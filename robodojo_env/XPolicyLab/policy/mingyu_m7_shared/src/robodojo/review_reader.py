"""Optional host-side three-image observation. No model is used by the frame selectors."""

from __future__ import annotations

import json
import os

from .review import image_bytes


class ThreeFrameReader:
    def __init__(self, model, base_url, key, *, task="", effort="high", transport=None):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = key
        self.task = task
        self.effort = effort
        self.transport = transport or self._post

    @classmethod
    def from_environment(cls, task):
        model = os.environ.get("ROBODOJO_REVIEW_READER_MODEL", "").strip()
        if not model:
            return None
        url = os.environ.get("ROBODOJO_REVIEW_BASE_URL", "").strip()
        key = os.environ.get("ROBODOJO_REVIEW_API_KEY", "").strip()
        if not url or not key:
            raise ValueError(
                "set ROBODOJO_REVIEW_BASE_URL and ROBODOJO_REVIEW_API_KEY for the reader"
            )
        return cls(
            model, url, key, task=task, effort=os.environ.get("ROBODOJO_REVIEW_EFFORT", "high")
        )

    def _post(self, body):
        import httpx

        response = httpx.post(
            self.url, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=20.0
        )
        response.raise_for_status()
        return response.json()

    def read(self, frames, picks):
        from .openai_runtime import image_part

        candidates = sorted(
            (p for p in picks if p.reason in ("peak", "extra_peak", "uniform", "uniform_fill")),
            key=lambda p: (
                p.rank is None,
                p.rank or 0,
                abs(2 * p.index - len(frames) + 1),
                p.index,
            ),
        )
        for candidate in candidates:
            i, cam = candidate.index, candidate.camera
            if i < 2 or frames[i - 1]["seq"] + 1 != frames[i]["seq"]:
                continue
            if all(cam in frames[j]["images"] for j in (0, i - 1, i)):
                break
        else:
            return {"status": "insufficient_frames"}
        indices = (0, i - 1, i)
        seqs = [frames[j]["seq"] for j in indices]
        metadata = dict(model=self.model, effort=self.effort, camera=cam, seqs=seqs)
        instruction = (
            "Compare the object to the fingers and the scene across the start, previous "
            "and current RGB images. Report directly visible changes and uncertainty. "
            "Answer JSON with observation (string), uncertainty (string), and evidence "
            "(list of the supplied integer seq values)."
        )
        context = dict(task=self.task, current_action=frames[i].get("tool"), camera=cam)
        content = [{"type": "text", "text": instruction + "\n" + json.dumps(context)}]
        try:
            for j in indices:
                content.append({"type": "text", "text": f"seq {frames[j]['seq']}"})
                content.append(image_part(image_bytes(frames[j]["images"][cam])))
            body = dict(model=self.model, messages=[{"role": "user", "content": content}])
            if self.effort:
                body["reasoning_effort"] = self.effort
            response = self.transport(body)
            answer = json.loads(response["choices"][0]["message"]["content"])
            evidence = answer["evidence"]
            if (
                not isinstance(answer["observation"], str)
                or not isinstance(answer["uncertainty"], str)
                or not isinstance(evidence, list)
                or not evidence
                or any(type(seq) is not int or seq not in seqs for seq in evidence)
            ):
                raise ValueError("invalid observation or frame citation")
            return dict(
                status="ok",
                **metadata,
                observation=answer["observation"][:1200],
                uncertainty=answer["uncertainty"][:500],
                evidence=evidence,
            )
        except Exception as exc:
            # Keep raw pixels available to the main policy on a transport or schema failure.
            return dict(status="unavailable", error_type=type(exc).__name__, **metadata)
