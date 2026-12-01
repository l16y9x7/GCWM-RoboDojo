"""Publish native RoboDojo results and artifacts to the 211 result store."""
from __future__ import annotations

import json
import http.client
import logging
import mimetypes
from pathlib import Path
import urllib.parse
import urllib.request

LOG = logging.getLogger("robodojo_sim_execution")


class ResultPublisher:
    def __init__(self, base_url: str, token: str = "", timeout_s: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_s = timeout_s

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(self.base_url + path, data=raw, headers=headers, method=method)
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            value = json.loads(response.read().decode("utf-8"))
        if not isinstance(value, dict):
            raise RuntimeError("result API returned a non-object response")
        return value

    def snapshot_request(self, job: str) -> dict:
        return self._request("GET", f"/v1/snapshot-jobs/{job}/request")

    def continuation_state(self, job: str) -> dict:
        return self._request("GET", f"/v1/snapshot-inputs/{job}")

    def save_snapshot(self, job: str, run: str, directory: Path):
        self._request("POST", f"/v1/snapshot-jobs/{job}/output", {
            "simulation_run_id": run,
            "state": json.loads((directory / "state.json").read_bytes()),
            "outcome": json.loads((directory / "outcome.json").read_bytes()),
        })

    def register(self, payload: dict, result: dict, report_path: str) -> dict:
        identity = {
            key: payload[key]
            for key in (
                "batch_id", "item_id", "execution_id", "simulation_run_id",
                "node_id", "resource_pool_id", "workstation_id", "process_id", "gpu_id",
                "policy_id", "policy_instance_id", "policy_session_id", "config_version",
            )
            if payload.get(key) is not None
        }
        layout_id = payload.get("layout_id")
        if layout_id is None:
            directory = Path(report_path).parent
            history = next((p for p in (directory/"actions.json", directory/"episode_0000000_actions.json") if p.is_file()), None)
            if history:
                layout_id = json.loads(history.read_bytes())["layout"]
        return self._request("POST", "/v1/results", {
            "result_id": payload["simulation_run_id"], "identity": identity,
            "task_name": payload["task_name"],
            "policy_id": payload.get("policy_id") or payload.get("policy_name"),
            "seed": int(payload.get("seed", 0)), "result": result,
            **({"layout_id": layout_id} if layout_id is not None else {}),
            "report_path": report_path,
        })

    def publish_files(self, payload: dict, files: list[tuple[Path, str]]) -> dict:
        batch = urllib.parse.quote(payload["batch_id"], safe="")
        result_id = urllib.parse.quote(payload["simulation_run_id"], safe="")
        uploaded = []
        errors = []
        for source, kind in files:
            if kind == "video":
                continue
            try:
                uploaded.append(self._upload(batch, result_id, source, kind))
            except Exception as exc:  # An artifact failure never changes the simulation verdict.
                message = f"{source.name}: {exc}"
                errors.append(message)
                LOG.exception("artifact_upload_failed simulation_run_id=%s file=%s",
                              payload["simulation_run_id"], source.name)
        status = "complete" if files and not errors else "partial" if uploaded else "failed"
        self._request("POST", f"/v1/results/{batch}/{result_id}/finalize", {
            "artifact_status": status, "artifact_error": "; ".join(errors),
            "started_at": payload.get("started_at"),
            "finished_at": payload.get("finished_at"),
            "duration_seconds": payload.get("duration_seconds"),
        })
        return {"status": status, "uploaded": uploaded, "errors": errors}

    def publish_videos(self, payload: dict, files: list[tuple[Path, str]]) -> dict:
        batch = urllib.parse.quote(payload["batch_id"], safe="")
        result_id = urllib.parse.quote(payload["simulation_run_id"], safe="")
        uploaded = []
        errors = []
        cameras = set()
        video_files = [(source, kind) for source, kind in files if kind == "video"]
        for source, _kind in video_files:
            camera = self._camera(source.name)
            if camera is None:
                errors.append(f"{source.name}: camera could not be identified")
                continue
            if camera in cameras:
                errors.append(f"{source.name}: duplicate {camera} camera video")
                continue
            cameras.add(camera)
            try:
                uploaded.append(self._upload_video(batch, result_id, source, camera))
            except Exception as exc:
                errors.append(f"{source.name}: {exc}")
                LOG.exception("video_upload_failed simulation_run_id=%s file=%s",
                              payload["simulation_run_id"], source.name)
        if not video_files:
            status = "none"
        elif len(cameras) == 3 and not errors and len(uploaded) == 3:
            status = "complete"
        elif uploaded:
            status = "partial"
        else:
            status = "failed"
        self._request("POST", f"/v1/videos/{batch}/{result_id}/finalize", {
            "video_status": status, "video_error": "; ".join(errors),
        })
        return {"video_status": status, "uploaded": uploaded, "errors": errors}

    def _upload(self, batch: str, result_id: str, source: Path, kind: str) -> dict:
        size = source.stat().st_size
        archive_name = {"episode_0000000_actions.json": "actions.json",
                        "episode_0000000_frames.zip": "command_frames.zip"}.get(source.name, source.name)
        filename = urllib.parse.quote(archive_name, safe="")
        headers = {
            "Content-Type": mimetypes.guess_type(source.name)[0] or "application/octet-stream",
            "Content-Length": str(size), "X-Artifact-Kind": kind,
            "X-Artifact-Source-Name": source.name,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        path = f"/v1/results/{batch}/{result_id}/artifacts/{filename}"
        parsed = urllib.parse.urlsplit(self.base_url)
        connection_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        connection = connection_type(parsed.hostname, parsed.port, timeout=max(self.timeout_s, 1800))
        try:
            connection.putrequest("PUT", parsed.path.rstrip("/") + path)
            for name, value in headers.items():
                connection.putheader(name, value)
            connection.endheaders()
            with source.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    connection.send(chunk)
            response = connection.getresponse()
            raw = response.read()
            if response.status < 200 or response.status >= 300:
                raise RuntimeError(f"artifact API returned HTTP {response.status}: {raw[:500].decode(errors='replace')}")
            value = json.loads(raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise RuntimeError("artifact API returned a non-object response")
            return value
        finally:
            connection.close()

    def _upload_video(self, batch: str, result_id: str, source: Path, camera: str) -> dict:
        size = source.stat().st_size
        filename = urllib.parse.quote(source.name, safe="")
        headers = {
            "Content-Type": mimetypes.guess_type(source.name)[0] or "video/mp4",
            "Content-Length": str(size), "X-Video-Camera": camera,
            "X-Video-Filename": source.name, "X-Artifact-Source-Name": source.name,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        path = f"/v1/videos/{batch}/{result_id}/{camera}/{filename}"
        parsed = urllib.parse.urlsplit(self.base_url)
        connection_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        connection = connection_type(parsed.hostname, parsed.port, timeout=max(self.timeout_s, 1800))
        try:
            connection.putrequest("PUT", parsed.path.rstrip("/") + path)
            for name, value in headers.items():
                connection.putheader(name, value)
            connection.endheaders()
            with source.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    connection.send(chunk)
            response = connection.getresponse()
            raw = response.read()
            if response.status < 200 or response.status >= 300:
                raise RuntimeError(f"video API returned HTTP {response.status}: {raw[:500].decode(errors='replace')}")
            value = json.loads(raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise RuntimeError("video API returned a non-object response")
            return value
        finally:
            connection.close()

    @staticmethod
    def _camera(filename: str) -> str | None:
        name = filename.lower()
        if "cam_head" in name or "_head_" in name or name.startswith("head"):
            return "head"
        if "cam_left_wrist" in name or "_left_wrist_" in name or name.startswith("left_wrist"):
            return "left_wrist"
        if "cam_right_wrist" in name or "_right_wrist_" in name or name.startswith("right_wrist"):
            return "right_wrist"
        return None


def result_files(report_path: str, log_path: str) -> list[tuple[Path, str]]:
    report = Path(report_path)
    files: list[tuple[Path, str]] = []
    if report.is_file():
        files.append((report, "result"))
    for path in sorted(report.parent.glob("*.mp4")):
        if path.is_file() and path.stat().st_size and ".tmp." not in path.name:
            files.append((path, "video"))
    history = report.parent / "episode_0000000_actions.json"
    if history.is_file() and not (report.parent / "actions.json").is_file():
        # The single-workstation evaluator already has its own report directory.
        files.append((history, "other"))
    frames = report.parent / "episode_0000000_frames.zip"
    if frames.is_file() and not (report.parent / "command_frames.zip").exists():
        files.append((frames, "other"))
    for name in ("robodojo.json", "batch_runtime.json", "actions.json", "command_frames.zip"):
        path = report.parent / name
        if path.is_file():
            files.append((path, "other"))
    log = Path(log_path)
    if log.is_file() and log.stat().st_size:
        files.append((log, "log"))
    return files
