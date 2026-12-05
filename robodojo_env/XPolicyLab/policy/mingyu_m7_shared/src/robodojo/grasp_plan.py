"""Per-episode contact decisions, written as they happen in the Python-tool cells."""
import hashlib
from datetime import datetime, timezone
from pathlib import Path


SKILL = Path(__file__).with_name("knowledge") / "grasp-planning" / "SKILL.md"
MODES = ("single_left", "single_right", "brace", "handoff", "co_lift")


def _text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 1600:
        raise ValueError("Each planning field needs a short, nonempty string (up to 1600 characters).")
    return " ".join(value.split())


class GraspPlan:
    def __init__(self, directory: Path):
        skill = SKILL.read_bytes()
        (directory / "SKILL.md").write_bytes(skill)
        self.path = directory / "grasp-plan.md"
        self.skill_sha256 = hashlib.sha256(skill).hexdigest()
        self.cell = 0
        self.revisions = 0
        self.mode = None
        self.needs_plan = True
        self.error_count = 0
        self.open_errors: set[int] = set()
        if not self.path.exists():
            self.path.write_text("# 抓取与双臂过程记录\n", encoding="utf-8")
        self._append(f"## 回合开始 · {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n\n"
                     f"等待策略提交第一份计划。技能快照 SHA-256 `{self.skill_sha256}`。"
                     "动作格号可对照[原始动作回执](calls.live.jsonl)。")

    def _append(self, entry):
        with self.path.open("a", encoding="utf-8") as file:
            file.write("\n" + entry + "\n")

    def plan(self, mode, target, contact, balance, left, right, check, *, grasp=None, observer=None):
        if mode not in MODES:
            raise ValueError(f"Choose an arm mode from {', '.join(MODES)}.")
        values = [_text(v) for v in (target, contact, balance, left, right, check)]
        values += [_text(v) if v is not None else "未注明" for v in (grasp, observer)]
        labels = ("目标与阶段", "接触位置", "承重依据与不确定性", "左臂", "右臂", "如何核对", "抓法", "观察臂")
        rev = self.revisions + 1
        self._append(f"### 计划 {rev} · 格 {self.cell} · {mode}\n\n"
                     + "\n".join(f"- **{label}**　{v}" for label, v in zip(labels, values)))
        self.revisions, self.mode, self.needs_plan = rev, mode, False
        return f"Recorded plan {rev} ({mode})."

    def observe(self, evidence, revise=False, *, action=None, expected=None,
                suspected=None, next_change=None, resolves=None):
        if not self.revisions:
            raise ValueError("Record the intended stage with plan_grasp before logging its outcome.")
        if type(revise) is not bool:
            raise ValueError("revise must be True or False.")
        note = _text(evidence)
        details = (action, expected, suspected, next_change)
        prefix = f"- 格 {self.cell} · 计划 {self.revisions} · 策略观察"
        revision = " · 需要改计划" if revise else ""
        if resolves is not None:
            if any(value is not None for value in details):
                raise ValueError("Log a new error and resolve an existing error in separate calls.")
            if type(resolves) is not int or resolves not in self.open_errors:
                raise ValueError("resolves must name an open error in this episode.")
            self._append(f"{prefix} · 错误 {resolves} 已解决　{note}{revision}")
            self.open_errors.remove(resolves)
            receipt = f"Resolved error {resolves}."
        elif any(value is not None for value in details):
            action, expected, suspected, next_change = map(_text, details)
            number = self.error_count + 1
            self._append(f"{prefix} · 错误 {number} 未解决{revision}\n"
                         f"  - 动作　{action}\n  - 预期　{expected}\n  - 看到什么　{note}\n"
                         f"  - 怀疑原因（未确认）　{suspected}\n  - 下次只改什么　{next_change}")
            self.error_count = number
            self.open_errors.add(number)
            receipt = f"Recorded open error {number}."
        else:
            self._append(f"{prefix}　{note}{revision}")
            receipt = "Observation recorded."
        self.needs_plan |= revise
        return receipt

    def require_plan(self):
        if self.needs_plan:
            raise ValueError("Call plan_grasp(mode,target,contact,balance,left,right,check) "
                             "with the current evidence before moving. Camera reads and dry runs are available.")

    def grip_result(self, arm, payload):
        holding = payload.get("holding")
        width = payload.get("width_m")
        estimate = f" · 宽度估计 {width:.4f} m" if type(width) in (float, int) else ""
        self._append(f"- 格 {self.cell} · {arm} 闭爪回执 holding={holding}{estimate}"
                     + (" · 下一次动作前重新规划" if holding is False else ""))
        if holding is False:
            self.needs_plan = True

    def finish(self, status):
        self._append(f"**回合结束**　{status} · 本次共提交 {self.revisions} 份计划。")
        return dict(document=self.path.name, skill="SKILL.md", skill_sha256=self.skill_sha256,
                    revisions=self.revisions, last_mode=self.mode, needs_plan=self.needs_plan,
                    errors=self.error_count, open_errors=sorted(self.open_errors))
