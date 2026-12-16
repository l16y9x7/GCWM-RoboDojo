"""Single-actor entry point for the shared GCWM_15 runtime."""

import os
from typing import Any

from XPolicyLab.policy.GCWM_15.model import Model as BaseModel


class Model(BaseModel):
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__(model_cfg)
        self.cfg["model"] = self.cfg.get("model") or os.environ.get("GCWM_MODEL") or "gpt-6-sol"
        self.cfg["openai_options"] = {
            **(self.cfg.get("openai_options") or {}),
            "lite_mode": True,
            "execution_reviewer": False,
        }
