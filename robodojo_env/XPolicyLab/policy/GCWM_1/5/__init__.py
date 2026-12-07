"""Allow older console clients to import GCWM_1.5.model and GCWM_1.5.deploy."""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[2] / "GCWM_15")]
