"""Paths for the private runtime; there is deliberately no legacy fallback."""
import os
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parents[1])
BENCHMARK = "CustomBenchmark"
_assets = os.environ.get("CUSTOM_BENCHMARK_ASSETS_ROOT")
if not _assets or not Path(_assets).is_absolute():
    raise RuntimeError("Set CUSTOM_BENCHMARK_ASSETS_ROOT to the independent absolute Assets directory")
ASSETS_PATH = str(Path(_assets).resolve(strict=True))
OBJECTS_PATH = str(Path(ASSETS_PATH) / "Object" / BENCHMARK)
ROBOTS_PATH = str(Path(ASSETS_PATH) / "Robots")
ENV_CONFIG_PATH = str(Path(ROOT_DIR) / "env_cfg")
ENV_REGEX_NAMESPACE = "{ENV_REGEX_NS}"
BATCH_NUM = 1
USD_PATH = os.environ.get("CUSTOM_BENCHMARK_USD_ASSET_PREFIX") or None
