"""Independent metadata boundary for converted rigid assets."""
import json
from pathlib import Path


def load_object_metadata(modeldir, index):
    path = Path(modeldir) / f"{index:05d}" / "metadata.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("geometry"), dict) or not data["geometry"]:
        raise ValueError(f"Missing geometry metadata: {path}")
    return {key: data.get(key, {}) for key in ("physics", "visual", "geometry", "active", "passive")}
