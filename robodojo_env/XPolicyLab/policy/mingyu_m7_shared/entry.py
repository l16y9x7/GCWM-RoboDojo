"""Load this external package through the normal XPolicyLab policy server."""
import sys
from pathlib import Path

from XPolicyLab import policy, setup_policy_server

package_dir = Path(__file__).resolve().parent
policy.__path__.insert(0, str(package_dir.parent))

if sys.argv[1:] == ["--check"]:
    from importlib import import_module

    import cv2
    import yaml
    from PIL import Image

    config = yaml.safe_load((package_dir / "deploy.yml").read_bytes())
    model = import_module(f"XPolicyLab.policy.{config['policy_name']}.model").Model(config)
    assert model.features.image_manager == config["policy_features"].get("image_manager", False)
    assert model.features.observer_arm == config["policy_features"].get("observer_arm", False)
    assert cv2.calcOpticalFlowFarneback and Image.Resampling.BOX
    print("M7 policy, configuration and image dependencies loaded")
else:
    setup_policy_server.main(setup_policy_server.parse_args_and_config())
