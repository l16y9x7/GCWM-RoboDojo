"""Bootstrap the frozen real-physics probe against an independent asset release."""
from __future__ import annotations
import argparse
import json
import runpy
import sys
from .bootstrap import RUNTIME_ROOT, asset_preflight


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--assets-root", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args, rest = parser.parse_known_args(argv)
    proof = asset_preflight(args.assets_root)
    if args.preflight_only:
        print(json.dumps(proof, indent=2))
        return
    path = RUNTIME_ROOT / "smoke_tableware.py"
    sys.argv = [str(path), *rest]
    runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
