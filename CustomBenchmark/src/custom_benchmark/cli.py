"""Read-only catalog entry point; simulation is loaded only for an explicit run."""
import argparse
import json

from .registry import capabilities, load_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["catalog", "capabilities"])
    args = parser.parse_args()
    print(json.dumps(load_manifest() if args.command == "catalog" else capabilities(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
