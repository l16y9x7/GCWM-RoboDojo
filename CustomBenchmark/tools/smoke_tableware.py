"""Run the real three-phase/14-check asset+reward probe without a policy."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from custom_benchmark.simulation.smoke import main

if __name__ == "__main__":
    main()
