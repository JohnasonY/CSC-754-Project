"""Compare the final frozen policy with fixed-time control on one validation case."""
import json
from pathlib import Path

from experiments.state_fine_actions.validation import run_validation


def main():
    folder = Path(__file__).resolve().parent / "experiments/state_fine_actions"
    manifest = json.loads((folder / "data/manifest.json").read_text())
    case = next(case for case in manifest["cases"] if case["split"] == "validation")
    table = folder / "results/qualified_controller.npy"
    for controller in ("q_learning", "fixed_time"):
        print(json.dumps(run_validation((case, table, controller)), indent=2))


if __name__ == "__main__":
    main()
