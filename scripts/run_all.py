"""
Reproduce every experiment in the report from the committed keypoints.

    python scripts/run_all.py            # ~10 min on CPU

Order: p2 (dataset) -> p3 (train, seeds 0 1 2) -> p5 (test evaluation), for each experiment,
then the lunge failure analysis and the report figures. The dataset left in data/dataset
at the end is the final model's (Exp 3), which p4 / p6 use.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
SEEDS = ["0", "1", "2"]

EXPERIMENTS = [
    # name,            p2 flags,                     p3 model
    ("exp0_baseline", [],                            "mlp"),
    ("exp1_mirror",   ["--mirror"],                  "mlp"),
    ("exp2_resample", ["--mirror", "--resample"],    "mlp"),
    ("exp3_cnn",      ["--mirror", "--resample"],    "cnn"),
]


def run(*args):
    print("\n$ python", " ".join(args), flush=True)
    subprocess.run([PY, *args], cwd=ROOT, check=True)


def main():
    for f in ["results/runs.csv", "results/test_runs.csv"]:   # these files are appended to
        (ROOT / f).unlink(missing_ok=True)
    for name, p2_flags, model in EXPERIMENTS:
        run("scripts/p2_create_dataset.py", *p2_flags)
        for seed in SEEDS:
            run("scripts/p3_train_mlp.py", "--exp", name, "--model", model, "--seed", seed)
        run("scripts/p5_evaluate.py", "--exp", name, "--seeds", *SEEDS)
    run("scripts/analyze_lunge_side.py")
    run("scripts/p7_figures.py")


if __name__ == "__main__":
    main()
