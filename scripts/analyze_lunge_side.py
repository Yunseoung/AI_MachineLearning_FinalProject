"""
Failure analysis: lunge accuracy on the test video split by which foot is forward.
Forward foot = ankle closer to the camera (smaller z) over the window
(MediaPipe 27 = left ankle, 28 = right ankle).

    python scripts/analyze_lunge_side.py --exps exp0_baseline exp1_mirror
"""
from pathlib import Path
from importlib import import_module
import argparse
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
p2 = import_module("p2_create_dataset")
load_model = import_module("p3_train_mlp").load_model

TEST_NPZ = ROOT / "data" / "test_keypoints" / "lunge" / "test_lunge_front.npz"
THRESH = 0.05   # metres of z difference to call a foot "forward"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+",
                    default=["exp0_baseline", "exp1_mirror", "exp2_resample", "exp3_cnn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    labels = json.load(open(ROOT / "data" / "dataset" / "labels.json", encoding="utf-8"))
    X = np.asarray(p2.create_sequences(p2.load_raw_keypoints(TEST_NPZ)), dtype=np.float32)
    pts = X.reshape(len(X), X.shape[1], 33, 3)
    dz = (pts[:, :, 27, 2] - pts[:, :, 28, 2]).mean(1)       # >0: right foot forward
    side = np.where(dz > THRESH, "right", np.where(dz < -THRESH, "left", "even"))
    print("windows:", {s: int((side == s).sum()) for s in ["right", "left", "even"]})

    rows = []
    for exp in args.exps:
        for s in ["right", "left"]:
            accs = []
            for seed in args.seeds:
                m = load_model(exp, seed, X.shape[1], X.shape[2], len(labels))
                with torch.no_grad():
                    pred = m(torch.tensor(X[side == s])).argmax(1).numpy()
                accs.append((pred == labels["lunge"]).mean())
                rows.append([exp, s, seed, f"{accs[-1]:.4f}"])
            print(f"{exp:15s} {s:5s}-foot forward: lunge acc "
                  f"{np.mean(accs):.2f} ± {np.std(accs, ddof=1):.2f}  per seed {np.round(accs, 2)}")


    out = ROOT / "results" / "lunge_side.csv"
    with open(out, "w", encoding="utf-8") as f:
        f.write("exp,forward_foot,seed,lunge_acc\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in rows)
    print("Saved:", out)


if __name__ == "__main__":
    main()
