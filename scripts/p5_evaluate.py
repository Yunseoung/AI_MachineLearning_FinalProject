"""
Evaluate trained checkpoints on the self-filmed TEST videos (never used for training).

    python scripts/p5_evaluate.py --exp exp0_baseline --seeds 0 1 2

Outputs (results/):
  test_runs.csv                        one row per (exp, seed): window acc, video acc
  <exp>_test_windows.csv               every window: time, true, pred, confidence (seed 0)
  figures/<exp>_test_confusion.png     window-level confusion matrix (sum over seeds)
"""
from pathlib import Path
from importlib import import_module
import argparse
import csv
import json
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
p2 = import_module("p2_create_dataset")
ActionMLP = import_module("p3_train_mlp").ActionMLP

TEST_DIR = ROOT / "data" / "test_keypoints"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
FIG_DIR = RESULT_DIR / "figures"


def load_test_windows(labels, resample=False):
    """Return list of (video_name, true_label_id, windows (N,30,99), start_times (N,))."""
    videos = []
    for class_dir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
        for path in sorted(class_dir.glob("*.npz")):
            segments, fps = p2.load_motion_segments(path, resample)
            seqs, starts, offset = [], [], 0
            for motion in segments:     # test videos: 100% detected -> one segment
                s = p2.create_sequences(motion)
                seqs.extend(s)
                starts.extend(offset + np.arange(len(s)) * p2.STRIDE / fps)
                offset += len(motion) / fps
            starts = np.asarray(starts)
            videos.append((path.stem, labels[class_dir.name],
                           np.asarray(seqs, dtype=np.float32), starts))
    return videos


def predict(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X)), dim=1).numpy()


def plot_confusion(cm, class_names, title, out_path):
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.0%})", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="exp0_baseline")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    prep_path = LABEL_PATH.parent / "preprocess.json"
    prep = json.load(open(prep_path)) if prep_path.exists() else {}
    print("Preprocessing (from p2):", prep)
    videos = load_test_windows(labels, resample=prep.get("resample", False))
    n_cls = len(labels)
    input_size = videos[0][2].shape[1] * videos[0][2].shape[2]

    cm_total = np.zeros((n_cls, n_cls), dtype=int)
    rows = []
    for seed in args.seeds:
        model = ActionMLP(input_size=input_size, num_classes=n_cls)
        model.load_state_dict(torch.load(MODEL_DIR / f"{args.exp}_seed{seed}.pth",
                                         weights_only=True))
        model.eval()

        correct = total = video_correct = 0
        per_video = []
        for name, y, X, starts in videos:
            probs = predict(model, X)
            pred = probs.argmax(1)
            for p in pred:
                cm_total[y, p] += 1
            correct += (pred == y).sum()
            total += len(pred)
            video_pred = probs.mean(0).argmax()      # same rule as p4: average softmax
            video_correct += int(video_pred == y)
            per_video.append(f"{name}:{(pred == y).mean():.2f}->{names[video_pred]}")

            if seed == args.seeds[0]:
                for t, pr in zip(starts, probs):
                    rows.append([name, f"{t:.2f}", f"{t + p2.SEQ_LENGTH / 30:.2f}",
                                 names[y], names[pr.argmax()], f"{pr.max():.3f}"]
                                + [f"{v:.3f}" for v in pr])

        win_acc = correct / total
        print(f"seed {seed}: window acc {win_acc:.3f} | video acc "
              f"{video_correct}/{len(videos)} | " + "  ".join(per_video))

        out = RESULT_DIR / "test_runs.csv"
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["exp", "seed", "test_window_acc", "test_video_acc", "n_windows"])
            w.writerow([args.exp, seed, f"{win_acc:.4f}",
                        f"{video_correct / len(videos):.4f}", total])

    with open(RESULT_DIR / f"{args.exp}_test_windows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "start_sec", "end_sec", "true", "pred", "confidence"]
                   + [f"p_{n}" for n in names])
        w.writerows(rows)

    accs = np.diag(cm_total).sum() / cm_total.sum()
    plot_confusion(cm_total, names,
                   f"{args.exp}\ntest windows, seeds {args.seeds}, acc {accs:.2f}",
                   FIG_DIR / f"{args.exp}_test_confusion.png")
    print("\nConfusion (rows=true, sum over seeds):", names)
    print(cm_total)


if __name__ == "__main__":
    main()
