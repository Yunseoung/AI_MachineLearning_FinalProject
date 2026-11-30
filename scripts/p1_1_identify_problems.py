"""
[Assignment 3 - Step 2] Problem Identification

Visualize the raw BlazePose 3D motion and measure its problems.

  1) Floor     : data is hip-centred (pelvis = origin), so the feet are below
                 y = 0 and their height changes every frame -> no real ground.
  2) Jitter    : joints shake from frame to frame (large acceleration spikes).
  3) Bone length: bone lengths (e.g. thigh, shin) change over time,
                 although a real person's bones never change.
  4) Visibility: occluded joints have low confidence (visibility < 0.5).

Usage (run inside final_project/):
  python scripts/p1_1_identify_problems.py           # print + save figure + 3D viewer
  python scripts/p1_1_identify_problems.py --no-vis  # print + save figure only

Output:
  data/figures/raw_problems.png
"""

import os
import sys
import argparse
from glob import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser, POSE_CONNECTIONS

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
FIG_DIR = os.path.join(ROOT, "data", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

FPS = 30.0
plt.rcParams["font.family"] = ["DejaVu Sans", "Malgun Gothic"]
plt.rcParams["axes.unicode_minus"] = False

# BlazePose joint indices
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_TOE, R_TOE = 31, 32
R_WRIST = 16

BONES = {  # name: (joint a, joint b)
    "L thigh": (L_HIP, L_KNEE), "R thigh": (R_HIP, R_KNEE),
    "L shin": (L_KNEE, L_ANKLE), "R shin": (R_KNEE, R_ANKLE),
}


def load_raw(npz_path):
    """Return raw sequence (T,33,3), visibility (T,33) and detected frame numbers."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    df = df.astype(float).sort_values(["frame", "landmark"])
    frames = df["frame"].unique().astype(int)
    T = len(frames)
    seq = df[["x", "y", "z"]].values.reshape(T, 33, 3)
    vis = df["visibility"].values.reshape(T, 33)
    return seq, vis, frames


def analyze(seq, vis, frames):
    """Compute the problem metrics and print them."""
    foot_y = np.minimum(seq[:, L_TOE, 1], seq[:, R_TOE, 1])          # lowest toe height
    vel = np.linalg.norm(np.diff(seq, axis=0), axis=2) * FPS          # (T-1,33) m/s
    acc = np.linalg.norm(np.diff(seq, n=2, axis=0), axis=2) * FPS**2  # (T-2,33) m/s^2
    bone = {k: np.linalg.norm(seq[:, a] - seq[:, b], axis=1) for k, (a, b) in BONES.items()}
    bone_cv = np.mean([v.std() / v.mean() for v in bone.values()]) * 100

    total = frames.max() + 1
    print("\n========== Raw data problems ==========")
    print(f"Frames detected        : {len(frames)} / {total}")
    print(f"[Floor]   lowest toe y : {foot_y.min():.3f} ~ {foot_y.max():.3f} m "
          f"(moves {(foot_y.max() - foot_y.min()) * 100:.1f} cm, always below 0)")
    print(f"[Floor]   pelvis y     : {seq[:, [L_HIP, R_HIP], 1].mean():.3f} m (fixed at origin)")
    print(f"[Jitter]  mean accel.  : {acc.mean():.1f} m/s^2  (max {acc.max():.1f})")
    print(f"[Bone]    length CV    : {bone_cv:.1f} %  (0 % = constant length)")
    for k, v in bone.items():
        print(f"           {k:8s}: {v.min() * 100:.1f} ~ {v.max() * 100:.1f} cm")
    print(f"[Visib.]  joints < 0.5 : {(vis < 0.5).mean() * 100:.1f} %")
    return foot_y, vel, bone


def draw_skeleton(ax, pts, dx, color):
    """Front view (x, y) of one frame, shifted by dx."""
    for a, b in POSE_CONNECTIONS:
        ax.plot([pts[a, 0] + dx, pts[b, 0] + dx], [pts[a, 1], pts[b, 1]], color=color, lw=2)
    ax.scatter(pts[11:, 0] + dx, pts[11:, 1], s=8, color=color, zorder=3)


def save_figure(seq, frames, foot_y, vel, bone, title, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"Raw 3D motion problems – {title}", fontsize=13, fontweight="bold")

    # (a) skeleton snapshots with the y = 0 line
    ax = axes[0, 0]
    pick = np.linspace(0, len(seq) - 1, 5).astype(int)
    for k, t in enumerate(pick):
        draw_skeleton(ax, seq[t], k * 1.0, "#f47230")
        ax.text(k * 1.0, -0.98, f"frame {frames[t]}", ha="center", fontsize=8)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.text(4.45, 0.04, "y = 0", fontsize=8)
    ax.set_ylim(-1.05, 0.9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_ylabel("height y (m)")
    ax.set_title("(a) Hip-centred: pelvis at y=0, feet below the 'floor'", loc="left")

    # (b) lowest toe height over time
    ax = axes[0, 1]
    ax.plot(frames, foot_y * 100, color="#f47230")
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("frame")
    ax.set_ylabel("cm")
    ax.set_title("(b) Lowest toe height – floor level is not fixed", loc="left")

    # (c) joint speed -> jitter spikes
    ax = axes[1, 0]
    ax.plot(frames[1:], vel[:, R_WRIST], color="#257de0", lw=1, label="right wrist")
    ax.plot(frames[1:], vel[:, L_ANKLE], color="#f47230", lw=1, label="left ankle")
    ax.set_xlabel("frame")
    ax.set_ylabel("speed (m/s)")
    ax.legend(frameon=False)
    ax.set_title("(c) Joint speed – sudden spikes = jitter", loc="left")

    # (d) bone length over time
    ax = axes[1, 1]
    for k, v in bone.items():
        ax.plot(frames, v * 100, lw=1.2, label=k)
    ax.set_xlabel("frame")
    ax.set_ylabel("length (cm)")
    ax.legend(frameon=False, ncol=2)
    ax.set_title("(d) Bone length changes over time", loc="left")

    for a in axes.flat[1:]:
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"\n📊 Saved figure → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-vis", action="store_true", help="skip the 3D viewer")
    args = parser.parse_args()

    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*.npz")))
    if not paths:
        print("No npz in data/raw_keypoints. Run p1_create_raw_keypoints.py first.")
        return
    path = paths[0]
    print(f"Loaded: {os.path.basename(path)}")

    seq, vis, frames = load_raw(path)
    print(f"Shape: {seq.shape}  (frames, joints, xyz)")
    foot_y, vel, bone = analyze(seq, vis, frames)
    save_figure(seq, frames, foot_y, vel, bone, "lunge",
                os.path.join(FIG_DIR, "raw_problems.png"))

    if not args.no_vis:
        print("\n3D viewer: open the address printed by viser (usually http://localhost:8080)")
        print("Stop with Ctrl + C")
        PoseViser(fps=FPS).play_sequence(seq)


if __name__ == "__main__":
    main()
