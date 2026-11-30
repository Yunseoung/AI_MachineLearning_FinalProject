"""
[Assignment 3 - Step 4] Results & Analysis

Compare the motion before and after post-processing:
    Raw  vs  Provided (height correction)  vs  Enhanced (bonus: smoothing)

Metrics (lower = better):
    Jitter       mean joint acceleration (m/s^2)                 -> smoothness
    Bone CV      variation of limb bone length (%)               -> body consistency
    Below floor  % of joint values under y = 0                   -> floor contact
    Floor std    std of the lowest foot height over time (cm)    -> floor stability
    Clamped      % of joint values cut to 0 (provided method)

Run p1_2_post_processing.py first.
Usage (inside final_project/):
    python scripts/p1_3_compare_results.py
Output:
    data/figures/compare.png
    data/figures/compare_metrics.png
    data/figures/compare_metrics.csv
"""

import os
import sys
from glob import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import POSE_CONNECTIONS

PROC_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "data", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

FPS = 30.0
plt.rcParams["font.family"] = ["DejaVu Sans", "Malgun Gothic"]
plt.rcParams["axes.unicode_minus"] = False

METHODS = [("raw", "Raw", "#f47230"),
           ("target", "Provided", "#257de0"),
           ("enhanced", "Enhanced (bonus)", "#00b894")]

L_HIP, R_HIP, R_WRIST = 23, 24, 16
FOOT_JOINTS = [27, 28, 29, 30, 31, 32]
LIMB_BONES = [(11, 13), (13, 15), (12, 14), (14, 16),   # arms
              (23, 25), (25, 27), (24, 26), (26, 28)]   # legs


# ---------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------
def jitter(seq):
    acc = np.diff(seq, n=2, axis=0) * FPS ** 2
    return np.linalg.norm(acc, axis=2).mean()


def bone_cv(seq):
    cvs = []
    for a, b in LIMB_BONES:
        length = np.linalg.norm(seq[:, a] - seq[:, b], axis=1)
        cvs.append(length.std() / length.mean())
    return np.mean(cvs) * 100


def below_floor(seq):
    return (seq[:, :, 1] < -1e-4).mean() * 100


def floor_std(seq):
    return seq[:, FOOT_JOINTS, 1].min(axis=1).std() * 100


def clamped_ratio(raw):
    """% of values the provided method forces to 0 (they were under the toe)."""
    toe = np.minimum(raw[:, 31, 1], raw[:, 32, 1])
    return ((raw[:, :, 1] - toe[:, None]) < -1e-4).mean() * 100


def compute_metrics(seqs):
    rows = []
    for key, label, _ in METHODS:
        s = seqs[key]
        rows.append({
            "method": label,
            "jitter (m/s^2)": jitter(s),
            "bone CV (%)": bone_cv(s),
            "below floor (%)": below_floor(s),
            "floor std (cm)": floor_std(s),
            "clamped (%)": clamped_ratio(seqs["raw"]) if key == "target" else 0.0,
        })
    return pd.DataFrame(rows).set_index("method")


# ---------------------------------------------------------------
# Figures
# ---------------------------------------------------------------
def draw_skeleton(ax, pts, dx, color, lw=2.0):
    for a, b in POSE_CONNECTIONS:
        ax.plot([pts[a, 0] + dx, pts[b, 0] + dx], [pts[a, 1], pts[b, 1]],
                color=color, lw=lw, solid_capstyle="round")
    ax.scatter(pts[11:, 0] + dx, pts[11:, 1], s=7, color=color, zorder=3)


def style(ax):
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def compare_figure(seqs, df, out_path):
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 1.1, 1.0], hspace=0.5, wspace=0.25)
    T = len(seqs["raw"])
    pick = np.linspace(0, T - 1, 7).astype(int)

    # Row 1: raw skeletons (hip-centred -> legs under y = 0)
    ax = fig.add_subplot(gs[0, :])
    for k, t in enumerate(pick):
        draw_skeleton(ax, seqs["raw"][t], k * 1.3, METHODS[0][2])
        ax.text(k * 1.3, -1.0, f"frame {t}", ha="center", fontsize=8)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_ylim(-1.1, 0.9)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_ylabel("y (m)")
    ax.set_title("Raw – pelvis at y = 0, legs go under the floor line", loc="left",
                 fontweight="bold")

    # Row 2: provided (blue) vs enhanced (aqua, shifted right) on the floor
    ax = fig.add_subplot(gs[1, :])
    for k, t in enumerate(pick):
        draw_skeleton(ax, seqs["target"][t], k * 1.3, METHODS[1][2])
        draw_skeleton(ax, seqs["enhanced"][t], k * 1.3 + 0.45, METHODS[2][2], lw=1.6)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_ylim(-0.1, 1.6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_ylabel("y (m)")
    ax.set_title("Provided (blue)  vs  Enhanced (aqua, shifted right) – both stand on y = 0",
                 loc="left", fontweight="bold")

    frames = np.arange(T)

    # Row 3a: pelvis height above floor
    ax = fig.add_subplot(gs[2, 0])
    for key, label, c in METHODS:
        ax.plot(frames, seqs[key][:, [L_HIP, R_HIP], 1].mean(1) * 100, color=c,
                lw=2.2 if key == "enhanced" else 1.3, label=label)
    ax.set_title("Pelvis height above floor (cm)", loc="left", fontweight="bold")
    ax.set_xlabel("frame")
    ax.legend(frameon=False, fontsize=8)
    style(ax)

    # Row 3b: right wrist height, 60-frame zoom -> jitter
    ax = fig.add_subplot(gs[2, 1])
    mid = T // 2
    z = slice(max(mid - 30, 0), min(mid + 30, T))
    for key, label, c in METHODS[1:]:
        ax.plot(frames[z], seqs[key][z, R_WRIST, 1] * 100, color=c,
                lw=2.2 if key == "enhanced" else 1.3, label=label,
                marker="o" if key == "target" else None, ms=3)
    ax.set_title("Right wrist height, 60-frame zoom (cm)", loc="left", fontweight="bold")
    ax.set_xlabel("frame")
    ax.legend(frameon=False, fontsize=8)
    style(ax)

    # Row 3c: metric table
    ax = fig.add_subplot(gs[2, 2])
    ax.axis("off")
    cols = ["jitter (m/s^2)", "bone CV (%)", "below floor (%)", "floor std (cm)", "clamped (%)"]
    cell = [[c] + [f"{df.loc[m, c]:.2f}" for m in df.index] for c in cols]
    tb = ax.table(cellText=cell, colLabels=["", "Raw", "Provided", "Enhanced"],
                  loc="center", cellLoc="center", colWidths=[0.40, 0.2, 0.22, 0.22])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.5)
    for (r, c), cl in tb.get_celld().items():
        cl.set_edgecolor("#dddddd")
        if r == 0 or c == 0:
            cl.set_text_props(fontweight="bold")
    ax.set_title("Metrics (lower = better)", loc="left", fontweight="bold")

    fig.suptitle("Before vs. after post-processing – lunge", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Saved → {out_path}")


def metrics_figure(df, out_path):
    panels = ["jitter (m/s^2)", "bone CV (%)", "below floor (%)", "floor std (cm)"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    colors = [c for *_, c in METHODS]
    names = ["Raw", "Provided", "Enhanced"]
    for ax, col in zip(axes, panels):
        vals = df[col].values
        bars = ax.bar(names, vals, color=colors, width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center",
                    va="bottom", fontsize=9)
        ax.set_title(col, loc="left", fontweight="bold")
        ax.set_ylim(0, max(vals.max() * 1.2, 1e-3))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Metrics per method (lower = better)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Saved → {out_path}")


def main():
    raw_paths = sorted(glob(os.path.join(PROC_DIR, "*_raw.npy")))
    if not raw_paths:
        print("No processed files. Run p1_2_post_processing.py first.")
        return
    base = raw_paths[0][:-len("_raw.npy")]
    seqs = {key: np.load(f"{base}_{key}.npy") for key, *_ in METHODS}
    print(f"Loaded: {os.path.basename(base)}  shape {seqs['raw'].shape}")

    df = compute_metrics(seqs)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    print("\n========== Metrics (lower = better) ==========")
    print(df.round(2))
    j_raw, j_prov, j_enh = df["jitter (m/s^2)"].values
    print(f"\nJitter: provided {100 * (j_prov - j_raw) / j_raw:+.1f} %,"
          f" enhanced {100 * (j_enh - j_raw) / j_raw:+.1f} % (vs raw)")

    df.to_csv(os.path.join(FIG_DIR, "compare_metrics.csv"), encoding="utf-8-sig")
    compare_figure(seqs, df, os.path.join(FIG_DIR, "compare.png"))
    metrics_figure(df, os.path.join(FIG_DIR, "compare_metrics.png"))


if __name__ == "__main__":
    main()
