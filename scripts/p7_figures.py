"""
Report figures from the CSVs in results/  ->  results/figures/*.png

    python scripts/p7_figures.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"

# reference palette, first three categorical slots (validated all-pairs) + text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

EXPS = ["exp0_baseline", "exp1_mirror", "exp2_resample", "exp3_cnn"]
EXP_LABELS = ["Exp 0\nbaseline MLP", "Exp 1\n+ mirror", "Exp 2\n+ 30 fps", "Exp 3\n1D-CNN"]

plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
})


def dot_range(ax, x, values, color, label=None):
    """Mean marker + ±1 std line + every seed as a small dot (all data shown)."""
    v = np.asarray(values, float)
    m, s = v.mean(), v.std(ddof=1)
    ax.plot([x, x], [m - s, m + s], color=color, lw=2, solid_capstyle="round", zorder=2)
    ax.scatter(np.full(len(v), x), v, s=18, color=color, alpha=0.45, zorder=3, lw=0)
    ax.scatter([x], [m], s=70, color=color, edgecolor="white", linewidth=2, zorder=4, label=label)
    return m


def fig_experiments():
    runs = pd.read_csv(RES / "runs.csv")
    test = pd.read_csv(RES / "test_runs.csv")
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for i, e in enumerate(EXPS):
        mv = dot_range(ax, i - 0.13, runs[runs.exp == e].best_val_acc, BLUE,
                       "validation (YouTube, 1 video / class)" if i == 0 else None)
        mt = dot_range(ax, i + 0.13, test[test.exp == e].test_window_acc, ORANGE,
                       "test (self-filmed, unseen)" if i == 0 else None)
        ax.annotate(f"{mt:.3f}", (i + 0.13, mt), xytext=(9, -4), textcoords="offset points",
                    fontsize=9, color=INK)
        ax.annotate(f"{mv:.3f}", (i - 0.13, mv), xytext=(-36, -4), textcoords="offset points",
                    fontsize=9, color=INK)
    ax.set_xticks(range(len(EXPS)), EXP_LABELS)
    ax.set_xlim(-0.6, len(EXPS) - 0.4)
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("window accuracy")
    ax.set_title("Accuracy per experiment (3 seeds: dots, mean, ±1 std)", loc="left", fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_experiments.png")
    plt.close(fig)


def fig_learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, metric, title in [(axes[0], "val_acc", "validation accuracy"),
                              (axes[1], "val_loss", "validation loss")]:
        for exp, color, name in [("exp2_resample", BLUE, "MLP (Exp 2)"),
                                 ("exp3_cnn", ORANGE, "1D-CNN (Exp 3)")]:
            curves = [pd.read_csv(RES / f"{exp}_seed{s}_history.csv")[metric] for s in range(3)]
            for c in curves:
                ax.plot(range(1, len(c) + 1), c, color=color, lw=1, alpha=0.35)
            mean = np.mean(curves, axis=0)
            ax.plot(range(1, len(mean) + 1), mean, color=color, lw=2, label=name)
            if metric == "val_loss":
                ax.annotate(name, (len(mean), mean[-1]), xytext=(4, 0), textcoords="offset points",
                            fontsize=9, color=INK, va="center")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(0.45, 1.0)
    axes[0].legend(fontsize=9, loc="lower right")
    axes[1].set_ylabel("cross-entropy loss")
    axes[1].set_xlim(0, 37)
    axes[1].set_ylim(0, 2.0)                      # one CNN seed spikes to ~4 at one epoch
    spikes = [(s, h.val_loss.idxmax() + 1, h.val_loss.max()) for s in range(3)
              for h in [pd.read_csv(RES / f"exp3_cnn_seed{s}_history.csv")] if h.val_loss.max() > 2]
    for s, ep, v in spikes:
        axes[1].annotate(f"CNN seed {s}: {v:.1f} at epoch {ep} (off scale)", (ep, 1.97),
                         xytext=(ep + 1.5, 1.8), fontsize=8.5, color=INK2,
                         arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    fig.suptitle("Same data, MLP vs 1D-CNN: thin = each seed, thick = mean", x=0.01, ha="left",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig_learning_curves.png")
    plt.close(fig)


def fig_lunge_side():
    d = pd.read_csv(RES / "lunge_side.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, e in enumerate(EXPS):
        for dx, side, color, name in [(-0.13, "right", BLUE, "right foot forward (43 windows)"),
                                      (0.13, "left", ORANGE, "left foot forward (28 windows)")]:
            v = d[(d.exp == e) & (d.forward_foot == side)].lunge_acc
            m = dot_range(ax, i + dx, v, color, name if i == 0 else None)
            ax.annotate(f"{m:.2f}", (i + dx, m), xytext=(8, -4), textcoords="offset points",
                        fontsize=9, color=INK)
    ax.set_xticks(range(len(EXPS)), EXP_LABELS)
    ax.set_xlim(-0.6, len(EXPS) - 0.4)
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("lunge accuracy (test)")
    ax.set_title("Test lunge accuracy by forward foot", loc="left", fontsize=12)
    ax.legend(loc="center right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_lunge_side.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_experiments()
    fig_learning_curves()
    fig_lunge_side()
    print("Saved figures to", FIG)


if __name__ == "__main__":
    main()
