"""Plot results/init_scale.csv (written by experiments/init_scale.py) into figures/init_scale.png."""
import csv
import math
import pathlib
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def main():
    rows = list(csv.DictReader(open(ROOT / "results" / "init_scale.csv")))
    targets = list(dict.fromkeys(r["target"] for r in rows))
    alphas = sorted({float(r["alpha"]) for r in rows})
    xs = list(range(len(alphas)))
    labels = ["NTK\nlimit" if math.isinf(a) else f"$10^{{{round(math.log10(a))}}}$" for a in alphas]

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    panels = [("test_acc", "accuracy on the unseen half", False),
              ("cut_rank", "rank of the learned function\nacross the root cut", False),
              ("train_loss", "final train loss", True)]
    for ax, (key, ylabel, log) in zip(axes, panels):
        for c, t in zip(COLORS, targets):
            vals = [[float(r[key]) for r in rows if r["target"] == t and float(r["alpha"]) == a] for a in alphas]
            if log:
                vals = [[max(v, 1e-12) for v in vs] for vs in vals]
            m = [st.median(v) for v in vals]
            ax.plot(xs, m, "-o", color=c, lw=2, ms=5, label=t)
            ax.fill_between(xs, [min(v) for v in vals], [max(v) for v in vals], color=c, alpha=0.12, lw=0)
            if key == "cut_rank":
                tr = float(next(r["target_cut_rank"] for r in rows if r["target"] == t))
                ax.plot([xs[0] - 0.3], [tr], "<", color=c, ms=7, clip_on=False)
        if log:
            ax.set_yscale("log")
        ax.set_xticks(xs, labels)
        ax.set_xlabel("output scale at init, alpha")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].axhline(0.5, color="#999999", lw=1, ls=":")
    axes[1].set_title("◂ marks the target's own rank", fontsize=8, color="#666666")
    axes[2].set_title("large alpha does not fit even the seen half in 30k steps", fontsize=8, color="#666666")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("TTN without copying, n = 8, r = 4, trained on a random half of the truth table "
                 "(median and range over 5 seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "init_scale.png", dpi=150)


if __name__ == "__main__":
    main()
