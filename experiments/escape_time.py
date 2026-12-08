"""How long does a TTN (no copying) sit at the origin before learning starts?

The TTN's output is a product of n - 1 node tensors along every path, so it is a homogeneous polynomial
of degree n - 1 in the parameters. From balanced small init of per-entry scale s0, gradient flow on such
a model grows the scale like ds/dt ~ s^(n-2), so the time to leave the plateau at the origin scales as
s0^-(n-3), that is, as alpha^-(n-3)/(n-1) in terms of the output scale alpha at init. This script
measures that time for n = 4 and 8 (degrees 3 and 7), and for n = 8 with two bond dimensions, and
compares the slopes. (n = 16 is left out: its per-entry scale is alpha^(1/15)/sqrt(r), which is not
small for any alpha we can afford to wait for, so it never sits in the small-init regime the scaling
assumes.)

    python experiments/escape_time.py        # results/escape_time.csv, figures/escape_time.png
"""
import csv
import itertools
import multiprocessing as mp
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttns import BinaryTTN, all_inputs, boolean, init_for_output  # noqa: E402

LR, TARGET = 0.3, "and_or"
CONFIGS = [(4, 2), (8, 2), (8, 4)]  # (n, bond dimension r)
ALPHAS = [10 ** (-k / 2) for k in range(2, 11)]  # 1e-1 ... 1e-5
SEEDS = range(3)
MAX_STEPS = 400000


def escape(args):
    (n, R), alpha, seed = args
    torch.set_num_threads(1)
    X, H = all_inputs(n)
    y = boolean.TARGETS[TARGET](X).double()
    model = BinaryTTN(n, r=R, init=init_for_output(n, R, alpha), generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    l0 = 0.5 * (y ** 2).mean().item()  # loss of the zero function, the plateau at the origin
    for t in range(MAX_STEPS + 1):
        loss = 0.5 * ((model(H) - y) ** 2).mean()
        if loss.item() < 0.9 * l0:
            return dict(n=n, r=R, alpha=alpha, seed=seed, escape_step=t, escaped=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(n=n, r=R, alpha=alpha, seed=seed, escape_step=MAX_STEPS, escaped=0)


def slope(rows, cfg, alpha_max=1e-3):
    """Least-squares slope of log(escape step) against log(alpha), over the small-init end alpha <= alpha_max
    (at larger alpha the escape takes only tens of steps and the time to descend dominates)."""
    import math
    pts = [(math.log(r["alpha"]), math.log(r["escape_step"])) for r in rows
           if (r["n"], r["r"]) == cfg and r["escaped"] and r["alpha"] <= alpha_max * 1.0001]
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    return sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import statistics as st

    import matplotlib.pyplot as plt
    colors = {(4, 2): "#257de0", (8, 2): "#f47230", (8, 4): "#00b894"}
    markers = {(4, 2): "o", (8, 2): "o", (8, 4): "s"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    for cfg in CONFIGS:
        n, R = cfg
        sub = [r for r in rows if (r["n"], r["r"]) == cfg and r["escaped"]]
        ax.loglog([r["alpha"] for r in sub], [r["escape_step"] for r in sub], markers[cfg], color=colors[cfg],
                  ms=5, label=f"n = {n}, r = {R}: slope {slope(rows, cfg):.2f}, predicted {-(n - 3) / (n - 1):.2f}")
        a = sorted({r["alpha"] for r in sub})
        ref = st.median([r["escape_step"] for r in sub if r["alpha"] == a[0]])
        ax.loglog(a, [ref * (x / a[0]) ** (-(n - 3) / (n - 1)) for x in a], "--", color=colors[cfg], lw=1)
    ax.set(xlabel="output scale at init, alpha", ylabel="steps until the loss drops 10% below the origin's",
           title=f"Leaving the origin: TTN without copying, target {TARGET}, lr={LR}\n"
                 "slopes fitted for alpha <= 1e-3; dashed: predicted slope\n"
                 "-(n-3)/(n-1), drawn through the smallest alpha")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(color="#e6e6e6", lw=0.8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "escape_time.png", dpi=150)


if __name__ == "__main__":
    if sys.argv[1:] == ["plot"]:  # replot from results/escape_time.csv
        rows = [{k: (float(v) if k == "alpha" else int(v)) for k, v in r.items()}
                for r in csv.DictReader(open(ROOT / "results" / "escape_time.csv"))]
        for cfg in CONFIGS:
            print(cfg, "slope", slope(rows, cfg), "predicted", -(cfg[0] - 3) / (cfg[0] - 1))
        plot(rows)
        sys.exit()
    jobs = list(itertools.product(CONFIGS, ALPHAS, SEEDS))
    jobs.sort(key=lambda j: (-j[0][0], j[1]))  # slow ones first
    with mp.Pool(mp.cpu_count()) as pool:
        rows = []
        for row in pool.imap_unordered(escape, jobs):
            rows.append(row)
            print(row, flush=True)
    rows.sort(key=lambda r: (r["n"], r["r"], r["alpha"], r["seed"]))
    with open(ROOT / "results" / "escape_time.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for cfg in CONFIGS:
        print(cfg, "slope", slope(rows, cfg), "predicted", -(cfg[0] - 3) / (cfg[0] - 1))
    plot(rows)
