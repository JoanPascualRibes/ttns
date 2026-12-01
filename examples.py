"""Train TTNs (no copying yet) on a set of Boolean functions and plot the results.

    python examples.py        # writes results/*.csv and figures/*.png (a few minutes on a CPU)
"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ttns import boolean, train

ROOT = pathlib.Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "figures"
STEPS = 6000


def save(name, h):
    RES.mkdir(exist_ok=True)
    r = len(h["root_bonds"][0][0])
    cols = ["step", "loss"] + [f"left_s{i+1}" for i in range(r)] + [f"right_s{i+1}" for i in range(r)]
    with open(RES / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for t, l, (L, R) in zip(h["step"], h["loss"], h["root_bonds"]):
            w.writerow([t, f"{l:.6e}", *(f"{s:.6e}" for s in L), *(f"{s:.6e}" for s in R)])


def loss_curves(n=4, r=2, init=0.15, lr=0.05):
    """Every target, same bond dimension and small init: plateaus and drops."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, f in boolean.TARGETS.items():
        h = train(f, n, r=r, init=init, lr=lr, steps=STEPS)
        save(f"n{n}_r{r}_{name}", h)
        ax.semilogy(h["step"], h["loss"], label=name)
        print(f"n={n} r={r} {name:12s} final loss {h['loss'][-1]:.2e}")
    ax.set(xlabel="gradient step", ylabel="loss (squared error)",
           title=f"Binary TTN, n={n} inputs, bond dimension {r}, init {init}")
    ax.set_ylim(1e-12, 1)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / f"loss_n{n}_r{r}.png", dpi=150)


def bond_dimension(n=4, rs=(1, 2, 3, 4)):
    """Final loss against bond dimension: a circuit aligned with the tree needs less rank."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name in ("and_or", "crossed_and", "parity", "majority"):
        losses = []
        for r in rs:
            h = train(boolean.TARGETS[name], n, r=r, steps=STEPS)
            losses.append(max(h["loss"][-1], 1e-16))
        ax.semilogy(rs, losses, "o-", label=name)
        print(f"n={n} {name:12s} final loss by r: " + ", ".join(f"{l:.1e}" for l in losses))
    ax.set(xlabel="bond dimension r", ylabel="final loss", xticks=list(rs),
           title=f"Rank needed at the root, n={n}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"bond_dimension_n{n}.png", dpi=150)


def spectra(name="parity", n=8, r=2, init=0.5, lr=0.2):
    """Loss and singular values of the two bonds into the root during training."""
    h = train(boolean.TARGETS[name], n, r=r, init=init, lr=lr, steps=STEPS)
    save(f"n{n}_r{r}_{name}_spectra", h)
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(6.5, 5))
    a1.semilogy(h["step"], h["loss"], color="k")
    a1.set(ylabel="loss", title=f"{name}, n={n}, r={r}: loss and root-bond spectra")
    for side, ls in ((0, "-"), (1, "--")):
        for i in range(r):
            a2.plot(h["step"], [b[side][i] for b in h["root_bonds"]], ls,
                    label=f"{'left' if side == 0 else 'right'} bond, s{i+1}")
    a2.set(xlabel="gradient step", ylabel="singular value")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"spectra_{name}_n{n}.png", dpi=150)
    print(f"n={n} r={r} {name} final loss {h['loss'][-1]:.2e}")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    loss_curves(n=4)
    loss_curves(n=8, init=0.5, lr=0.2)
    bond_dimension(n=4)
    spectra("parity", n=8)
    spectra("and_or", n=8)
