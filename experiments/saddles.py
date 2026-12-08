"""Which critical points does GD pass through? Hessians at the plateaus of a TTN without copying.

A binary TTN (n = 8, bond dimension r) is trained from small init on the full truth table. Along the
trajectory we keep the parameters, find the plateaus (local minima of the gradient norm) and, at each,
compute the loss, the Hessian spectrum (how many descent directions, how many flat ones) and the rank of
the function across the root cut. For comparison, the Eckart-Young losses: the best loss of any
function of rank k across the root cut (truncated SVD of the target's 16 x 16 matrix).

    python experiments/saddles.py        # results/saddles_*.csv, figures/saddles.png
"""
import csv
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttns import BinaryTTN, all_inputs, boolean, cut_spectrum, init_for_output  # noqa: E402

N, R = 8, 2
ALPHA, LR, STEPS, EVERY = 1e-4, 0.3, 20000, 10
TARGETS = ["and_or", "xor_and", "parity", "majority"]


def loss_fn(model, H, y):
    return 0.5 * ((model(H) - y) ** 2).mean()


def eckart_young(y, n, kmax):
    """0.5 * mean squared error of the best rank-k approximation of y across the root cut."""
    s = cut_spectrum(y, n)
    return [0.5 * (s[k:] ** 2).sum().item() / len(y) for k in range(kmax + 1)]


def hessian_at(model, flat, H, y):
    shapes = [p.shape for p in model.parameters()]
    sizes = [p.numel() for p in model.parameters()]

    def f(theta):
        v, out = H, None
        ws = [t.reshape(s) for t, s in zip(torch.split(theta, sizes), shapes)]
        for W in ws:
            v = torch.einsum("bka,bkc,kacd->bkd", v[:, 0::2], v[:, 1::2], W)
        return 0.5 * ((v[:, 0, 0] - y) ** 2).mean()

    return torch.linalg.eigvalsh(torch.autograd.functional.hessian(f, flat))


def run(name, seed=0):
    X, H = all_inputs(N)
    y = boolean.TARGETS[name](X).double()
    model = BinaryTTN(N, r=R, init=init_for_output(N, R, ALPHA), generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    traj = []
    for t in range(STEPS + 1):
        loss = loss_fn(model, H, y)
        opt.zero_grad()
        loss.backward()
        if t % EVERY == 0:
            g = torch.cat([p.grad.reshape(-1) for p in model.parameters()]).norm().item()
            flat = torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()
            traj.append((t, loss.item(), g, flat))
        opt.step()
    # plateaus: local minima of the gradient norm (over a window), away from the start and the end
    plateaus, w = [], 15
    for i in range(w, len(traj) - w):
        gs = [traj[j][2] for j in range(i - w, i + w + 1)]
        if traj[i][2] == min(gs) and traj[i][1] > 1e-8:
            plateaus.append(i)
    plateaus = [0] + plateaus + [len(traj) - 1]
    rows = []
    for i in plateaus:
        t, l, g, flat = traj[i]
        ev = hessian_at(model, flat, H, y)
        tol = 1e-6 * ev.abs().max().item()
        with torch.no_grad():
            ws, k = list(model.parameters()), 0
            for p in ws:
                p.copy_(flat[k:k + p.numel()].reshape(p.shape))
                k += p.numel()
            s = cut_spectrum(model(H), N)
        rows.append(dict(step=t, loss=l, grad_norm=g, n_neg=int((ev < -tol).sum()), n_zero=int((ev.abs() <= tol).sum()),
                         n_pos=int((ev > tol).sum()), lambda_min=ev[0].item(), lambda_max=ev[-1].item(),
                         cut_rank=int((s > 1e-3 * max(s[0].item(), 1e-12)).sum()) if s[0] > 1e-6 else 0))
    return traj, rows, eckart_young(y, N, 4)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COLORS = ["#257de0", "#f47230", "#00b894", "#ee7fac"]
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(13, 3.6), sharey=True)
    for ax, name, c in zip(axes, TARGETS, COLORS):
        traj, rows, ey = run(name)
        with open(ROOT / "results" / f"saddles_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name, "Eckart-Young", [f"{e:.4f}" for e in ey])
        for r in rows:
            print("  ", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in r.items()})
        ax.semilogy([p[0] for p in traj], [p[1] for p in traj], color=c, lw=2)
        for k, e in enumerate(ey):
            if e > 1e-10:
                ax.axhline(e, color="#999999", lw=0.8, ls=":")
                ax.text(STEPS, e, f" rank {k}", fontsize=7, color="#666666", va="center")
        for r in rows[1:-1]:
            ax.plot(r["step"], r["loss"], "o", color="#191919", ms=4)
            ax.annotate(f"{r['n_neg']}−/{r['n_zero']}0", (r["step"], r["loss"]), fontsize=7,
                        textcoords="offset points", xytext=(3, 4), color="#191919")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("gradient step")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("loss")
    fig.suptitle(f"Plateaus of a TTN without copying (n={N}, r={R}, alpha={ALPHA}). Dots: plateaus, labelled "
                 "(descent directions)−/(flat directions)0 of the Hessian; dotted: best loss at each rank across "
                 "the root cut", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "saddles.png", dpi=150)
