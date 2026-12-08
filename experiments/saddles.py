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
ALPHA, LR, STEPS, EVERY = 1e-2, 0.3, 30000, 10
SEEDS = range(16)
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


def find_plateaus(traj, window=30, flat=0.01, min_len=10):
    """Plateaus: runs of logged steps where the loss changes by less than a fraction `flat` over
    `window` logged steps (and is not yet ~0). Returns, for each run, the index of its smallest
    gradient norm, i.e. the point closest to the critical point GD is passing."""
    L = [p[1] for p in traj]
    is_flat = [i + window < len(L) and L[i] > 1e-8 and abs(L[i + window] - L[i]) < flat * L[i]
               for i in range(len(L))]
    out, i = [], 0
    while i < len(L):
        if is_flat[i]:
            j = i
            while j + 1 < len(L) and is_flat[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append(min(range(i, j + window // 2), key=lambda k: traj[k][2]))
            i = j + 1
        else:
            i += 1
    return out


def run(name, seed=0, hessians=True):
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
    plateaus = (find_plateaus(traj) if hessians else []) + [len(traj) - 1]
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


def seed_run(args):
    name, seed = args
    torch.set_num_threads(1)
    _, rows, _ = run(name, seed, hessians=False)
    return dict(target=name, seed=seed, **rows[-1])


def gauge_dim():
    """Dimension of the gauge group: an invertible r x r matrix on every internal bond."""
    return (N - 2) * R * R


if __name__ == "__main__":
    import multiprocessing as mp

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COLORS = ["#257de0", "#f47230", "#00b894", "#ee7fac"]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    with mp.Pool(mp.cpu_count()) as pool:
        seeds = pool.map(seed_run, [(t, s) for t in TARGETS for s in SEEDS])
        detailed = pool.map(run, TARGETS)
    with open(ROOT / "results" / "saddles_seeds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seeds[0]))
        w.writeheader()
        w.writerows(seeds)
    print("gauge dimension", gauge_dim())

    fig, axes = plt.subplots(2, len(TARGETS), figsize=(13, 6.2), gridspec_kw={"height_ratios": [3, 2]})
    for k, (name, c, (traj, rows, ey)) in enumerate(zip(TARGETS, COLORS, detailed)):
        with open(ROOT / "results" / f"saddles_{name}_curve.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "loss", "grad_norm"])
            w.writerows([(p[0], f"{p[1]:.6e}", f"{p[2]:.6e}") for p in traj])
        with open(ROOT / "results" / f"saddles_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name, "Eckart-Young", [f"{e:.4f}" for e in ey])
        for r in rows:
            print("  ", {key: (f"{v:.3g}" if isinstance(v, float) else v) for key, v in r.items()})
        finals = [r for r in seeds if r["target"] == name]
        print("   final losses over seeds:", sorted(round(r["loss"], 4) for r in finals),
              "| (neg, zero) at end:", sorted({(r["n_neg"], r["n_zero"]) for r in finals}))
        ax, bx = axes[0, k], axes[1, k]
        ax.semilogy([p[0] for p in traj], [max(p[1], 1e-12) for p in traj], color=c, lw=2)
        for j, e in enumerate(ey):
            if e > 1e-10:
                for a in (ax, bx):
                    a.axhline(e, color="#999999", lw=0.8, ls=":")
                close = j > 0 and ey[j - 1] / e < 2.5
                ax.text(STEPS, e, f" rank {j}", fontsize=7, color="#666666", va="top" if close else "bottom")
        for i, r in enumerate(rows[:-1]):
            ax.plot(r["step"], r["loss"], "o", color="#191919", ms=4)
            ax.annotate(f"{r['n_neg']} descent", (r["step"], r["loss"]), fontsize=7, textcoords="offset points",
                        xytext=(5, 5) if i % 2 == 0 else (5, -11), color="#191919")
        ax.set_title(name)
        ax.set_xlabel("gradient step")
        ax.set_ylim(1e-12, 1)
        fl = [max(r["loss"], 1e-12) for r in finals]
        bx.plot(range(len(fl)), fl, "o", color=c, ms=5)
        bx.set_yscale("log")
        bx.set_ylim(1e-12, 1)
        bx.set_xlabel("seed")
    axes[0, 0].set_ylabel("loss (seed 0)")
    axes[1, 0].set_ylabel("final loss")
    fig.suptitle(f"TTN without copying, n={N}, r={R}, alpha={ALPHA}, lr={LR}. Top: loss of seed 0, plateaus (dots) "
                 "with the number of descent directions of the Hessian. Bottom: final loss for 16 seeds.\n"
                 "Dotted: best loss of any function of rank k across the root cut. Losses below 1e-12 are drawn "
                 "at 1e-12.", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "saddles.png", dpi=150)
