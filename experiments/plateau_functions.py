"""What function does a TTN (no copying) compute on its first plateau after the origin?

Two candidates, for a TTN on n = 8 inputs:
- the best function of rank 1 across the root cut (Eckart-Young, a truncated SVD of the 16 x 16 matrix),
- the best function of rank 1 on *every* bond, i.e. a product g1(x1, x2) g2(x3, x4) g3(x5, x6) g4(x7, x8)
  of one function per input pair (found by alternating least squares, best of 20 restarts).
The second is a subset of the first, so its loss is at least as large. The script trains from small init
(alpha = 0.01, r = 2, lr 0.3, 8 seeds), takes the first plateau below the origin's loss (the first local
minimum of the gradient norm there) and compares.

    python experiments/plateau_functions.py      # results/plateau_functions.csv
"""
import csv
import multiprocessing as mp
import pathlib
import statistics as st
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from saddles import eckart_young  # noqa: E402
from ttns import BinaryTTN, all_inputs, boolean, init_for_output  # noqa: E402

N, R, ALPHA, LR, STEPS, EVERY = 8, 2, 1e-2, 0.3, 8000, 5
TARGETS = ["and_or", "xor_and", "parity", "majority"]
SEEDS = range(8)


def best_pair_product(y, n, restarts=20, sweeps=300):
    """0.5 * mean squared error of the best product of one function per input pair (ALS)."""
    X, _ = all_inputs(n)
    P = 2 * X[:, 0::2] + X[:, 1::2]  # value of each pair, 0..3
    k = n // 2
    best = float("inf")
    for seed in range(restarts):
        G = torch.rand(k, 4, generator=torch.Generator().manual_seed(seed), dtype=torch.double) + 0.5
        for _ in range(sweeps):
            for i in range(k):
                others = torch.ones(len(y), dtype=torch.double)
                for j in range(k):
                    if j != i:
                        others = others * G[j][P[:, j]]
                for v in range(4):
                    m = P[:, i] == v
                    G[i, v] = (others[m] * y[m]).sum() / (others[m] ** 2).sum().clamp_min(1e-300)
        f = torch.ones(len(y), dtype=torch.double)
        for j in range(k):
            f = f * G[j][P[:, j]]
        best = min(best, 0.5 * ((f - y) ** 2).mean().item())
    return best


def first_plateau(args):
    name, seed = args
    torch.set_num_threads(1)
    X, H = all_inputs(N)
    y = boolean.TARGETS[name](X).double()
    model = BinaryTTN(N, r=R, init=init_for_output(N, R, ALPHA), generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    traj = []
    for t in range(STEPS + 1):
        loss = 0.5 * ((model(H) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        if t % EVERY == 0:
            g = torch.cat([p.grad.reshape(-1) for p in model.parameters()]).norm().item()
            traj.append((t, loss.item(), g, None))
        opt.step()
    # the first plateau below the origin: the first local minimum of the gradient norm (over +-w logged
    # steps) once the loss is 10% below the origin's
    l0, w = traj[0][1], 10
    g = [p[2] for p in traj]
    start = next((i for i, p in enumerate(traj) if p[1] < 0.9 * l0), None)
    if start is None:  # never left the origin within STEPS
        return name, seed, float("nan")
    i = next((i for i in range(start + w, len(traj) - w) if g[i] <= min(g[i - w:i + w + 1])), None)
    if i is None:  # still on the plateau at the end: take its slowest point
        i = min(range(start, len(traj)), key=lambda k: g[k])
    return name, seed, traj[i][1]


if __name__ == "__main__":
    with mp.Pool(mp.cpu_count()) as pool:
        found = pool.map(first_plateau, [(t, s) for t in TARGETS for s in SEEDS])
    rows = []
    for name in TARGETS:
        X, _ = all_inputs(N)
        y = boolean.TARGETS[name](X).double()
        ey = eckart_young(y, N, 1)
        losses = [l for t, _, l in found if t == name and l == l]  # drop seeds that never left the origin
        rows.append(dict(target=name, origin=ey[0], root_rank1=ey[1], pair_product=best_pair_product(y, N),
                         plateau_median=st.median(losses), plateau_min=min(losses), plateau_max=max(losses), seeds=len(losses)))
        print({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    with open(ROOT / "results" / "plateau_functions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
