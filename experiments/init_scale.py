"""Which function does a TTN learn from part of a truth table, and how does init scale decide it?

No copying. A binary TTN with n = 8 inputs and bond dimension r = 4 (more than the tree-aligned targets
need) is trained by full-batch GD on a random half of the 256 inputs. The other half is never seen, so
many functions fit the data; the question is which one GD picks. The knob is the output scale alpha
at init: small alpha is the rich (saddle-to-saddle) regime, large alpha with a centred model the lazy
(kernel) regime.

    python experiments/init_scale.py          # results/init_scale.csv, figures/init_scale_*.png
"""
import csv
import itertools
import math
import multiprocessing as mp
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttns import BinaryTTN, all_inputs, boolean, cut_spectrum, fit, init_for_output  # noqa: E402
from ttns.train import ntk_predict, ntk_top_eig  # noqa: E402

N, R, FRAC = 8, 4, 0.5
ALPHAS = [1e-3, 1e-2, 1e-1, 1, 10, math.inf]  # inf: the NTK limit, solved in closed form
TARGETS = ["dictator", "and_or", "xor_and", "parity", "majority", "crossed_and"]
SEEDS = range(5)
LR_MAX, STEPS = 0.5, 30000


def effective_rank(s, rel=1e-2):
    return int((s > rel * s[0]).sum())


def top_sv(s, k=8):
    """The k largest singular values across the root cut, relative to the largest."""
    return {f"sv{i + 1}": (s[i] / s[0]).item() for i in range(k)}


def one_run(args):
    name, alpha, seed = args
    torch.set_num_threads(1)
    X, H = all_inputs(N)
    y = boolean.TARGETS[name](X).double()
    train_idx = torch.randperm(2 ** N, generator=torch.Generator().manual_seed(1000 + seed))[: int(FRAC * 2 ** N)]
    if alpha == math.inf:
        model = BinaryTTN(N, r=R, init=init_for_output(N, R, 1.0), generator=torch.Generator().manual_seed(seed))
        f = ntk_predict(model, H, y, train_idx)
        test = torch.ones(2 ** N, dtype=torch.bool)
        test[train_idx] = False
        return dict(target=name, alpha=alpha, seed=seed, lr=0.0, steps=0,
                    train_loss=0.5 * ((f[train_idx] - y[train_idx]) ** 2).mean().item(),
                    test_loss=0.5 * ((f[test] - y[test]) ** 2).mean().item(),
                    test_acc=((f[test] > 0.5).double() == y[test]).double().mean().item(),
                    movement=0.0, cut_rank=effective_rank(cut_spectrum(f, N)),
                    target_cut_rank=effective_rank(cut_spectrum(y, N)), **top_sv(cut_spectrum(f, N)))
    s = init_for_output(N, R, alpha)
    probe = BinaryTTN(N, r=R, init=s, generator=torch.Generator().manual_seed(seed))
    lr = min(LR_MAX, 1.0 / ntk_top_eig(probe, H[train_idx]))
    for _ in range(10):  # halve lr if GD diverges (the curvature grows during rich training)
        model = BinaryTTN(N, r=R, init=s, generator=torch.Generator().manual_seed(seed))
        h = fit(model, H, y, train_idx, lr, STEPS, centered=True)
        if h is not None:
            break
        lr /= 2
    sv = cut_spectrum(h["f"], N)
    return dict(target=name, alpha=alpha, seed=seed, lr=lr, steps=h["step"][-1],
                train_loss=h["train"][-1], test_loss=h["test"][-1], test_acc=h["test_acc"],
                movement=h["movement"], cut_rank=effective_rank(sv),
                target_cut_rank=effective_rank(cut_spectrum(y, N)), **top_sv(sv))


def main():
    jobs = list(itertools.product(TARGETS, ALPHAS, SEEDS))
    with mp.Pool(mp.cpu_count()) as pool:
        rows = []
        for row in pool.imap_unordered(one_run, jobs):
            rows.append(row)
            print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    rows.sort(key=lambda r: (TARGETS.index(r["target"]), r["alpha"], r["seed"]))
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "init_scale.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        for a in (math.inf,):
            print(one_run(("and_or", a, 0)))
    else:
        main()
