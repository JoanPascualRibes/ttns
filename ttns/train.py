"""Full-batch gradient descent on all 2^n inputs of a Boolean function."""
import torch

from .model import BinaryTTN, all_inputs, bond_spectra


def train(target, n, r=2, init=0.15, lr=0.05, steps=6000, log_every=20, seed=0):
    """Train a BinaryTTN on target: (2^n, n) bits -> (2^n,) values in {0, 1}, with squared loss.

    Returns a dict with the logged steps, losses and singular values of the bonds into the root.
    """
    g = torch.Generator().manual_seed(seed)
    X, H = all_inputs(n)
    y = target(X).double()
    model = BinaryTTN(n, r=r, init=init, generator=g)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    hist = {"step": [], "loss": [], "root_bonds": []}
    for t in range(steps + 1):
        out, messages = model(H, return_messages=True)
        loss = 0.5 * ((out - y) ** 2).mean()
        if t % log_every == 0:
            with torch.no_grad():
                hist["step"].append(t)
                hist["loss"].append(loss.item())
                hist["root_bonds"].append(bond_spectra(messages)[-1].tolist())  # (2, r)
        opt.zero_grad()
        loss.backward()
        opt.step()
    hist["model"] = model
    return hist
