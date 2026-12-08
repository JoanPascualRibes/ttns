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


def flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def jacobian(model, H):
    """d output / d parameters at every input: (batch, number of parameters)."""
    params = list(model.parameters())
    out = model(H)
    rows = [torch.cat([g.reshape(-1) for g in torch.autograd.grad(out[i], params, retain_graph=True)])
            for i in range(len(out))]
    return torch.stack(rows)


def ntk_top_eig(model, H):
    """Largest eigenvalue of J J^T / batch, the Gauss-Newton curvature of the mean squared loss."""
    J = jacobian(model, H)
    return torch.linalg.eigvalsh(J @ J.T / len(H))[-1].item()


def ntk_predict(model, H, y, train_idx):
    """The lazy limit (alpha -> infinity, centred): kernel regression with the NTK at init.

    GD in the kernel regime converges to f = K(., train) K(train, train)^+ y. The overall scale of the
    kernel cancels, so this does not depend on alpha.
    """
    J = jacobian(model, H).detach()
    K = J @ J[train_idx].T
    return K @ torch.linalg.lstsq(K[train_idx], y[train_idx].unsqueeze(1), rcond=1e-10).solution.squeeze(1)


def fit(model, H, y, train_idx, lr, steps, centered=False, tol=1e-7, log_every=50):
    """Full-batch GD on the inputs train_idx only; logs train loss and loss on the other inputs.

    centered: the model predicts f_theta(x) - f_theta0(x), so its output at init is exactly 0 (the
    standard way to get a lazy regime that does not have to cancel a large random function first).
    Stops early once the train loss is below tol. Returns a history dict (None if GD diverged).
    """
    test_idx = torch.ones(len(y), dtype=torch.bool)
    test_idx[train_idx] = False
    with torch.no_grad():
        f0 = model(H) if centered else torch.zeros_like(y)
    theta0 = flat_params(model)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    hist = {"step": [], "train": [], "test": []}
    for t in range(steps + 1):
        out = model(H) - f0
        loss = 0.5 * ((out[train_idx] - y[train_idx]) ** 2).mean()
        if not torch.isfinite(loss) or loss.item() > 1e8:
            return None
        done = loss.item() < tol or t == steps
        if t % log_every == 0 or done:
            hist["step"].append(t)
            hist["train"].append(loss.item())
            hist["test"].append(0.5 * ((out[test_idx] - y[test_idx]) ** 2).mean().item())
        if done:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        f = model(H) - f0
    hist["f"] = f
    hist["test_acc"] = ((f[test_idx] > 0.5).double() == y[test_idx]).double().mean().item()
    hist["movement"] = ((flat_params(model) - theta0).norm() / theta0.norm()).item()
    return hist
