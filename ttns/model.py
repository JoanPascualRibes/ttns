"""A balanced binary tree tensor network (TTN) on Boolean inputs, without copying.

Each of the n = 2^L leaves receives a one-hot encoding of one input bit. Each internal node k at a
level holds a tensor W[k, a, b, c] that contracts the messages of its left child (index a) and right
child (index b) into a message of bond dimension r (index c). The root outputs a scalar.

So the network is a multilinear function of the one-hot inputs, and the bond dimension at each edge
bounds how much information about its subtree can reach the rest of the tree.
"""
import itertools

import torch


def all_inputs(n):
    """All 2^n Boolean inputs, as bits (2^n, n) and one-hot (2^n, n, 2)."""
    X = torch.tensor(list(itertools.product([0, 1], repeat=n)))
    return X, torch.nn.functional.one_hot(X, 2).double()


class BinaryTTN(torch.nn.Module):
    def __init__(self, n, r=2, init=0.5, generator=None):
        super().__init__()
        if n < 2 or n & (n - 1):
            raise ValueError("n must be a power of two >= 2")
        self.n, self.r = n, r
        self.levels = torch.nn.ParameterList()
        width, d_in = n, 2
        while width > 1:
            width //= 2
            d_out = 1 if width == 1 else r
            W = init * torch.randn(width, d_in, d_in, d_out, generator=generator, dtype=torch.double)
            self.levels.append(torch.nn.Parameter(W))
            d_in = d_out

    def forward(self, onehot, return_messages=False):
        """onehot: (batch, n, 2). Returns (batch,) outputs, optionally the messages at every level."""
        v, messages = onehot, []
        for W in self.levels:
            left, right = v[:, 0::2], v[:, 1::2]
            v = torch.einsum("bka,bkc,kacd->bkd", left, right, W)
            messages.append(v)
        out = v[:, 0, 0]
        return (out, messages) if return_messages else out


def bond_spectra(messages):
    """Singular values of the message matrix (inputs x bond) on every internal bond.

    Returns a list over levels (leaves' parents first, root excluded) of tensors (width, r).
    The number of non-negligible singular values is the rank the network actually uses on that bond.
    """
    return [torch.linalg.svdvals(m.transpose(0, 1)) for m in messages[:-1]]
