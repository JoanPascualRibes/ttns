"""Boolean target functions on bits X of shape (2^n, n). Each returns a (2^n,) tensor in {0, 1}."""


def AND(X):
    return X.prod(1)


def OR(X):
    return 1 - (1 - X).prod(1)


def parity(X):
    return X.sum(1) % 2


def majority(X):
    """1 if strictly more than half of the bits are 1."""
    return (2 * X.sum(1) > X.shape[1]).long()


def dictator(X):
    """Depends on the first bit only."""
    return X[:, 0]


def and_or(X):
    """(x1 AND x2) OR (x3 AND x4) OR ...: an AND/OR circuit aligned with the tree."""
    pairs = X[:, 0::2] & X[:, 1::2]
    return 1 - (1 - pairs).prod(1)


def xor_and(X):
    """(x1 AND x2) XOR (x3 AND x4) XOR ..."""
    return (X[:, 0::2] & X[:, 1::2]).sum(1) % 2


def crossed_and(X):
    """(x1 AND x_{n/2+1}) OR (x2 AND x_{n/2+2}) OR ...: pairs that straddle the root, misaligned with the tree."""
    h = X.shape[1] // 2
    pairs = X[:, :h] & X[:, h:]
    return 1 - (1 - pairs).prod(1)


TARGETS = {
    "AND": AND,
    "OR": OR,
    "parity": parity,
    "majority": majority,
    "dictator": dictator,
    "and_or": and_or,
    "xor_and": xor_and,
    "crossed_and": crossed_and,
}
