# ttns — Tree Tensor Networks with copying

Research project on tree tensor networks (TTNs) with copying: the structure of their critical points
when trained to learn Boolean circuits, and which circuits gradient descent ends up learning.

**Status:** work in progress (started November 2026). This first version trains plain binary TTNs,
**without copying**, on a set of Boolean functions, as a baseline. Copying comes next.

## The question

A Boolean function can be computed by many different circuits. When a network is trained on data
from a fixed formula, which of these circuits does it learn, and through which sequence of saddles
(plateaus in the loss) does training pass? TTNs are a convenient model for this: they are multilinear,
their structure is a tree like a circuit, and the bond dimension on each edge bounds how much
information about a subtree reaches the rest of the network.

With *copying*, a wire can feed several gates, which takes the network from tree-shaped formulas to
general circuits. Following the circuit calculus of Snikkers, Salazar, Murfet and Troiani (arXiv
2609.04661, App. A.2), copying is the diagonal map μ ↦ (μ, …, μ), whose copies are independent, so
the next gate sees μ⊗μ. This is not the (linear) COPY tensor: the two agree only on one-hot vectors.
As a consequence, two circuits that compute the same Boolean function, such as `s AND NOT s` and the
constant 0, can be different polynomials (p(1−p) versus 0), so training can tell them apart.

Planned experiments: copying only the inputs versus also internal wires (tied weights), and free TTN
nodes versus a fixed circuit structure where only the tensors are trained.

## What is here

- `ttns/model.py`: a balanced binary TTN on one-hot Boolean inputs, and the singular values of the
  message matrix on each bond.
- `ttns/boolean.py`: target functions (AND, OR, parity, majority, dictator, and tree-aligned and
  misaligned AND/OR and XOR/AND formulas).
- `ttns/train.py`: full-batch gradient descent on all 2^n inputs with squared loss.
- `examples.py`: runs everything below; results go to `results/` (CSV) and `figures/` (PNG).

```bash
pip install -r requirements.txt
python examples.py
```

## First results (no copying)

**Loss curves.** Bond dimension 2; initialisation scale 0.15 for n = 4 and 0.5 for n = 8 (smaller
inits stay at the origin for 8 inputs). Training sits on plateaus and then drops. At n = 8, AND and
OR (one input in 256 differs from the rest) stay at the constant predictor, and majority and
`crossed_and` need more rank than r = 2 provides.

![Loss curves, n = 4](figures/loss_n4_r2.png)
![Loss curves, n = 8](figures/loss_n8_r2.png)

**Bond dimension and tree alignment.** `and_or` = (x1∧x2)∨(x3∧x4) follows the tree and is learned
with bond dimension 2. `crossed_and` = (x1∧x3)∨(x2∧x4) is the same kind of formula with pairs that
straddle the root: across the root split it is a rank-4 function, and it is only close to fitted
at r = 4.

![Final loss against bond dimension](figures/bond_dimension_n4.png)

**Saddle-to-saddle.** Singular values of the two bonds into the root during training: the loss
drops when a new direction on the bond switches on.

![Parity spectra](figures/spectra_parity_n8.png)
![AND/OR spectra](figures/spectra_and_or_n8.png)

## References

- Snikkers, Salazar, Murfet, Troiani, *Interpretability for Turing Machines*, arXiv 2609.04661.
- Murfet, Troiani, *Programs as Singularities*, arXiv 2504.08075.
- Furman, Wäldchen, Bei, Hodgkinson, *Benign Loss Landscapes Can Coexist with Worst-Case Hardness*,
  arXiv 2609.13057.
- Dooms, Gauderis, Wiggins, Oramas, *Compositionality Unlocks Deep Interpretable Models*,
  arXiv 2504.02667.
