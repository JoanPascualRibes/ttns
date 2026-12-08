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
- `examples.py`: runs the first results below; results go to `results/` (CSV) and `figures/` (PNG).
- `experiments/`: one script per later experiment (still without copying), each documented in its
  docstring and in a section below.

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

## Which function is learned from half the truth table? (init scale, no copying)

With the full truth table there is nothing to choose: in a tree without copying, an exact fit at the
minimal bond dimension fixes the subspace on every bond. So to ask *which* function GD learns, the
network is trained on a random half of the 256 inputs of an 8-input formula, with bond dimension 4
(more than the tree-aligned targets need), and scored on the half it never sees. The knob is the output
scale α at init (`init_for_output`: per-entry scale α^(1/7)/√r, since the output is a product of 7 node
tensors). The model is centred (f_θ − f_θ₀, so its output at init is 0), and the α → ∞ end is the
NTK limit, computed in closed form as kernel regression. The middle panel is the rank of the learned
function across the root split, which does not depend on the gauge.

![Init scale](figures/init_scale.png)

- **Small init (α ≤ 0.1) generalises perfectly on tree-aligned targets.** `dictator`, `and_or`,
  `xor_and` and `parity` reach 100% on the unseen half, and at α = 10⁻³ the learned function has
  exactly the target's rank across the root (1 for `dictator`, 2 for the rest). Among the many
  functions that fit the seen half, GD picks the low-rank one, and that one is the target.
- **Large init loses it.** As α grows the learned rank climbs to the maximum the centred model allows
  (8), and accuracy on the unseen half falls towards chance. The NTK limit is at chance (0.45–0.58).
  Two caveats: at α = 10 the training loss is still ≈ 10⁻² after 30k steps (the kernel is badly
  conditioned), and in the NTK limit the kernel cannot even fit the seen half (train loss ≈ 3·10⁻²),
  because the Jacobian at init has rank 112 < 128: of the 208 parameters, 96 are gauge directions
  (an invertible 4 × 4 matrix on each of the 6 internal bonds), and 208 − 96 = 112.
- **Rank decides what is learnable.** `majority` needs rank 4 or 5 across the root and gets 96%.
  `crossed_and` needs rank 15, which bond dimension 4 cannot express: it does not fit even the seen
  half (train loss ≈ 10⁻³) and gets about 72% at every small init. Same kind of formula as `and_or`,
  only misaligned with the tree.

Reproduce: `python experiments/init_scale.py && python experiments/plot_init_scale.py` (about an hour
on 4 CPU cores; results in `results/init_scale.csv`, with the top 8 singular values across the root).

## Which critical points does training pass through? (no copying)

Same TTN, now with bond dimension 2 and the full truth table, from small init (α = 0.01, lr 0.3). Along
the way the script finds the plateaus (runs where the loss barely changes) and, at the point of each
with the smallest gradient, computes the full Hessian (52 parameters): how many directions go down,
how many are flat. The dotted lines are the Eckart–Young losses, the best any function of rank k
across the root split can do. (A first version of this section said the plateaus sat on these lines;
only the first one, at the origin, does in general, see below.)

![Saddles](figures/saddles.png)

- **The plateau after the origin is a product of pair functions, not the best rank-1 cut.** The first plateau is
  at the origin (the zero function, the rank-0 level). The next one is *not* the best function of
  rank 1 across the root (the dotted rank-1 line). It is the best function of rank 1 on *every* bond:
  a product g₁(x₁, x₂) g₂(x₃, x₄) g₃(x₅, x₆) g₄(x₇, x₈) of one function per input pair. Loss of the
  first plateau below the origin (median over the seeds that left the origin within 8000 steps, from
  `experiments/plateau_functions.py`):

  | target | origin | best rank 1 across the root | best product of pair functions | plateau |
  |---|---|---|---|---|
  | `and_or` | 0.342 | 0.052 | 0.063 | 0.063 |
  | `xor_and` | 0.234 | 0.117 | 0.121 | 0.121 |
  | `parity` | 0.250 | 0.125 | 0.125 | 0.125 |
  | `majority` | 0.182 | 0.038 | 0.047 | 0.047 |

  For `parity` the two coincide: both are the constant ½. So training does not add one singular mode
  of the root cut at a time, as a deep linear network would. It first switches on one direction on
  every bond at once, and only then adds rank. (One `xor_and` seed out of 16 stops instead at 0.1171,
  the rank-1 root level, a saddle with 14 descent directions.)
- **They are saddles, not minima.** Each plateau has descent directions in its Hessian (9–25 at the
  plateaus marked). Yet `parity` stays on its second plateau (the constant ½) for 20k steps with seed 0, and 12 of 16
  seeds have not left it after 30k: its negative eigenvalues are tiny (about −4·10⁻⁴ against 1 for the
  largest).
- **The minima are non-degenerate up to gauge.** Every minimum found has exactly 24 zero Hessian
  eigenvalues, the dimension of the gauge group (an invertible 2 × 2 matrix on each of the 6 internal
  bonds), and no others.
- **`majority` at r = 2 ends at loss 0.0219 for all 16 seeds**, a minimum with no descent directions.
  Majority needs rank 3 on the bonds out of each pair (the pair's count can be 0, 1 or 2), so r = 2
  cannot fit it; since every seed lands at the same loss, this looks like the best r = 2 can do
  rather than a spurious local minimum (not proved).

Reproduce: `python experiments/saddles.py` (about 10 minutes on 4 cores; per-plateau Hessian counts
in `results/saddles_<target>.csv`, loss curves in `results/saddles_<target>_curve.csv`, final points
for every seed in `results/saddles_seeds.csv`); the table comes from
`python experiments/plateau_functions.py` (about a minute; `results/plateau_functions.csv`).

## How long does training sit at the origin? (init scale and depth, no copying)

The TTN's output is a product of n − 1 node tensors along every path, so it is a homogeneous
polynomial of degree n − 1 in the parameters. From small balanced init of per-entry scale s₀, gradient
flow grows the scale like ds/dt ∝ s^(n−2), so the first plateau, at the origin, lasts about
s₀^−(n−3) ∝ α^−(n−3)/(n−1) steps. The script measures the number of steps until the loss is 10% below
the loss of the zero function (target `and_or`, lr 0.3, 3 seeds per point).

![Escape time](figures/escape_time.png)

- **The exponent matches.** Fitted on α ≤ 10⁻³: −0.36 for n = 4 (predicted −1/3) and −0.71 for
  n = 8 (predicted −5/7 ≈ −0.71), with bond dimension 2 or 4. At larger α the plateau is only tens of
  steps long and the slope steepens, because the time to actually go down the loss then counts too.
- **Depth makes the origin much stickier.** At α = 10⁻⁵ the n = 8 network waits about 100 times
  longer than the n = 4 one (≈ 1.8·10⁵ against ≈ 1.6·10³ steps for r = 2). This is the deep-linear
  picture (Saxe et al. 2014) with depth replaced by the degree n − 1 of the tree.
- **Bond dimension changes the constant, not the exponent:** r = 4 leaves the origin about 3 times
  sooner than r = 2 at the same α (2.8 times at α = 10⁻⁵, 3.7 at α = 0.1).
- For n = 16 the per-entry scale α^(1/15)/√r is not small for any α we can wait for, so it never
  sits in this regime; it is left out.

Reproduce: `python experiments/escape_time.py` (about 15 minutes on 4 cores; `results/escape_time.csv`;
`python experiments/escape_time.py plot` redraws the figure from it).

## References

- Snikkers, Salazar, Murfet, Troiani, *Interpretability for Turing Machines*, arXiv 2609.04661.
- Murfet, Troiani, *Programs as Singularities*, arXiv 2504.08075.
- Furman, Wäldchen, Bei, Hodgkinson, *Benign Loss Landscapes Can Coexist with Worst-Case Hardness*,
  arXiv 2609.13057.
- Dooms, Gauderis, Wiggins, Oramas, *Compositionality Unlocks Deep Interpretable Models*,
  arXiv 2504.02667.
