# Convexification

![Three distinct mathematical promises: tight cone relaxation, safeguarded local flow models, and continuous-time path accumulation.](assets/convexification_promises.png)

<p align="center"><sub><em>Left (LCvx): lifting the hollow thrust shell ρ<sub>min</sub> ≤ ‖T‖<sub>2</sub> ≤ ρ<sub>max</sub>
into the second-order cone ‖T‖<sub>2</sub> ≤ σ fills the nonconvex hole while primer-vector
alignment forces optimal trajectories back onto the tight cone mantle (3.12 × 10<sup>−3</sup> N
gap). Middle (SCvx): across the cart-pole zero-authority line θ = π/2, one affine model
misses upright by −1.05 rad while repeated ratio-managed linearizations converge to a
4.3 × 10<sup>−10</sup> shooting defect in 8 accepted steps. Right (CT-SCvx): on the unchanged
16-knot grid, accumulating squared violation ẏ = Λ<sub>track</sub>(p) with Δy<sub>k</sub> ≤ ε cuts
inter-sample track excursion 20.8× (38.7 mm → 1.86 mm).</em></sub></p>

`Convexification` is an executable lecture repository on how continuous-time nonconvex
optimal-control problems become sparse quadratic and second-order-cone subproblems — and
what mathematical promise survives each transformation. Within every comparison, the knot
grid, zero-order-hold (`ZOH`) parameterization, variable scaling, `Clarabel` tolerances,
and dense 241-point-per-interval `DOP853` open-loop evaluator stay fixed so **relaxation
tightness**, **nonlinear dynamic consistency**, and **inter-sample path feasibility** are
isolated cleanly.

For the full four-act derivation — Pontryagin primer-vector cone tightness, asymmetric
$z = \log m$ envelopes, $\ell_1$ virtual-control exactness, the 2024 `SCvx` convergence
correction, the $\nabla\Lambda \equiv 0$ LICQ Catch-22, the $(4\varepsilon\omega)^{1/3}$
tent-area bound, and convex-composite prox-linear descent — see the companion essay
[*Convexification in Trajectory Optimization*](https://denglinc.github.io/blog/convexification-in-trajectory-optimization/).

## quick start

Run the standalone CLI verifier and paired comparison tables (~45 s) with Python
$\ge 3.12$ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python verify.py
```

Or launch / re-execute [`Convexification.ipynb`](Convexification.ipynb), which is
committed with all narrative derivations, trajectory diagnostics, assertions, and the
figures on this page:

```bash
uv run jupyter nbconvert \
  --to notebook \
  --execute \
  --inplace \
  Convexification.ipynb \
  --ExecutePreprocessor.timeout=600
```

## three convexified objects

```math
\begin{aligned}
\text{LCvx:}\quad & \mathcal{U}_{\mathrm{noncvx}} \subset \mathcal{U}_{\mathrm{SOC}},
&& \text{prove } u^\star(t) \in \partial\mathcal{U}_{\mathrm{SOC}} \text{ a.e. in one SOCP}, \\
\text{SCvx:}\quad & \Phi_k(x_k, u_k) \mapsto A_k^j x_k + B_k^j u_k + c_k^j + v_k,
&& \text{guard with } \lambda\lVert v\rVert_1 \text{ and trust ratio } \varrho_j, \\
\text{CT-SCvx:}\quad & g(t) \le 0 \mapsto \dot{y} = \lVert [g]_+ \rVert_2^2,\ \Delta y_k \le \varepsilon,
&& \text{solve } \min_{z \in \mathcal{Z}} J_{\mathrm{cvx}}(z) + H(G(z)) \text{ via prox-linear steps.}
\end{aligned}
```

| Path | Role |
| :--- | :--- |
| [`convexification/numerics.py`](convexification/numerics.py) | `DOP853` interval flows, inverse-free forward variational sensitivities, dense `ZOH` rollout, and shooting defects |
| [`convexification/rocket.py`](convexification/rocket.py) | 3-DoF Mars log-mass `LCvx` SOCP and prox-linear $\varepsilon$-continued glide-slope solver |
| [`convexification/cartpole.py`](convexification/cartpole.py) | CasADi symbolic cart-pole dynamics, coarse primal reference builder, ratio-managed `SCvx`, and prox-linear `CT-SCvx` |
| [`convexification/plotting.py`](convexification/plotting.py) | Conceptual lifting/violation diagrams, 2×2 rollout comparisons, outer histories, and README summary banners |
| [`verify.py`](verify.py) | Command-line runner printing paired rocket & cart-pole tables and asserting all 10 trajectory invariants |
| [`Convexification.ipynb`](Convexification.ipynb) | Executable lecture notebook deriving and testing every stage |

## controlled paired experiments

![3-DoF Mars glide-slope repair, nodal lower-thrust scope, and outer defect and epsilon-continuation histories.](assets/paired_experiments.png)

<p align="center"><sub><em>Left: on an unchanged 8-knot Mars landing grid (t<sub>f</sub> = 84 s), single-shot LCvx
satisfies every knot yet dips 47.42 m below the 6° glide-slope cone between knots;
routing [g<sub>glide</sub>]<sub>+</sub><sup>2</sup> into y and continuing ε → 10<sup>−5</sup> cuts penetration to 0.63 m
(+1.90 kg propellant). Middle: physical thrust ‖T(t)‖<sub>2</sub> candidly retains a 77.8 N
inter-sample dip below T<sub>min</sub> = 4.97 kN because lower thrust remained nodal — only
channels routed through y inherit continuous-time protection. Right: outer defect
convergence and ε-continuation staircase across accepted steps.</em></sub></p>

## scope and limitations

- educational reference specializations of the 2011–2024 formulations rather than
  historical flight code: fixed final time, `ZOH` control, one accumulated path family per
  experiment, and numerical `DOP853` integration tolerances;
- `LCvx` certifies global optimality only for its restricted affine-after-transform class;
  `SCvx` and `CT-SCvx` certify local stationarity of their finite penalized problems, with
  pointwise inter-sample overshoot bounded by $(4\varepsilon\omega)^{1/3}$ at positive
  $\varepsilon$.

## companion repositories

This repository is the formulation leg of a three-part convex trajectory-optimization
series:

| Repository | Companion Essay | Mathematical Focus |
| :--- | :--- | :--- |
| **`Convexification`** | [*Convexification in Trajectory Optimization*](https://denglinc.github.io/blog/convexification-in-trajectory-optimization/) | How nonconvex continuous-time maneuvers become QPs & SOCPs (`LCvx` $\to$ `SCvx` $\to$ `CT-SCvx`) |
| [`barrierQP`](https://github.com/denglinc/barrierQP) | [*Mehrotra’s Predictor–Corrector Interior-Point Method*](https://denglinc.github.io/blog/mehrotra-predictor-corrector-interior-point-method/) | Second-order Newton barrier solves ($5\text{–}15$ KKT factorizations to $10^{-8}$ accuracy) |
| [`splitQP`](https://github.com/denglinc/splitQP) | [*ADMM and Proportional–Integral Projected Gradient*](https://denglinc.github.io/blog/admm-and-pipg/) | Single-Cholesky operator splitting and factorization-free conic `xPIPG` |

## references

- B. Açıkmeşe and L. Blackmore, [*Lossless Convexification of a Class of Optimal Control Problems with Non-Convex Control Constraints*](https://doi.org/10.1016/j.automatica.2010.10.037), *Automatica*, 2011.
- B. Açıkmeşe, J. M. Carson III, and L. Blackmore, [*Lossless Convexification of Nonconvex Control Bound and Pointing Constraints of the Soft Landing Optimal Control Problem*](https://doi.org/10.1109/TCST.2012.2237346), *IEEE Trans. Control Syst. Technol.*, 2013.
- Y. Mao, M. Szmuk, and B. Açıkmeşe, [*Successive Convexification of Non-Convex Optimal Control Problems and Its Convergence Properties*](https://arxiv.org/abs/1608.05133), 2016.
- D. Luo, P. Elango, and B. Açıkmeşe, [*Remarks on “Successive Convexification: A Superlinearly Convergent Algorithm for Non-convex Optimal Control Problems”*](https://arxiv.org/abs/2403.00733), 2024.
- P. Elango, D. Luo, A. G. Kamath, S. Uzun, T. Kim, and B. Açıkmeşe, [*Successive Convexification for Trajectory Optimization with Continuous-Time Constraint Satisfaction*](https://arxiv.org/abs/2404.16826), 2024.
