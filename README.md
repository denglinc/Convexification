# From Lossless Convexification to Continuous-Time SCvx

Executable reference implementations accompanying the essay
[*Convexification in Trajectory Optimization*](https://denglinc.github.io/blog/convexification-in-trajectory-optimization/).

The repository isolates three distinct mathematical promises of convexification
in optimal control while holding grids, zero-order-hold (ZOH) parameterizations,
scaling, and dense `DOP853` rollouts fixed across comparisons:

1. **Lossless convexification (`LCvx`)**: lift a structured nonconvex thrust
   annulus $\rho_{\min} \le \lVert T \rVert_2 \le \rho_{\max}$ into a second-order
   cone $\lVert T \rVert_2 \le \sigma$ and change variables to $z = \log m$ so
   one SOCP recovers a global optimum of the structured point-mass model.
2. **Successive convexification (`SCvx`)**: replace nonlinear interval flows
   $\Phi_k(x_k, u_k)$ by variational first-order models guarded by $\ell_1$
   exact-penalty virtual controls and ratio-managed trust regions.
3. **Continuous-time SCvx (`CT-SCvx`)**: embed semi-infinite path inequalities
   $g(t, x, u) \le 0$ into a $C^1$ monotone state $\dot y = \lVert [g]_+ \rVert_2^2$
   with relaxed interval budgets $y_{k+1} - y_k \le \varepsilon$ and solve the
   resulting convex-composite multiple-shooting problem via prox-linear updates.

## Controlled Experiments

- **3-DoF Mars powered descent (`K = 8`, `t_f = 84 s`, ZOH)**:
  single-shot node-only `LCvx` ($47.423\text{ m}$ inter-sample glide-slope
  penetration) $\rightarrow$ $\varepsilon$-continued continuous-time glide-slope
  formulation ($0.632\text{ m}$ penetration at $+1.899\text{ kg}$ propellant).
- **Cart-pole swing-up (`K = 16`, `t_f = 5 s`, ZOH, `|p| <= 0.28 m`)**:
  one affine model ($-1.047\text{ rad}$ terminal miss across the $\theta = \pi/2$
  authority zero) $\rightarrow$ node-only `SCvx` ($4.296 \times 10^{-10}$ scaled
  defect, $38.746\text{ mm}$ inter-sample track excursion) $\rightarrow$
  `CT-SCvx` ($1.864\text{ mm}$ excursion on the same 16-knot grid).

## Quick Start

Run the standalone CLI verification and comparison tables (~45 s):

```bash
uv sync
uv run python verify.py
```

Re-execute the full narrative notebook [`Convexification.ipynb`](Convexification.ipynb)
in place:

```bash
uv run jupyter nbconvert \
  --to notebook \
  --execute \
  --inplace \
  Convexification.ipynb \
  --ExecutePreprocessor.timeout=600
```

## Layout

| Path | Description |
| :--- | :--- |
| `convexification/numerics.py` | `DOP853` interval-flow integration, forward variational ODE sensitivities, dense ZOH rollout, and shooting defects |
| `convexification/rocket.py` | 3-DoF log-mass `LCvx` SOCP and prox-linear $\varepsilon$-continued glide-slope formulation |
| `convexification/cartpole.py` | CasADi symbolic dynamics, coarse primal reference builder, ratio-managed `SCvx`, and prox-linear `CT-SCvx` |
| `convexification/plotting.py` | Conceptual lifting/violation diagrams, 2×2 trajectory comparisons, and outer-loop histories |
| `verify.py` | Command-line runner printing paired comparison tables and asserting all 10 trajectory invariants |
| `Convexification.ipynb` | Executable lecture notebook deriving and plotting each stage |

## Companion Solver Repositories

Once `LCvx`, `SCvx`, or `CT-SCvx` transcribes a continuous-time maneuver into a
sparse QP or SOCP subproblem, two companion repositories study how to solve
those inner convex programs:

- [`barrierQP`](https://github.com/denglinc/barrierQP)
  ([essay](https://denglinc.github.io/blog/mehrotra-predictor-corrector-interior-point-method/)):
  Mehrotra predictor-corrector primal-dual interior-point QP solver (5–15 Newton
  factorizations to $10^{-8}$ accuracy).
- [`splitQP`](https://github.com/denglinc/splitQP)
  ([essay](https://denglinc.github.io/blog/admm-and-pipg/)):
  OSQP-style operator-splitting ADMM and factorization-free proportional-integral
  projected gradient (`xPIPG`) for embedded conic trajectory subproblems
  (cf. [AIAA 2023-2003](https://doi.org/10.2514/6.2023-2003)).
