# From Lossless Convexification to Continuous-Time SCvx

This repository contains an executable lecture note on how convex trajectory
optimization progresses from a tight structured relaxation, to repeated local
convex models, and then to a finite formulation that carries continuous-time
path-violation information. The notebook keeps the mathematical exposition
and experiment orchestration visible while placing reusable numerical code in
small Python modules.

The two experiment lines are:

- **3-DoF rocket:** node-only LCvx → continuous-time glide-slope treatment.
- **Cart-pole:** one affine model → node-only SCvx → CT-SCvx.

## Run

```bash
uv sync
uv run jupyter nbconvert \
  --to notebook \
  --execute \
  --inplace \
  Convexification.ipynb \
  --ExecutePreprocessor.timeout=600
```

The notebook is
[`Convexification.ipynb`](Convexification.ipynb).
<<<<<<< HEAD
This is an educational Python implementation informed by the pinned official
CT-SCvx repository and later reference software; it is not the historical
paper code.

## Related

The companion
[`splitQP/pipg`](https://github.com/denglinc/splitQP/tree/main/pipg)
looks at the solver side of these problems: when can a customized,
factorization-free first-order method outperform a more general implicit
solve? Interestingly, this direction has been developed for real-time
onboard 6-DoF powered-descent guidance in
[AIAA 2023-2003](https://doi.org/10.2514/6.2023-2003).
=======
>>>>>>> 4c93c22c02cfb1ea3f3e118d7feeccc2d8e1e40b
