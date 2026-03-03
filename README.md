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
This is an educational Python implementation informed by the pinned official
CT-SCvx repository and later reference software; it is not the historical
paper code.
