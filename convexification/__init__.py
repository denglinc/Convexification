"""Educational LCvx, SCvx, and CT-SCvx trajectory-optimization formulations."""

from .cartpole import (
    CARTPOLE,
    CartpoleParameters,
    prepare_cartpole_reference,
    solve_cartpole_ctscvx,
    solve_cartpole_scvx,
)
from .numerics import (
    SETTINGS,
    SolverSettings,
    TrajectoryResult,
    integrate_flow,
    integrate_flow_and_sensitivities,
    nonlinear_defects,
    resample_zoh_controls,
    zoh_dense_rollout,
)
from .rocket import (
    ROCKET,
    RocketParameters,
    solve_node_only_lcvx,
    solve_rocket_ct,
)

__all__ = [
    "CARTPOLE",
    "CartpoleParameters",
    "ROCKET",
    "RocketParameters",
    "SETTINGS",
    "SolverSettings",
    "TrajectoryResult",
    "integrate_flow",
    "integrate_flow_and_sensitivities",
    "nonlinear_defects",
    "prepare_cartpole_reference",
    "resample_zoh_controls",
    "solve_cartpole_ctscvx",
    "solve_cartpole_scvx",
    "solve_node_only_lcvx",
    "solve_rocket_ct",
    "zoh_dense_rollout",
]
