"""Shared flow integration and trajectory diagnostics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

VectorField = Callable[[float, np.ndarray, np.ndarray], np.ndarray]
VectorFieldJacobian = Callable[
    [float, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]


@dataclass(frozen=True)
class SolverSettings:
    """Numerical tolerances shared by all experiments."""

    clarabel_tol: float = 1e-8
    max_outer: int = 80
    flow_rtol: float = 2e-9
    flow_atol: float = 1e-11
    dense_points_per_interval: int = 241


@dataclass
class TrajectoryResult:
    """States, controls, diagnostics, and iteration history for one solve."""

    model: str
    method: str
    t_nodes: np.ndarray
    x_nodes: np.ndarray
    u_nodes: np.ndarray
    t_dense: np.ndarray
    x_dense: np.ndarray
    u_dense: np.ndarray
    objective: float
    metrics: dict[str, float]
    history: dict[str, list[float]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


SETTINGS = SolverSettings()


def integrate_flow(
    f: VectorField,
    x0: np.ndarray,
    u: np.ndarray,
    t0: float,
    dt: float,
    *,
    dense_output: bool = False,
) -> Any:
    """Numerically evaluate one constant-control interval flow."""

    solution = solve_ivp(
        lambda t, x: f(t, x, u),
        (t0, t0 + dt),
        np.asarray(x0, dtype=float),
        method="DOP853",
        rtol=SETTINGS.flow_rtol,
        atol=SETTINGS.flow_atol,
        dense_output=dense_output,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution if dense_output else solution.y[:, -1]


def integrate_flow_and_sensitivities(
    f_jac: VectorFieldJacobian,
    x0: np.ndarray,
    u: np.ndarray,
    t0: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate a flow and its state and ZOH-control sensitivities."""

    x0 = np.asarray(x0, dtype=float)
    u = np.asarray(u, dtype=float)
    nx, nu = x0.size, u.size
    # Integrate the state and both variational systems in one IVP so that all
    # derivatives correspond to the same numerical reference flow.
    augmented_initial = np.concatenate(
        [x0, np.eye(nx).ravel(), np.zeros((nx, nu)).ravel()]
    )

    def rhs(t: float, augmented: np.ndarray) -> np.ndarray:
        x = augmented[:nx]
        phi_x = augmented[nx : nx + nx * nx].reshape(nx, nx)
        phi_u = augmented[nx + nx * nx :].reshape(nx, nu)
        fx, a, b = f_jac(t, x, u)
        # ZOH makes the input sensitivity satisfy S_u' = A S_u + B.
        return np.concatenate([fx, (a @ phi_x).ravel(), (a @ phi_u + b).ravel()])

    solution = solve_ivp(
        rhs,
        (t0, t0 + dt),
        augmented_initial,
        method="DOP853",
        rtol=SETTINGS.flow_rtol,
        atol=SETTINGS.flow_atol,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    augmented_final = solution.y[:, -1]
    flow = augmented_final[:nx]
    state_sensitivity = augmented_final[nx : nx + nx * nx].reshape(nx, nx)
    control_sensitivity = augmented_final[nx + nx * nx :].reshape(nx, nu)
    return flow, state_sensitivity, control_sensitivity


def zoh_dense_rollout(
    f: VectorField,
    t_nodes: np.ndarray,
    x0: np.ndarray,
    u_intervals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out ZOH controls with dense samples on every interval."""

    times: list[np.ndarray] = []
    states: list[np.ndarray] = []
    controls: list[np.ndarray] = []
    x_start = np.asarray(x0, dtype=float)
    points = SETTINGS.dense_points_per_interval

    for k, (ta, tb) in enumerate(zip(t_nodes[:-1], t_nodes[1:])):
        # Reintegrate from the propagated endpoint, not from optimized nodes;
        # this exposes dynamic inconsistency in a candidate trajectory.
        solution = integrate_flow(
            f,
            x_start,
            u_intervals[:, k],
            ta,
            tb - ta,
            dense_output=True,
        )
        local_t = np.linspace(
            ta,
            tb,
            points,
            endpoint=(k == len(t_nodes) - 2),
        )
        local_x = solution.sol(local_t)
        if k < len(t_nodes) - 2:
            local_t = local_t[:-1]
            local_x = local_x[:, :-1]
        times.append(local_t)
        states.append(local_x)
        controls.append(np.repeat(u_intervals[:, [k]], local_t.size, axis=1))
        x_start = solution.y[:, -1]

    return (
        np.concatenate(times),
        np.concatenate(states, axis=1),
        np.concatenate(controls, axis=1),
    )


def nonlinear_defects(
    f: VectorField,
    t_nodes: np.ndarray,
    x_nodes: np.ndarray,
    u_intervals: np.ndarray,
) -> np.ndarray:
    """Evaluate multiple-shooting defects with the nonlinear flow."""

    defects = []
    for k, (ta, tb) in enumerate(zip(t_nodes[:-1], t_nodes[1:])):
        # Each defect compares an independent shooting state with the
        # nonlinear flow initialized at the preceding shooting state.
        flow = integrate_flow(
            f,
            x_nodes[:, k],
            u_intervals[:, k],
            ta,
            tb - ta,
        )
        defects.append(x_nodes[:, k + 1] - flow)
    return np.column_stack(defects)


def resample_zoh_controls(
    source_t_nodes: np.ndarray,
    source_u: np.ndarray,
    target_t_nodes: np.ndarray,
) -> np.ndarray:
    """Resample interval controls while preserving the ZOH convention."""

    indices = np.searchsorted(
        source_t_nodes[1:],
        target_t_nodes[:-1],
        side="right",
    )
    indices = np.minimum(indices, source_u.shape[1] - 1)
    return source_u[:, indices]
