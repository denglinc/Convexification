"""DOP853 interval-flow integration, variational sensitivities, and shooting diagnostics."""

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
    """Conic solver tolerances, outer-loop cap, and DOP853 integration settings."""

    clarabel_tol: float = 1e-8
    max_outer: int = 80
    flow_rtol: float = 2e-9
    flow_atol: float = 1e-11
    dense_points_per_interval: int = 241


@dataclass
class TrajectoryResult:
    """
    Nodal and dense rollout trajectories, scalar metrics, and outer-loop history.
    Note: t_nodes has shape (K,), x_nodes shape (nx, K), u_nodes shape (nu, K - 1),
    t_dense shape (N,), x_dense shape (nx, N), and u_dense shape (nu, N).
    """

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
    """
    Integrates dx/dt = f(t, x(t), u) over [t0, t0 + dt] under constant ZOH control u.
    Args:
        - f: vector field (t, x, u) -> dx/dt
        - x0: initial state at t0, shape (nx,)
        - u: constant interval control, shape (nu,)
        - t0: interval start time
        - dt: interval duration
        - dense_output: return full OdeResult interpolant when True, else terminal state
    Returns:
        - phi_or_sol: terminal state Phi(x0, u) of shape (nx,), or scipy OdeResult
    """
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
    return solution if dense_output else solution.y[:, -1]  # (nx,)


def integrate_flow_and_sensitivities(
    f_jac: VectorFieldJacobian,
    x0: np.ndarray,
    u: np.ndarray,
    t0: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Integrates dx/dt = f(t, x, u) together with variational ODEs dS_x/dt = A S_x (S_x(t0) = I)
    and dS_u/dt = A S_u + B (S_u(t0) = 0) over [t0, t0 + dt] under ZOH control u.
    Args:
        - f_jac: oracle returning (f(t, x, u), df/dx, df/du)
        - x0: initial state at t0, shape (nx,)
        - u: constant interval control, shape (nu,)
        - t0: interval start time
        - dt: interval duration
    Returns:
        - flow: terminal state Phi(x0, u), shape (nx,)
        - state_sensitivity: D_x Phi(x0, u) = S_x(t0 + dt), shape (nx, nx)
        - control_sensitivity: D_u Phi(x0, u) = S_u(t0 + dt), shape (nx, nu)
    """
    x0 = np.asarray(x0, dtype=float)
    u = np.asarray(u, dtype=float)
    nx, nu = x0.size, u.size
    augmented_initial = np.concatenate(
        [x0, np.eye(nx).ravel(), np.zeros((nx, nu)).ravel()]
    )  # (nx + nx*nx + nx*nu,)

    def rhs(t: float, augmented: np.ndarray) -> np.ndarray:
        x = augmented[:nx]  # (nx,)
        phi_x = augmented[nx : nx + nx * nx].reshape(nx, nx)  # (nx, nx)
        phi_u = augmented[nx + nx * nx :].reshape(nx, nu)  # (nx, nu)
        fx, a, b = f_jac(t, x, u)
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

    augmented_final = solution.y[:, -1]  # (nx + nx*nx + nx*nu,)
    flow = augmented_final[:nx]  # (nx,)
    state_sensitivity = augmented_final[nx : nx + nx * nx].reshape(nx, nx)  # (nx, nx)
    control_sensitivity = augmented_final[nx + nx * nx :].reshape(nx, nu)  # (nx, nu)
    return flow, state_sensitivity, control_sensitivity


def zoh_dense_rollout(
    f: VectorField,
    t_nodes: np.ndarray,
    x0: np.ndarray,
    u_intervals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Propagates open-loop ZOH controls from x0 across [t_0, ..., t_{K-1}] on a dense grid.
    Args:
        - f: vector field (t, x, u) -> dx/dt
        - t_nodes: knot timestamps, shape (K,)
        - x0: initial state at t_nodes[0], shape (nx,)
        - u_intervals: piecewise-constant ZOH controls, shape (nu, K - 1)
    Returns:
        - t_dense: dense evaluation timestamps, shape (N,)
        - x_dense: propagated open-loop states, shape (nx, N)
        - u_dense: ZOH controls repeated on t_dense, shape (nu, N)
    """
    times: list[np.ndarray] = []
    states: list[np.ndarray] = []
    controls: list[np.ndarray] = []
    x_start = np.asarray(x0, dtype=float)
    points = SETTINGS.dense_points_per_interval

    for k, (ta, tb) in enumerate(zip(t_nodes[:-1], t_nodes[1:])):
        # Propagate from the previous integrated endpoint to expose open-loop drift.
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
        local_x = solution.sol(local_t)  # (nx, local_t.size)
        if k < len(t_nodes) - 2:
            local_t = local_t[:-1]
            local_x = local_x[:, :-1]
        times.append(local_t)
        states.append(local_x)
        controls.append(np.repeat(u_intervals[:, [k]], local_t.size, axis=1))  # (nu, local_t.size)
        x_start = solution.y[:, -1]

    return (
        np.concatenate(times),  # (N,)
        np.concatenate(states, axis=1),  # (nx, N)
        np.concatenate(controls, axis=1),  # (nu, N)
    )


def nonlinear_defects(
    f: VectorField,
    t_nodes: np.ndarray,
    x_nodes: np.ndarray,
    u_intervals: np.ndarray,
) -> np.ndarray:
    """
    Evaluates multiple-shooting defects d_k = x_{k+1} - Phi_k(x_k, u_k).
    Args:
        - f: vector field (t, x, u) -> dx/dt
        - t_nodes: knot timestamps, shape (K,)
        - x_nodes: shooting states at knots, shape (nx, K)
        - u_intervals: piecewise-constant ZOH controls, shape (nu, K - 1)
    Returns:
        - defects: interval shooting residuals, shape (nx, K - 1)
    """
    defects = []
    for k, (ta, tb) in enumerate(zip(t_nodes[:-1], t_nodes[1:])):
        flow = integrate_flow(
            f,
            x_nodes[:, k],
            u_intervals[:, k],
            ta,
            tb - ta,
        )
        defects.append(x_nodes[:, k + 1] - flow)  # (nx,)
    return np.column_stack(defects)  # (nx, K - 1)


def resample_zoh_controls(
    source_t_nodes: np.ndarray,
    source_u: np.ndarray,
    target_t_nodes: np.ndarray,
) -> np.ndarray:
    """
    Evaluates a ZOH control sequence defined on source_t_nodes at target_t_nodes[:-1].
    Args:
        - source_t_nodes: source knot timestamps, shape (K_src,)
        - source_u: source ZOH interval controls, shape (nu, K_src - 1)
        - target_t_nodes: target knot timestamps, shape (K_dst,)
    Returns:
        - target_u: resampled ZOH interval controls, shape (nu, K_dst - 1)
    """
    indices = np.searchsorted(
        source_t_nodes[1:],
        target_t_nodes[:-1],
        side="right",
    )
    indices = np.minimum(indices, source_u.shape[1] - 1)  # (K_dst - 1,)
    return source_u[:, indices]  # (nu, K_dst - 1)
