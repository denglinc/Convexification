"""Three-degree-of-freedom LCvx and continuous-time glide-slope models."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy.linalg import expm

from .numerics import (
    SETTINGS,
    TrajectoryResult,
    integrate_flow,
    integrate_flow_and_sensitivities,
    nonlinear_defects,
    zoh_dense_rollout,
)


@dataclass(frozen=True)
class RocketParameters:
    """Physical and grid parameters for 3-DoF Mars powered descent (K = 8, t_f = 84 s)."""

    knots: int = 8
    final_time: float = 84.0
    wet_mass: float = 1905.0
    dry_mass: float = 1505.0
    max_thrust: float = 16572.0
    lower_fraction: float = 0.30
    upper_fraction: float = 0.80
    isp: float = 225.0
    earth_g: float = 9.806
    max_speed: float = 500.0 * 5.0 / 18.0
    glide_slope_deg: float = 6.0
    pointing_deg: float = 40.0
    epsilon_ct: float = 1e-5

    @property
    def alpha(self) -> float:
        return 1.0 / (self.isp * self.earth_g)

    @property
    def thrust_min(self) -> float:
        return self.lower_fraction * self.max_thrust

    @property
    def thrust_max(self) -> float:
        return self.upper_fraction * self.max_thrust

    @property
    def gravity(self) -> np.ndarray:
        return np.array([0.0, 0.0, -3.71])

    @property
    def t_nodes(self) -> np.ndarray:
        return np.linspace(0.0, self.final_time, self.knots)


ROCKET = RocketParameters()
ROCKET_PATH_SCALE = np.array([1e-5, 1e-3, 1e-2, 1.0, 1.0, 1.0, 1.0, 1e-1, 1e1, 7e1])
ROCKET_PATH_NAMES = (
    "glide_slope",
    "altitude",
    "speed",
    "mass_upper",
    "mass_lower",
    "pointing",
    "thrust_cone",
    "sigma_nonnegative",
    "thrust_lower_envelope",
    "thrust_upper_envelope",
)
ROCKET_STATE_SCALE = np.array([2000.0, 1000.0, 1500.0, 150.0, 150.0, 150.0, 0.25, 1.0])
ROCKET_CONTROL_SCALE = np.full(
    4,
    ROCKET.thrust_max / ROCKET.dry_mass,
)


def rocket_envelopes(
    t: float,
    p: RocketParameters = ROCKET,
) -> dict[str, float]:
    """
    Computes Taylor-approximated log-mass thrust envelopes around z_0(t) = log(m_fast(t)):
    lower quadratic mu_1 * (1 - dz + 0.5 * dz**2) <= sigma and upper affine sigma <= mu_2 * (1 - dz).
    Args:
        - t: physical timestamp in [0, t_f]
        - p: rocket physical parameters
    Returns:
        - env: coefficients {mu1, mu2, p0, p1, pmin, a1, b1, c1, a2, b2}
    """
    # These time-indexed mass bounds yield convex envelopes in log mass. They
    # are a separate approximation from the lossless thrust-magnitude lift.
    m_fast = p.wet_mass - p.alpha * p.thrust_max * t
    m_slow = p.wet_mass - p.alpha * p.thrust_min * t
    if m_fast <= 0 or m_slow <= 0:
        raise ValueError("Mass envelope became nonpositive.")
    p0 = np.log(m_fast)
    p1 = np.log(m_slow)
    mu1 = p.thrust_min / m_fast
    mu2 = p.thrust_max / m_fast
    return {
        "mu1": mu1,
        "mu2": mu2,
        "p0": p0,
        "p1": p1,
        "pmin": max(np.log(p.dry_mass), p0),
        "a1": mu1 * (1.0 + p0 + 0.5 * p0**2),
        "b1": -mu1 * (1.0 + p0),
        "c1": 0.5 * mu1,
        "a2": -mu2 * (1.0 + p0),
        "b2": mu2,
    }


def rocket_physical_f(
    t: float,
    x: np.ndarray,
    u: np.ndarray,
    p: RocketParameters = ROCKET,
) -> np.ndarray:
    """
    Evaluates affine 3-DoF rocket dynamics dx/dt = [v, g + a, -alpha * sigma].
    Args:
        - t: timestamp (unused; autonomous)
        - x: state [r_x, r_y, r_z, v_x, v_y, v_z, z], shape (7,)
        - u: control [a_x, a_y, a_z, sigma], shape (4,)
        - p: rocket physical parameters
    Returns:
        - dx_dt: time derivative, shape (7,)
    """
    del t
    return np.concatenate([x[3:6], p.gravity + u[:3], [-p.alpha * u[3]]])  # (7,)


def rocket_affine_zoh(
    dt: float,
    p: RocketParameters = ROCKET,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes exact ZOH transition x_{k+1} = A_d x_k + B_d u_k + c_d via matrix exponential.
    Args:
        - dt: interval duration
        - p: rocket physical parameters
    Returns:
        - A_d: discrete state transition matrix, shape (7, 7)
        - B_d: discrete ZOH input matrix, shape (7, 4)
        - c_d: discrete gravity drift vector, shape (7,)
    """
    continuous_a = np.block(
        [
            [np.zeros((3, 3)), np.eye(3), np.zeros((3, 1))],
            [np.zeros((4, 7))],
        ]
    )
    continuous_b = np.block(
        [
            [np.zeros((3, 4))],
            [np.eye(3), np.zeros((3, 1))],
            [np.zeros((1, 3)), -p.alpha * np.ones((1, 1))],
        ]
    )
    continuous_c = np.concatenate([np.zeros(3), p.gravity, [0.0]])
    block = np.block(
        [
            [continuous_a, continuous_b, continuous_c[:, None]],
            [np.zeros((5, 12))],
        ]
    )
    transition = expm(block * dt)  # (12, 12)
    return (
        transition[:7, :7],  # (7, 7)
        transition[:7, 7:11],  # (7, 4)
        transition[:7, 11],  # (7,)
    )


def rocket_path_raw_and_jac(
    t: float,
    x: np.ndarray,
    u: np.ndarray,
    p: RocketParameters = ROCKET,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates scaled path inequalities g(t, x, u) <= 0 and analytic Jacobians (dg/dx, dg/du).
    Args:
        - t: timestamp in [0, t_f]
        - x: physical state [r, v, z], shape (7,)
        - u: lifted control [a, sigma], shape (4,)
        - p: rocket physical parameters
    Returns:
        - g_scaled: scaled path values (positive = violation), shape (10,)
        - dg_dx: state Jacobian, shape (10, 7)
        - dg_du: control Jacobian, shape (10, 4)
    """
    env = rocket_envelopes(t, p)
    tan_glide = np.tan(np.deg2rad(p.glide_slope_deg))
    cos_point = np.cos(np.deg2rad(p.pointing_deg))
    # Positive entries denote violation. Scaling affects conditioning and the
    # accumulated CT budget, but physical margins are reported separately.
    raw = np.array(
        [
            tan_glide**2 * np.dot(x[:2], x[:2]) - x[2] ** 2,
            -x[2],
            np.dot(x[3:6], x[3:6]) - p.max_speed**2,
            x[6] - env["p1"],
            -x[6] + env["pmin"],
            -u[2] / cos_point + u[3],
            np.dot(u[:3], u[:3]) - u[3] ** 2,
            -u[3],
            env["a1"] + env["b1"] * x[6] + env["c1"] * x[6] ** 2 - u[3],
            env["b2"] * x[6] + u[3] + env["a2"],
        ]
    )
    state_jacobian = np.zeros((10, 7))
    control_jacobian = np.zeros((10, 4))
    state_jacobian[0, :3] = [
        2.0 * tan_glide**2 * x[0],
        2.0 * tan_glide**2 * x[1],
        -2.0 * x[2],
    ]
    state_jacobian[1, 2] = -1.0
    state_jacobian[2, 3:6] = 2.0 * x[3:6]
    state_jacobian[3, 6] = 1.0
    state_jacobian[4, 6] = -1.0
    control_jacobian[5] = [0.0, 0.0, -1.0 / cos_point, 1.0]
    control_jacobian[6] = np.concatenate([2.0 * u[:3], [-2.0 * u[3]]])
    control_jacobian[7, 3] = -1.0
    state_jacobian[8, 6] = env["b1"] + 2.0 * env["c1"] * x[6]
    control_jacobian[8, 3] = -1.0
    state_jacobian[9, 6] = env["b2"]
    control_jacobian[9, 3] = 1.0
    return (
        ROCKET_PATH_SCALE * raw,  # (10,)
        ROCKET_PATH_SCALE[:, None] * state_jacobian,  # (10, 7)
        ROCKET_PATH_SCALE[:, None] * control_jacobian,  # (10, 4)
    )


def rocket_path_values(
    t: float,
    x: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """Evaluates scaled rocket path functions g(t, x, u), shape (10,)."""
    return rocket_path_raw_and_jac(t, x, u)[0]


def rocket_augmented_f_jac(
    t: float,
    xa: np.ndarray,
    u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates glide-slope-augmented dynamics d(x, y)/dt = (f(x, u), [g_glide]_+**2) and Jacobians.
    Args:
        - t: timestamp in [0, t_f]
        - xa: augmented state [r, v, z, y], shape (8,)
        - u: lifted control [a, sigma], shape (4,)
    Returns:
        - dynamics: augmented vector field, shape (8,)
        - state_jacobian: d(dynamics)/d(xa), shape (8, 8)
        - control_jacobian: d(dynamics)/du, shape (8, 4)
    """
    x = xa[:7]  # (7,)
    path, state_path_jac, control_path_jac = rocket_path_raw_and_jac(
        t,
        x,
        u,
    )
    # Only the glide-slope family is accumulated in this experiment.
    positive = max(float(path[0]), 0.0)
    physical = rocket_physical_f(t, x, u)
    dynamics = np.concatenate([physical, [positive**2]])

    state_jacobian = np.zeros((8, 8))
    control_jacobian = np.zeros((8, 4))
    state_jacobian[:3, 3:6] = np.eye(3)
    control_jacobian[3:6, :3] = np.eye(3)
    control_jacobian[6, 3] = -ROCKET.alpha
    state_jacobian[7, :7] = 2.0 * positive * state_path_jac[0]
    control_jacobian[7] = 2.0 * positive * control_path_jac[0]
    return dynamics, state_jacobian, control_jacobian


def rocket_augmented_f(
    t: float,
    xa: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """Evaluates glide-slope-augmented rocket vector field, shape (8,)."""
    return rocket_augmented_f_jac(t, xa, u)[0]


def rocket_dense_metrics(
    result: TrajectoryResult,
    p: RocketParameters = ROCKET,
) -> dict[str, float]:
    """
    Evaluates nodal and dense inter-sample path violations and physical thrust/glide margins.
    Args:
        - result: solved rocket TrajectoryResult
        - p: rocket physical parameters
    Returns:
        - metrics: scalar diagnostic dictionary
    """
    dense_values = np.column_stack(
        [
            rocket_path_values(t, x[:7], u)
            for t, x, u in zip(
                result.t_dense,
                result.x_dense.T,
                result.u_dense.T,
            )
        ]
    )
    node_values = np.column_stack(
        [
            rocket_path_values(
                t,
                result.x_nodes[:7, k],
                result.u_nodes[
                    :,
                    min(k, result.u_nodes.shape[1] - 1),
                ],
            )
            for k, t in enumerate(result.t_nodes)
        ]
    )
    mass = np.exp(result.x_dense[6])
    thrust = mass * np.linalg.norm(result.u_dense[:3], axis=0)
    physical_glide_margin = result.x_dense[2] - np.tan(
        np.deg2rad(p.glide_slope_deg)
    ) * np.linalg.norm(result.x_dense[:2], axis=0)
    positive = np.maximum(dense_values, 0.0)
    glide_positive = np.maximum(dense_values[0], 0.0)
    return {
        "max_scaled_node_violation": float(np.max(np.maximum(node_values, 0.0))),
        "max_scaled_node_glide_violation": float(
            np.max(np.maximum(node_values[0], 0.0))
        ),
        "max_scaled_dense_violation": float(np.max(positive)),
        "integrated_scaled_violation": float(
            np.trapezoid(
                np.sum(positive**2, axis=0),
                result.t_dense,
            )
        ),
        "max_scaled_dense_glide_violation": float(np.max(glide_positive)),
        "integrated_scaled_glide_violation": float(
            np.trapezoid(glide_positive**2, result.t_dense)
        ),
        "min_physical_thrust_lower_margin_N": float(np.min(thrust - p.thrust_min)),
        "max_physical_thrust_upper_violation_N": float(
            np.max(np.maximum(thrust - p.thrust_max, 0.0))
        ),
        "min_glide_slope_margin_m": float(np.min(physical_glide_margin)),
    }


def solve_node_only_lcvx(
    p: RocketParameters = ROCKET,
) -> tuple[TrajectoryResult, np.ndarray]:
    """
    Solves the single-shot node-only 3-DoF LCvx SOCP: min -z(t_f) subject to exact ZOH affine
    dynamics, lifted thrust cone ||a_k||_2 <= sigma_k, and nodal state/control envelopes.
    Args:
        - p: rocket physical parameters
    Returns:
        - result: nodal and dense TrajectoryResult (x_nodes shape (7, K), u_nodes shape (4, K - 1))
        - u_nodes: full knot-indexed control solution including duplicated terminal column, shape (4, K)
    """
    t_nodes = p.t_nodes  # (K,)
    dt = t_nodes[1] - t_nodes[0]
    discrete_a, discrete_b, discrete_c = rocket_affine_zoh(dt, p)
    x = cp.Variable((7, p.knots), name="rocket_state")
    u = cp.Variable((4, p.knots), name="rocket_control")
    constraints: list[cp.Constraint] = []

    for k in range(p.knots - 1):
        # The transformed physical dynamics are affine, so their ZOH map is
        # represented directly rather than linearized about a reference.
        constraints.append(
            x[:, k + 1] == discrete_a @ x[:, k] + discrete_b @ u[:, k] + discrete_c
        )

    tan_glide = np.tan(np.deg2rad(p.glide_slope_deg))
    cos_point = np.cos(np.deg2rad(p.pointing_deg))
    for k, tk in enumerate(t_nodes):
        env = rocket_envelopes(float(tk), p)
        delta_z = x[6, k] - env["p0"]
        constraints.extend(
            [
                # LCvx lift and thrust-pointing cone.
                cp.norm(u[:3, k], 2) <= u[3, k],
                u[2, k] >= cos_point * u[3, k],
                u[3, k] >= env["mu1"] * (1.0 - delta_z + 0.5 * cp.square(delta_z)),
                u[3, k] <= env["mu2"] * (1.0 - delta_z),
                cp.norm(x[3:6, k], 2) <= p.max_speed,
                tan_glide * cp.norm(x[:2, k], 2) <= x[2, k],
                x[6, k] >= env["p0"],
                x[6, k] <= env["p1"],
            ]
        )
    constraints.append(u[:, -1] == u[:, -2])

    initial_position = np.array([2000.0, 0.0, 1500.0])
    initial_velocity = np.array([288.0, 108.0, -270.0]) * 5.0 / 18.0
    constraints.extend(
        [
            x[:3, 0] == initial_position,
            x[3:6, 0] == initial_velocity,
            x[6, 0] == np.log(p.wet_mass),
            x[:3, -1] == 0.0,
            x[3:6, -1] == 0.0,
            x[6, -1] >= np.log(p.dry_mass),
        ]
    )

    problem = cp.Problem(cp.Minimize(-x[6, -1]), constraints)
    start = time.perf_counter()
    problem.solve(
        solver=cp.CLARABEL,
        tol_gap_abs=SETTINGS.clarabel_tol,
        tol_gap_rel=SETTINGS.clarabel_tol,
        tol_feas=SETTINGS.clarabel_tol,
        max_iter=1000,
        verbose=False,
    )
    elapsed = time.perf_counter() - start
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"LCvx solve failed: {problem.status}")

    x_nodes = np.asarray(x.value)  # (7, K)
    u_nodes = np.asarray(u.value)  # (4, K)
    t_dense, x_dense, u_dense = zoh_dense_rollout(
        rocket_physical_f,
        t_nodes,
        x_nodes[:, 0],
        u_nodes[:, :-1],
    )
    normalized_gap = u_nodes[3] - np.linalg.norm(
        u_nodes[:3],
        axis=0,
    )
    physical_gap = np.exp(x_nodes[6]) * normalized_gap
    defects = nonlinear_defects(
        rocket_physical_f,
        t_nodes,
        x_nodes,
        u_nodes[:, :-1],
    )

    result = TrajectoryResult(
        model="3-DoF rocket",
        method="node-only LCvx",
        t_nodes=t_nodes,
        x_nodes=x_nodes,
        u_nodes=u_nodes[:, :-1],
        t_dense=t_dense,
        x_dense=x_dense,
        u_dense=u_dense,
        objective=float(p.wet_mass - np.exp(x_nodes[6, -1])),
        metrics={
            "final_mass_kg": float(np.exp(x_nodes[6, -1])),
            "fuel_used_kg": float(p.wet_mass - np.exp(x_nodes[6, -1])),
            "max_normalized_relaxation_gap": float(np.max(normalized_gap)),
            "max_physical_relaxation_gap_N": float(np.max(physical_gap)),
            "max_dynamic_defect": float(np.max(np.abs(defects))),
        },
        metadata={
            "convex_solver": "CLARABEL",
            "convex_solves": 1,
            "solve_time_s": elapsed,
            "status": problem.status,
            "control_hold": "ZOH",
        },
    )
    result.metrics.update(rocket_dense_metrics(result, p))
    return result, u_nodes


def rocket_linearized_flows(
    xa: np.ndarray,
    u: np.ndarray,
    t_nodes: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    Integrates augmented interval flows Phi_k and sensitivities (D_xa Phi_k, D_u Phi_k).
    Args:
        - xa: reference augmented states, shape (8, K)
        - u: reference ZOH controls, shape (4, K - 1)
        - t_nodes: knot timestamps, shape (K,)
    Returns:
        - flows: list of K - 1 terminal states, each shape (8,)
        - state_jacobians: list of K - 1 matrices D_xa Phi_k, each shape (8, 8)
        - control_jacobians: list of K - 1 matrices D_u Phi_k, each shape (8, 4)
    """
    flows: list[np.ndarray] = []
    state_jacobians: list[np.ndarray] = []
    control_jacobians: list[np.ndarray] = []
    for k, (ta, tb) in enumerate(zip(t_nodes[:-1], t_nodes[1:])):
        flow, state_jac, control_jac = integrate_flow_and_sensitivities(
            rocket_augmented_f_jac,
            xa[:, k],
            u[:, k],
            ta,
            tb - ta,
        )
        flows.append(flow)
        state_jacobians.append(state_jac)
        control_jacobians.append(control_jac)
    return flows, state_jacobians, control_jacobians


def rocket_actual_augmented_defects(
    xa: np.ndarray,
    u: np.ndarray,
    t_nodes: np.ndarray,
) -> np.ndarray:
    """
    Evaluates scaled augmented shooting defects (xa_{k+1} - Phi_k(xa_k, u_k)) / scale.
    Args:
        - xa: augmented shooting states, shape (8, K)
        - u: ZOH interval controls, shape (4, K - 1)
        - t_nodes: knot timestamps, shape (K,)
    Returns:
        - defects: scaled shooting residuals, shape (8, K - 1)
    """
    defects = []
    for k, (ta, tb) in enumerate(zip(t_nodes[:-1], t_nodes[1:])):
        flow = integrate_flow(
            rocket_augmented_f,
            xa[:, k],
            u[:, k],
            ta,
            tb - ta,
        )
        defects.append((xa[:, k + 1] - flow) / ROCKET_STATE_SCALE)
    return np.column_stack(defects)


def rocket_penalty_objective(
    xa: np.ndarray,
    u: np.ndarray,
    t_nodes: np.ndarray,
    *,
    penalty_weight: float,
    cost_factor: float,
) -> tuple[float, np.ndarray]:
    """
    Evaluates nonlinear composite objective Theta(xa, u) = J_fuel(xa) + lambda * ||d_y||_1.
    Args:
        - xa: augmented shooting states, shape (8, K)
        - u: ZOH interval controls, shape (4, K - 1)
        - t_nodes: knot timestamps, shape (K,)
        - penalty_weight: exact l1 penalty weight on y-row shooting defects
        - cost_factor: scaling weight on normalized terminal log-mass
    Returns:
        - theta: scalar composite merit value
        - defects: scaled augmented shooting residuals, shape (8, K - 1)
    """
    defects = rocket_actual_augmented_defects(xa, u, t_nodes)  # (8, K - 1)
    cost = -cost_factor * (xa[6, -1] - np.log(ROCKET.dry_mass)) / ROCKET_STATE_SCALE[6]
    # Physical dynamics are imposed with their affine map in the subproblem;
    # only the nonlinear accumulated-violation row needs this defect penalty.
    return (
        float(cost + penalty_weight * np.sum(np.abs(defects[7]))),
        defects,
    )


def solve_rocket_ct(
    initial: TrajectoryResult,
    *,
    penalty_weight: float = 20.0,
    cost_factor: float = 0.003,
    initial_prox_weight: float = 1.0,
    epsilon_schedule: tuple[float, ...] = (
        1.10,
        0.50,
        0.20,
        0.08,
        0.03,
        0.01,
        0.003,
        0.001,
        3e-4,
        1e-4,
        3e-5,
        1e-5,
    ),
    stage_iterations: int = 24,
    use_backtracking: bool = True,
) -> TrajectoryResult:
    """
    Solves the prox-linear continuous-time glide-slope rocket problem with y_{k+1} - y_k <= eps
    and continuation over epsilon_schedule warm-started from initial.
    Args:
        - initial: primal warm-start TrajectoryResult (e.g. from solve_node_only_lcvx)
        - penalty_weight: l1 defect penalty weight lambda
        - cost_factor: terminal log-mass objective weight
        - initial_prox_weight: initial inverse proximal step weight 1 / rho_0
        - epsilon_schedule: decreasing continuation values for per-interval y budget
        - stage_iterations: outer prox-linear iteration cap per continuation stage
        - use_backtracking: adapt trial proximal weight via sufficient-decrease backtracking
    Returns:
        - result: augmented TrajectoryResult (x_nodes shape (8, K), u_nodes shape (4, K - 1))
    """
    t_nodes = initial.t_nodes  # (K,)
    xbar = np.vstack([initial.x_nodes, np.zeros((1, initial.x_nodes.shape[1]))])  # (8, K)
    ubar = initial.u_nodes.copy()
    prox_weight = initial_prox_weight
    current_theta, current_defects = rocket_penalty_objective(
        xbar,
        ubar,
        t_nodes,
        penalty_weight=penalty_weight,
        cost_factor=cost_factor,
    )
    history: dict[str, list[float]] = {
        "penalty_objective": [current_theta],
        "max_defect": [float(np.max(np.abs(current_defects)))],
        "step": [],
        "prox_weight": [],
        "max_y_increment": [0.0],
        "accepted": [],
        "epsilon": [],
    }
    solve_count = 0
    start = time.perf_counter()

    initial_position = initial.x_nodes[:3, 0]
    initial_velocity = initial.x_nodes[3:6, 0]
    initial_log_mass = initial.x_nodes[6, 0]
    control_bound = ROCKET.thrust_max / ROCKET.dry_mass
    discrete_a, discrete_b, discrete_c = rocket_affine_zoh(
        t_nodes[1] - t_nodes[0],
        ROCKET,
    )

    total_outer = 0
    for active_epsilon in epsilon_schedule:
        # Project only the auxiliary shooting states onto the new budget.
        # Altering the physical state or control here would change the common
        # warm start rather than merely initialize the tighter CT relaxation.
        xbar[7, 0] = 0.0
        for k in range(xbar.shape[1] - 1):
            xbar[7, k + 1] = min(
                max(xbar[7, k + 1], 0.0),
                xbar[7, k] + active_epsilon,
            )
        current_theta, current_defects = rocket_penalty_objective(
            xbar,
            ubar,
            t_nodes,
            penalty_weight=penalty_weight,
            cost_factor=cost_factor,
        )
        prox_weight = initial_prox_weight

        if current_theta <= 0.0 or (
            float(np.max(np.abs(current_defects[7]))) < max(2e-6, active_epsilon * 0.1)
            and float(np.max(np.diff(xbar[7]))) <= active_epsilon * 1.02
        ):
            continue

        for stage_outer in range(stage_iterations):
            outer = total_outer
            total_outer += 1
            flows, state_jacobians, control_jacobians = rocket_linearized_flows(
                xbar, ubar, t_nodes
            )
            accepted = False
            trial_weight = prox_weight
            trial_diagnostics: list[tuple[float, float, float, str]] = []

            for _ in range(24 if use_backtracking else 1):
                xa = cp.Variable(xbar.shape)
                u = cp.Variable(ubar.shape)
                defect_scaled = cp.Variable(ubar.shape[1])
                constraints: list[cp.Constraint] = [
                    xa[:3, 0] == initial_position,
                    xa[3:6, 0] == initial_velocity,
                    xa[6, 0] == initial_log_mass,
                    xa[7, 0] == 0.0,
                    xa[:3, -1] == 0.0,
                    xa[3:6, -1] == 0.0,
                    xa[7, :] >= 0.0,
                    xa[6, :] >= np.log(ROCKET.dry_mass) - 0.05,
                    xa[6, :] <= np.log(ROCKET.wet_mass) + 0.02,
                    u[:3, :] <= control_bound,
                    u[:3, :] >= -control_bound,
                    u[3, :] >= 0.0,
                    u[3, :] <= control_bound,
                ]
                for k in range(ubar.shape[1]):
                    affine_offset = (
                        flows[k]
                        - state_jacobians[k] @ xbar[:, k]
                        - control_jacobians[k] @ ubar[:, k]
                    )
                    env = rocket_envelopes(
                        float(t_nodes[k]),
                        ROCKET,
                    )
                    delta_z = xa[6, k] - env["p0"]
                    constraints.extend(
                        [
                            # Keep the affine physical flow exact for ZOH; only
                            # the accumulated y row uses the local flow model.
                            xa[:7, k + 1]
                            == discrete_a @ xa[:7, k]
                            + discrete_b @ u[:, k]
                            + discrete_c,
                            xa[7, k + 1]
                            == state_jacobians[k][7] @ xa[:, k]
                            + control_jacobians[k][7] @ u[:, k]
                            + affine_offset[7]
                            + defect_scaled[k],
                            xa[7, k + 1] - xa[7, k] <= active_epsilon,
                            cp.norm(u[:3, k], 2) <= u[3, k],
                            u[2, k]
                            >= np.cos(np.deg2rad(ROCKET.pointing_deg)) * u[3, k],
                            u[3, k]
                            >= env["mu1"] * (1.0 - delta_z + 0.5 * cp.square(delta_z)),
                            u[3, k] <= env["mu2"] * (1.0 - delta_z),
                            cp.norm(xa[3:6, k], 2) <= ROCKET.max_speed,
                            np.tan(np.deg2rad(ROCKET.glide_slope_deg))
                            * cp.norm(xa[:2, k], 2)
                            <= xa[2, k],
                            xa[6, k] >= env["p0"],
                            xa[6, k] <= env["p1"],
                        ]
                    )

                terminal_env = rocket_envelopes(
                    float(t_nodes[-1]),
                    ROCKET,
                )
                constraints.extend(
                    [
                        cp.norm(xa[3:6, -1], 2) <= ROCKET.max_speed,
                        np.tan(np.deg2rad(ROCKET.glide_slope_deg))
                        * cp.norm(xa[:2, -1], 2)
                        <= xa[2, -1],
                        xa[6, -1] >= terminal_env["p0"],
                        xa[6, -1] <= terminal_env["p1"],
                    ]
                )

                scaled_state_step = cp.multiply(
                    1.0 / ROCKET_STATE_SCALE[:, None],
                    xa - xbar,
                )
                scaled_control_step = cp.multiply(
                    1.0 / ROCKET_CONTROL_SCALE[:, None],
                    u - ubar,
                )
                objective = (
                    -cost_factor
                    * (xa[6, -1] - np.log(ROCKET.dry_mass))
                    / ROCKET_STATE_SCALE[6]
                    + penalty_weight * cp.norm1(defect_scaled)
                    + 0.5
                    * trial_weight
                    * (
                        cp.sum_squares(scaled_state_step)
                        + cp.sum_squares(scaled_control_step)
                    )
                )
                problem = cp.Problem(
                    cp.Minimize(objective),
                    constraints,
                )
                try:
                    problem.solve(
                        solver=cp.CLARABEL,
                        tol_gap_abs=max(SETTINGS.clarabel_tol, 1e-7),
                        tol_gap_rel=max(SETTINGS.clarabel_tol, 1e-7),
                        tol_feas=max(SETTINGS.clarabel_tol, 1e-7),
                        max_iter=1000,
                        verbose=False,
                    )
                except cp.error.SolverError:
                    trial_diagnostics.append(
                        (
                            trial_weight,
                            np.nan,
                            np.nan,
                            "solver_error",
                        )
                    )
                    trial_weight *= 2.0
                    solve_count += 1
                    continue
                solve_count += 1

                if problem.status not in (
                    cp.OPTIMAL,
                    cp.OPTIMAL_INACCURATE,
                ):
                    trial_diagnostics.append(
                        (
                            trial_weight,
                            np.nan,
                            np.nan,
                            str(problem.status),
                        )
                    )
                    trial_weight *= 2.0
                    continue

                xtrial = np.asarray(xa.value)
                utrial = np.asarray(u.value)
                trial_theta, trial_defects = rocket_penalty_objective(
                    xtrial,
                    utrial,
                    t_nodes,
                    penalty_weight=penalty_weight,
                    cost_factor=cost_factor,
                )
                step = float(
                    np.sqrt(
                        np.sum(((xtrial - xbar) / ROCKET_STATE_SCALE[:, None]) ** 2)
                        + np.sum(((utrial - ubar) / ROCKET_CONTROL_SCALE[:, None]) ** 2)
                    )
                )
                sufficient = (
                    not use_backtracking
                    or trial_theta <= current_theta - 1e-6 * trial_weight * step**2
                )
                trial_diagnostics.append(
                    (
                        trial_weight,
                        trial_theta,
                        step,
                        str(problem.status),
                    )
                )
                # The first step after tightening epsilon may need a nearly
                # neutral bridge before ordinary proximal descent resumes.
                continuation_bridge = (
                    stage_outer == 0 and trial_theta <= 1.05 * current_theta + 1e-9
                )

                if (
                    sufficient
                    or continuation_bridge
                    or trial_theta <= current_theta + 1e-9
                ):
                    accepted = True
                    xbar, ubar = xtrial, utrial
                    current_theta = trial_theta
                    current_defects = trial_defects
                    prox_weight = (
                        max(
                            initial_prox_weight * 0.25,
                            trial_weight / 1.25,
                        )
                        if use_backtracking
                        else initial_prox_weight
                    )
                    y_increment = np.diff(xbar[7])
                    history["penalty_objective"].append(current_theta)
                    history["max_defect"].append(float(np.max(np.abs(current_defects))))
                    history["step"].append(step)
                    history["prox_weight"].append(trial_weight)
                    history["max_y_increment"].append(float(np.max(y_increment)))
                    history["accepted"].append(1.0)
                    history["epsilon"].append(active_epsilon)
                    break
                trial_weight *= 2.0

            if not accepted:
                history["accepted"].append(0.0)
                finite_trials = [
                    item
                    for item in trial_diagnostics
                    if np.isfinite(item[1]) and np.isfinite(item[2])
                ]
                if finite_trials:
                    best_trial = min(
                        finite_trials,
                        key=lambda item: item[1],
                    )
                    if best_trial[1] <= current_theta + 1e-5 and best_trial[2] <= 1e-4:
                        break
                raise RuntimeError(
                    "Rocket CT backtracking failed at iteration "
                    f"{outer}; epsilon={active_epsilon:.3e}, "
                    f"current={current_theta:.6e}, "
                    f"trials={trial_diagnostics}"
                )

            max_defect = float(np.max(np.abs(current_defects[7])))
            max_y_increment = float(np.max(np.diff(xbar[7])))
            if (
                history["step"][-1] < 2e-5
                and max_defect < max(2e-6, active_epsilon * 0.1)
                and max_y_increment <= active_epsilon * 1.02
            ):
                break

    elapsed = time.perf_counter() - start
    t_dense, xa_dense, u_dense = zoh_dense_rollout(
        rocket_augmented_f,
        t_nodes,
        xbar[:, 0],
        ubar,
    )
    defects = rocket_actual_augmented_defects(
        xbar,
        ubar,
        t_nodes,
    )
    result = TrajectoryResult(
        model="3-DoF rocket",
        method="continuous-time formulation",
        t_nodes=t_nodes,
        x_nodes=xbar,
        u_nodes=ubar,
        t_dense=t_dense,
        x_dense=xa_dense,
        u_dense=u_dense,
        objective=float(ROCKET.wet_mass - np.exp(xbar[6, -1])),
        metrics={
            "final_mass_kg": float(np.exp(xbar[6, -1])),
            "fuel_used_kg": float(ROCKET.wet_mass - np.exp(xbar[6, -1])),
            "max_dynamic_defect": float(np.max(np.abs(defects))),
            "max_y_increment": float(np.max(np.diff(xbar[7]))),
            "rollout_accumulated_violation": float(xa_dense[7, -1]),
        },
        history=history,
        metadata={
            "convex_solver": "CLARABEL",
            "convex_solves": solve_count,
            "outer_iterations": len(history["step"]),
            "solve_time_s": elapsed,
            "control_hold": "ZOH",
            "epsilon": epsilon_schedule[-1],
            "penalty_weight": penalty_weight,
        },
    )
    result.metrics.update(rocket_dense_metrics(result))
    return result
