"""Cart-pole initialization, SCvx, and CT-SCvx experiments."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import casadi as ca
import cvxpy as cp
import numpy as np

from .numerics import (
    TrajectoryResult,
    integrate_flow,
    integrate_flow_and_sensitivities,
    nonlinear_defects,
    resample_zoh_controls,
    zoh_dense_rollout,
)


@dataclass(frozen=True)
class CartpoleParameters:
    """Physical and grid parameters for cart-pole swing-up (K = 16, t_f = 5.0 s, |p| <= 0.28 m)."""

    cart_mass: float = 1.0
    pole_mass: float = 0.2
    pole_length: float = 0.5
    gravity: float = 9.81
    force_max: float = 12.0
    track_max: float = 0.28
    final_time: float = 5.0
    knots: int = 16
    initializer_intervals: int = 15
    epsilon_ct: float = 1e-6

    @property
    def t_nodes(self) -> np.ndarray:
        return np.linspace(0.0, self.final_time, self.knots)

    @property
    def state_scale(self) -> np.ndarray:
        return np.array([self.track_max, np.pi, 2.0, 8.0])


CARTPOLE = CartpoleParameters()
CART_AUG_SCALE = np.concatenate([CARTPOLE.state_scale, [1e-2]])
CARTPOLE_TARGET = np.array([0.0, np.pi, 0.0, 0.0])


def build_cartpole_symbolics(
    p: CartpoleParameters = CARTPOLE,
) -> tuple[ca.Function, ca.Function, ca.Function]:
    """
    Builds symbolic CasADi graphs for cart-pole dynamics dx/dt = f(x, u) and Jacobians (df/dx, df/du).
    Args:
        - p: cart-pole physical parameters
    Returns:
        - cartpole_f: CasADi map (x: (4,), u: (1,)) -> dx/dt: (4,)
        - cartpole_a: CasADi map (x: (4,), u: (1,)) -> df/dx: (4, 4)
        - cartpole_b: CasADi map (x: (4,), u: (1,)) -> df/du: (4, 1)
    """
    # One symbolic definition supplies both the NLP initializer and the
    # Jacobians used in variational flow integration.
    x = ca.MX.sym("x", 4)
    u = ca.MX.sym("u", 1)
    _position, theta, position_rate, theta_rate = ca.vertsplit(x)
    force = u[0]
    denominator = p.cart_mass + p.pole_mass * ca.sin(theta) ** 2
    position_acceleration = (
        force
        + p.pole_mass
        * ca.sin(theta)
        * (p.pole_length * theta_rate**2 + p.gravity * ca.cos(theta))
    ) / denominator
    angle_acceleration = (
        -force * ca.cos(theta)
        - p.pole_mass * p.pole_length * theta_rate**2 * ca.cos(theta) * ca.sin(theta)
        - (p.cart_mass + p.pole_mass) * p.gravity * ca.sin(theta)
    ) / (p.pole_length * denominator)
    dynamics = ca.vertcat(
        position_rate,
        theta_rate,
        position_acceleration,
        angle_acceleration,
    )
    return (
        ca.Function("cartpole_f", [x, u], [dynamics]),
        ca.Function(
            "cartpole_a",
            [x, u],
            [ca.jacobian(dynamics, x)],
        ),
        ca.Function(
            "cartpole_b",
            [x, u],
            [ca.jacobian(dynamics, u)],
        ),
    )


CART_F_CA, CART_A_CA, CART_B_CA = build_cartpole_symbolics()


def cartpole_f(
    t: float,
    x: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """
    Evaluates nonlinear cart-pole dynamics dx/dt = [p_dot, theta_dot, p_ddot, theta_ddot].
    Args:
        - t: timestamp (unused; autonomous)
        - x: state [p, theta, p_dot, theta_dot], shape (4,)
        - u: horizontal cart force [F], shape (1,)
    Returns:
        - dx_dt: time derivative, shape (4,)
    """
    del t
    return np.asarray(CART_F_CA(x, u)).reshape(-1)  # (4,)


def cartpole_f_jac(
    t: float,
    x: np.ndarray,
    u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates cart-pole dynamics dx/dt = f(x, u) and analytic Jacobians (df/dx, df/du).
    Args:
        - t: timestamp (unused; autonomous)
        - x: state [p, theta, p_dot, theta_dot], shape (4,)
        - u: horizontal cart force [F], shape (1,)
    Returns:
        - fx: vector field f(x, u), shape (4,)
        - A: state Jacobian df/dx, shape (4, 4)
        - B: control Jacobian df/du, shape (4, 1)
    """
    del t
    return (
        np.asarray(CART_F_CA(x, u)).reshape(-1),  # (4,)
        np.asarray(CART_A_CA(x, u)),  # (4, 4)
        np.asarray(CART_B_CA(x, u)),  # (4, 1)
    )


def coarse_cartpole_initializer(
    p: CartpoleParameters = CARTPOLE,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Solves a loose-tolerance 15-interval multiple-shooting NLP in IPOPT for a coarse swing-up guess.
    Args:
        - p: cart-pole physical parameters
    Returns:
        - x_init: coarse knot states, shape (4, intervals + 1)
        - u_init: coarse ZOH interval forces, shape (1, intervals)
        - metadata: solver diagnostics dictionary
    """
    intervals = p.initializer_intervals
    dt = p.final_time / intervals
    x_symbol = ca.MX.sym("x_init", 4)
    u_symbol = ca.MX.sym("u_init", 1)
    dae = {
        "x": x_symbol,
        "p": u_symbol,
        "ode": CART_F_CA(x_symbol, u_symbol),
    }
    interval_map = ca.integrator(
        "cartpole_initializer_map",
        "cvodes",
        dae,
        0.0,
        dt,
        {"abstol": 1e-8, "reltol": 1e-8},
    )

    problem = ca.Opti()
    x = problem.variable(4, intervals + 1)
    u = problem.variable(1, intervals)
    problem.subject_to(x[:, 0] == np.zeros(4))
    for k in range(intervals):
        problem.subject_to(x[:, k + 1] == interval_map(x0=x[:, k], p=u[:, k])["xf"])
    problem.subject_to(problem.bounded(-p.force_max, u, p.force_max))
    problem.subject_to(problem.bounded(-p.track_max, x[0, :], p.track_max))

    terminal_error = (x[:, -1] - CARTPOLE_TARGET) / p.state_scale
    # A soft terminal target and loose tolerances identify a trajectory family;
    # this NLP is intentionally not the final trajectory optimizer.
    objective = (
        1e-3 * dt * ca.sumsqr(u)
        + 350.0 * ca.sumsqr(terminal_error)
        + 1e-3 * dt * ca.sumsqr(x[0, :] / p.track_max)
    )
    problem.minimize(objective)

    phase = np.linspace(0.0, 1.0, intervals + 1)
    state_guess = np.vstack(
        [
            0.25 * np.sin(2.0 * np.pi * phase),
            np.pi * phase,
            np.zeros(intervals + 1),
            np.full(intervals + 1, np.pi / p.final_time),
        ]
    )
    problem.set_initial(x, state_guess)
    problem.set_initial(u, 0.0)

    # FATROP's automatic structure detector rejects this readable Opti form.
    problem.solver(
        "ipopt",
        {"expand": True, "print_time": False},
        {
            "tol": 1e-4,
            "constr_viol_tol": 1e-4,
            "acceptable_tol": 5e-4,
            "max_iter": 350,
            "print_level": 0,
            "sb": "yes",
        },
    )
    start = time.perf_counter()
    solution = problem.solve()
    elapsed = time.perf_counter() - start
    return (
        np.asarray(solution.value(x)),
        np.asarray(solution.value(u)).reshape(1, intervals),
        {
            "backend": "IPOPT",
            "fatrop_plugin_available": bool(ca.has_nlpsol("fatrop")),
            "intervals": intervals,
            "solve_time_s": elapsed,
            "objective": float(solution.value(objective)),
            "terminal_error_scaled": float(
                np.linalg.norm(solution.value(terminal_error))
            ),
        },
    )


def prepare_cartpole_reference(
    p: CartpoleParameters = CARTPOLE,
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """
    Resamples primal controls from coarse_cartpole_initializer onto p.t_nodes and rolls out x_ref.
    Args:
        - p: cart-pole physical parameters
    Returns:
        - initial_state: dynamically consistent knot reference states, shape (4, K)
        - initial_control: resampled ZOH reference forces, shape (1, K - 1)
        - metadata: coarse initializer summary dictionary
        - dense: tuple (t_dense, x_dense, u_dense) of shapes ((N,), (4, N), (1, N))
    """
    # Discard NLP states and multipliers. Only primal controls are resampled,
    # then propagated to form a dynamically consistent common reference.
    _, coarse_control, metadata = coarse_cartpole_initializer(p)
    coarse_nodes = np.linspace(
        0.0,
        p.final_time,
        p.initializer_intervals + 1,
    )
    initial_control = resample_zoh_controls(
        coarse_nodes,
        coarse_control,
        p.t_nodes,
    )
    dense = zoh_dense_rollout(
        cartpole_f,
        p.t_nodes,
        np.zeros(4),
        initial_control,
    )
    dense_time, dense_state, _ = dense
    node_indices = np.array(
        [np.argmin(np.abs(dense_time - node_time)) for node_time in p.t_nodes]
    )
    initial_state = dense_state[:, node_indices]
    initial_state[:, 0] = 0.0
    return initial_state, initial_control, metadata, dense


def cartpole_linearized_flows(
    x: np.ndarray,
    u: np.ndarray,
    t_nodes: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    Integrates physical interval flows Phi_k and sensitivities (D_x Phi_k, D_u Phi_k).
    Args:
        - x: reference states at knots, shape (4, K)
        - u: reference ZOH forces, shape (1, K - 1)
        - t_nodes: knot timestamps, shape (K,)
    Returns:
        - flows: list of K - 1 terminal states, each shape (4,)
        - state_jacobians: list of K - 1 matrices D_x Phi_k, each shape (4, 4)
        - control_jacobians: list of K - 1 matrices D_u Phi_k, each shape (4, 1)
    """
    flows: list[np.ndarray] = []
    state_jacobians: list[np.ndarray] = []
    control_jacobians: list[np.ndarray] = []
    for k, (ta, tb) in enumerate(zip(t_nodes[:-1], t_nodes[1:])):
        flow, state_jac, control_jac = integrate_flow_and_sensitivities(
            cartpole_f_jac,
            x[:, k],
            u[:, k],
            ta,
            tb - ta,
        )
        flows.append(flow)
        state_jacobians.append(state_jac)
        control_jacobians.append(control_jac)
    return flows, state_jacobians, control_jacobians


def cartpole_stage_cost(
    x: np.ndarray,
    u: np.ndarray,
    p: CartpoleParameters = CARTPOLE,
) -> float:
    """
    Evaluates normalized quadratic control effort J_0(u) = 2e-3 * dt * sum_k (u_k / F_max)**2.
    Args:
        - x: knot states (unused), shape (4, K)
        - u: ZOH interval forces, shape (1, K - 1)
        - p: cart-pole physical parameters
    Returns:
        - cost: scalar quadratic effort
    """
    del x
    dt = p.final_time / (p.knots - 1)
    return float(dt * 2e-3 * np.sum((u[0] / p.force_max) ** 2))


def cartpole_penalty_objective(
    x: np.ndarray,
    u: np.ndarray,
    *,
    virtual_weight: float,
    terminal_weight: float,
) -> tuple[float, np.ndarray]:
    """
    Evaluates nonlinear SCvx merit J_nl(x, u) = J_0(u) + w_v * ||D_x^-1 d||_1 + w_f * ||D_x^-1 e_f||_1.
    Args:
        - x: shooting states at knots, shape (4, K)
        - u: ZOH interval forces, shape (1, K - 1)
        - virtual_weight: l1 penalty weight on scaled shooting defects
        - terminal_weight: l1 penalty weight on scaled terminal residual
    Returns:
        - value: scalar nonlinear merit value
        - scaled_defects: componentwise-scaled shooting residuals, shape (4, K - 1)
    """
    defects = nonlinear_defects(
        cartpole_f,
        CARTPOLE.t_nodes,
        x,
        u,
    )
    scaled_defects = defects / CARTPOLE.state_scale[:, None]
    terminal = (x[:, -1] - CARTPOLE_TARGET) / CARTPOLE.state_scale
    value = (
        cartpole_stage_cost(x, u)
        + virtual_weight * np.sum(np.abs(scaled_defects))
        + terminal_weight * np.sum(np.abs(terminal))
    )
    return float(value), scaled_defects


def cartpole_rollout_metrics(
    x_nodes: np.ndarray,
    u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """
    Propagates open-loop ZOH controls on a dense grid and evaluates track/defect/terminal diagnostics.
    Args:
        - x_nodes: shooting states at knots, shape (4, K)
        - u: ZOH interval forces, shape (1, K - 1)
    Returns:
        - t_dense: dense evaluation timestamps, shape (N,)
        - x_dense: open-loop dense states, shape (4, N)
        - u_dense: ZOH controls on t_dense, shape (1, N)
        - metrics: scalar diagnostic dictionary
    """
    t_dense, x_dense, u_dense = zoh_dense_rollout(
        cartpole_f,
        CARTPOLE.t_nodes,
        np.zeros(4),
        u,
    )
    defects = nonlinear_defects(
        cartpole_f,
        CARTPOLE.t_nodes,
        x_nodes,
        u,
    )
    node_violation = np.max(
        np.maximum(
            np.abs(x_nodes[0]) - CARTPOLE.track_max,
            0.0,
        )
    )
    dense_positive = np.maximum(
        np.abs(x_dense[0]) - CARTPOLE.track_max,
        0.0,
    )
    metrics = {
        "max_node_track_violation_m": float(node_violation),
        "max_dense_track_violation_m": float(np.max(dense_positive)),
        "integrated_track_violation_m2s": float(
            np.trapezoid(dense_positive**2, t_dense)
        ),
        "terminal_error_scaled": float(
            np.linalg.norm((x_dense[:, -1] - CARTPOLE_TARGET) / CARTPOLE.state_scale)
        ),
        "terminal_position_error_m": float(x_dense[0, -1] - CARTPOLE_TARGET[0]),
        "terminal_angle_error_rad": float(x_dense[1, -1] - CARTPOLE_TARGET[1]),
        "max_dynamic_defect_scaled": float(
            np.max(np.abs(defects / CARTPOLE.state_scale[:, None]))
        ),
    }
    return t_dense, x_dense, u_dense, metrics


def solve_cartpole_scvx(
    initial_x: np.ndarray,
    initial_u: np.ndarray,
    *,
    max_outer: int = 60,
    one_shot: bool = False,
    virtual_weight: float = 80.0,
    terminal_weight: float = 100.0,
) -> TrajectoryResult:
    """
    Solves one affine subproblem (one_shot=True) or the ratio-managed trust-region node-only SCvx loop.
    Args:
        - initial_x: initial knot reference states, shape (4, K)
        - initial_u: initial ZOH reference forces, shape (1, K - 1)
        - max_outer: outer iteration cap when one_shot is False
        - one_shot: solve only the first affine subproblem without reference updates
        - virtual_weight: l1 exact-penalty weight on scaled virtual controls
        - terminal_weight: l1 penalty weight on scaled terminal error in nonlinear merit
    Returns:
        - result: TrajectoryResult (x_nodes shape (4, K), u_nodes shape (1, K - 1))
    """
    xbar = initial_x.copy()  # (4, K)
    ubar = initial_u.copy()  # (1, K - 1)
    t_nodes = CARTPOLE.t_nodes
    trust_radius = 6.0
    trust_min, trust_max = 1e-4, 30.0
    reference_value, reference_defects = cartpole_penalty_objective(
        xbar,
        ubar,
        virtual_weight=virtual_weight,
        terminal_weight=terminal_weight,
    )
    history: dict[str, list[float]] = {
        "penalty_objective": [reference_value],
        "max_defect": [float(np.max(np.abs(reference_defects)))],
        "virtual_control_l1": [],
        "step": [],
        "trust_radius": [],
        "ratio": [],
        "accepted": [],
    }
    solve_count = 0
    start = time.perf_counter()

    for outer in range(1 if one_shot else max_outer):
        flows, state_jacobians, control_jacobians = cartpole_linearized_flows(
            xbar, ubar, t_nodes
        )
        x = cp.Variable(xbar.shape)
        u = cp.Variable(ubar.shape)
        virtual = cp.Variable((4, ubar.shape[1]))
        constraints: list[cp.Constraint] = [
            x[:, 0] == 0.0,
            x[:, -1] == CARTPOLE_TARGET,
            x[0, :] <= CARTPOLE.track_max,
            x[0, :] >= -CARTPOLE.track_max,
            u <= CARTPOLE.force_max,
            u >= -CARTPOLE.force_max,
        ]
        for k in range(ubar.shape[1]):
            affine_offset = (
                flows[k]
                - state_jacobians[k] @ xbar[:, k]
                - control_jacobians[k] @ ubar[:, k]
            )
            constraints.append(
                # Virtual control is scaled componentwise before its l1 penalty.
                x[:, k + 1]
                == state_jacobians[k] @ x[:, k]
                + control_jacobians[k] @ u[:, k]
                + affine_offset
                + cp.multiply(
                    CARTPOLE.state_scale,
                    virtual[:, k],
                )
            )

        scaled_state_step = cp.multiply(
            1.0 / CARTPOLE.state_scale[:, None],
            x - xbar,
        )
        scaled_control_step = (u - ubar) / CARTPOLE.force_max
        constraints.append(
            cp.sum_squares(scaled_state_step) + cp.sum_squares(scaled_control_step)
            <= trust_radius**2
        )
        dt = CARTPOLE.final_time / (CARTPOLE.knots - 1)
        convex_cost = dt * 2e-3 * cp.sum_squares(u / CARTPOLE.force_max)
        model_objective = convex_cost + virtual_weight * cp.norm1(virtual)
        problem = cp.Problem(
            cp.Minimize(model_objective),
            constraints,
        )
        problem.solve(
            solver=cp.CLARABEL,
            tol_gap_abs=1e-7,
            tol_gap_rel=1e-7,
            tol_feas=1e-7,
            max_iter=1000,
            verbose=False,
        )
        solve_count += 1
        if problem.status not in (
            cp.OPTIMAL,
            cp.OPTIMAL_INACCURATE,
        ):
            raise RuntimeError(f"Cart-pole SCvx failed: {problem.status}")

        xtrial = np.asarray(x.value)
        utrial = np.asarray(u.value)
        virtual_trial = np.asarray(virtual.value)
        trial_value, trial_defects = cartpole_penalty_objective(
            xtrial,
            utrial,
            virtual_weight=virtual_weight,
            terminal_weight=terminal_weight,
        )
        model_value = float(problem.value)
        # Compare the convex model prediction with the nonlinear shooting
        # penalty evaluated at exactly the same candidate.
        predicted_decrease = reference_value - model_value
        actual_decrease = reference_value - trial_value
        ratio = (
            actual_decrease / predicted_decrease
            if predicted_decrease > 1e-12
            else -np.inf
        )
        step = float(
            np.sqrt(
                np.sum(((xtrial - xbar) / CARTPOLE.state_scale[:, None]) ** 2)
                + np.sum(((utrial - ubar) / CARTPOLE.force_max) ** 2)
            )
        )

        accept = True if one_shot else ratio >= 0.1 and actual_decrease >= -1e-9
        if not accept:
            trust_radius = max(
                trust_min,
                0.5 * trust_radius,
            )
            history["accepted"].append(0.0)
            history["ratio"].append(float(ratio))
            history["trust_radius"].append(trust_radius)
            if trust_radius <= trust_min * 1.01:
                if (
                    np.max(np.abs(reference_defects)) < 2e-6
                    and abs(actual_decrease) < 1e-5
                ):
                    break
                raise RuntimeError(
                    "Cart-pole SCvx trust region collapsed; "
                    f"outer={outer}, ratio={ratio:.3e}, "
                    f"actual={actual_decrease:.3e}, "
                    f"predicted={predicted_decrease:.3e}, "
                    f"theta={reference_value:.3e}, "
                    f"trial={trial_value:.3e}, "
                    f"history={history}"
                )
            continue

        xbar, ubar = xtrial, utrial
        reference_value = trial_value
        reference_defects = trial_defects
        if ratio < 0.25:
            trust_radius = max(
                trust_min,
                0.5 * trust_radius,
            )
        elif ratio >= 0.9 and step >= 0.8 * trust_radius:
            trust_radius = min(
                trust_max,
                2.0 * trust_radius,
            )
        history["penalty_objective"].append(reference_value)
        history["max_defect"].append(float(np.max(np.abs(reference_defects))))
        history["virtual_control_l1"].append(float(np.sum(np.abs(virtual_trial))))
        history["step"].append(step)
        history["trust_radius"].append(trust_radius)
        history["ratio"].append(float(ratio))
        history["accepted"].append(1.0)

        if one_shot:
            break
        if (
            step < 2e-5
            and np.max(np.abs(reference_defects)) < 2e-6
            and np.sum(np.abs(virtual_trial)) < 2e-5
        ):
            break

    elapsed = time.perf_counter() - start
    t_dense, x_dense, u_dense, metrics = cartpole_rollout_metrics(xbar, ubar)
    metrics["virtual_control_l1"] = float(
        history["virtual_control_l1"][-1] if history["virtual_control_l1"] else np.nan
    )
    return TrajectoryResult(
        model="cart-pole",
        method=("one-shot affine model" if one_shot else "node-only SCvx"),
        t_nodes=t_nodes,
        x_nodes=xbar,
        u_nodes=ubar,
        t_dense=t_dense,
        x_dense=x_dense,
        u_dense=u_dense,
        objective=cartpole_stage_cost(xbar, ubar),
        metrics=metrics,
        history=history,
        metadata={
            "convex_solver": "CLARABEL",
            "convex_solves": solve_count,
            "outer_iterations": len(history["step"]),
            "solve_time_s": elapsed,
            "control_hold": "ZOH",
            "virtual_weight": virtual_weight,
        },
    )


def cartpole_augmented_f_jac(
    t: float,
    xa: np.ndarray,
    u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates track-augmented dynamics d(x, y)/dt = (f(x, u), Lambda_track(p)) and Jacobians.
    Args:
        - t: timestamp in [0, t_f]
        - xa: augmented state [p, theta, p_dot, theta_dot, y], shape (5,)
        - u: horizontal cart force [F], shape (1,)
    Returns:
        - dynamics: augmented vector field, shape (5,)
        - state_jacobian: d(dynamics)/d(xa), shape (5, 5)
        - control_jacobian: d(dynamics)/du, shape (5, 1)
    """
    physical, physical_a, physical_b = cartpole_f_jac(
        t,
        xa[:4],
        u,
    )
    # The two normalized inequalities encode |p| <= p_max. Their squared
    # positive parts make y nondecreasing and continuously differentiable.
    path = np.array(
        [
            (xa[0] - CARTPOLE.track_max) / CARTPOLE.track_max,
            (-xa[0] - CARTPOLE.track_max) / CARTPOLE.track_max,
        ]
    )
    positive = np.maximum(path, 0.0)
    path_jacobian = np.array(
        [
            [1.0 / CARTPOLE.track_max, 0.0, 0.0, 0.0],
            [-1.0 / CARTPOLE.track_max, 0.0, 0.0, 0.0],
        ]
    )
    dynamics = np.concatenate([physical, [positive @ positive]])
    state_jacobian = np.zeros((5, 5))
    control_jacobian = np.zeros((5, 1))
    state_jacobian[:4, :4] = physical_a
    control_jacobian[:4] = physical_b
    state_jacobian[4, :4] = 2.0 * positive @ path_jacobian
    return dynamics, state_jacobian, control_jacobian


def cartpole_augmented_f(
    t: float,
    xa: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """Evaluates track-violation-augmented cart-pole vector field, shape (5,)."""
    return cartpole_augmented_f_jac(t, xa, u)[0]


def cartpole_augmented_reference(
    physical_x: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """
    Propagates the augmented state xa = (x, y) forward from xa_0 = 0 under reference controls u.
    Args:
        - physical_x: physical reference states (provides knot count K), shape (4, K)
        - u: reference ZOH forces, shape (1, K - 1)
    Returns:
        - xa: dynamically consistent augmented reference states, shape (5, K)
    """
    xa = np.vstack([physical_x, np.zeros((1, physical_x.shape[1]))])  # (5, K)
    xa[:, 0] = np.concatenate([np.zeros(4), [0.0]])
    for k, (ta, tb) in enumerate(zip(CARTPOLE.t_nodes[:-1], CARTPOLE.t_nodes[1:])):
        xa[:, k + 1] = integrate_flow(
            cartpole_augmented_f,
            xa[:, k],
            u[:, k],
            ta,
            tb - ta,
        )
    return xa


def cartpole_augmented_linearized_flows(
    xa: np.ndarray,
    u: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    Integrates augmented interval flows Phi_k and sensitivities (D_xa Phi_k, D_u Phi_k).
    Args:
        - xa: reference augmented states, shape (5, K)
        - u: reference ZOH forces, shape (1, K - 1)
    Returns:
        - flows: list of K - 1 terminal states, each shape (5,)
        - state_jacobians: list of K - 1 matrices D_xa Phi_k, each shape (5, 5)
        - control_jacobians: list of K - 1 matrices D_u Phi_k, each shape (5, 1)
    """
    flows: list[np.ndarray] = []
    state_jacobians: list[np.ndarray] = []
    control_jacobians: list[np.ndarray] = []
    for k, (ta, tb) in enumerate(zip(CARTPOLE.t_nodes[:-1], CARTPOLE.t_nodes[1:])):
        flow, state_jac, control_jac = integrate_flow_and_sensitivities(
            cartpole_augmented_f_jac,
            xa[:, k],
            u[:, k],
            ta,
            tb - ta,
        )
        flows.append(flow)
        state_jacobians.append(state_jac)
        control_jacobians.append(control_jac)
    return flows, state_jacobians, control_jacobians


def cartpole_augmented_defects(
    xa: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """
    Evaluates scaled augmented shooting defects (xa_{k+1} - Phi_k(xa_k, u_k)) / scale.
    Args:
        - xa: augmented shooting states, shape (5, K)
        - u: ZOH interval forces, shape (1, K - 1)
    Returns:
        - scaled_defects: componentwise-scaled shooting residuals, shape (5, K - 1)
    """
    defects = nonlinear_defects(
        cartpole_augmented_f,
        CARTPOLE.t_nodes,
        xa,
        u,
    )
    return defects / CART_AUG_SCALE[:, None]  # (5, K - 1)


def cartpole_ct_penalty(
    xa: np.ndarray,
    u: np.ndarray,
    *,
    defect_weight: float,
    terminal_weight: float,
) -> tuple[float, np.ndarray]:
    """
    Evaluates nonlinear CT-SCvx composite objective Theta(xa, u) = J_0(u) + lambda * ||d||_1 + w_f * ||e_f||_1.
    Args:
        - xa: augmented shooting states, shape (5, K)
        - u: ZOH interval forces, shape (1, K - 1)
        - defect_weight: l1 penalty weight on scaled augmented shooting defects
        - terminal_weight: l1 penalty weight on scaled terminal residual
    Returns:
        - value: scalar composite merit value
        - defects: scaled augmented shooting residuals, shape (5, K - 1)
    """
    defects = cartpole_augmented_defects(xa, u)  # (5, K - 1)
    terminal = (xa[:4, -1] - CARTPOLE_TARGET) / CARTPOLE.state_scale
    value = (
        cartpole_stage_cost(xa[:4], u)
        + defect_weight * np.sum(np.abs(defects))
        + terminal_weight * np.sum(np.abs(terminal))
    )
    return float(value), defects


def solve_cartpole_ctscvx(
    initial_x: np.ndarray,
    initial_u: np.ndarray,
    *,
    defect_weight: float = 100.0,
    terminal_weight: float = 100.0,
    initial_prox_weight: float = 1.0,
    epsilon_schedule: tuple[float, ...] = (
        1e-1,
        3e-2,
        1e-2,
        3e-3,
        1e-3,
        3e-4,
        1e-4,
        3e-5,
        1e-5,
        3e-6,
        1e-6,
    ),
    stage_iterations: int = 24,
) -> TrajectoryResult:
    """
    Solves the prox-linear CT-SCvx cart-pole swing-up with y_{k+1} - y_k <= eps and continuation
    over epsilon_schedule from the shared physical rollout reference (initial_x, initial_u).
    Args:
        - initial_x: initial physical reference states, shape (4, K)
        - initial_u: initial ZOH reference forces, shape (1, K - 1)
        - defect_weight: l1 exact-penalty weight on scaled augmented shooting defects
        - terminal_weight: l1 penalty weight on scaled terminal error in nonlinear merit
        - initial_prox_weight: initial inverse proximal step weight 1 / rho_0
        - epsilon_schedule: decreasing continuation values for per-interval y budget
        - stage_iterations: outer prox-linear iteration cap per continuation stage
    Returns:
        - result: augmented TrajectoryResult (x_nodes shape (5, K), u_nodes shape (1, K - 1))
    """
    xbar = cartpole_augmented_reference(initial_x, initial_u)  # (5, K)
    ubar = initial_u.copy()  # (1, K - 1)
    history: dict[str, list[float]] = {
        "penalty_objective": [],
        "max_defect": [],
        "defect_l1": [],
        "step": [],
        "prox_weight": [],
        "max_y_increment": [],
        "epsilon": [],
        "accepted": [],
    }
    solve_count = 0
    start = time.perf_counter()

    for active_epsilon in epsilon_schedule:
        # Tighten only the auxiliary shooting-state increments; the physical
        # trajectory remains the same warm start for every continuation stage.
        xbar[4, 0] = 0.0
        for k in range(xbar.shape[1] - 1):
            xbar[4, k + 1] = min(
                max(xbar[4, k + 1], 0.0),
                xbar[4, k] + active_epsilon,
            )
        current_value, current_defects = cartpole_ct_penalty(
            xbar,
            ubar,
            defect_weight=defect_weight,
            terminal_weight=terminal_weight,
        )
        prox_weight = initial_prox_weight

        for stage_outer in range(stage_iterations):
            flows, state_jacobians, control_jacobians = (
                cartpole_augmented_linearized_flows(xbar, ubar)
            )
            accepted = False
            trial_weight = prox_weight
            trial_records: list[tuple[float, float, float]] = []
            best_candidate: (
                tuple[
                    float,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    float,
                ]
                | None
            ) = None

            for _ in range(24):
                xa = cp.Variable(xbar.shape)
                u = cp.Variable(ubar.shape)
                defect = cp.Variable((5, ubar.shape[1]))
                constraints: list[cp.Constraint] = [
                    xa[:4, 0] == 0.0,
                    xa[4, 0] == 0.0,
                    xa[:4, -1] == CARTPOLE_TARGET,
                    xa[4, :] >= 0.0,
                    # The true track limit is represented through y. These
                    # broad bounds only keep the convex subproblem well scaled.
                    xa[0, :] <= 1.2,
                    xa[0, :] >= -1.2,
                    u <= CARTPOLE.force_max,
                    u >= -CARTPOLE.force_max,
                ]
                for k in range(ubar.shape[1]):
                    affine_offset = (
                        flows[k]
                        - state_jacobians[k] @ xbar[:, k]
                        - control_jacobians[k] @ ubar[:, k]
                    )
                    constraints.extend(
                        [
                            xa[:, k + 1]
                            == state_jacobians[k] @ xa[:, k]
                            + control_jacobians[k] @ u[:, k]
                            + affine_offset
                            + cp.multiply(
                                CART_AUG_SCALE,
                                defect[:, k],
                            ),
                            xa[4, k + 1] - xa[4, k] <= active_epsilon,
                        ]
                    )

                scaled_state_step = cp.multiply(
                    1.0 / CART_AUG_SCALE[:, None],
                    xa - xbar,
                )
                scaled_control_step = (u - ubar) / CARTPOLE.force_max
                dt = CARTPOLE.final_time / (CARTPOLE.knots - 1)
                effort = 2e-3 * dt * cp.sum_squares(u / CARTPOLE.force_max)
                objective = (
                    effort
                    # l1 defects implement the finite exact-penalty model;
                    # trial_weight is the inverse prox-linear step size.
                    + defect_weight * cp.norm1(defect)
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
                        tol_gap_abs=1e-7,
                        tol_gap_rel=1e-7,
                        tol_feas=1e-7,
                        max_iter=1000,
                        verbose=False,
                    )
                except cp.error.SolverError:
                    solve_count += 1
                    trial_weight *= 2.0
                    continue
                solve_count += 1
                if problem.status not in (
                    cp.OPTIMAL,
                    cp.OPTIMAL_INACCURATE,
                ):
                    trial_weight *= 2.0
                    continue

                xtrial = np.asarray(xa.value)
                utrial = np.asarray(u.value)
                trial_value, trial_defects = cartpole_ct_penalty(
                    xtrial,
                    utrial,
                    defect_weight=defect_weight,
                    terminal_weight=terminal_weight,
                )
                step = float(
                    np.sqrt(
                        np.sum(((xtrial - xbar) / CART_AUG_SCALE[:, None]) ** 2)
                        + np.sum(((utrial - ubar) / CARTPOLE.force_max) ** 2)
                    )
                )
                trial_records.append((trial_weight, trial_value, step))
                if best_candidate is None or trial_value < best_candidate[0]:
                    best_candidate = (
                        trial_value,
                        xtrial,
                        utrial,
                        trial_defects,
                        step,
                    )

                sufficient = (
                    trial_value <= current_value - 1e-6 * trial_weight * step**2
                )
                continuation_bridge = (
                    stage_outer == 0
                    and trial_value
                    <= current_value + max(1e-5, 0.03 * abs(current_value))
                )
                if sufficient or continuation_bridge:
                    accepted = True
                    xbar, ubar = xtrial, utrial
                    current_value = trial_value
                    current_defects = trial_defects
                    prox_weight = max(
                        initial_prox_weight * 0.25,
                        trial_weight / 1.25,
                    )
                    history["penalty_objective"].append(current_value)
                    history["max_defect"].append(float(np.max(np.abs(current_defects))))
                    history["defect_l1"].append(float(np.sum(np.abs(current_defects))))
                    history["step"].append(step)
                    history["prox_weight"].append(trial_weight)
                    history["max_y_increment"].append(float(np.max(np.diff(xbar[4]))))
                    history["epsilon"].append(active_epsilon)
                    history["accepted"].append(1.0)
                    break
                trial_weight *= 2.0

            if not accepted:
                history["accepted"].append(0.0)
                if best_candidate is not None:
                    best_value, _, _, _, best_step = best_candidate
                    if best_value <= current_value + 2e-5 and best_step <= 2e-4:
                        break
                raise RuntimeError(
                    "Cart-pole CT-SCvx backtracking failed; "
                    f"epsilon={active_epsilon:.3e}, "
                    f"current={current_value:.6e}, "
                    f"trials={trial_records}"
                )

            if (
                history["step"][-1] < 3e-5
                and np.max(np.abs(current_defects)) < max(2e-6, 0.1 * active_epsilon)
                and np.max(np.diff(xbar[4])) <= 1.02 * active_epsilon
            ):
                break

    elapsed = time.perf_counter() - start
    t_dense, xa_dense, u_dense = zoh_dense_rollout(
        cartpole_augmented_f,
        CARTPOLE.t_nodes,
        xbar[:, 0],
        ubar,
    )
    _, _, _, metrics = cartpole_rollout_metrics(
        xbar[:4],
        ubar,
    )
    defects = cartpole_augmented_defects(xbar, ubar)
    metrics.update(
        {
            "max_augmented_defect_scaled": float(np.max(np.abs(defects))),
            "defect_l1": float(np.sum(np.abs(defects))),
            "max_y_increment": float(np.max(np.diff(xbar[4]))),
            "rollout_accumulated_violation": float(xa_dense[4, -1]),
        }
    )
    return TrajectoryResult(
        model="cart-pole",
        method="CT-SCvx",
        t_nodes=CARTPOLE.t_nodes,
        x_nodes=xbar,
        u_nodes=ubar,
        t_dense=t_dense,
        x_dense=xa_dense,
        u_dense=u_dense,
        objective=cartpole_stage_cost(xbar[:4], ubar),
        metrics=metrics,
        history=history,
        metadata={
            "convex_solver": "CLARABEL",
            "convex_solves": solve_count,
            "outer_iterations": len(history["step"]),
            "solve_time_s": elapsed,
            "control_hold": "ZOH",
            "epsilon": epsilon_schedule[-1],
            "defect_weight": defect_weight,
            "same_physical_initializer_as_node_scvx": True,
        },
    )
