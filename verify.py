"""Command-line verification and comparison runner for LCvx, SCvx, and CT-SCvx."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np

from convexification import (
    CARTPOLE,
    TrajectoryResult,
    prepare_cartpole_reference,
    solve_cartpole_ctscvx,
    solve_cartpole_scvx,
    solve_node_only_lcvx,
    solve_rocket_ct,
)


def assert_experiment_invariants(
    rocket_lcvx: TrajectoryResult,
    rocket_ct: TrajectoryResult,
    cart_scvx: TrajectoryResult,
    cart_ctscvx: TrajectoryResult,
) -> None:
    """
    Verifies all qualitative and quantitative trajectory invariants across the five solves.
    Args:
        - rocket_lcvx: single-shot node-only 3-DoF LCvx result
        - rocket_ct: continuous-time glide-slope rocket result
        - cart_scvx: ratio-managed node-only SCvx cart-pole result
        - cart_ctscvx: prox-linear CT-SCvx cart-pole result
    """
    assert rocket_lcvx.metrics["max_physical_relaxation_gap_N"] < 0.1
    assert rocket_lcvx.metrics["max_scaled_dense_glide_violation"] > 0.1
    assert rocket_ct.metrics["max_scaled_dense_glide_violation"] < 0.01
    assert rocket_ct.metrics["rollout_accumulated_violation"] < 1.1e-5
    assert rocket_ct.metrics["min_physical_thrust_lower_margin_N"] < 0.0
    assert cart_scvx.metrics["terminal_error_scaled"] < 1e-3
    assert cart_scvx.metrics["max_dynamic_defect_scaled"] < 1e-6
    assert cart_scvx.metrics["max_dense_track_violation_m"] > 0.02
    assert cart_ctscvx.metrics["max_dense_track_violation_m"] < 0.005
    assert cart_ctscvx.metrics["rollout_accumulated_violation"] < 1.1e-6


def check_golden_parity(
    golden_path: Path,
    results: dict[str, TrajectoryResult],
    cart_initial_x: np.ndarray,
    cart_initial_u: np.ndarray,
) -> float:
    """
    Computes the maximum absolute deviation across all arrays against a saved .npz baseline.
    Args:
        - golden_path: path to saved .npz golden archive
        - results: mapping from solve key to TrajectoryResult
        - cart_initial_x: common cart-pole initial reference states, shape (4, K)
        - cart_initial_u: common cart-pole initial ZOH forces, shape (1, K - 1)
    Returns:
        - max_diff: maximum absolute difference across all stored arrays and metrics
    """
    golden = np.load(golden_path)
    max_diff = float(
        max(
            np.max(np.abs(cart_initial_x - golden["cart_initial_x"])),
            np.max(np.abs(cart_initial_u - golden["cart_initial_u"])),
        )
    )
    for prefix, res in results.items():
        for field_name in ("t_nodes", "x_nodes", "u_nodes", "t_dense", "x_dense", "u_dense"):
            arr = np.asarray(getattr(res, field_name), dtype=float)
            max_diff = max(max_diff, float(np.max(np.abs(arr - golden[f"{prefix}_{field_name}"]))))
        max_diff = max(max_diff, abs(float(res.objective) - float(golden[f"{prefix}_objective"])))
        for k, v in res.metrics.items():
            max_diff = max(max_diff, abs(float(v) - float(golden[f"{prefix}_metric_{k}"])))
        for k, v in res.history.items():
            arr = np.asarray(v, dtype=float)
            max_diff = max(max_diff, float(np.max(np.abs(arr - golden[f"{prefix}_hist_{k}"]))))
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-golden",
        type=Path,
        default=None,
        help="Optional .npz archive for bitwise parity verification.",
    )
    args = parser.parse_args()

    warnings.filterwarnings(
        "ignore",
        message="Solution may be inaccurate.*",
        category=UserWarning,
        module=r"cvxpy\.problems\.problem",
    )
    np.random.seed(7)

    rocket_lcvx, _ = solve_node_only_lcvx()
    rocket_ct = solve_rocket_ct(
        rocket_lcvx,
        penalty_weight=200.0,
        use_backtracking=True,
    )

    cart_initial_x, cart_initial_u, cart_init_meta, cart_init_dense = prepare_cartpole_reference()
    init_term_err = float(
        np.linalg.norm((cart_initial_x[:, -1] - np.array([0.0, np.pi, 0.0, 0.0])) / CARTPOLE.state_scale)
    )
    cart_one_shot = solve_cartpole_scvx(cart_initial_x, cart_initial_u, one_shot=True)
    cart_scvx = solve_cartpole_scvx(cart_initial_x, cart_initial_u)
    cart_ctscvx = solve_cartpole_ctscvx(cart_initial_x, cart_initial_u)

    print("3-DoF Rocket Powered Descent (K = 8, t_f = 84 s, ZOH)")
    print("-" * 74)
    print(f"{'Metric':<34}{'Node-only LCvx':>20}{'CT glide-slope':>20}")
    print("-" * 74)
    rocket_rows = (
        ("Convex solves", f"{rocket_lcvx.metadata['convex_solves']}", f"{rocket_ct.metadata['convex_solves']}"),
        ("Final mass (kg)", f"{rocket_lcvx.metrics['final_mass_kg']:.3f}", f"{rocket_ct.metrics['final_mass_kg']:.3f}"),
        ("Propellant used (kg)", f"{rocket_lcvx.metrics['fuel_used_kg']:.3f}", f"{rocket_ct.metrics['fuel_used_kg']:.3f}"),
        (
            "Lift gap / max Delta y",
            f"{rocket_lcvx.metrics['max_physical_relaxation_gap_N']:.3e} N",
            f"{rocket_ct.metrics['max_y_increment']:.3e}",
        ),
        (
            "Nodal glide violation (scaled)",
            f"{rocket_lcvx.metrics['max_scaled_node_glide_violation']:.3e}",
            f"{rocket_ct.metrics['max_scaled_node_glide_violation']:.3e}",
        ),
        (
            "Dense glide penetration (m)",
            f"{max(0.0, -rocket_lcvx.metrics['min_glide_slope_margin_m']):.3f}",
            f"{max(0.0, -rocket_ct.metrics['min_glide_slope_margin_m']):.3f}",
        ),
        (
            "Lower-thrust shortfall (N)",
            f"{max(0.0, -rocket_lcvx.metrics['min_physical_thrust_lower_margin_N']):.3f}",
            f"{max(0.0, -rocket_ct.metrics['min_physical_thrust_lower_margin_N']):.3f}",
        ),
    )
    for label, v_lcvx, v_ct in rocket_rows:
        print(f"{label:<34}{v_lcvx:>20}{v_ct:>20}")

    print()
    print(
        f"Cart-Pole Swing-Up (K = 16, t_f = 5 s, ZOH; {cart_init_meta['backend']} init err "
        f"{init_term_err:.3e}, peak |p| {np.max(np.abs(cart_init_dense[1][0])):.3f} m)"
    )
    print("-" * 92)
    print(f"{'Metric':<32}{'One affine model':>20}{'Node-only SCvx':>20}{'CT-SCvx':>20}")
    print("-" * 92)
    cart_rows = (
        (
            "Outer steps / convex solves",
            f"{cart_one_shot.metadata['outer_iterations']} / {cart_one_shot.metadata['convex_solves']}",
            f"{cart_scvx.metadata['outer_iterations']} / {cart_scvx.metadata['convex_solves']}",
            f"{cart_ctscvx.metadata['outer_iterations']} / {cart_ctscvx.metadata['convex_solves']}",
        ),
        (
            "Scaled terminal error",
            f"{cart_one_shot.metrics['terminal_error_scaled']:.3e}",
            f"{cart_scvx.metrics['terminal_error_scaled']:.3e}",
            f"{cart_ctscvx.metrics['terminal_error_scaled']:.3e}",
        ),
        (
            "Terminal angle error (rad)",
            f"{cart_one_shot.metrics['terminal_angle_error_rad']:.3f}",
            f"{cart_scvx.metrics['terminal_angle_error_rad']:.3e}",
            f"{cart_ctscvx.metrics['terminal_angle_error_rad']:.3e}",
        ),
        (
            "Scaled physical defect",
            f"{cart_one_shot.metrics['max_dynamic_defect_scaled']:.3e}",
            f"{cart_scvx.metrics['max_dynamic_defect_scaled']:.3e}",
            f"{cart_ctscvx.metrics['max_dynamic_defect_scaled']:.3e}",
        ),
        (
            "Nodal track violation (m)",
            f"{cart_one_shot.metrics['max_node_track_violation_m']:.3e}",
            f"{cart_scvx.metrics['max_node_track_violation_m']:.3e}",
            f"{cart_ctscvx.metrics['max_node_track_violation_m']:.3e}",
        ),
        (
            "Dense track violation (mm)",
            f"{1e3 * cart_one_shot.metrics['max_dense_track_violation_m']:.3f}",
            f"{1e3 * cart_scvx.metrics['max_dense_track_violation_m']:.3f}",
            f"{1e3 * cart_ctscvx.metrics['max_dense_track_violation_m']:.3f}",
        ),
    )
    for label, v_one, v_scvx, v_ct in cart_rows:
        print(f"{label:<32}{v_one:>20}{v_scvx:>20}{v_ct:>20}")

    assert_experiment_invariants(rocket_lcvx, rocket_ct, cart_scvx, cart_ctscvx)
    print("\nAll 10 trajectory invariants passed.")

    if args.check_golden is not None:
        max_diff = check_golden_parity(
            args.check_golden,
            {
                "rocket_lcvx": rocket_lcvx,
                "rocket_ct": rocket_ct,
                "cart_one_shot": cart_one_shot,
                "cart_scvx": cart_scvx,
                "cart_ctscvx": cart_ctscvx,
            },
            cart_initial_x,
            cart_initial_u,
        )
        print(f"Golden parity max_abs_diff = {max_diff:.3e}")
        assert max_diff == 0.0, f"Expected bitwise 0.0 parity, got {max_diff:.3e}"


if __name__ == "__main__":
    main()
