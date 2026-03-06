"""Conceptual and result figures used by the lecture notebook."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.integrate import cumulative_trapezoid

from .cartpole import CARTPOLE
from .numerics import TrajectoryResult
from .rocket import ROCKET, rocket_path_values


def set_plot_style() -> None:
    """Configures Matplotlib rcParams for notebook figures."""
    mpl.rcParams.update(
        {
            "figure.figsize": (8.0, 4.6),
            "figure.dpi": 120,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "mathtext.fontset": "stix",
            "font.family": "DejaVu Sans",
        }
    )


def figure_lcvx_lifting() -> mpl.figure.Figure:
    """Plots the 2D nonconvex thrust annulus rho_min <= ||T||_2 <= rho_max and lifted SOC slice."""
    node_color = "#6C78E8"
    tight_color = "#E66A4E"
    dark_color = "#272A31"
    grid_color = "#DADDE7"

    rho_min, rho_max = 0.55, 1.0
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))

    ax = axes[0]
    ax.add_patch(
        Circle(
            (0, 0),
            rho_max,
            color=node_color,
            alpha=0.18,
        )
    )
    ax.add_patch(Circle((0, 0), rho_min, color="white", zorder=2))
    for radius, style in ((rho_min, "--"), (rho_max, "-")):
        ax.add_patch(
            Circle(
                (0, 0),
                radius,
                fill=False,
                color=node_color,
                linestyle=style,
                linewidth=1.8,
                zorder=3,
            )
        )
    ax.annotate(
        r"$\rho_{\min}\leq\Vert T\Vert_2\leq\rho_{\max}$",
        xy=(0.66, 0.66),
        xytext=(-1.08, 1.18),
        arrowprops={"arrowstyle": "->", "color": dark_color},
    )
    ax.set(
        xlim=(-1.3, 1.3),
        ylim=(-1.3, 1.3),
        xlabel=r"$T_1$",
        ylabel=r"$T_2$",
        title="Original control set: nonconvex",
        aspect="equal",
    )
    ax.axhline(0, color=grid_color, linewidth=0.8, zorder=0)
    ax.axvline(0, color=grid_color, linewidth=0.8, zorder=0)

    ax = axes[1]
    sigma = np.linspace(rho_min, rho_max, 200)
    ax.fill_betweenx(
        sigma,
        -sigma,
        sigma,
        color=node_color,
        alpha=0.18,
        label="lifted convex set",
    )
    ax.plot(sigma, sigma, color=tight_color, linewidth=2.3)
    ax.plot(-sigma, sigma, color=tight_color, linewidth=2.3)
    ax.hlines(
        [rho_min, rho_max],
        [-rho_min, -rho_max],
        [rho_min, rho_max],
        color=node_color,
        linewidth=1.5,
    )
    ax.annotate(
        r"tight face: $\Vert T^\star\Vert_2=\sigma^\star$",
        xy=(0.82, 0.82),
        xytext=(-0.95, 1.17),
        arrowprops={"arrowstyle": "->", "color": tight_color},
        color=tight_color,
    )
    ax.text(
        0,
        0.69,
        r"$\Vert T\Vert_2\leq\sigma$",
        ha="center",
        va="center",
        color=dark_color,
    )
    ax.set(
        xlim=(-1.25, 1.25),
        ylim=(0.45, 1.3),
        xlabel="one thrust component",
        ylabel=r"$\sigma$",
        title="Lifted relaxation: convex",
    )
    fig.tight_layout()
    return fig


def figure_intersample_concept() -> mpl.figure.Figure:
    """Plots an inter-sample path excursion g(t) > 0 and its monotone integral y(t) = int [g]_+**2 dt."""
    node_color = "#6C78E8"
    violation_color = "#E66A4E"
    dark_color = "#272A31"
    grid_color = "#DADDE7"

    time = np.linspace(0.0, 3.0, 800)
    path = -0.12 + 0.7 * np.sin(np.pi * time) ** 4
    positive = np.maximum(path, 0.0)
    accumulated = cumulative_trapezoid(
        positive**2,
        time,
        initial=0.0,
    )
    nodes = np.arange(4)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.35))
    ax = axes[0]
    ax.axhspan(0.0, 0.7, color=violation_color, alpha=0.08)
    ax.axhline(0.0, color=dark_color, linewidth=1.0)
    ax.plot(time, path, color=node_color, linewidth=2.0)
    ax.scatter(
        nodes,
        np.full_like(nodes, -0.12, dtype=float),
        color=node_color,
        edgecolor="white",
        zorder=3,
        label=r"nodes: $g_k\leq0$",
    )
    ax.fill_between(
        time,
        0.0,
        positive,
        where=positive > 0,
        color=violation_color,
        alpha=0.25,
        label="hidden violation",
    )
    ax.set(
        xlabel="time",
        ylabel=r"$g(x(t),u(t))$",
        title="Nodal feasibility is not path feasibility",
        xticks=nodes,
    )
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(
        time,
        accumulated,
        color=violation_color,
        linewidth=2.2,
    )
    for node in nodes:
        ax.axvline(node, color=grid_color, linewidth=0.8)
    ax.scatter(
        nodes,
        np.interp(nodes, time, accumulated),
        color=violation_color,
        zorder=3,
    )
    ax.set(
        xlabel="time",
        ylabel=r"$y(t)=\int_0^t[g]_+^2\,dt$",
        title="The violation becomes monotone state growth",
        xticks=nodes,
    )
    fig.tight_layout()
    return fig


def rocket_glide_quantities(
    result: TrajectoryResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts horizontal distance ||r_xy||_2, altitude r_z, and scaled violation [g_glide]_+ on t_dense.
    Args:
        - result: rocket TrajectoryResult with x_dense of shape (7 or 8, N)
    Returns:
        - radial: horizontal range ||r_xy(t)||_2, shape (N,)
        - altitude: vertical coordinate r_z(t), shape (N,)
        - glide_violation: nonnegative scaled glide-slope violation, shape (N,)
    """
    radial = np.linalg.norm(result.x_dense[:2], axis=0)  # (N,)
    altitude = result.x_dense[2]  # (N,)
    values = np.array(
        [
            rocket_path_values(t, x[:7], u)[0]
            for t, x, u in zip(
                result.t_dense,
                result.x_dense.T,
                result.u_dense.T,
            )
        ]
    )
    return radial, altitude, np.maximum(values, 0.0)


def figure_rocket_results(
    node_result: TrajectoryResult,
    ct_result: TrajectoryResult,
) -> mpl.figure.Figure:
    """
    Plots 2x2 comparison of node-only LCvx vs. continuous-time glide-slope rocket rollouts.
    Args:
        - node_result: node-only LCvx TrajectoryResult
        - ct_result: continuous-time glide-slope TrajectoryResult
    Returns:
        - fig: 2x2 Matplotlib Figure
    """
    node_color = "#6C78E8"
    ct_color = "#E66A4E"
    safe_color = "#6EAD72"
    dark_color = "#272A31"

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.0))
    tan_glide = np.tan(np.deg2rad(ROCKET.glide_slope_deg))
    for result, label, color in (
        (node_result, "node-only LCvx", node_color),
        (ct_result, "CT glide-slope", ct_color),
    ):
        radial, altitude, violation = rocket_glide_quantities(result)
        axes[0, 0].plot(
            radial,
            altitude,
            color=color,
            label=label,
        )
        axes[0, 0].scatter(
            np.linalg.norm(result.x_nodes[:2], axis=0),
            result.x_nodes[2],
            color=color,
            s=16,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        physical_margin = altitude - tan_glide * radial
        axes[0, 1].plot(
            result.t_dense,
            physical_margin,
            color=color,
            label=label,
        )
        axes[1, 0].semilogy(
            result.t_dense,
            np.maximum(violation, 1e-12),
            color=color,
            label=label,
        )
        mass = np.exp(result.x_dense[6])
        thrust = mass * np.linalg.norm(
            result.u_dense[:3],
            axis=0,
        )
        axes[1, 1].plot(
            result.t_dense,
            thrust / 1000,
            color=color,
        )

    max_radius = max(
        np.max(np.linalg.norm(node_result.x_dense[:2], axis=0)),
        np.max(np.linalg.norm(ct_result.x_dense[:2], axis=0)),
    )
    radial_line = np.linspace(0.0, max_radius, 200)
    axes[0, 0].plot(
        radial_line,
        tan_glide * radial_line,
        "--",
        color=safe_color,
        label="glide-slope boundary",
    )
    axes[0, 0].set(
        xlabel="horizontal distance to target (m)",
        ylabel="altitude (m)",
        title="Dense nonlinear trajectory",
    )
    axes[0, 0].legend()
    axes[0, 1].axhline(
        0.0,
        color=dark_color,
        linewidth=0.9,
    )
    axes[0, 1].set(
        xlabel="time (s)",
        ylabel="glide-slope margin (m)",
        title="Physical margin",
    )
    axes[1, 0].set(
        xlabel="time (s)",
        ylabel=r"$[g_{\rm glide}]_+$ (scaled)",
        title="Dense violation",
        ylim=(1e-12, 2.0),
    )
    axes[1, 1].axhline(
        ROCKET.thrust_min / 1000,
        color=dark_color,
        linestyle="--",
        linewidth=1.0,
        label="physical bounds",
    )
    axes[1, 1].axhline(
        ROCKET.thrust_max / 1000,
        color=dark_color,
        linestyle="--",
        linewidth=1.0,
    )
    axes[1, 1].set(
        xlabel="time (s)",
        ylabel=r"$\Vert T\Vert_2$ (kN)",
        title="Lower-thrust bound remains nodal",
    )
    axes[1, 1].legend()
    fig.tight_layout()
    return fig


def figure_cartpole_results(
    one_shot: TrajectoryResult,
    node_result: TrajectoryResult,
    ct_result: TrajectoryResult,
) -> mpl.figure.Figure:
    """
    Plots 2x2 comparison of one affine model, node-only SCvx, and CT-SCvx cart-pole rollouts.
    Args:
        - one_shot: single affine subproblem TrajectoryResult
        - node_result: ratio-managed node-only SCvx TrajectoryResult
        - ct_result: prox-linear CT-SCvx TrajectoryResult
    Returns:
        - fig: 2x2 Matplotlib Figure
    """
    affine_color = "#82C9E8"
    node_color = "#6C78E8"
    ct_color = "#E66A4E"
    safe_color = "#6EAD72"
    reference_color = "#7A7A7A"
    dark_color = "#272A31"

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.0))
    methods = (
        (one_shot, "one affine model", affine_color, 1.7),
        (node_result, "node-only SCvx", node_color, 2.0),
        (ct_result, "CT-SCvx", ct_color, 2.0),
    )
    for result, label, color, width in methods:
        axes[0, 0].plot(
            result.t_dense,
            result.x_dense[0],
            color=color,
            linewidth=width,
            label=label,
        )
        axes[0, 0].scatter(
            result.t_nodes,
            result.x_nodes[0],
            s=12,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
        axes[0, 1].plot(
            result.t_dense,
            result.x_dense[1],
            color=color,
            linewidth=width,
            label=label,
        )
        axes[1, 0].plot(
            result.x_dense[1],
            result.x_dense[0],
            color=color,
            linewidth=width,
            label=label,
        )
        violation = np.maximum(
            np.abs(result.x_dense[0]) - CARTPOLE.track_max,
            0.0,
        )
        axes[1, 1].semilogy(
            result.t_dense,
            np.maximum(violation, 1e-8),
            color=color,
            linewidth=width,
            label=label,
        )

    axes[0, 0].axhspan(
        -CARTPOLE.track_max,
        CARTPOLE.track_max,
        color=safe_color,
        alpha=0.08,
    )
    for sign in (-1.0, 1.0):
        axes[0, 0].axhline(
            sign * CARTPOLE.track_max,
            color=dark_color,
            linestyle="--",
            linewidth=0.9,
        )
    axes[0, 0].set(
        xlabel="time (s)",
        ylabel="cart position (m)",
        title="Nodes lie on or inside the finite track",
    )
    axes[0, 0].legend()
    axes[0, 1].axhline(
        np.pi,
        color=dark_color,
        linestyle="--",
        linewidth=0.9,
    )
    axes[0, 1].axhline(
        np.pi / 2,
        color=reference_color,
        linestyle=":",
        linewidth=0.9,
    )
    axes[0, 1].set(
        xlabel="time (s)",
        ylabel=r"unwrapped angle $\theta$ (rad)",
        title="One local model misses the swing-up",
    )
    axes[1, 0].set(
        xlabel=r"unwrapped angle $\theta$ (rad)",
        ylabel="cart position (m)",
        title="Open-loop phase portrait",
    )
    axes[1, 1].set(
        xlabel="time (s)",
        ylabel=r"$[|p|-p_{\max}]_+$ (m)",
        title="Dense track violation",
        ylim=(1e-8, 1e-1),
    )
    fig.tight_layout()
    return fig


def figure_iteration_histories(
    rocket_ct: TrajectoryResult,
    cartpole_scvx: TrajectoryResult,
    cartpole_ct: TrajectoryResult,
) -> mpl.figure.Figure:
    """
    Plots 1x3 outer-loop defect convergence and epsilon-continuation histories.
    Args:
        - rocket_ct: continuous-time glide-slope rocket TrajectoryResult
        - cartpole_scvx: node-only SCvx cart-pole TrajectoryResult
        - cartpole_ct: prox-linear CT-SCvx cart-pole TrajectoryResult
    Returns:
        - fig: 1x3 Matplotlib Figure
    """
    node_color = "#6C78E8"
    ct_color = "#E66A4E"
    reference_color = "#7A7A7A"

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.25))
    axes[0].semilogy(
        np.arange(
            1,
            len(cartpole_scvx.history["max_defect"]) + 1,
        ),
        np.maximum(
            cartpole_scvx.history["max_defect"],
            1e-14,
        ),
        marker="o",
        color=node_color,
        label="node-only SCvx",
    )
    axes[0].semilogy(
        np.arange(
            1,
            len(cartpole_ct.history["max_defect"]) + 1,
        ),
        np.maximum(
            cartpole_ct.history["max_defect"],
            1e-14,
        ),
        color=ct_color,
        label="CT-SCvx",
    )
    axes[0].set(
        xlabel="accepted outer step",
        ylabel="maximum scaled defect",
        title="Model agreement",
    )
    axes[0].legend()

    axes[1].semilogy(
        np.arange(
            1,
            len(cartpole_ct.history["epsilon"]) + 1,
        ),
        cartpole_ct.history["epsilon"],
        color=reference_color,
        label=r"continuation $\varepsilon$",
    )
    axes[1].semilogy(
        np.arange(
            1,
            len(cartpole_ct.history["max_y_increment"]) + 1,
        ),
        np.maximum(
            cartpole_ct.history["max_y_increment"],
            1e-14,
        ),
        color=ct_color,
        label=r"$\max\Delta y_k$",
    )
    axes[1].set(
        xlabel="accepted outer step",
        ylabel="violation-state increment",
        title="Cart-pole CT continuation",
    )
    axes[1].legend()

    axes[2].semilogy(
        np.arange(1, len(rocket_ct.history["epsilon"]) + 1),
        rocket_ct.history["epsilon"],
        color=reference_color,
        label=r"continuation $\varepsilon$",
    )
    axes[2].semilogy(
        np.arange(
            1,
            len(rocket_ct.history["max_y_increment"]) + 1,
        ),
        np.maximum(
            rocket_ct.history["max_y_increment"],
            1e-14,
        ),
        color=ct_color,
        label=r"$\max\Delta y_k$",
    )
    axes[2].set(
        xlabel="accepted outer step",
        ylabel="violation-state increment",
        title="Rocket CT continuation",
    )
    axes[2].legend()
    fig.tight_layout()
    return fig
