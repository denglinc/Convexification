"""Conceptual and result figures used by the lecture notebook."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


def _house_rc_context() -> mpl.RcParams | Any:
    """Returns Matplotlib rc_context matching the trilogy's 1920x800 #F7F7F5 banner style."""
    bg, dark, grid = "#F7F7F5", "#2F3437", "#D9D9D6"
    return plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12.5,
            "axes.titlesize": 13.5,
            "axes.labelsize": 12.5,
            "legend.fontsize": 11.0,
            "axes.facecolor": bg,
            "figure.facecolor": bg,
            "savefig.facecolor": bg,
            "text.color": dark,
            "axes.edgecolor": grid,
            "axes.labelcolor": dark,
            "xtick.color": dark,
            "ytick.color": dark,
        }
    )


def figure_readme_promises(
    one_shot: TrajectoryResult,
    cart_scvx: TrajectoryResult,
    cart_ct: TrajectoryResult,
    out_path: str | Path | None = "assets/convexification_promises.png",
) -> mpl.figure.Figure:
    """
    Plots the 1920x800 three-panel hero summary of LCvx, SCvx, and CT-SCvx promises.
    Args:
        - one_shot: single affine model cart-pole TrajectoryResult
        - cart_scvx: node-only SCvx cart-pole TrajectoryResult
        - cart_ct: prox-linear CT-SCvx cart-pole TrajectoryResult
        - out_path: optional output PNG path (saved at 160 dpi -> 1920x800)
    Returns:
        - fig: 1x3 Matplotlib Figure
    """
    blue, orange, green, gray, dark, bg, grid = (
        "#4477AA",
        "#CC6677",
        "#228833",
        "#6B7280",
        "#2F3437",
        "#F7F7F5",
        "#D9D9D6",
    )
    with _house_rc_context():
        fig, (ax_l, ax_s, ax_c) = plt.subplots(
            1,
            3,
            figsize=(12, 5),
            dpi=160,
            layout="constrained",
            width_ratios=[0.96, 1.02, 1.08],
        )

        # Panel 1: LCvx thrust annulus lift and tight cone boundary
        r_min, r_max = 0.55, 1.0
        ang = np.linspace(0.0, 2.0 * np.pi, 240)
        ax_l.add_patch(Circle((0, 0), r_max, color=blue, alpha=0.15, lw=0))
        ax_l.add_patch(Circle((0, 0), r_min, color=bg, zorder=2, lw=0))
        ax_l.plot(r_max * np.cos(ang), r_max * np.sin(ang), color=blue, lw=1.9, zorder=3)
        ax_l.plot(r_min * np.cos(ang), r_min * np.sin(ang), color=orange, lw=1.6, ls="--", zorder=3)
        ax_l.axhline(0, color=grid, lw=0.8, zorder=1)
        ax_l.axvline(0, color=grid, lw=0.8, zorder=1)
        ta = np.array([0.80, 0.34])
        tb = np.array([-0.76, 0.40])
        tmid = 0.5 * (ta + tb)
        ax_l.plot([ta[0], tb[0]], [ta[1], tb[1]], color=orange, lw=1.8, ls="--", zorder=4)
        ax_l.plot(*ta, marker="o", ms=5.5, color=blue, zorder=5)
        ax_l.plot(*tb, marker="o", ms=5.5, color=blue, zorder=5)
        ax_l.plot(*tmid, marker="o", ms=5.0, color=orange, zorder=5)
        ax_l.annotate(r"$T^{(a)}$", ta + np.array([0.08, 0.06]), color=blue, fontsize=11.5)
        ax_l.annotate(r"$T^{(b)}$", tb + np.array([-0.34, 0.08]), color=blue, fontsize=11.5)
        ax_l.annotate(r"$\bar T$ in hole", xy=tmid, xytext=(-0.44, -0.24), color=orange, fontsize=11,
                      arrowprops=dict(arrowstyle="-", lw=0.7, color=orange))
        ax_l.annotate(r"lift $\|T\|_2 \leq \sigma$" + "\n" + r"optimum $\|T^\star\|_2 = \sigma^\star$",
                      (0.0, -1.25), ha="center", va="center", color=dark, fontsize=10.8)
        ax_l.set(xlim=(-1.32, 1.32), ylim=(-1.48, 1.28), aspect="equal",
                 xlabel=r"$T_1$", ylabel=r"$T_2$", title="LCvx: tight cone relaxation")

        # Panel 2: SCvx repeated flow models across theta = pi/2 authority reversal
        ax_s.axhline(np.pi, color=green, lw=1.2, ls=":", alpha=0.85)
        ax_s.axhline(0.5 * np.pi, color=dark, lw=0.9, ls="--", alpha=0.55)
        ax_s.annotate(r"$\theta=\pi/2$ ($\cos\theta=0$)", (0.15, 0.5 * np.pi + 0.12),
                      color=dark, fontsize=10.5, alpha=0.85)
        h_one, = ax_s.plot(one_shot.t_dense, one_shot.x_dense[1], color=gray, lw=1.7, ls="--",
                           label="one affine model")
        h_scvx, = ax_s.plot(cart_scvx.t_dense, cart_scvx.x_dense[1], color=blue, lw=2.2,
                            label="node-only SCvx")
        h_ct, = ax_s.plot(cart_ct.t_dense, cart_ct.x_dense[1], color=orange, lw=2.1,
                          label="CT-SCvx")
        ax_s.annotate("−1.05 rad miss", xy=(5.0, one_shot.x_dense[1, -1]),
                      xytext=(3.15, 1.15), color=gray, fontsize=11,
                      arrowprops=dict(arrowstyle="-", lw=0.7, color=gray))
        ax_s.set(xlim=(0.0, 5.05), ylim=(-1.65, 3.55),
                 xlabel="time $t$ [s]", ylabel=r"pole angle $\theta(t)$ [rad]",
                 title="SCvx: nonlinear flow agreement")
        ax_s.grid(True, color=grid, lw=0.7, alpha=0.8)

        # Panel 3: CT-SCvx inter-sample track bound |p(t)| <= 0.28 m on fixed 16-knot grid
        p_max = CARTPOLE.track_max
        ax_c.axhspan(-p_max, p_max, color=green, alpha=0.08, lw=0)
        h_bnd = ax_c.axhline(p_max, color=green, lw=1.2, ls=":", label=r"track / cone bound")
        ax_c.axhline(-p_max, color=green, lw=1.2, ls=":")
        ax_c.plot(one_shot.t_dense, one_shot.x_dense[0], color=gray, lw=1.4, ls="--", alpha=0.8)
        ax_c.plot(cart_scvx.t_dense, cart_scvx.x_dense[0], color=blue, lw=2.1)
        ax_c.plot(cart_scvx.t_nodes, cart_scvx.x_nodes[0], ls="none", marker="o", ms=3.2, color=blue)
        ax_c.plot(cart_ct.t_dense, cart_ct.x_dense[0], color=orange, lw=2.2)
        ax_c.plot(cart_ct.t_nodes, cart_ct.x_nodes[0], ls="none", marker="o", ms=3.2, color=orange)
        i_pk = int(np.argmax(cart_scvx.x_dense[0]))
        ax_c.annotate("SCvx: +38.7 mm excursion",
                      xy=(cart_scvx.t_dense[i_pk], cart_scvx.x_dense[0, i_pk]),
                      xytext=(2.58, 0.342), color=blue, fontsize=10.5, va="center",
                      arrowprops=dict(arrowstyle="-", lw=0.7, color=blue))
        ax_c.annotate("CT-SCvx: 1.86 mm\n(same 16 knots)",
                      xy=(cart_ct.t_dense[i_pk], cart_ct.x_dense[0, i_pk]),
                      xytext=(2.45, -0.225), color=orange, fontsize=10.5, va="center",
                      arrowprops=dict(arrowstyle="-", lw=0.7, color=orange))
        ax_c.set(xlim=(0.0, 5.05), ylim=(-0.35, 0.39),
                 xlabel="time $t$ [s]", ylabel="cart position $p(t)$ [m]",
                 title="CT-SCvx: inter-sample path integral")
        ax_c.grid(True, color=grid, lw=0.7, alpha=0.8)

        for ax in (ax_l, ax_s, ax_c):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=3, width=0.8, labelsize=11.5)

        fig.legend([h_one, h_scvx, h_ct, h_bnd],
                   ["one affine model", "node-only SCvx / LCvx",
                    r"CT-SCvx ($\Delta y_k \leq \varepsilon$)", "constraint boundary"],
                   loc="outside lower center", ncol=4, frameon=False,
                   handlelength=2.2, columnspacing=1.8, fontsize=11)

        if out_path is not None:
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=160, bbox_inches=None)
    return fig


def figure_readme_experiments(
    rocket_lcvx: TrajectoryResult,
    rocket_ct: TrajectoryResult,
    cart_scvx: TrajectoryResult,
    cart_ct: TrajectoryResult,
    out_path: str | Path | None = "assets/paired_experiments.png",
) -> mpl.figure.Figure:
    """
    Plots the 1920x800 three-panel rocket glide-slope, nodal thrust scope, and outer continuation summary.
    Args:
        - rocket_lcvx: single-shot node-only 3-DoF LCvx TrajectoryResult
        - rocket_ct: continuous-time glide-slope rocket TrajectoryResult
        - cart_scvx: node-only SCvx cart-pole TrajectoryResult
        - cart_ct: prox-linear CT-SCvx cart-pole TrajectoryResult
        - out_path: optional output PNG path (saved at 160 dpi -> 1920x800)
    Returns:
        - fig: 1x3 Matplotlib Figure
    """
    blue, orange, green, gray, dark, _, grid = (
        "#4477AA",
        "#CC6677",
        "#228833",
        "#6B7280",
        "#2F3437",
        "#F7F7F5",
        "#D9D9D6",
    )
    tan_g = np.tan(np.deg2rad(ROCKET.glide_slope_deg))
    rad_n, alt_n, _ = rocket_glide_quantities(rocket_lcvx)
    rad_c, alt_c, _ = rocket_glide_quantities(rocket_ct)
    margin_n = alt_n - tan_g * rad_n
    margin_c = alt_c - tan_g * rad_c

    with _house_rc_context():
        fig, (ax_m, ax_t, ax_h) = plt.subplots(
            1,
            3,
            figsize=(12, 5),
            dpi=160,
            layout="constrained",
        )

        # Panel 1: Rocket physical glide-slope margin on [22, 85] s (zoomed where cone binds)
        ax_m.axhspan(-85.0, 0.0, color=orange, alpha=0.09, lw=0)
        h_cone = ax_m.axhline(0.0, color=green, lw=1.3, ls=":", label="constraint / ε budget")
        h_n, = ax_m.plot(rocket_lcvx.t_dense, margin_n, color=blue, lw=2.2, label="node-only LCvx / SCvx")
        h_c, = ax_m.plot(rocket_ct.t_dense, margin_c, color=orange, lw=2.2, label="CT formulation")
        node_mn = rocket_lcvx.x_nodes[2] - tan_g * np.linalg.norm(rocket_lcvx.x_nodes[:2], axis=0)
        node_mc = rocket_ct.x_nodes[2] - tan_g * np.linalg.norm(rocket_ct.x_nodes[:2], axis=0)
        ax_m.plot(rocket_lcvx.t_nodes, node_mn, ls="none", marker="o", ms=3.8, color=blue)
        ax_m.plot(rocket_ct.t_nodes, node_mc, ls="none", marker="o", ms=3.8, color=orange)
        i_dip = int(np.argmin(margin_n))
        ax_m.annotate("LCvx dip: −47.4 m\n(CT: −0.63 m)",
                      xy=(rocket_lcvx.t_dense[i_dip], margin_n[i_dip]),
                      xytext=(43.0, -48.0), color=blue, fontsize=10.8, va="center",
                      arrowprops=dict(arrowstyle="-", lw=0.7, color=blue))
        ax_m.set(xlim=(22.0, 85.0), ylim=(-85.0, 320.0),
                 xlabel="rocket flight time $t$ [s] ($K=8$)",
                 ylabel="glide-slope margin [m]",
                 title="3-DoF rocket glide-slope margin")
        ax_m.grid(True, color=grid, lw=0.7, alpha=0.8)

        # Panel 2: Rocket physical thrust ||T(t)||_2 showing nodal lower-thrust scope
        t_min_kn, t_max_kn = ROCKET.thrust_min / 1e3, ROCKET.thrust_max / 1e3
        ax_t.axhline(t_min_kn, color=green, lw=1.2, ls=":")
        ax_t.axhline(t_max_kn, color=green, lw=1.2, ls=":")
        th_n = np.exp(rocket_lcvx.x_dense[6]) * np.linalg.norm(rocket_lcvx.u_dense[:3], axis=0) / 1e3
        th_c = np.exp(rocket_ct.x_dense[6]) * np.linalg.norm(rocket_ct.u_dense[:3], axis=0) / 1e3
        ax_t.plot(rocket_lcvx.t_dense, th_n, color=blue, lw=2.0)
        ax_t.plot(rocket_ct.t_dense, th_c, color=orange, lw=2.1)
        i_tdip = int(np.argmin(th_c))
        ax_t.annotate("77.8 N shortfall\n($T_{\\min}$ left nodal)",
                      xy=(rocket_ct.t_dense[i_tdip], th_c[i_tdip]),
                      xytext=(24.0, 6.4), color=dark, fontsize=10.8,
                      arrowprops=dict(arrowstyle="-", lw=0.7, color=dark))
        ax_t.set(xlim=(0.0, 85.0), ylim=(4.1, 14.3),
                 xlabel="rocket flight time $t$ [s]",
                 ylabel=r"physical thrust $\|T(t)\|_2$ [kN]",
                 title="only channels in $y$ are continuous")
        ax_t.grid(True, color=grid, lw=0.7, alpha=0.8)

        # Panel 3: Outer defect & epsilon-continuation history
        sc_def = np.maximum(cart_scvx.history["max_defect"][1:], 1e-12)
        ct_def = np.maximum(cart_ct.history["max_defect"], 1e-12)
        ct_eps = np.asarray(cart_ct.history["epsilon"])
        ct_dy = np.maximum(cart_ct.history["max_y_increment"], 1e-12)
        ax_h.semilogy(np.arange(1, len(sc_def) + 1), sc_def, color=blue, lw=2.2, marker="o", ms=3.5)
        ax_h.semilogy(np.arange(1, len(ct_def) + 1), ct_def, color=orange, lw=1.9)
        ax_h.semilogy(np.arange(1, len(ct_eps) + 1), ct_eps, color=green, lw=1.6, ls=":")
        h_dy, = ax_h.semilogy(np.arange(1, len(ct_dy) + 1), ct_dy, color=gray, lw=1.6, ls="--",
                              label=r"CT $\max_k \Delta y_k$")
        ax_h.annotate("SCvx: 8 steps", xy=(len(sc_def), sc_def[-1]), xytext=(1.5, 3.8e-11),
                      color=blue, fontsize=10.5,
                      arrowprops=dict(arrowstyle="-", lw=0.7, color=blue))
        ax_h.annotate(r"$\varepsilon: 10^{-1} \to 10^{-6}$", (24.0, 3.5e-2), color=green, fontsize=10.8)
        ax_h.set(xlim=(0, len(ct_eps) + 2), ylim=(1.2e-11, 1e0),
                 xlabel="accepted outer iteration",
                 ylabel="scaled defect / $\\varepsilon$ budget",
                 title="outer defect & $\\varepsilon$-continuation")
        ax_h.grid(True, color=grid, lw=0.7, alpha=0.8)

        for ax in (ax_m, ax_t, ax_h):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=3, width=0.8, labelsize=11.5)

        fig.legend([h_n, h_c, h_cone, h_dy],
                   ["node-only LCvx / SCvx", "continuous-time (CT) solve",
                    r"constraint / continuation $\varepsilon$", r"CT $\max_k \Delta y_k$"],
                   loc="outside lower center", ncol=4, frameon=False,
                   handlelength=2.2, columnspacing=1.7, fontsize=11)

        if out_path is not None:
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=160, bbox_inches=None)
    return fig
