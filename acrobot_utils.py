"""
Helper functions for the acrobot DDP notebook (same role as `cartpole_utils` in the
homework): simulation, state/control plots and the animation.
The actual project code (model, cost, DDP solver) lives in the notebook itself.
"""
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, display

jax.config.update("jax_enable_x64", True)

L1 = L2 = 1.0          # link lengths used only for drawing
VISUAL_OUTPUT_DIR = Path(__file__).resolve().parent / "visual_outputs"


def simulate_acrobot(f, t, x0, controller, closed_loop=True, substeps=1, kick=None):
    """Simulate the acrobot under a controller with zero-order-hold torque.

    Args:
        f:           continuous dynamics  xdot = f(x, u)
        t:           time grid, shape (N+1,), uniform spacing dt
        x0:          initial state
        controller:  object with compute_control(k, x, closed_loop) -> u (shape (m,))
        closed_loop: use feedback if True, nominal open-loop torque if False
        substeps:    RK4 sub-steps per control interval (1 = the discrete model,
                     >1 = finer 'true' continuous-time integration)
        kick:        optional (k_kick, delta_x): add delta_x to the state at step k_kick

    Returns:
        x: states, shape (N+1, n);  u: torques, shape (N, m)
    """
    dt = float(t[1] - t[0])
    h = dt / substeps
    N = len(t) - 1

    @jax.jit
    def step(x, u):
        def body(_, xx):
            k1 = f(xx, u)
            k2 = f(xx + 0.5 * h * k1, u)
            k3 = f(xx + 0.5 * h * k2, u)
            k4 = f(xx + h * k3, u)
            return xx + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return jax.lax.fori_loop(0, substeps, body, x)

    x = np.zeros((N + 1, len(x0)))
    x[0] = x0
    u_hist = []
    for k in range(N):
        if kick is not None and k == kick[0]:
            x[k] = x[k] + np.asarray(kick[1])
        u = np.atleast_1d(np.asarray(controller.compute_control(k, x[k], closed_loop)))
        u_hist.append(u)
        x[k + 1] = np.asarray(step(jnp.asarray(x[k]), jnp.asarray(u)))
    return x, np.array(u_hist)


def plot_state_and_control_history(x, u, t, x_bar=None, name=None):
    """Five panels: q1, q2, q1dot, q2dot (blue = simulated, orange dashed = nominal
    plan) and the torque u. Named plots are saved in visual_outputs/."""
    labels = [r"$q_1(t)$", r"$q_2(t)$", r"$\dot q_1(t)$", r"$\dot q_2(t)$"]
    fig, axs = plt.subplots(1, 5, figsize=(18, 3))
    for i in range(4):
        axs[i].plot(t, x[:, i], color="tab:blue")
        if x_bar is not None:
            axs[i].plot(t, x_bar[:, i], "--", color="tab:orange")
        axs[i].set_ylabel(labels[i]); axs[i].set_xlabel("t")
    axs[4].plot(t[:-1], np.asarray(u).reshape(len(t) - 1, -1)[:, 0], color="tab:blue")
    axs[4].set_ylabel("u(t)"); axs[4].set_xlabel("t")
    for a in axs:
        a.grid(alpha=0.3)
    plt.tight_layout()
    if name:
        VISUAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(VISUAL_OUTPUT_DIR / (name + ".png"), dpi=120)
    plt.show()


def animate_acrobot(t, x, u=None, skip=3, trail=True):
    """Inline animation player (no ffmpeg needed). Shows the arm and, if u is given,
    the torque history with a moving marker."""
    x = np.asarray(x)
    N = len(t) - 1
    frames = list(range(0, N + 1, skip))
    two = u is not None
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(9 if two else 4.5, 4.2),
                             gridspec_kw={"width_ratios": [1, 1.3]} if two else None)
    ax = axes[0] if two else axes
    R = L1 + L2 + 0.2
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal")
    ax.axhline(0, color="0.85", lw=0.8); ax.plot(0, 0, "ks", ms=7)
    ax.set_xticks([]); ax.set_yticks([])
    link, = ax.plot([], [], "-o", color="tab:blue", lw=4, ms=8)
    trace, = ax.plot([], [], "-", color="tab:orange", lw=1, alpha=0.7)
    txt = ax.text(-R + 0.1, R - 0.1, "", fontsize=10, va="top")
    pts = []
    if two:
        u1 = np.asarray(u).reshape(N, -1)[:, 0]
        axes[1].step(t[:-1], u1, where="post", color="tab:green")
        axes[1].set_xlabel("time [s]"); axes[1].set_ylabel("torque u [N m]")
        axes[1].grid(alpha=0.3)
        marker = axes[1].axvline(0, color="k", lw=1)

    def update(i):
        q1, q2 = x[i, 0], x[i, 1]
        joint = np.array([L1 * np.sin(q1), -L1 * np.cos(q1)])
        tip = joint + np.array([L2 * np.sin(q1 + q2), -L2 * np.cos(q1 + q2)])
        link.set_data([0, joint[0], tip[0]], [0, joint[1], tip[1]])
        if trail:
            pts.append(tip); p = np.array(pts)
            trace.set_data(p[:, 0], p[:, 1])
        txt.set_text(f"t = {t[i]:.2f} s")
        if two:
            marker.set_xdata([t[i], t[i]])
        return link, trace, txt

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    plt.close(fig)
    display(HTML(anim.to_jshtml()))
    return anim
