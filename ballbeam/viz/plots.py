import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")


def _save(fig, path, default_name):
    path = path or os.path.join(RESULTS_DIR, default_name)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return os.path.abspath(path)


def plot_time_series(res, path=None):
    """x / theta / u / a_d 四子图时间曲线。"""
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    axes[0].plot(res.t, res.x * 100, lw=1.2, color="C0")
    axes[0].set_ylabel("ball x (cm)")
    axes[0].grid(alpha=0.3)
    axes[1].plot(res.t, np.degrees(res.theta), lw=1.2, label="theta")
    axes[1].plot(res.t, np.degrees(res.theta_cmd), lw=0.8, alpha=0.6, label="theta_cmd")
    axes[1].set_ylabel("beam angle (deg)")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.3)
    axes[2].plot(res.t, np.degrees(res.theta_cmd), lw=1.0, color="C3")
    axes[2].set_ylabel("control u (deg)")
    axes[2].grid(alpha=0.3)
    axes[3].plot(res.t, res.a_d, lw=1.0, color="C2")
    axes[3].set_ylabel("disturbance a_d (m/s^2)")
    axes[3].set_xlabel("t (s)")
    axes[3].grid(alpha=0.3)
    fig.suptitle("Ball-beam time series")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return _save(fig, path, "time_series.png")


def plot_step_response(res, path=None):
    """目标 + 球位 + ±1cm 合格带。"""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(res.t, res.target * 100, "k--", lw=1.2, label="target")
    ax.plot(res.t, res.x * 100, lw=1.2, label="ball")
    ax.fill_between(res.t, (res.target - 0.01) * 100, (res.target + 0.01) * 100,
                    color="g", alpha=0.12, label="±1cm band")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("ball x (cm)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Step response with ±1cm acceptance band")
    return _save(fig, path, "step_response.png")


def plot_robustness_heatmap(rows, path=None):
    """mu_rs × vib_sigma 云图。rows 可为 robustness_table() 返回的
    (table, mu_rs_mult, vib_sigma_mult) 元组或直接是 2D table（单位 cm）。"""
    if isinstance(rows, tuple) and len(rows) == 3:
        table, mu_rs_mult, vib_sigma_mult = rows
    else:
        table, mu_rs_mult, vib_sigma_mult = np.asarray(rows), (1.0,), (1.0,)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(table, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(vib_sigma_mult)))
    ax.set_xticklabels([f"{v:g}" for v in vib_sigma_mult])
    ax.set_yticks(range(len(mu_rs_mult)))
    ax.set_yticklabels([f"{m:g}" for m in mu_rs_mult])
    ax.set_xlabel("vib_sigma multiplier")
    ax.set_ylabel("mu_rs multiplier")
    for i in range(len(mu_rs_mult)):
        for j in range(len(vib_sigma_mult)):
            ax.text(j, i, f"{table[i, j]:.2f}", ha="center", va="center",
                    color="w", fontsize=9)
    fig.colorbar(im, ax=ax, label="e_hold_5cm (cm)")
    ax.set_title("Robustness: static friction vs vibration")
    fig.tight_layout()
    return _save(fig, path, "robustness_heatmap.png")
