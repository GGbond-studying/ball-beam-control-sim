import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch, Circle

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")

# 机构颜色
C_BASE = "#475569"      # 基座
C_MOTOR = "#334155"     # 电机壳
C_CRANK = "#f59e0b"     # 曲柄
C_COUPLER = "#94a3b8"   # 连杆
C_BEAM = "#e2e8f0"      # 水管（摆杆）
C_BALL = "#38bdf8"
C_SCALE = "#b45309"     # 水管刻度（深琥珀，浅色水管上清晰）


class _LinkageState:
    """机构分支连续性状态（记录上一帧曲柄端点 B）。"""

    def __init__(self):
        self.last_B = None



def _assemblable(theta, params):
    """判断给定水管倾角下曲柄连杆机构是否可装配（不抛异常）。"""
    D = np.array([params.beam_x0, params.hinge_height])
    C = D + params.beam_length * np.array([np.cos(theta), -np.sin(theta)])
    A = np.array([params.motor_x, params.motor_y])
    d = float(np.linalg.norm(C - A))
    return abs(params.coupler - params.crank) - 1e-9 <= d <= params.crank + params.coupler + 1e-9


def mechanism_geometry(theta, params, lk=None):

    """机构侧视几何（y 向上，地面 y=0）。

    实际装配：水管左端 D 为固定铰链，电机固定在右侧地面（输出轴 A），
    曲柄 A->B 绕电机轴转动，连杆 B->C 连接水管右端 C。
    给定 theta（水管倾角，抬头为正），由两圆交点求 B（|B-A|=crank, |B-C|=coupler），
    在两条装配分支中选择与上一帧最近的一条保证 phi 连续。
    """
    D = np.array([params.beam_x0, params.hinge_height])          # 铰链（左端固定）
    C = D + params.beam_length * np.array([np.cos(theta), -np.sin(theta)])
    A = np.array([params.motor_x, params.motor_y])               # 电机轴（右端）
    r, l = params.crank, params.coupler
    d = float(np.linalg.norm(C - A))
    if d > r + l or d < abs(l - r) - 1e-9:
        raise ValueError("linkage assembly failure")
    a = (r * r - l * l + d * d) / (2.0 * d)
    h = float(np.sqrt(max(r * r - a * a, 0.0)))
    u = (C - A) / d
    P = A + a * u
    perp = np.array([-u[1], u[0]])
    cands = [P + h * perp, P - h * perp]
    if lk is not None and getattr(lk, "last_B", None) is not None:
        B = min(cands, key=lambda b: float(np.linalg.norm(b - lk.last_B)))
    else:
        B = min(cands, key=lambda b: float(np.linalg.norm(b - (A + r * np.array([1.0, 0.0])))))  # 初始选'曲柄水平向右'装配分支（零位：曲柄水平、摇杆竖直、水管水平）
    if lk is not None:
        lk.last_B = B
    return {"A": A, "B": B, "C": C, "D": D,
            "phi": float(np.arctan2(B[1] - A[1], B[0] - A[0])),
            "psi": float(-theta)}


def _geometry(res, params, i, lk=None):
    """摆杆/球/机构几何：铰链 D 在左端 (beam_x0, hinge_height)，球以水管中心为 0。"""
    theta = res.theta[i]
    hinge = np.array([params.beam_x0, params.hinge_height])
    half = params.beam_length / 2.0
    tip = hinge + np.array([params.beam_length * np.cos(theta),
                            -params.beam_length * np.sin(theta)])
    ball = hinge + np.array([(res.x[i] + half) * np.cos(theta),
                             -(res.x[i] + half) * np.sin(theta)])
    mech = mechanism_geometry(theta, params, lk=lk)
    return hinge, tip, ball, mech


def animate_beam_ball(res, params, path, fps=30, dpi=160, max_frames=360,
                      task_label=None, controller_label=None,
                      disturbance_label=None):
    """matplotlib FuncAnimation：右侧电机+曲柄连杆+水管+小球 侧视动画，输出 .gif。

    画面：地面基座（y=0）、右侧电机壳+输出轴 A、曲柄 A->B、连杆 B->C（C=水管
    右端）、固定铰链 D（左端）、水管、球心圆（位置以水管中心为 0）、目标刻度、
    ±1cm 合格带、水管位置刻度（-10..+10 cm，随摆杆旋转）、扰动箭头、时间/误差文本。
    点数过多时均匀抽帧。

    可选标签参数会在标题中显示当前生效的选项（任务/算法/扰动）：
    task_label / controller_label / disturbance_label。
    """
    n = len(res.t)
    if n > max_frames:
        idx = np.linspace(0, n - 1, max_frames).astype(int)
        t, x, theta, a_d = res.t[idx], res.x[idx], res.theta[idx], res.a_d[idx]
        target = res.target[idx]
    else:
        t, x, theta, a_d = res.t, res.x, res.theta, res.a_d
        target = res.target

    lk = _LinkageState()
    # 机构可达角度范围（按当前 crank/coupler 几何），防止 θ 越界时动画崩溃
    reach = [np.radians(d) for d in np.arange(-20.0, 20.01, 0.25)
             if _assemblable(np.radians(d), params)]
    th_min, th_max = reach[0] + np.radians(0.1), reach[-1] - np.radians(0.1)
    clamped_once = [False]
    fig, ax = plt.subplots(figsize=(16.0, 10.0))
    L = params.beam_length
    half = L / 2.0
    hinge_y = params.hinge_height
    ax.set_xlim(-0.16, 0.48)
    ax.set_ylim(-0.20, hinge_y + 0.18)
    ax.set_aspect("equal")
    labels = [lab for lab in (task_label, controller_label, disturbance_label)
              if lab]
    if labels:
        ax.set_title(" | ".join(labels), fontsize=17)
    else:
        ax.set_title("Stepper (right) + crank-rocker -> pipe + ball (side view)",
                     fontsize=16)
    ax.grid(alpha=0.15)
    ax.tick_params(labelsize=12)
    ax.set_xlabel("x (m)", fontsize=13)
    ax.set_ylabel("y (m)", fontsize=13)

    # ---------- 静态元素 ----------
    ax.plot([-0.15, 0.47], [0, 0], color=C_BASE, lw=8,
            solid_capstyle="butt", zorder=1)                     # 地面基座
    motor = FancyBboxPatch((params.motor_x - 0.035, -0.004),
                           0.07, params.motor_y + 0.008,
                           boxstyle="round,pad=0.002,rounding_size=0.006",
                           fc=C_MOTOR, ec="#64748b", lw=1, zorder=3)
    ax.add_patch(motor)
    ax.text(params.motor_x, params.motor_y + 0.022, "stepper",
            fontsize=12, ha="center", color="#94a3b8")
    ax.plot([params.beam_x0, params.beam_x0], [0, hinge_y], color=C_BASE,
            lw=4, solid_capstyle="round", zorder=2)              # 铰链立柱（左端）
    ax.plot([params.beam_x0 - 0.02, params.beam_x0 + 0.06],
            [hinge_y, hinge_y], color="#64748b", lw=1.5,
            ls=":", alpha=0.6)                                   # 铰链参考线
    ax.text(params.beam_x0 - 0.05, 0.012, "hinge", fontsize=12,
            color="#94a3b8", ha="center")

    # 水管位置刻度（以水管中心为 0，-10/-5/0/+5/+10 cm，随摆杆旋转）
    scale_x = np.arange(-0.10, 0.101, 0.05)
    scale_ticks = [ax.plot([], [], color=C_SCALE, lw=1.4, zorder=5)[0]
                   for _ in scale_x]
    scale_texts = [ax.text(0.0, 0.0, f"{v * 100:+.0f}",
                           fontsize=10.5, ha="center", va="center",
                           color=C_SCALE, zorder=6) for v in scale_x]

    # 机构（动态）
    (crank_line,) = ax.plot([], [], color=C_CRANK, lw=4, zorder=4)
    (coupler_line,) = ax.plot([], [], color=C_COUPLER, lw=2.5, zorder=3)
    (beam_line,) = ax.plot([], [], color=C_BEAM, lw=7,
                           solid_capstyle="round", zorder=3)
    pivot_B = Circle((0, 0), 0.006, fc="white", ec=C_CRANK, lw=1.5, zorder=5)
    pivot_C = Circle((0, 0), 0.006, fc="white", ec=C_COUPLER, lw=1.5, zorder=5)
    shaft = Circle((0, 0), 0.012, fc="#e2e8f0", ec="#475569", lw=1.5, zorder=5)
    ax.add_patch(pivot_B)
    ax.add_patch(pivot_C)
    ax.add_patch(shaft)

    # 摆杆与球（动态）
    (ball_dot,) = ax.plot([], [], "o", color=C_BALL,
                          ms=10 * params.ball_radius / 0.005, zorder=6)
    (target_mark,) = ax.plot([], [], "r|", ms=14, mew=3, zorder=6)
    (band_marks,) = ax.plot([], [], "g|", ms=8, mew=2, zorder=5)
    arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color="#4ade80", lw=2))
    time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=13)
    state_text = ax.text(0.02, 0.86, "", transform=ax.transAxes, fontsize=13,
                             va="top", linespacing=1.5)

    hinge, tip, ball, mech = _geometry(res, params, 0, lk=lk)

    def _dir(theta_v):
        return np.array([np.cos(theta_v), -np.sin(theta_v)])

    def update(i):
        th = float(np.clip(theta[i], th_min, th_max))
        if th != theta[i] and not clamped_once[0]:
            clamped_once[0] = True
            print(f"警告: 水管倾角 {np.degrees(theta[i]):.1f}deg 超出机构可达范围"
                  f"[{np.degrees(th_min):.1f}, {np.degrees(th_max):.1f}]deg，动画已限位")

        h = np.array([params.beam_x0, hinge_y])
        tp = h + L * _dir(th)
        b = h + (x[i] + half) * _dir(th)
        m = mechanism_geometry(th, params, lk=lk)
        A, B, C, D = m["A"], m["B"], m["C"], m["D"]
        beam_line.set_data([h[0], tp[0]], [h[1], tp[1]])
        ball_dot.set_data([b[0]], [b[1]])
        crank_line.set_data([A[0], B[0]], [A[1], B[1]])
        coupler_line.set_data([B[0], C[0]], [B[1], C[1]])
        pivot_B.center = (B[0], B[1])
        pivot_C.center = (C[0], C[1])
        shaft.center = (A[0], A[1])
        tgt = h + (target[i] + half) * _dir(th)
        target_mark.set_data([tgt[0]], [tgt[1]])
        bnd = np.array([h + (target[i] - 0.01 + half) * _dir(th),
                        h + (target[i] + 0.01 + half) * _dir(th)])
        band_marks.set_data(bnd[:, 0], bnd[:, 1])
        # 水管刻度随摆杆旋转：短刻度线 + 水平数字（保持可读）
        perp = np.array([np.sin(th), np.cos(th)])
        for xk, tick, txt in zip(scale_x, scale_ticks, scale_texts):
            p = h + (xk + half) * _dir(th)
            tick.set_data([p[0] - 0.006 * perp[0], p[0] + 0.006 * perp[0]],
                          [p[1] - 0.006 * perp[1], p[1] + 0.006 * perp[1]])
            txt.set_position((p[0] + 0.014 * perp[0], p[1] + 0.014 * perp[1]))
        if abs(a_d[i]) > 1e-4:
            arrow.set_visible(True)
            s = 0.012 * np.clip(np.abs(a_d[i]) / 1.0, 0.0, 1.0)
            arrow.xy = (b[0] - s * np.sign(a_d[i]) * 0.5, b[1])
            arrow.xytext = (b[0] + s * np.sign(a_d[i]) * 0.5, b[1])
        else:
            arrow.set_visible(False)
        err = x[i] - target[i]
        time_text.set_text(
            f"t = {t[i]:.2f} s   x = {x[i]*100:+.1f} cm   "
            f"tgt = {target[i]*100:+.1f} cm   e = {err*100:+.1f} cm")
        state_text.set_text(
            f"theta = {np.degrees(th):+.1f} deg\n"
            f"phi   = {np.degrees(m['phi']):+.1f} deg\n"
            f"a_d   = {a_d[i]:+.2f} m/s^2")
        return (beam_line, ball_dot, crank_line, coupler_line,
                pivot_B, pivot_C, shaft, target_mark, band_marks,
                arrow, time_text, state_text)

    anim = FuncAnimation(fig, update, frames=len(t), interval=1000 / fps,
                         blit=False)
    out = path or os.path.join(RESULTS_DIR, "beam_ball.gif")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return os.path.abspath(out)


def main():
    from ..control.pid import PidBallController
    from ..scenarios.task3_seq import run_task3
    from ..model.params import Params
    res = run_task3(PidBallController(), seed=1)
    path = animate_beam_ball(res, Params(),
                             os.path.join(RESULTS_DIR, "task3_animation.gif"))
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
