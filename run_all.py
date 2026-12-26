"""一键生成全部仿真产物与报告。

用法: python run_all.py
产出 (results/):
  compare_task3.csv / compare_task3.png   任务3 三算法对比
  task3_lqi_timeseries.png / task3_lqi_step.png / task3_animation.gif
  robustness_heatmap.png                  mu_rs x vib_sigma 云图
  vehicle_timeseries.png / vehicle_compare.csv   整车盲控 vs 前馈
  dqn_curve.png                            DQN 训练曲线
  interactive_panel.html                  单文件交互面板
  report.md                               仿真报告（本文件生成）
"""
import csv
import datetime
import os

import numpy as np

from ballbeam.control.adrc import ADRC
from ballbeam.control.feedforward import FeedforwardWrapper
from ballbeam.control.lqr import LQIController
from ballbeam.control.pid import PidBallController
from ballbeam.model.params import Params
from ballbeam.scenarios.compare import RESULTS_DIR, compare_algorithms, plot_comparison
from ballbeam.scenarios.disturbance import run_disturbance
from ballbeam.scenarios.dqn_train import evaluate_dqn, train_dqn
from ballbeam.scenarios.robustness import robustness_table
from ballbeam.scenarios.task3_seq import run_task3
from ballbeam.scenarios.vehicle import blind_vs_feedforward, run_vehicle, vehicle_metrics
from ballbeam.viz.animate import animate_beam_ball
from ballbeam.viz.interactive import write_interactive_panel
from ballbeam.viz.plots import (plot_robustness_heatmap, plot_step_response,
                                plot_time_series)


def md_table(headers, rows, colfmt=None):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "---|" * len(headers)]
    for row in rows:
        cells = []
        for i, v in enumerate(row):
            if colfmt and i < len(colfmt):
                cells.append(colfmt[i](v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    report = ["# 摆杆-钢球控制仿真报告", "",
              "> 2026 电赛 H 题「摆杆—钢球定位子系统」仿真；生成时间: "
              + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ""]
    p = Params()

    # ---------- 1. 任务3 算法对比 ----------
    algs = {"PID": PidBallController,
            "LQI": lambda: LQIController(Params()),
            "ADRC": lambda: ADRC(Params())}
    comp = compare_algorithms(algs, seed=1)
    plot_comparison(comp)
    headers = ["算法", "e@5cm(cm)", "e@0(cm)", "e@-5cm(cm)", "settle@5cm(s)", "超调@5cm(cm)"]
    rows = []
    for name, m in comp.items():
        rows.append([name, m["e_hold_5cm"], m["e_hold_0"], m["e_hold_neg5"],
                     m["settle_5cm"], m["overshoot_5cm"]])
    report += ["## 1. 任务3（静止版）算法对比", "",
               "场景：0 -> +5cm (t=2) -> 0 (t=3.5) -> -5cm (t=5)，7s 折返，含静/滚动摩擦、机构振动、60Hz 摄像头（±2mm/1帧延迟）。",
               "验收：稳态误差 ≤1cm（目标 ≤0.5cm）、settle ≤5s。", "",
               md_table(headers, rows,
                        colfmt=[str, lambda v: f"{v*100:.2f}", lambda v: f"{v*100:.2f}",
                                lambda v: f"{v*100:.2f}", lambda v: f"{v:.2f}",
                                lambda v: f"{v*100:.2f}"]), ""]

    # ---------- 2. 任务3 LQI 曲线与动画 ----------
    res = run_task3(LQIController(Params()), seed=1)
    plot_time_series(res, os.path.join(RESULTS_DIR, "task3_lqi_timeseries.png"))
    plot_step_response(res, os.path.join(RESULTS_DIR, "task3_lqi_step.png"))
    animate_beam_ball(res, Params(),
                      os.path.join(RESULTS_DIR, "task3_animation.gif"))
    report += ["## 2. 时间曲线与动画", "",
               "- 时间曲线: `results/task3_lqi_timeseries.png`",
               "- 阶跃响应+±1cm 合格带: `results/task3_lqi_step.png`",
               "- 摆杆+小球动画: `results/task3_animation.gif`", ""]

    # ---------- 3. 鲁棒性（静摩擦 x 振动） ----------
    table, muls, vuls = robustness_table(lambda: LQIController(Params()), seed=1)
    plot_robustness_heatmap((table, muls, vuls),
                            os.path.join(RESULTS_DIR, "robustness_heatmap.png"))
    report += ["## 3. 参数鲁棒性（LQI）", "",
               "行 = mu_rs 倍率，列 = vib_sigma 倍率；数值 = 5cm 保持段最大误差 (cm)。", "",
               md_table(["mu_rs \\ vib_sigma"] +
                        [f"{v:g}" for v in vuls],
                        [[f"{m:g}"] + [f"{table[i, j]:.2f}" for j in range(len(vuls))]
                         for i, m in enumerate(muls)]), ""]

    # ---------- 4. 抗扰（恒定扰动） ----------
    res_d = run_disturbance(LQIController(Params()), t_d=3.0, amp=0.05)
    e_d = np.max(np.abs(res_d.x[res_d.t > 5.0]))
    plot_time_series(res_d, os.path.join(RESULTS_DIR, "disturbance_timeseries.png"))
    report += ["## 4. 恒定扰动抑制", "",
               f"t=3s 起施加沿摆杆 0.05 m/s² 恒定扰动，t>5s 最大偏差 = {e_d*100:.2f} cm。", ""]

    # ---------- 5. 整车：盲控 vs IMU 加速度前馈 ----------
    out = blind_vs_feedforward(lambda: LQIController(Params()), seed=1)
    res_v = run_vehicle(FeedforwardWrapper(LQIController(Params())), duration=30.0, seed=1)
    plot_time_series(res_v, os.path.join(RESULTS_DIR, "vehicle_timeseries.png"))
    with open(os.path.join(RESULTS_DIR, "vehicle_compare.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "e_max(m)", "e_max_cruise(m)", "iae"])
        for mode in ("blind", "ff"):
            m = out[mode]
            w.writerow([mode, f"{m['e_max']:.5f}", f"{m['e_max_cruise']:.5f}", f"{m['iae']:.5f}"])
    report += ["## 5. 整车（阶段2）扰动对比", "",
               "赛道：直道 1.5m x2 + 半圆 r=0.5m x2（约 6.14m），v_straight=0.55 m/s，v_curve=0.35 m/s；",
               "加速度剖面含 0.2s 上升时间平滑，并叠加电机/轮胎振动 σ=0.05；IMU 含零偏 0.05 + 噪声 σ=0.02 + 低通 + 1帧延迟。",
               "", md_table(["模式", "全程 e_max(cm)", "巡航 e_max(cm)", "IAE"],
                           [["盲控", out["blind"]["e_max"], out["blind"]["e_max_cruise"], out["blind"]["iae"]],
                            ["IMU前馈", out["ff"]["e_max"], out["ff"]["e_max_cruise"], out["ff"]["iae"]]],
                           colfmt=[str, lambda v: f"{v*100:.2f}", lambda v: f"{v*100:.2f}", lambda v: f"{v:.4f}"]), ""]

    # ---------- 6. DQN ----------
    agent, hist = train_dqn(episodes=60, steps=300, seed=0)
    eval_e = evaluate_dqn(agent)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(hist * 1000, lw=1.5)
    ax.set_xlabel("episode"); ax.set_ylabel("mean |e| (mm)")
    ax.set_title("DQN training curve (ball-beam, 9 discrete actions)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "dqn_curve.png"), dpi=150)
    plt.close(fig)
    report += ["## 6. DQN 备选方案（研究基线）", "",
               f"纯 numpy MLP(4-32-9) + 经验回放 + 目标网络；状态 [x/0.1, v/0.5, θ/0.17, target/0.1]；",
               f"奖励 r = -|e| - 0.1|u|；60 集 x 300 步训练。",
               f"- 前 20 集平均 |e| = {np.mean(hist[:20])*100:0.2f} cm，后 20 集 = {np.mean(hist[-20:])*100:0.2f} cm",
               f"- 贪心评估平均 |e| = {eval_e*100:.2f} cm",
               "- 结论：DQN 能从随机策略显著学习，但受 9 档离散动作与二阶+静摩擦动力学限制，",
               "  60 集预算下无法达到 ±1cm；作为对照，模型控制（PID/LQI/ADRC）更适合作赛题主方案，",
               "  DQN 后续可用连续动作（DDPG/PPO）或参考轨迹+残差学习改进。",
               "- 训练曲线: `results/dqn_curve.png`", ""]

    # ---------- 7. 交互面板 ----------
    panel = write_interactive_panel()
    report += ["## 7. 交互面板", "",
               f"单文件 HTML（canvas + JS RK4 与 Python ODE 一致，PID/LQI/ADRC 可切换、滑杆调参、拖动目标）：",
               f"`{panel}`", ""]

    with open(os.path.join(RESULTS_DIR, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print("全部产物已生成 ->", os.path.abspath(RESULTS_DIR))


if __name__ == "__main__":
    main()