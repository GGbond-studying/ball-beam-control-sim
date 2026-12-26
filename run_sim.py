"""主入口：读取 ballbeam/config.py 的"宏定义"，运行所选任务/算法/扰动并输出动画。

用法:
    python run_sim.py

改配置: 编辑 ballbeam/config.py（TASK / CONTROLLER / DISTURBANCE_MODE / ...）。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ballbeam.config as cfg
from ballbeam.control.adrc import ADRC
from ballbeam.control.dqn import DQNController
from ballbeam.control.feedforward import FeedforwardWrapper
from ballbeam.control.lqr import LQIController
from ballbeam.control.pid import PidBallController
from ballbeam.model.params import Params
from ballbeam.scenarios.disturbance import run_disturbance
from ballbeam.scenarios.dqn_train import train_dqn
from ballbeam.scenarios.task3_seq import TARGET_SEQ
from ballbeam.scenarios.vehicle import run_vehicle
from ballbeam.sim.runner import run_scenario
from ballbeam.viz.animate import animate_beam_ball

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# ============================================================================
# 任务目标函数（时间, 目标位置 m）
#   TASK1 恒为 0；TASK2 复用 0->+5cm->0->-5cm 折返序列；
#   TASK3 0->+7cm 阶跃并稳定
# ============================================================================
TASK2_SEQ = TARGET_SEQ
TASK3_SEQ = [(0.8, 0.0), (1.0, 0.07)]      # 0.8s 前待命，1.0s 阶跃到 +7cm

TASK_LABELS = {
    "TASK1": "Task1: hold 0",
    "TASK2": "Task2: 0<->+/-5cm",
    "TASK3": "Task3: 0->+7cm",
}


def make_target_fn(seq):
    def target_fn(t):
        target = seq[0][1]
        for tt, v in seq:
            if t >= tt:
                target = v
        return target
    return target_fn


TARGET_FNS = {
    "TASK1": lambda t: 0.0,
    "TASK2": make_target_fn(TASK2_SEQ),
    "TASK3": make_target_fn(TASK3_SEQ),
}


def build_controller():
    """按 cfg.CONTROLLER 构造控制器，返回 (controller, 图例短名)。"""
    p = Params()
    if cfg.CONTROLLER == "PID":
        return PidBallController(), "PID"
    if cfg.CONTROLLER == "LQI":
        return LQIController(p), "LQI"
    if cfg.CONTROLLER == "ADRC":
        return ADRC(p), "ADRC"
    if cfg.CONTROLLER == "DQN":
        dq_target = float(TARGET_FNS[cfg.TASK](1e9))   # 按任务末段目标训练
        print(f"训练 DQN（60 集 x 300 步，目标 {dq_target * 100:+.0f} cm，约 7s）...")
        agent, hist = train_dqn(episodes=60, steps=300, seed=cfg.SEED,
                                target=dq_target)
        print(f"DQN 训练完成：后 20 集平均 |e| = {np.mean(hist[-20:]) * 100:.2f} cm")
        return DQNController(agent), "DQN"
    raise ValueError(f"config.py 中 CONTROLLER 取值无效: {cfg.CONTROLLER}")


def run():
    target_fn = TARGET_FNS[cfg.TASK]
    controller, ctrl_label = build_controller()
    dist_label = "Dist: off (static)"

    mode = cfg.DISTURBANCE_MODE
    if mode == "off":
        duration = cfg.TASK_DURATION[cfg.TASK]
        res = run_scenario(controller, Params(), target_fn, duration,
                           seed=cfg.SEED)
    elif mode == "car":
        duration = cfg.CAR_DURATION
        wrapped = FeedforwardWrapper(controller) if cfg.FEEDFORWARD else controller
        res = run_vehicle(wrapped, duration=duration, seed=cfg.SEED,
                          target_fn=target_fn)
        dist_label = "Dist: car accel + IMU-FF" if cfg.FEEDFORWARD else "Dist: car accel (blind)"
    elif mode == "const":
        duration = cfg.TASK_DURATION[cfg.TASK]
        res = run_disturbance(controller, t_d=cfg.CONST_T_D, amp=cfg.CONST_AMP,
                              duration=duration, seed=cfg.SEED,
                              target_fn=target_fn)
        dist_label = f"Dist: const {cfg.CONST_AMP} m/s^2"
    else:
        raise ValueError(f"config.py 中 DISTURBANCE_MODE 取值无效: {mode}")

    e = res.x - res.target
    print("=" * 62)
    print(f"TASK        = {cfg.TASK}    ({TASK_LABELS[cfg.TASK]})")
    print(f"CONTROLLER  = {cfg.CONTROLLER}    ({ctrl_label})")
    print(f"DISTURBANCE = {mode}    ({dist_label})")
    print(f"FEEDFORWARD = {cfg.FEEDFORWARD}    SEED = {cfg.SEED}")
    print("=" * 62)
    print(f"时长 {res.t[-1]:.1f}s | max|e| = {np.max(np.abs(e)) * 100:.2f} cm | "
          f"末段 |e| = {np.abs(e[-int(len(e) * 0.2):]).mean() * 100:.2f} cm")

    if cfg.ANIMATE:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, f"task{cfg.TASK[-1]}_animation.gif")
        out = animate_beam_ball(
            res, Params(), path, fps=cfg.FPS, max_frames=cfg.MAX_FRAMES,
            task_label=TASK_LABELS[cfg.TASK],
            controller_label=f"Ctrl: {ctrl_label}",
            disturbance_label=dist_label)
        print(f"动画 -> {out}")
    else:
        print("ANIMATE=False，未生成动画（可改 ballbeam/config.py 打开）")


if __name__ == "__main__":
    run()