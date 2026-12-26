"""批量生成 24 个动画：4 控制器 x 3 任务 x 2 加速度扰动档，按控制器分文件夹。

用法:  python run_matrix.py [--workers 4]
输出:
  results/matrix/{PID|LQI|ADRC|DQN}/{TASK1|TASK2|TASK3}_{off|car}.gif
  results/matrix/summary.csv         各组合 max|e| / 末段|e| 总览

任务:  TASK1 稳定 0 点 / TASK2 0<->+/-5cm 折返 / TASK3 0->+7cm 阶跃
扰动:  off = 静止版（仅机构振动） / car = 整车加速度 + IMU 前馈
DQN:   每个任务按末段目标训练一次（60 集，seed 与 config 一致）
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ballbeam.config as cfg
from ballbeam.control.adrc import ADRC
from ballbeam.control.dqn import DQNController
from ballbeam.control.feedforward import FeedforwardWrapper
from ballbeam.control.lqr import LQIController
from ballbeam.control.pid import PidBallController
from ballbeam.model.params import Params
from ballbeam.scenarios.dqn_train import train_dqn
from ballbeam.scenarios.task3_seq import TARGET_SEQ
from ballbeam.scenarios.vehicle import run_vehicle
from ballbeam.sim.runner import run_scenario
from ballbeam.viz.animate import animate_beam_ball

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results", "matrix")
CTRLS = ("PID", "LQI", "ADRC", "DQN")
TASKS = ("TASK1", "TASK2", "TASK3")
DISTS = ("off", "car")
DURATIONS = {"TASK1": 10.0, "TASK2": 7.5, "TASK3": 10.0}
TASK_LABELS = {"TASK1": "Task1: hold 0", "TASK2": "Task2: 0<->+/-5cm",
               "TASK3": "Task3: 0->+7cm"}


def target_fn_for(task):
    if task == "TASK1":
        return lambda t: 0.0
    seq = TARGET_SEQ if task == "TASK2" else [(0.8, 0.0), (1.0, 0.07)]

    def fn(t):
        v = seq[0][1]
        for tt, x in seq:
            if t >= tt:
                v = x
        return v
    return fn


def build_controller(ctrl, task):
    p = Params()
    if ctrl == "PID":
        return PidBallController()
    if ctrl == "LQI":
        return LQIController(p)
    if ctrl == "ADRC":
        return ADRC(p)
    dq_target = float(target_fn_for(task)(1e9))
    print(f"  训练 DQN ({task}, 目标 {dq_target*100:+.0f}cm, 60 集)...",
          flush=True)
    agent, _ = train_dqn(episodes=60, steps=300, seed=cfg.SEED, target=dq_target)
    return DQNController(agent)


def solve(ctrl, task, dist):
    p = Params()
    tgt = target_fn_for(task)
    ctrl_obj = build_controller(ctrl, task)
    if dist == "off":
        res = run_scenario(ctrl_obj, p, tgt, DURATIONS[task], seed=cfg.SEED)
        dist_label = "Dist: off (static)"
    else:
        wrapped = (FeedforwardWrapper(ctrl_obj) if cfg.FEEDFORWARD
                   else ctrl_obj)
        res = run_vehicle(wrapped, duration=cfg.CAR_DURATION, seed=cfg.SEED,
                          target_fn=tgt)
        dist_label = ("Dist: car accel + IMU-FF" if cfg.FEEDFORWARD
                      else "Dist: car accel (blind)")
    e = res.x - res.target
    max_e = float(np.max(np.abs(e))) * 100.0
    end_e = float(np.mean(np.abs(e[-int(len(e) * 0.2):]))) * 100.0
    outdir = os.path.join(RESULTS, ctrl)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{task}_{dist}.gif")
    # 断点续跑：已存在且大小正常的 GIF 直接跳过（崩溃残留的小文件会被重写）
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        print(f"  跳过 {ctrl}/{task}_{dist}（已存在 {os.path.getsize(path)//1024}KB）",
              flush=True)
        return {"ctrl": ctrl, "task": task, "dist": dist, "max_e": max_e,
                "end_e": end_e, "gif": os.path.relpath(path, RESULTS),
                "skipped": True}
    animate_beam_ball(res, p, path, fps=cfg.FPS, max_frames=cfg.MAX_FRAMES,
                      task_label=TASK_LABELS[task],
                      controller_label=f"Ctrl: {ctrl}",
                      disturbance_label=dist_label)
    return {"ctrl": ctrl, "task": task, "dist": dist, "max_e": max_e,
            "end_e": end_e, "gif": os.path.relpath(path, RESULTS),
            "skipped": False}


def main():
    ap = argparse.ArgumentParser(description="24 组合动画批量生成")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    jobs = [(c, t, d) for c in CTRLS for t in TASKS for d in DISTS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(solve, *j): j for j in jobs}
        for i, f in enumerate(futs, 1):
            r = f.result()
            rows.append(r)
            tag = "跳过" if r.get("skipped") else "生成"
            print(f"[{i:2d}/24] {tag} {r['ctrl']:4s} {r['task']:5s} {r['dist']:3s} "
                  f"max|e|={r['max_e']:.2f}cm 末段|e|={r['end_e']:.2f}cm "
                  f"-> {r['gif']}", flush=True)
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ctrl", "task", "dist", "max_e",
                                          "end_e", "gif", "skipped"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("完成 ->", RESULTS)


if __name__ == "__main__":
    main()
