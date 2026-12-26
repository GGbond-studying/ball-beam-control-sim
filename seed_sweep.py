"""SEED 鲁棒性扫描：同一算法（LQI）在 SEED=1..N 下的任务3 保持段误差。

用法: python seed_sweep.py
输出: results/seed_sweep.png + 控制台统计
说明: 单一 SEED 只是噪声的一次实现；多 SEED 统计（均值/最差/标准差）
才是鲁棒性的可靠证据。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ballbeam.control.lqr import LQIController
from ballbeam.model.params import Params
from ballbeam.scenarios.task3_seq import run_task3, task3_metrics

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
N_SEEDS = 10

KEYS = [("e_hold_5cm", "e @ +5cm"), ("e_hold_0", "e @ 0"), ("e_hold_neg5", "e @ -5cm")]


def main():
    seeds = list(range(1, N_SEEDS + 1))
    mat = np.zeros((len(seeds), len(KEYS)))
    for i, seed in enumerate(seeds):
        res = run_task3(LQIController(Params()), seed=seed)
        m = task3_metrics(res)
        mat[i] = [m[k] * 100 for k, _ in KEYS]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for j, (_, label) in enumerate(KEYS):
        ax.plot(seeds, mat[:, j], "o-", lw=1.5, ms=5, label=label)
    ax.axhline(1.0, color="red", ls="--", lw=1, label="qualification band (1 cm)")
    ax.set_xlabel("SEED")
    ax.set_ylabel("hold-segment max |e| (cm)")
    ax.set_title(f"LQI task-3 hold error vs SEED (N={N_SEEDS})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "seed_sweep.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)

    print(f"saved -> {out}")
    print(f"{'SEED':<6}" + "".join(f"{lab:>14}" for _, lab in KEYS))
    for i, seed in enumerate(seeds):
        print(f"{seed:<6}" + "".join(f"{mat[i, j]:>14.3f}" for j in range(len(KEYS))))
    print("-" * 48)
    print(f"{'mean':<6}" + "".join(f"{mat[:, j].mean():>14.3f}" for j in range(len(KEYS))))
    print(f"{'max':<6}" + "".join(f"{mat[:, j].max():>14.3f}" for j in range(len(KEYS))))
    print(f"{'std':<6}" + "".join(f"{mat[:, j].std():>14.3f}" for j in range(len(KEYS))))
    worst = np.argmax(mat[:, 0])
    print(f"\nSEED=1 的 e@+5cm = {mat[0, 0]:.3f} cm，"
          f"10 个 SEED 中最差为 SEED={seeds[worst]} ({mat[worst, 0]:.3f} cm)，"
          f"SEED=1 排名 {np.sum(mat[:, 0] < mat[0, 0]) + 1}/{N_SEEDS}")


if __name__ == "__main__":
    main()