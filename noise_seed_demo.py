"""SEED 对比演示：三种噪声源在 SEED=1/2/3 下的波形与统计。

用法: python noise_seed_demo.py
输出: results/noise_seed_waveforms.png
说明: 相同 SEED 得到完全相同波形；不同 SEED 波形不同但统计特性（std）一致。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ballbeam.model.disturbances import BandLimitedNoise
from ballbeam.model.params import Params
from ballbeam.model.sensor import Camera, IMU

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SEEDS = (1, 2, 3)
DURATION = 2.0            # 每段采样时长（s）
WARMUP = 5                # 丢弃摄像头/IMU 延迟占位帧


def main():
    p = Params()
    t_ctrl = np.arange(0.0, DURATION, 1.0 / p.fs)      # 60Hz 控制周期
    t_vib = np.arange(0.0, DURATION, 0.001)            # 1ms 物理步长

    rows, stats = {}, {}
    for seed in SEEDS:
        cam = Camera(fs=p.fs, delay_frames=p.delay_frames,
                     sigma=p.meas_sigma, quant=p.quant, seed=seed)
        vib = BandLimitedNoise(0.001, p.vib_sigma, p.vib_f_high, seed)
        imu = IMU(fs=p.fs, sigma=p.imu_sigma, bias=p.imu_bias,
                  fc=p.imu_fc, delay_frames=p.delay_frames, seed=seed)
        cam_err = np.array([cam.sample(0.05) - 0.05 for _ in t_ctrl])[WARMUP:]
        vib_seq = np.array([vib.sample() for _ in t_vib])
        imu_err = np.array([imu.sample(0.0) - p.imu_bias
                            for _ in t_ctrl])[WARMUP:]
        rows[seed] = (t_ctrl[WARMUP:], cam_err, t_vib, vib_seq,
                      t_ctrl[WARMUP:], imu_err)
        stats[seed] = (np.std(cam_err), np.std(vib_seq), np.std(imu_err))

    colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c"}
    specs = [
        ("Camera measurement noise (x_true = 5 cm, design sigma = 2 mm, 60 Hz)",
         "noise (mm)", 1000.0, True),
        ("Mechanism vibration on ball (design sigma = 0.02 m/s^2, 1 kHz sim)",
         "a (m/s^2)", 1.0, False),
        ("IMU accel noise, bias removed (design sigma = 0.02, 25 Hz LP, 60 Hz)",
         "a (m/s^2)", 1.0, True),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5))
    for row, (ax, spec) in enumerate(zip(axes, specs)):
        title, ylab, scale, ctrl_rate = spec
        ax.set_title(title, fontsize=9)
        for seed in SEEDS:
            tc, ce, tv, vs, ti, ie = rows[seed]
            if row == 0:
                ax.plot(tc, ce * scale, color=colors[seed], lw=1.0,
                        label=f"SEED={seed}  (std={stats[seed][0]*scale:.2f} mm)")
            elif row == 1:
                ax.plot(tv, vs * scale, color=colors[seed], lw=0.7,
                        label=f"SEED={seed}  (std={stats[seed][1]*scale:.3f})")
            else:
                ax.plot(ti, ie * scale, color=colors[seed], lw=1.0,
                        label=f"SEED={seed}  (std={stats[seed][2]*scale:.3f})")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Same statistics, different waveforms: SEED = 1 vs 2 vs 3",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(RESULTS_DIR, "noise_seed_waveforms.png")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)

    print(f"saved -> {out}")
    print(f"{'source':<34}{'SEED=1':>10}{'SEED=2':>10}{'SEED=3':>10}")
    names = ["camera noise (mm)", "vibration (m/s^2)", "imu noise (m/s^2)"]
    scale = [1000.0, 1.0, 1.0]
    for i, name in enumerate(names):
        row = [stats[s][i] * scale[i] for s in SEEDS]
        print(f"{name:<34}{row[0]:>10.3f}{row[1]:>10.3f}{row[2]:>10.3f}")


if __name__ == "__main__":
    main()