from dataclasses import dataclass
import numpy as np


@dataclass
class Params:
    # ---- ball & beam ----
    ball_radius: float = 0.005          # m, steel ball d=1cm
    ball_mass: float = 0.0041           # kg
    beam_length: float = 0.25           # m, 水管总长 25cm；球位置 x 以水管中心为 0（可动范围 ±0.125m）
    hinge_height: float = 0.10          # m, 左端铰链离地高度（用户实测约10cm）
    theta_max: float = float(np.radians(20))
    g: float = 9.81

    # ---- friction (Stribeck) ----
    mu_rs: float = 0.02                 # static rolling friction (breakaway)
    mu_rr: float = 0.01                 # kinetic rolling friction
    v_s: float = 0.01                   # Stribeck velocity
    stick_eps: float = 1e-6             # velocity dead-zone

    # ---- vibration / process noise ----
    vib_sigma: float = 0.02             # m/s^2 ball-equivalent
    vib_f_high: float = 30.0            # Hz
    angle_jitter: float = float(np.radians(0.2))

    # ---- actuator (closed-loop stepper) ----
    tau_m: float = 0.03                 # s servo time constant
    omega_max: float = float(np.radians(200))
    alpha_max: float = float(np.radians(2000))

    # ---- 右侧电机 + 曲柄连杆驱动水管右端（m） ----
    # 电机固定在右侧地面，输出轴在 (motor_x, motor_y)；
    # 曲柄 A->B 绕电机轴转，连杆 B->C 连接水管右端 C；水管左端 D 为固定铰链。
    beam_x0: float = 0.02            # 铰链 D 的水平位置（水管左端）
    motor_x: float = 0.22            # m, 电机轴 A 水平位置 = beam_x0 + L - crank（零位时曲柄水平向右、摇杆竖直）
    motor_y: float = 0.04            # m, 电机轴 A 高度 = hinge_height - coupler（曲柄水平+摇杆竖直时水管水平）
    crank: float = 0.05              # m, 曲柄长（A->B），用户实配 5cm
    coupler: float = 0.06            # m, 连杆/摇杆长（B->C），用户实配 6cm
    rocker: float = 0.08             # 旧四杆模块（linkage.py）参数，新机构不再使用
    ground: float = 0.2088           # m, 机架：铰链 D 到电机轴 A 的直线距离 sqrt(0.2^2+0.06^2)

    # ---- camera sensor ----
    fs: float = 60.0
    delay_frames: int = 1
    meas_sigma: float = 0.002           # m (+-2mm)
    quant: float = 0.001                # m (0.1cm scale)

    # ---- IMU (phase 2) ----
    imu_sigma: float = 0.02             # m/s^2
    imu_bias: float = 0.05              # m/s^2
    imu_fc: float = 25.0                # Hz

    # ---- car (phase 2) ----
    straight_len: float = 1.5           # m
    arc_radius: float = 0.5             # m
    v_straight: float = 0.55            # m/s
    v_curve: float = 0.35               # m/s
    a_acc: float = 0.8                  # m/s^2
    a_dec: float = 1.0                  # m/s^2
    car_vib_sigma: float = 0.05         # m/s^2
    car_vib_f_high: float = 50.0        # Hz
    car_jerk_tau: float = 0.2           # s, 加速度平滑时间（电机/轮胎上升时间）
