from dataclasses import dataclass
import numpy as np
from ..model.ball_beam import BallBeam
from ..model.actuator import StepperServo
from ..model.sensor import Camera
from ..model.disturbances import BandLimitedNoise


@dataclass
class SimResult:
    t: np.ndarray
    x: np.ndarray
    v: np.ndarray
    theta: np.ndarray
    theta_cmd: np.ndarray
    x_meas: np.ndarray
    a_d: np.ndarray
    target: np.ndarray
    a_car_meas: np.ndarray


def run_scenario(controller, params, target_fn, duration, dt=1e-3, seed=0,
                 car=None, imu=None, theta_limit=np.radians(10)):
    """固定步长联合仿真：物理 1ms，控制环 1/fs（60Hz）。

    - 扰动：a_d = a_car_true*cos(theta) + 球等效振动（带限噪声 σ=vib_sigma）。
    - car: 可选 CarMotion，每物理步 step()，提供 a_car_true。
    - imu: 可选 IMU，60Hz 为控制器提供 a_car_meas（噪声+零偏+低通+延迟）。
    """
    rng = np.random.default_rng(seed)
    plant = BallBeam(params)
    act = StepperServo(params.tau_m, params.omega_max, params.alpha_max)
    cam = Camera(fs=params.fs, delay_frames=params.delay_frames,
                 sigma=params.meas_sigma, quant=params.quant, seed=seed)
    vib = BandLimitedNoise(dt, params.vib_sigma, params.vib_f_high, seed + 7)
    controller.reset()
    Ts = 1.0 / params.fs
    n = int(round(duration / dt))
    ts = np.zeros(n)
    xs = np.zeros(n)
    vs = np.zeros(n)
    ths = np.zeros(n)
    cmds = np.zeros(n)
    ms = np.zeros(n)
    ads = np.zeros(n)
    tgs = np.zeros(n)
    acc_meas = np.zeros(n)
    next_c = 0.0
    theta_cmd = 0.0
    z = 0.0
    a_meas = 0.0
    t = 0.0
    for i in range(n):
        target = float(target_fn(t))
        if t >= next_c - 1e-12:
            z = cam.sample(plant.x)
            if imu is not None:
                a_true = car.accel_true() if car is not None else 0.0
                a_meas = imu.sample(a_true)
            theta_cmd = controller.step(Ts, z, target, a_meas)
            next_c += Ts
        theta_cmd = float(np.clip(theta_cmd, -theta_limit, theta_limit))
        if car is not None:
            car.step(dt)
        act.step(dt, theta_cmd)
        theta_jitter = float(rng.normal(0.0, params.angle_jitter / 3.0))
        a_car_true = car.accel_true() if car is not None else 0.0
        a_d = a_car_true * np.cos(act.theta) + vib.sample() + theta_jitter * 0.0
        plant.step(dt, act.theta, a_d)
        ts[i] = t
        xs[i] = plant.x
        vs[i] = plant.v
        ths[i] = act.theta
        cmds[i] = theta_cmd
        ms[i] = z
        ads[i] = a_d
        tgs[i] = target
        acc_meas[i] = a_meas
        t += dt
    return SimResult(ts, xs, vs, ths, cmds, ms, ads, tgs, acc_meas)
