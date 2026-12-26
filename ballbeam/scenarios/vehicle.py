import numpy as np
from ..sim.runner import run_scenario
from ..model.params import Params
from ..model.disturbances import CarMotion
from ..model.sensor import IMU
from ..control.feedforward import FeedforwardWrapper


def zero_target_fn(t):
    return 0.0



def run_vehicle(controller, params=None, duration=30.0, seed=1,
                car=None, imu=None, target_fn=None):
    p = params or Params()
    car = car or CarMotion(p, seed=seed)
    imu = imu or IMU(fs=p.fs, sigma=p.imu_sigma, bias=p.imu_bias,
                     fc=p.imu_fc, delay_frames=p.delay_frames, seed=seed + 100)
    return run_scenario(controller, p, target_fn or zero_target_fn, duration,
                        seed=seed, car=car, imu=imu)


def vehicle_metrics(res, target=0.0):
    e = res.x - target
    cru = np.abs(res.a_car_meas) < 0.15          # 近似巡航段（加速度小）
    return {
        "e_max": float(np.max(np.abs(e))),
        "e_max_cruise": float(np.max(np.abs(e[cru]))) if cru.any() else 0.0,
        "iae": float(np.trapezoid(np.abs(e), res.t)),
    }


def blind_vs_feedforward(factory, seed=1, duration=30.0):
    p = Params()
    blind = run_vehicle(factory(), p, duration, seed, car=CarMotion(p, seed=seed))
    ff = run_vehicle(FeedforwardWrapper(factory()), p, duration, seed,
                     car=CarMotion(p, seed=seed))
    return {"blind": vehicle_metrics(blind), "ff": vehicle_metrics(ff)}
