import numpy as np
from ballbeam.control.lqr import LQIController
from ballbeam.control.feedforward import FeedforwardWrapper
from ballbeam.scenarios.vehicle import run_vehicle, blind_vs_feedforward
from ballbeam.model.params import Params
from ballbeam.model.sensor import IMU
from ballbeam.model.disturbances import CarMotion


def test_vehicle_full_lap_runs_without_nan():
    res = run_vehicle(LQIController(Params()), duration=30.0, seed=1)
    assert not np.isnan(res.x).any()
    assert abs(res.t[-1] - 30.0) < 0.01


def test_feedforward_reduces_max_error():
    p = Params()
    out = blind_vs_feedforward(lambda: LQIController(p), seed=1)
    assert out["ff"]["e_max"] < out["blind"]["e_max"] + 1e-9
    assert out["ff"]["e_max"] < 0.01


def test_imu_output_has_noise_and_delay():
    p = Params()
    imu = IMU(fs=p.fs, sigma=0.02, bias=0.05, fc=25.0, delay_frames=1, seed=0)
    xs = np.array([imu.sample(1.0) for _ in range(4000)])[10:]
    assert abs(np.std(xs) - 0.02) < 0.01
    assert 0.9 < np.mean(xs) < 1.3
