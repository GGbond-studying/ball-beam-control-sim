import numpy as np
from ballbeam.model.disturbances import BandLimitedNoise, CarMotion
from ballbeam.model.params import Params


def test_bandlimited_noise_sigma():
    n = BandLimitedNoise(0.001, 0.05, 50.0, seed=3)
    xs = [n.sample() for _ in range(20000)]
    assert abs(np.std(xs) - 0.05) < 0.01


def test_car_motion_completes_lap_within_30s():
    p = Params()
    car = CarMotion(p, seed=1)
    t = 0.0
    total = p.straight_len * 2 + 2 * np.pi * p.arc_radius
    while t < 30.0:
        s, v, a = car.step(0.01)
        assert v >= -1e-9
        t += 0.01
        if s >= total - 1e-6:
            break
    assert s >= total - 1e-6
    assert t < 30.0


def test_car_acceleration_bounded():
    p = Params()
    car = CarMotion(p, seed=1)
    amax = 0.0
    for _ in range(2000):
        s, v, a = car.step(0.01)
        amax = max(amax, abs(a))
    assert amax < 2.0
