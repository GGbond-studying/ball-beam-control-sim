import numpy as np
from ballbeam.model.friction import RollingFriction


def test_stribeck_limits():
    fr = RollingFriction(0.02, 0.01, 0.01)
    assert fr.mu(0.0) == 0.02
    assert abs(fr.mu(100.0) - 0.01) < 1e-9


def test_decel_direction_and_magnitude():
    fr = RollingFriction(0.02, 0.01, 0.01)
    th = np.radians(10)
    a = fr.decel(0.5, th)
    assert a > 0
    assert a < 0.02 * 9.81 * np.cos(th) + 1e-12
    assert abs(fr.decel(-0.5, th) + fr.decel(0.5, th)) < 1e-12
    a0 = fr.decel(0.0, th)
    assert abs(a0 - 0.02 * 9.81 * np.cos(th)) < 1e-12
