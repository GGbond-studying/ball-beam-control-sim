import numpy as np
from ballbeam.model.ball_beam import BallBeam, K_ROLL
from ballbeam.model.params import Params


def test_roll_factor():
    assert abs(K_ROLL - 5.0 / 7.0) < 1e-12


def test_free_acceleration_on_incline():
    p = Params()
    p.mu_rs = 0.0
    p.mu_rr = 0.0
    bb = BallBeam(p)
    th = np.radians(1.0)
    a_theory = K_ROLL * p.g * np.sin(th)
    bb.step(0.001, th)
    assert abs(bb.v / 0.001 - a_theory) < 1e-6


def test_stiction_dead_zone():
    p = Params()
    bb = BallBeam(p)
    small = np.radians(0.5)
    bb.step(0.1, small)
    assert bb.v == 0.0 and bb.x == 0.0
    bb.step(0.1, np.radians(2.0))
    assert bb.v > 0.0


def test_disturbance_pushes_ball_back():
    p = Params()
    p.mu_rs = 0.0
    p.mu_rr = 0.0
    bb = BallBeam(p)
    bb.step(0.001, 0.0, a_d=0.5)
    assert bb.v < 0.0
