import numpy as np
from ballbeam.model.params import Params


def test_defaults_match_spec():
    p = Params()
    assert p.ball_radius == 0.005
    assert p.ball_mass == 0.0041
    assert p.beam_length == 0.25
    assert p.theta_max == np.radians(20)
    assert p.mu_rs == 0.02 and p.mu_rr == 0.01
    assert p.v_s == 0.01
    assert p.tau_m == 0.03
    assert abs(p.fs - 60.0) < 1e-9
    assert p.delay_frames == 1
    assert p.meas_sigma == 0.002
    assert p.quant == 0.001
    assert p.straight_len == 1.5 and p.arc_radius == 0.5


def test_params_are_mutable():
    p = Params()
    p.mu_rs = 0.04
    assert p.mu_rs == 0.04
