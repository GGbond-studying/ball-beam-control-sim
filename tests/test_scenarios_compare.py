import numpy as np
from ballbeam.scenarios.compare import compare_algorithms
from ballbeam.scenarios.robustness import robustness_sweep
from ballbeam.scenarios.disturbance import run_disturbance
from ballbeam.control.pid import PidBallController
from ballbeam.control.lqr import LQIController
from ballbeam.control.adrc import ADRC
from ballbeam.model.params import Params


def test_compare_all_algorithms_meet_task3():
    algs = {
        "pid": PidBallController,
        "lqi": lambda: LQIController(Params()),
        "adrc": lambda: ADRC(Params()),
    }
    res = compare_algorithms(algs, seed=1)
    for name, m in res.items():
        assert m["e_hold_5cm"] < 0.01, (name, m)
        assert m["e_hold_0"] < 0.01, (name, m)
        assert m["e_hold_neg5"] < 0.01, (name, m)


def test_disturbance_rejected_within_band():
    res = run_disturbance(ADRC(Params()), t_d=3.0, amp=0.05)
    after = res.x[res.t > 5.0]
    assert np.max(np.abs(after)) < 0.02


def test_robustness_within_margin():
    rows = robustness_sweep(PidBallController, mu_rs_mult=(0.5, 1.0, 2.0), seed=1)
    for row in rows:
        assert row["e_hold_5cm"] < 0.015
