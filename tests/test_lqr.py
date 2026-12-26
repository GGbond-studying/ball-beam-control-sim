import numpy as np
from ballbeam.control.lqr import LQIController, linear_model, design_lqi, kalman_gain
from ballbeam.model.params import Params


def test_linear_model_shapes():
    Ad, Bd, C = linear_model(Params())
    assert Ad.shape == (4, 4) and Bd.shape == (4, 1) and C.shape == (1, 4)


def test_lqi_gains_finite():
    K = design_lqi(Params())
    L = kalman_gain(Params())
    assert K.shape == (5,) and np.all(np.isfinite(K))
    assert L.shape == (4,) and np.all(np.isfinite(L))


def test_lqi_task3_meets_spec():
    from ballbeam.scenarios.task3_seq import run_task3, task3_metrics
    for seed in [1, 2, 3]:
        res = run_task3(LQIController(Params()), seed=seed)
        m = task3_metrics(res)
        assert m["e_hold_5cm"] < 0.01, (seed, m)
        assert m["e_hold_0"] < 0.01, (seed, m)
        assert m["e_hold_neg5"] < 0.01, (seed, m)
