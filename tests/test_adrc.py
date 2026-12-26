import numpy as np
from ballbeam.control.adrc import ADRC
from ballbeam.model.params import Params


def test_adrc_task3_meets_spec():
    from ballbeam.scenarios.task3_seq import run_task3, task3_metrics
    for seed in [1, 2, 3]:
        res = run_task3(ADRC(Params()), seed=seed)
        m = task3_metrics(res)
        assert m["e_hold_5cm"] < 0.01, (seed, m)
        assert m["e_hold_0"] < 0.01, (seed, m)
        assert m["e_hold_neg5"] < 0.01, (seed, m)
