import numpy as np
from ballbeam.scenarios.task3_seq import run_task3, task3_metrics, TARGET_SEQ
from ballbeam.control.pid import PidBallController


def _pid(seed=1):
    return PidBallController()


def test_task3_pid_meets_spec_multiple_seeds():
    for seed in [1, 2, 3]:
        res = run_task3(_pid(seed), seed=seed)
        m = task3_metrics(res)
        assert m["e_hold_5cm"] < 0.01, (seed, m)
        assert m["e_hold_0"] < 0.01, (seed, m)
        assert m["e_hold_neg5"] < 0.01, (seed, m)
        # 2.0s 发出 5cm 指令后，1.5s 内进入 ±1cm 并保持
        assert m["settle_5cm"] < 3.5, (seed, m)
        assert m["overshoot_5cm"] < 0.01, (seed, m)
