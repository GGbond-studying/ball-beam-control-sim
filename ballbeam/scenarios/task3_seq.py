import numpy as np
from ..sim.runner import run_scenario
from ..sim.metrics import settling_time, overshoot, steady_state_error

TARGET_SEQ = [(0.5, 0.0), (2.0, 0.05), (3.5, 0.0), (5.0, -0.05)]


def target_fn(t):
    target = TARGET_SEQ[0][1]
    for tt, v in TARGET_SEQ:
        if t >= tt:
            target = v
    return target


def run_task3(controller, seed=1, duration=7.0):
    from ..model.params import Params
    return run_scenario(controller, Params(), target_fn, duration, seed=seed)


def task3_metrics(res):
    t, x = res.t, res.x
    m = {}
    m["e_hold_5cm"] = float(np.max(np.abs(x[(t >= 3.0) & (t < 3.5)] - 0.05)))
    m["e_hold_0"] = float(np.max(np.abs(x[(t >= 4.5) & (t < 5.0)])))
    m["e_hold_neg5"] = float(np.max(np.abs(x[(t >= 6.2)] + 0.05)))
    m["settle_5cm"] = settling_time(t, x, 0.05, band=0.01)
    m["settle_0"] = settling_time(t, x, 0.0, band=0.01)
    m["settle_neg5"] = settling_time(t, x, -0.05, band=0.01)
    m["overshoot_5cm"] = overshoot(x[(t >= 2.0) & (t < 3.5)], 0.05)
    return m


def main():
    from ..control.pid import PidBallController
    res = run_task3(PidBallController())
    m = task3_metrics(res)
    for k, v in m.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
