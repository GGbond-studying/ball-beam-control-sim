import numpy as np
from ballbeam.sim.metrics import iae, settling_time, overshoot, steady_state_error
from ballbeam.sim.runner import SimResult, run_scenario
from ballbeam.model.params import Params


def test_metrics_on_synthetic():
    t = np.linspace(0, 10, 1001)
    e = np.ones_like(t)
    assert abs(iae(t, e) - 10.0) < 1e-6
    x = np.concatenate([np.zeros(400), np.linspace(0, 1, 100), np.ones(501)])
    tt = np.linspace(0, 10, len(x))
    assert overshoot(x, 1.0) <= 0.0
    assert abs(steady_state_error(x, 1.0) - 0.0) < 1e-9


def test_settling_time_returns_band_entry():
    t = np.linspace(0, 5, 501)
    x = np.where(t < 1.0, 0.0, 0.05)
    st = settling_time(t, x, 0.05, band=0.01)
    assert abs(st - 1.0) < 1e-6


def test_runner_deterministic_and_sampling():
    p = Params()

    class DummyCtl:
        def reset(self):
            pass

        def step(self, dt, z, target, a_car_meas=None):
            return 0.0

    r1 = run_scenario(DummyCtl(), p, lambda t: 0.0, 1.0, seed=1)
    r2 = run_scenario(DummyCtl(), p, lambda t: 0.0, 1.0, seed=1)
    assert np.allclose(r1.t, r2.t)
    assert np.allclose(r1.x, r2.x)
    assert len(r1.t) > 900
    assert abs(r1.t[0]) < 1e-9
