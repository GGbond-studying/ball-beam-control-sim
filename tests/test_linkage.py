import numpy as np
from ballbeam.model.linkage import CrankRocker


def test_default_work_range_covers_plus_minus_20deg():
    lk = CrankRocker(0.03, 0.09, 0.08, 0.08)
    phis = np.linspace(np.radians(112.0), np.radians(263.7), 200)
    ths = [lk.forward(p) for p in phis]
    assert np.degrees(min(ths)) <= -19.5
    assert np.degrees(max(ths)) >= 19.5


def test_forward_monotonic_in_work_range():
    lk = CrankRocker(0.03, 0.09, 0.08, 0.08)
    phis = np.linspace(np.radians(112.0), np.radians(263.7), 200)
    ths = [lk.forward(p) for p in phis]
    assert all(b > a for a, b in zip(ths, ths[1:]))


def test_roundtrip():
    lk = CrankRocker(0.03, 0.09, 0.08, 0.08)
    for th_deg in [-15.0, 0.0, 15.0]:
        th = np.radians(th_deg)
        phi = lk.inverse(th)
        assert abs(lk.forward(phi) - th) < 1e-9
