import numpy as np


def iae(t, e):
    return float(np.trapezoid(np.abs(e), t))


def ise(t, e):
    return float(np.trapezoid(e ** 2, t))


def max_abs_error(e):
    return float(np.max(np.abs(e)))


def settling_time(t, x, target, band=0.01, hold=0.3):
    """进入 |x-target|<=band 且之后 hold 秒内不越界的时刻（相对 t[0]）。"""
    idx = np.where(np.abs(x - target) <= band)[0]
    for i in idx:
        w = (t >= t[i]) & (t <= t[i] + hold)
        if np.all(np.abs(x[w] - target) <= band):
            return float(t[i] - t[0])
    return float("inf")


def overshoot(x, target):
    peak = np.max(x - target)
    return float(peak) if peak > 0 else 0.0


def steady_state_error(x, target, frac=0.1):
    n = max(1, int(len(x) * frac))
    return float(np.mean(np.abs(x[-n:] - target)))
