import numpy as np


class TrapezoidProfile:
    """梯形（或三角形）速度剖面参考轨迹。"""

    def __init__(self, x0, x1, vmax, amax):
        self.x0 = float(x0)
        self.x1 = float(x1)
        self.vmax = float(vmax)
        self.amax = float(amax)
        s = x1 - x0
        self.sign = 1.0 if s >= 0 else -1.0
        s = abs(s)
        ta = self.vmax / self.amax
        da = 0.5 * self.amax * ta * ta
        if s <= 2 * da:
            ta = np.sqrt(s / self.amax)
            self.t1, self.t2, self.t3 = ta, ta, 0.0
            self.vp = self.amax * ta
        else:
            dc = s - 2 * da
            self.t1, self.t2, self.t3 = ta, dc / self.vmax, ta
            self.vp = self.vmax

    def total(self):
        return self.t1 + self.t2 + self.t3

    def eval(self, t):
        sign = self.sign
        if t < 0:
            return self.x0, 0.0
        if t < self.t1:
            return self.x0 + sign * 0.5 * self.amax * t * t, sign * self.amax * t
        if t < self.t1 + self.t2:
            d1 = 0.5 * self.amax * self.t1 * self.t1
            return self.x0 + sign * (d1 + self.vp * (t - self.t1)), sign * self.vp
        if t < self.t1 + self.t2 + self.t3:
            tr = t - self.t1 - self.t2
            return self.x1 - sign * 0.5 * self.amax * (self.t3 - tr) ** 2, \
                sign * (self.vp - self.amax * tr)
        return self.x1, 0.0

    def accel(self, t):
        if t < 0 or t > self.total():
            return 0.0
        if t < self.t1:
            return self.sign * self.amax
        if t < self.t1 + self.t2:
            return 0.0
        return -self.sign * self.amax
