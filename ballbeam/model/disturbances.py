import numpy as np


class BandLimitedNoise:
    """一阶低通白噪声，稳态标准差标定为 sigma。"""

    def __init__(self, dt, sigma, f_high, seed=0):
        self.alpha = 1.0 - np.exp(-2 * np.pi * f_high * dt)
        self.gain = np.sqrt(self.alpha / (2 - self.alpha))
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)
        self.y = 0.0

    def sample(self):
        self.y += self.alpha * (self.rng.normal(0.0, 1.0) - self.y)
        return self.sigma * self.y / self.gain


class CarMotion:
    """阶段 2 车体：按赛道弧长生成梯形速度剖面。

    赛道：直道 1.5m x2 + 半圆 r=0.5m x2（周长 = 3 + pi ≈ 6.14m）。
    zone 表: (s0, s1, kind, v0, val)；kind 为 "cruise"（val=巡航速度）
    或 "ramp"（val=带符号加速度）。v_at 用 v0^2 + 2*val*(s-s0)（减速为负）。
    accel_true() = 剖面加速度 + 电机/轮胎振动。
    """

    def __init__(self, params, seed=0):
        p = params
        self.p = p
        self.s = 0.0
        self.v = 0.0
        self.t = 0.0
        self._a_profile = 0.0
        self.vib = BandLimitedNoise(0.001, p.car_vib_sigma, p.car_vib_f_high, seed)
        self.a_vib = 0.0
        self.a_smooth = 0.0            # 一阶平滑后的实际加速度（加加速度限制）
        self.jerk_tau = getattr(p, "car_jerk_tau", 0.15)
        self.zones = self._plan()

    def _plan(self):
        p = self.p
        arc = np.pi * p.arc_radius
        L = p.straight_len
        total = 2 * L + 2 * arc
        vs, vc = p.v_straight, p.v_curve
        aacc, adec = p.a_acc, p.a_dec
        d_up = (vs ** 2 - vc ** 2) / (2 * aacc)
        d_dn = (vs ** 2 - vc ** 2) / (2 * adec)
        d0 = vs ** 2 / (2 * aacc)
        d_stop = vc ** 2 / (2 * adec)
        # 末段停车只能在第二段圆弧内完成：取实际停车距离并做保护
        d_stop = min(d_stop, 2 * arc - 1e-9)
        return [
            (0.0, d0, "ramp", 0.0, aacc),
            (d0, L - d_dn, "cruise", vs, vs),
            (L - d_dn, L, "ramp", vs, -adec),
            (L, L + arc, "cruise", vc, vc),
            (L + arc, L + arc + d_up, "ramp", vc, aacc),
            (L + arc + d_up, 2 * L - d_dn, "cruise", vs, vs),
            (2 * L - d_dn, 2 * L, "ramp", vs, -adec),
            (2 * L, total - d_stop, "cruise", vc, vc),
            (total - d_stop, total, "ramp", vc, -adec),
        ]

    def _zone_at(self, s):
        for z in self.zones:
            if z[0] - 1e-12 <= s <= z[1] + 1e-12:
                return z
        return self.zones[-1]

    def accel_at(self, s):
        z = self._zone_at(s)
        return 0.0 if z[2] == "cruise" else z[4]

    def v_at(self, s):
        s = float(s)
        for s0, s1, kind, v0, val in self.zones:
            if s0 - 1e-12 <= s <= s1 + 1e-12:
                if kind == "cruise":
                    return val
                return np.sqrt(max(0.0, v0 * v0 + 2 * val * (s - s0)))
        return 0.0

    def step(self, dt):
        total = self.zones[-1][1]
        if self.s >= total - 1e-9:
            self.s = total
            self.v = 0.0
            self._a_profile = 0.0
        else:
            a = self.accel_at(self.s)
            self.s += self.v * dt + 0.5 * a * dt * dt
            if self.s >= total - 1e-9:
                self.s = total
                self.v = 0.0
                self._a_profile = 0.0
            else:
                self.v = self.v_at(self.s)
                self._a_profile = a
                # 电机/轮胎无法产生阶跃加速度：一阶平滑（tau≈加加速度限制）
                self.a_smooth += (a - self.a_smooth) * min(1.0, dt / self.jerk_tau)
        self.t += dt
        self.a_vib = self.vib.sample()
        return self.s, self.v, self._a_profile

    def accel_true(self):
        """真实纵向加速度（m/s^2，+ = 车头方向）= 剖面 + 电机/轮胎振动。"""
        return self.a_smooth + self.a_vib

    def reset(self):
        self.s = 0.0
        self.v = 0.0
        self.t = 0.0
        self.a_vib = 0.0
        self._a_profile = 0.0
        self.a_smooth = 0.0
