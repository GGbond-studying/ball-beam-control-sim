import numpy as np


class RollingFriction:
    """Stribeck 型滚动/静摩擦模型（等效减速度）。

    低速时摩擦系数趋于 mu_rs（静摩擦/破裂值），高速时趋于 mu_rr。
    decel() 返回的减速度方向与运动方向相反（v>0 时为正）。
    """

    def __init__(self, mu_rs=0.02, mu_rr=0.01, v_s=0.01):
        self.mu_rs = float(mu_rs)
        self.mu_rr = float(mu_rr)
        self.v_s = float(v_s)

    def mu(self, v):
        av = abs(float(v))
        if av < 1e-6:
            return self.mu_rs
        return self.mu_rr + (self.mu_rs - self.mu_rr) * np.exp(-(av / self.v_s) ** 2)

    def decel(self, v, theta, g=9.81):
        n = g * np.cos(theta)
        if abs(v) < 1e-6:
            return self.mu_rs * n
        return self.mu(v) * n * np.sign(v)
