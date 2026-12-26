import numpy as np


class CrankRocker:
    """四杆曲柄摇杆机构：电机转角 phi -> 摆杆倾角 theta。

    闭环矢量方程 A*cos(psi)+B*sin(psi)=C（Norton 位置分析法）求解摇杆角 psi，
    theta = psi - psi0；psi0 = 最长单调段最小 psi + 20deg（预验证标定）。
    默认 r=3, c=9, s=8, d=8cm：工作区 phi ∈ [112.0, 263.7]deg 单调映射
    theta ∈ [-20, +20]deg（机构实测后可替换参数重标定）。
    inverse() 按与上一位置连续的原则在两条装配分支中选择 phi。
    """

    def __init__(self, r, c, s, d, branch=1.0):
        self.r = float(r)
        self.c = float(c)
        self.s = float(s)
        self.d = float(d)
        self.branch = float(branch)
        self._last_phi = 0.0
        self.psi0 = self._center()

    def _psi(self, phi):
        r, c, s, d = self.r, self.c, self.s, self.d
        A = 2 * s * (r * np.cos(phi) - d)
        B = 2 * s * r * np.sin(phi)
        C = d * d + s * s + r * r - c * c - 2 * r * d * np.cos(phi)
        D = A * A + B * B - C * C
        if D < 0:
            raise ValueError("four-bar assembly failure")
        psi = 2 * np.arctan2(B + self.branch * np.sqrt(D), A + C)
        return float(psi % (2 * np.pi))

    def _center(self):
        phis = np.linspace(0.0, 2 * np.pi, 3601, endpoint=False)
        ps = np.array([self._psi(p) for p in phis])
        dp = np.sign(np.diff(ps))
        runs, start = [], 0
        for i in range(1, len(dp)):
            if dp[i] != dp[i - 1]:
                runs.append((start, i))
                start = i
        runs.append((start, len(dp)))
        best = max(runs, key=lambda t: t[1] - t[0])
        i0, i1 = best
        rising = ps[i1] > ps[i0]
        if rising:
            psi0 = float(np.min(ps[i0:i1 + 1])) + np.radians(20.0)
        else:
            psi0 = float(np.max(ps[i0:i1 + 1])) - np.radians(20.0)
        # 工作区中心（theta=0）对应的 phi，作为反解连续性初值
        j = int(np.argmin(np.abs(ps[i0:i1 + 1] - psi0)))
        self._last_phi = float(phis[i0 + j])
        return psi0

    def forward(self, phi):
        return self._psi(phi) - self.psi0

    def inverse(self, theta):
        psi = (theta + self.psi0) % (2 * np.pi)
        r, c, s, d = self.r, self.c, self.s, self.d
        A = 2 * r * (d + s * np.cos(psi))
        B = 2 * r * s * np.sin(psi)
        C = d * d + s * s + r * r - c * c + 2 * d * s * np.cos(psi)
        D = A * A + B * B - C * C
        if D < 0:
            raise ValueError("four-bar assembly failure")
        cands = []
        for br in (1.0, -1.0):
            phi = 2 * np.arctan2(B + br * np.sqrt(D), A + C)
            cands.append(float(phi % (2 * np.pi)))
        phi = min(cands, key=lambda p: abs(self._wrap(p - self._last_phi)))
        self._last_phi = float(phi)
        return phi

    def ratio(self, phi, dh=1e-6):
        return (self.forward(phi + dh) - self.forward(phi - dh)) / (2 * dh)

    @staticmethod
    def _wrap(a):
        return (a + np.pi) % (2 * np.pi) - np.pi
