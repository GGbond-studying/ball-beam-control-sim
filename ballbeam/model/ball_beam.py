import numpy as np
from .friction import RollingFriction

K_ROLL = 5.0 / 7.0


class BallBeam:
    """钢球在倾斜摆杆凹槽内纯滚动。

    状态: (x [m], v [m/s])，沿摆杆方向，正向为车头方向。
    控制输入: theta [rad]（抬头为正）。扰动: a_d [m/s^2]（沿摆杆，>0 使球后溜）。
    动力学: x_ddot = (5/7)[ g*sin(theta) - a_d - friction_decel ]
    """

    def __init__(self, params):
        self.p = params
        self.friction = RollingFriction(params.mu_rs, params.mu_rr, params.v_s)
        self.reset()

    def reset(self, x=0.0, v=0.0):
        self.x = float(x)
        self.v = float(v)
        return self.x, self.v

    def driving_acc(self, theta, a_d=0.0):
        return K_ROLL * (self.p.g * np.sin(theta) - a_d)

    def breakaway_acc(self, theta):
        return K_ROLL * self.friction.mu_rs * self.p.g * np.cos(theta)

    def step(self, dt, theta, a_d=0.0):
        driving = self.driving_acc(theta, a_d)
        if abs(self.v) <= self.p.stick_eps and abs(driving) <= self.breakaway_acc(theta):
            self.v = 0.0
            return self.x, self.v
        a = driving - K_ROLL * self.friction.decel(self.v, theta, self.p.g)
        self.v += a * dt
        self.x += self.v * dt
        return self.x, self.v
