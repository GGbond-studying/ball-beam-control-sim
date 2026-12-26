import numpy as np

K_ROLL = 5.0 / 7.0


class FeedforwardWrapper:
    """任意控制器叠加加速度前馈：theta_ff = +arctan(a_meas/g)。

    符号：+a_car 车头前冲 → 球相对后溜，需抬头（+theta）补偿；
    与 ẍ=(5/7)(g·sinθ − a_car·cosθ) 一致，静态抵消需 tanθ = a_car/g。
    """

    def __init__(self, inner, theta_limit=np.radians(10)):
        self.inner = inner
        self.theta_limit = theta_limit

    def reset(self):
        self.inner.reset()

    def step(self, dt, z, target, a_car_meas=None):
        u = self.inner.step(dt, z, target, a_car_meas)
        if a_car_meas is not None:
            ff = np.arctan(np.clip(a_car_meas / 9.81, -1.0, 1.0))
            u += ff
        return float(np.clip(u, -self.theta_limit, self.theta_limit))
