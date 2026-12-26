import numpy as np


class StepperServo:
    """闭环步进电机：二阶临界阻尼位置伺服。

    a = Kp*(cmd - theta) + Kd*(0 - omega)，Kp=1/tau^2, Kd=2/tau，
    输出受角速度/角加速度上限约束（alpha_max 足够大以保证 tau=30ms 的
    10 度阶跃不被限幅，默认 6000 deg/s^2）。
    """

    def __init__(self, tau=0.03, omega_max=np.radians(200), alpha_max=np.radians(6000)):
        self.tau = float(tau)
        self.omega_max = float(omega_max)
        self.alpha_max = float(alpha_max)
        self.reset()

    def reset(self, theta=0.0, omega=0.0):
        self.theta = float(theta)
        self.omega = float(omega)
        return self.theta, self.omega

    def step(self, dt, theta_cmd):
        kp = 1.0 / self.tau ** 2
        kd = 2.0 / self.tau
        a = np.clip(kp * (theta_cmd - self.theta) - kd * self.omega,
                    -self.alpha_max, self.alpha_max)
        self.omega = np.clip(self.omega + a * dt, -self.omega_max, self.omega_max)
        self.theta += self.omega * dt
        return self.theta, self.omega
