import numpy as np
from .trajectory import TrapezoidProfile

K_ROLL = 5.0 / 7.0


class PID:
    """位置式 PID：微分作用在（滤波后的）速度上，带积分限幅与输出限幅。"""

    def __init__(self, kp, ki, kd, output_limit, integral_limit=1.0):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.output_limit = float(output_limit)
        self.integral_limit = float(integral_limit)
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.last_error = 0.0

    def step(self, dt, error, velocity=None):
        self.integral = np.clip(self.integral + self.ki * error * dt,
                                -self.integral_limit, self.integral_limit)
        d = -velocity if velocity is not None else 0.0
        raw = self.kp * error + self.integral + self.kd * d
        u = float(np.clip(raw, -self.output_limit, self.output_limit))
        self.last_error = error
        return u


class PidBallController:
    """任务 3 基线：梯形参考跟踪 + 加速度前馈 + 相对参考速度阻尼 + 破静摩擦 nudge。

    参数为仿真整定值：kp=1.2, ki=0.3, kd=1.0, vmax=0.06 m/s, amax=0.3 m/s^2，
    三个种子下任务 3 各保持段误差 <=0.6cm、超调 <=0.5cm。
    """

    def __init__(self, kp=1.2, ki=0.3, kd=1.0, v_alpha=0.85,
                 vmax=0.06, amax=0.3, theta_limit=np.radians(10), fs=60.0,
                 stick_deg=4.0, stick_vth=0.03, stick_deadband=0.003,
                 stick_hold=0.10):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.v_alpha = v_alpha
        self.vmax, self.amax = vmax, amax
        self.theta_limit = theta_limit
        self.Ts = 1.0 / fs
        self.stick = np.radians(stick_deg)
        self.stick_vth = stick_vth
        self.stick_deadband = stick_deadband
        self.stick_hold = stick_hold
        self.pid = PID(kp, ki, kd, output_limit=theta_limit, integral_limit=1.0)
        self.reset()

    def reset(self):
        self.pid.reset()
        self.vel = 0.0
        self.z_prev = 0.0
        self.target_prev = None
        self.profile = None
        self.profile_t = 0.0
        self.stick_timer = 0.0

    def step(self, dt, z, target, a_car_meas=None):
        if target != self.target_prev:
            self.profile = TrapezoidProfile(self.z_prev, target, self.vmax, self.amax)
            self.profile_t = 0.0
            self.target_prev = target
        if self.profile is not None:
            x_ref, v_ref = self.profile.eval(self.profile_t)
            a_ref = self.profile.accel(self.profile_t)
            self.profile_t += dt
        else:
            x_ref, v_ref, a_ref = target, 0.0, 0.0
        self.vel = self.v_alpha * self.vel + (1 - self.v_alpha) * (z - self.z_prev) / max(dt, 1e-9)
        self.z_prev = z
        e = x_ref - z
        u = self.pid.step(dt, e, velocity=self.vel - v_ref)
        if a_ref != 0.0:
            u += float(np.arcsin(np.clip(a_ref / K_ROLL / 9.81, -1.0, 1.0)))
        if abs(target - z) > self.stick_deadband and abs(self.vel) < self.stick_vth:
            self.stick_timer += dt
        else:
            self.stick_timer = 0.0
        if self.stick_timer >= self.stick_hold:
            u += self.stick * np.sign(target - z)
        return float(np.clip(u, -self.theta_limit, self.theta_limit))
