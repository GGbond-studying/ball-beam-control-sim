import numpy as np

K_ROLL = 5.0 / 7.0


class ADRC:
    """自抗扰（PI-ADRC）：三阶 ESO（x, v, 总扰动）+ 误差积分 + PD + 破静摩擦 nudge。

    关键处理（针对静摩擦死区 + 60Hz±2mm 测量）：
    - 测量预滤波（meas_alpha=0.6），降低 ESO 对量测噪声的放大；
    - 目标切换时重置 z3/积分，避免上一段的“扰动记忆”抵消新控制量；
    - 位置停滞检测（滤波位置 stall_dt 内变化 < stall_dx）触发持续 nudge，
      nudge 期间冻结 z3 积分，防止 ESO 把破死区偏置当扰动吃掉。
    """

    def __init__(self, params, wo=7.0, kp=11.0, kd=7.0, ki=4.0, b=None,
                 meas_alpha=0.6, stick_deg=3.0, stall_dt=0.25, stall_dx=0.006,
                 stick_deadband=0.004, nudge_max=0.03, int_limit=0.3,
                 theta_limit=np.radians(10)):
        self.params = params
        self.Ts = 1.0 / params.fs
        self.wo = float(wo)
        self.kp = float(kp)
        self.kd = float(kd)
        self.ki = float(ki)
        self.b = K_ROLL * params.g if b is None else float(b)
        self.meas_alpha = meas_alpha
        self.stick = np.radians(stick_deg)
        self.stall_dt = stall_dt
        self.stall_dx = stall_dx
        self.stick_deadband = stick_deadband
        self.nudge_max = nudge_max
        self.int_limit = int_limit
        self.theta_limit = theta_limit
        self.l1 = 3 * wo
        self.l2 = 3 * wo * wo
        self.l3 = wo ** 3
        self.reset()

    def reset(self):
        self.z1 = 0.0
        self.z2 = 0.0
        self.z3 = 0.0
        self.u = 0.0
        self.yf = 0.0
        self.err_int = 0.0
        self.zslow = 0.0
        self.stall_t = 0.0
        self.nudge_t = 0.0
        self._tg = None

    def step(self, dt, y, target, a_car_meas=None):
        if self._tg is not None and target != self._tg:
            # 目标切换：重置扰动记忆与积分
            self.z3 = 0.0
            self.err_int = 0.0
            self.stall_t = 0.0
        self._tg = target
        self.yf = self.meas_alpha * self.yf + (1 - self.meas_alpha) * y
        y = self.yf
        e_obs = y - self.z1
        err = target - self.z1
        if self.nudge_t > 0:
            # nudge：冻结 z3，正常跟踪 z1/z2
            self.z1 += dt * (self.z2 + self.l1 * e_obs)
            self.z2 += dt * (self.l2 * e_obs + self.b * self.u)
        else:
            self.z1 += dt * (self.z2 + self.l1 * e_obs)
            self.z2 += dt * (self.z3 + self.l2 * e_obs + self.b * self.u)
            self.z3 += dt * (self.l3 * e_obs)
        self.err_int = np.clip(self.err_int + self.ki * err * dt,
                               -self.int_limit, self.int_limit)
        u0 = self.kp * err + self.err_int - self.kd * self.z2
        u = (u0 - self.z3) / self.b
        # 位置停滞检测（抗噪声）：滤波位置 stall_dt 内变化 < stall_dx
        self.zslow = 0.9 * self.zslow + 0.1 * y
        if abs(y - self.zslow) > self.stall_dx:
            self.stall_t = 0.0
        else:
            self.stall_t += dt
        nudging = (self.stall_t > self.stall_dt
                   and self.stick_deadband < abs(err) < self.nudge_max)
        if nudging:
            self.nudge_t = 0.05
            u = self.stick * np.sign(err)
        self.nudge_t = max(0.0, self.nudge_t - dt)
        self.u = float(np.clip(u, -self.theta_limit, self.theta_limit))
        return self.u
