import numpy as np
from scipy.linalg import solve_discrete_are, expm

K_ROLL = 5.0 / 7.0

DEFAULT_Q = np.diag([2000.0, 20.0, 80.0, 2.0, 400.0])
DEFAULT_R = np.array([[0.3]])
DEFAULT_QW = np.diag([1e-10, 1e-6, 1e-8, 1e-8])
DEFAULT_RV = np.array([[4e-6]])


def linear_model(params):
    b = K_ROLL * params.g
    tau = params.tau_m
    kp_a = 1.0 / tau ** 2
    kd_a = 2.0 / tau
    A = np.array([[0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, b, 0.0],
                  [0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, -kp_a, -kd_a]])
    B = np.array([[0.0], [0.0], [0.0], [kp_a]])
    C = np.array([[1.0, 0.0, 0.0, 0.0]])
    Ts = 1.0 / params.fs
    M = expm(np.block([[A, B], [np.zeros((1, 4)), 0.0]]) * Ts)
    Ad = M[:4, :4]
    Bd = M[:4, 4:]
    return Ad, Bd, C


def design_lqi(params, Q=None, R=None):
    Ad, Bd, _ = linear_model(params)
    Ts = 1.0 / params.fs
    Aa = np.zeros((5, 5))
    Aa[:4, :4] = Ad
    Aa[4, 0] = -Ts
    Aa[4, 4] = 1.0
    Ba = np.zeros((5, 1))
    Ba[:4, 0] = Bd.ravel()
    Q = DEFAULT_Q if Q is None else Q
    R = DEFAULT_R if R is None else R
    P = solve_discrete_are(Aa, Ba, Q, R)
    K = np.linalg.solve(Ba.T @ P @ Ba + R, Ba.T @ P @ Aa)
    return K.ravel()


def kalman_gain(params, Qw=None, Rv=None):
    Ad, _, C = linear_model(params)
    Qw = DEFAULT_QW if Qw is None else Qw
    Rv = DEFAULT_RV if Rv is None else Rv
    P = solve_discrete_are(Ad.T, C.T, Qw, Rv)
    return (P @ C.T @ np.linalg.inv(C @ P @ C.T + Rv)).ravel()


class LQIController:
    """LQI + 稳态卡尔曼 + 1 帧延迟补偿 + 破静摩擦 nudge + 前馈期间积分冻结。"""

    def __init__(self, params, Q=None, R=None, Qw=None, Rv=None,
                 vel_alpha=0.3, stick_deg=2.0, stall_dt=0.25,
                 stall_dx=0.006, stick_deadband=0.004, nudge_dur=0.25,
                 ff_freezes_int=True, ff_th=0.1,
                 theta_limit=np.radians(10)):
        self.params = params
        self.Ts = 1.0 / params.fs
        self.Ad, self.Bd, self.C = linear_model(params)
        self.K = design_lqi(params, Q, R)
        self.L = kalman_gain(params, Qw, Rv)
        self.vel_alpha = vel_alpha
        self.stick = np.radians(stick_deg)
        self.stall_dt = stall_dt
        self.stall_dx = stall_dx
        self.stick_deadband = stick_deadband
        self.nudge_dur = nudge_dur
        self.ff_freezes_int = ff_freezes_int
        self.ff_th = ff_th
        self.theta_limit = theta_limit
        self.reset()

    def reset(self):
        self.xhat = np.zeros(4)
        self.vf = 0.0
        self.zint = 0.0
        self.ulast = 0.0
        self.zslow = 0.0
        self.stall_t = 0.0
        self.nudge_t = 0.0

    def step(self, dt, z, target, a_car_meas=None):
        innov = z - self.xhat[0]
        self.xhat = self.xhat + self.L * innov
        self.xhat = self.Ad @ self.xhat + self.Bd.ravel() * self.ulast
        self.vf = self.vel_alpha * self.vf + (1 - self.vel_alpha) * self.xhat[1]
        e = self.xhat[0] - target
        # 前馈（IMU 加速度）工作期间冻结积分，防 windup
        if not (self.ff_freezes_int and a_car_meas is not None and abs(a_car_meas) > self.ff_th):
            self.zint = np.clip(self.zint + self.Ts * (-e), -0.15, 0.15)
        u = -float(self.K[0] * (self.xhat[0] - target)
                   + self.K[1] * self.vf
                   + self.K[2] * self.xhat[2]
                   + self.K[3] * self.xhat[3]) - self.K[4] * self.zint
        self.zslow = 0.9 * self.zslow + 0.1 * z
        if abs(z - self.zslow) > self.stall_dx:
            self.stall_t = 0.0
        else:
            self.stall_t += dt
        if self.stall_t > self.stall_dt and abs(e) > self.stick_deadband:
            self.nudge_t = self.nudge_dur
        if self.nudge_t > 0.0:
            u += self.stick * np.sign(-e)
            self.nudge_t -= dt
        u = float(np.clip(u, -self.theta_limit, self.theta_limit))
        self.ulast = u
        return u
