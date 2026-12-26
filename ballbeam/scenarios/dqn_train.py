import numpy as np

from ..control.dqn import ACTIONS, DQNAgent, ReplayBuffer
from ..model.actuator import StepperServo
from ..model.ball_beam import BallBeam
from ..model.disturbances import BandLimitedNoise
from ..model.params import Params



class DQNEnv:
    """DQN 训练环境：BallBeam + StepperServo，60Hz 控制、1ms 物理、轻噪声。"""

    def __init__(self, seed=0, vib_sigma=0.01, meas_sigma=0.001):
        self.p = Params()
        self.vib = BandLimitedNoise(0.001, vib_sigma, 15.0, seed)
        self.rng = np.random.default_rng(seed + 5)
        self.meas_sigma = meas_sigma
        self.plant = BallBeam(self.p)
        self.servo = StepperServo(self.p.tau_m, self.p.omega_max, self.p.alpha_max)
        self.reset()

    def reset(self, x0=0.0, v0=0.0):
        self.plant.reset(x0, v0)
        self.servo.reset()
        self.t = 0.0
        return self.state()

    def _obs(self):
        return self.plant.x + self.rng.normal(0.0, self.meas_sigma)

    def state(self, target=0.05):
        return np.array([self._obs() / 0.1, self.plant.v / 0.5,
                         self.servo.theta / 0.17, target / 0.1])

    def step(self, theta_cmd, target, dt_ctrl=1.0 / 60.0):
        n_sub = int(round(dt_ctrl / 0.001))
        for _ in range(n_sub):
            a_d = self.vib.sample()
            self.servo.step(0.001, theta_cmd)
            self.plant.step(0.001, self.servo.theta, a_d)
        self.t += dt_ctrl
        e = self.plant.x - target
        r = -abs(e) - 0.1 * abs(theta_cmd)
        return self.state(target), r, False


def train_dqn(episodes=150, steps=400, seed=0, target=0.05, batch=64,
              buffer_cap=20000, eps_start=0.5, eps_end=0.05, lr=1e-3,
              gamma=0.95, hidden=32):
    """训练 DQN 到给定目标位置，返回 (agent, history)，history 为每集平均 |e|。"""
    agent = DQNAgent(4, len(ACTIONS), hidden=hidden, lr=lr, gamma=gamma,
                     eps=eps_start, seed=seed)
    buf = ReplayBuffer(buffer_cap)
    env = DQNEnv(seed=seed)
    history = []
    for ep in range(episodes):
        frac = ep / max(1, episodes - 1)
        eps = eps_start * (eps_end / eps_start) ** frac
        agent.eps = float(eps)
        s = env.reset(0.0, 0.0)
        ep_err = 0.0
        for _ in range(steps):
            a = agent.act(s, eps)
            cmd = ACTIONS[a]
            s2, r, done = env.step(cmd, target)
            buf.push(s, a, r, s2, done)
            if len(buf) >= batch:
                agent.learn(buf.sample(batch))
            ep_err += abs(env.plant.x - target)
            s = s2
        history.append(ep_err / steps)
    return agent, np.asarray(history)


def evaluate_dqn(agent, episodes=10, seed=1, target=0.05, steps=200):
    """用贪心策略评估 DQN，返回平均 |e|（m）。"""
    env = DQNEnv(seed=seed)
    errs = []
    for _ in range(episodes):
        s = env.reset(0.0, 0.0)
        ep = 0.0
        for _ in range(steps):
            a = agent.act(s, eps=0.0)
            s, _, _ = env.step(ACTIONS[a], target)
            ep += abs(env.plant.x - target)
        errs.append(ep / steps)
    return float(np.mean(errs))
