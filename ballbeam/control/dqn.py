import numpy as np


class MLP:
    """Pure-numpy 2-layer MLP (ReLU hidden) with Adam update."""

    def __init__(self, n_in, n_out, hidden=32, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden), (hidden, n_out))
        self.b2 = np.zeros(n_out)
        self.m = {}
        self.v = {}
        for name, g in (("W1", self.W1), ("b1", self.b1),
                        ("W2", self.W2), ("b2", self.b2)):
            self.m[name] = np.zeros_like(g)
            self.v[name] = np.zeros_like(g)
        self._t = 0

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        h = np.maximum(0.0, x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    def _adam(self, name, grad, lr, eps=1e-8, beta1=0.9, beta2=0.999):
        self._t += 1
        g = np.asarray(grad)
        self.m[name] = beta1 * self.m[name] + (1 - beta1) * g
        self.v[name] = beta2 * self.v[name] + (1 - beta2) * g * g
        mhat = self.m[name] / (1 - beta1 ** self._t)
        vhat = self.v[name] / (1 - beta2 ** self._t)
        param = getattr(self, name)
        param -= lr * mhat / (np.sqrt(vhat) + eps)

    def train_step(self, xb, yb, lr):
        xb = np.asarray(xb, dtype=float)
        yb = np.asarray(yb, dtype=float)
        h = np.maximum(0.0, xb @ self.W1 + self.b1)
        pred = h @ self.W2 + self.b2
        dl = (pred - yb) / len(xb)
        self._adam("W2", h.T @ dl, lr)
        self._adam("b2", dl.sum(0), lr)
        dh = dl @ self.W2.T
        back = dh * (h > 0)
        self._adam("W1", xb.T @ back, lr)
        self._adam("b1", back.sum(0), lr)
        return float(np.mean((pred - yb) ** 2))


class ReplayBuffer:
    """Fixed-capacity experience replay."""

    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.buf = []
        self.pos = 0

    def push(self, s, a, r, s2, done):
        if len(self.buf) < self.capacity:
            self.buf.append(None)
        self.buf[self.pos] = (np.asarray(s, dtype=float), int(a), float(r),
                              np.asarray(s2, dtype=float), bool(done))
        self.pos = (self.pos + 1) % self.capacity

    def __len__(self):
        return len(self.buf)

    def sample(self, batch):
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(self.buf), size=batch)
        s = np.stack([self.buf[i][0] for i in idx])
        a = np.array([self.buf[i][1] for i in idx])
        r = np.array([self.buf[i][2] for i in idx])
        s2 = np.stack([self.buf[i][3] for i in idx])
        d = np.array([self.buf[i][4] for i in idx])
        return s, a, r, s2, d


class DQNAgent:
    """DQN with epsilon-greedy, target network and soft update (pure numpy)."""

    def __init__(self, state_dim, n_actions, hidden=32, lr=1e-3, gamma=0.95,
                 eps=0.3, seed=0, tau=0.01):
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.tau = float(tau)
        self.online = MLP(state_dim, n_actions, hidden=hidden, seed=seed)
        self.target = MLP(state_dim, n_actions, hidden=hidden, seed=seed + 1)
        self._sync_target(1.0)
        self.rng = np.random.default_rng(seed + 2)

    def _sync_target(self, tau):
        for name in ("W1", "b1", "W2", "b2"):
            setattr(self.target, name,
                    tau * getattr(self.online, name)
                    + (1 - tau) * getattr(self.target, name))

    def act(self, s, eps=None):
        eps = self.eps if eps is None else eps
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        q = self.online.forward(np.asarray(s, dtype=float))
        return int(np.argmax(q))

    def learn(self, batch):
        s, a, r, s2, d = batch
        q_next = self.target.forward(s2).max(axis=1)
        y = r + self.gamma * q_next * (1.0 - d)
        yb = self.online.forward(s)
        yb[np.arange(len(a)), a] = y
        self.online.train_step(s, yb, self.lr)
        self._sync_target(self.tau)

# ---- 9 档离散动作表（-10deg .. +10deg），DQNController 与训练环境共用 ----
THETA_MAX = np.radians(10.0)
ACTIONS = np.linspace(-THETA_MAX, THETA_MAX, 9)


class DQNController:
    """把训练好的 DQNAgent 包装成 run_scenario 控制器接口（60Hz）。

    状态与 DQNEnv.state 一致: [x/0.1, v_est/0.5, theta_est/0.17, target/0.1]；
    v / theta 用一阶滤波估计（实车上可由 IMU / 编码器 / 位置差分获得）。
    """

    def __init__(self, agent, actions=None):
        self.agent = agent
        self.actions = ACTIONS if actions is None else np.asarray(actions)
        self.reset()

    def reset(self):
        self.z_prev = 0.0
        self.v_est = 0.0
        self.theta_est = 0.0

    def step(self, dt, z, target, a_car_meas=None):
        self.v_est = 0.3 * self.v_est + 0.7 * (z - self.z_prev) / max(dt, 1e-9)
        self.z_prev = z
        s = np.array([z / 0.1, self.v_est / 0.5,
                      self.theta_est / 0.17, target / 0.1])
        a = self.agent.act(s, eps=0.0)
        self.theta_est = float(self.actions[a])
        return self.theta_est