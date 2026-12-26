import numpy as np
from ballbeam.control.dqn import MLP, ReplayBuffer, DQNAgent
from ballbeam.scenarios.dqn_train import train_dqn, evaluate_dqn


def test_replay_buffer_shapes():
    buf = ReplayBuffer(100)
    buf.push(np.zeros(4), 2, -0.1, np.ones(4), False)
    s, a, r, s2, d = buf.sample(1)
    assert s.shape == (1, 4) and a.shape == (1,) and r.shape == (1,)
    assert s2.shape == (1, 4) and d.shape == (1,)


def test_mlp_forward_shape():
    net = MLP(4, 9, hidden=16, seed=0)
    assert net.forward(np.zeros(4)).shape == (9,)


def test_dqn_training_reduces_error():
    agent, hist = train_dqn(episodes=60, steps=300, seed=0)
    early = np.mean(hist[:20])
    late = np.mean(hist[-20:])
    assert late < early
