"""Unit tests for the DQNAgent (Phase 3)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from agents.dqn_agent import DQNAgent, QNetwork
from training.replay_buffer import ReplayBuffer


OBS_DIM = 309
N_ACTIONS = 7


@pytest.fixture
def agent() -> DQNAgent:
    return DQNAgent(
        agent_id=0,
        observation_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        device="cpu",
        seed=0,
    )


def test_qnetwork_forward_shape():
    net = QNetwork(OBS_DIM, N_ACTIONS)
    batch = torch.randn(32, OBS_DIM)
    out = net(batch)
    assert out.shape == (32, N_ACTIONS)


def test_act_returns_action_in_range(agent: DQNAgent):
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    for _ in range(50):
        a = agent.act(obs)
        assert 0 <= a < N_ACTIONS


def test_act_handles_dead_agent(agent: DQNAgent):
    # observation=None means the agent is dead; act must not crash.
    a = agent.act(None)
    assert isinstance(a, int)


def test_act_uses_argmax_when_epsilon_zero(agent: DQNAgent):
    agent.epsilon = 0.0
    obs = np.random.default_rng(0).standard_normal(OBS_DIM).astype(np.float32)
    # Deterministic argmax — same input, same answer.
    a1 = agent.act(obs)
    a2 = agent.act(obs)
    assert a1 == a2
    assert 0 <= a1 < N_ACTIONS


def test_learn_returns_a_float_loss(agent: DQNAgent):
    buf = ReplayBuffer(capacity=200, observation_dim=OBS_DIM, seed=1)
    rng = np.random.default_rng(2)
    for _ in range(128):
        s = rng.standard_normal(OBS_DIM).astype(np.float32)
        ns = rng.standard_normal(OBS_DIM).astype(np.float32)
        buf.push(s, action=int(rng.integers(0, N_ACTIONS)), reward=float(rng.normal()),
                 next_state=ns, done=False)

    loss = agent.learn(buf.sample(64))
    assert isinstance(loss, float)
    assert loss >= 0.0


def test_learn_none_is_noop(agent: DQNAgent):
    assert agent.learn(None) is None


def test_update_target_syncs_weights(agent: DQNAgent):
    # Perturb policy weights, sync, then check target matches policy bit-for-bit.
    with torch.no_grad():
        for p in agent.policy_net.parameters():
            p.add_(torch.randn_like(p))
    agent.update_target()
    for p, t in zip(agent.policy_net.parameters(), agent.target_net.parameters()):
        assert torch.equal(p, t)


def test_epsilon_decay_floors_at_min(agent: DQNAgent):
    agent.epsilon = 0.5
    agent.epsilon_min = 0.1
    for _ in range(200):
        agent.decay_epsilon(0.5)
    assert agent.epsilon == pytest.approx(0.1)


def test_save_and_load_roundtrip(agent: DQNAgent, tmp_path):
    # Train for one step so weights are non-trivial.
    buf = ReplayBuffer(capacity=200, observation_dim=OBS_DIM, seed=7)
    rng = np.random.default_rng(8)
    for _ in range(64):
        s = rng.standard_normal(OBS_DIM).astype(np.float32)
        ns = rng.standard_normal(OBS_DIM).astype(np.float32)
        buf.push(s, 0, 1.0, ns, False)
    agent.learn(buf.sample(64))
    agent.epsilon = 0.42

    ckpt = tmp_path / "dqn0.pt"
    agent.save(ckpt)

    fresh = DQNAgent(agent_id=0, observation_dim=OBS_DIM, n_actions=N_ACTIONS, device="cpu", seed=99)
    assert fresh.epsilon != agent.epsilon
    fresh.load(ckpt)
    assert fresh.epsilon == pytest.approx(0.42)
    for p, q in zip(agent.policy_net.parameters(), fresh.policy_net.parameters()):
        assert torch.equal(p, q)
