"""Tests for the RandomAgent baseline."""
from agents.random_agent import RandomAgent


def test_act_returns_action_in_range():
    agent = RandomAgent(agent_id=0, seed=0)
    for _ in range(200):
        a = agent.act(None)
        assert 0 <= a < agent.n_actions


def test_learn_is_noop():
    agent = RandomAgent(agent_id=0, seed=0)
    assert agent.learn(None) is None
    assert agent.learn() is None


def test_seed_determinism():
    a1 = RandomAgent(agent_id=0, seed=7)
    a2 = RandomAgent(agent_id=0, seed=7)
    assert [a1.act(None) for _ in range(20)] == [a2.act(None) for _ in range(20)]
