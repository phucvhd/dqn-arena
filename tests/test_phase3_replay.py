"""Unit tests for the Phase 3 replay buffer."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from training.replay_buffer import ReplayBuffer, TransitionBatch


OBS_DIM = 309


def _fake_state(rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(OBS_DIM, dtype=np.float32)


def test_push_then_sample_returns_correct_shapes():
    buf = ReplayBuffer(capacity=1000, observation_dim=OBS_DIM, seed=0)
    rng = np.random.default_rng(1)
    for _ in range(100):
        buf.push(_fake_state(rng), action=3, reward=1.5, next_state=_fake_state(rng), done=False)

    assert len(buf) == 100
    batch = buf.sample(64)
    assert isinstance(batch, TransitionBatch)
    assert batch.states.shape == (64, OBS_DIM)
    assert batch.actions.shape == (64,)
    assert batch.rewards.shape == (64,)
    assert batch.next_states.shape == (64, OBS_DIM)
    assert batch.dones.shape == (64,)
    assert batch.states.dtype == torch.float32
    assert batch.actions.dtype == torch.int64
    assert batch.rewards.dtype == torch.float32
    assert batch.dones.dtype == torch.float32


def test_circular_overwrite_when_full():
    buf = ReplayBuffer(capacity=5, observation_dim=OBS_DIM, seed=0)
    rng = np.random.default_rng(2)
    # Push 12 transitions into a buffer of 5 — final state is the last 5.
    for k in range(12):
        buf.push(_fake_state(rng), action=k, reward=float(k), next_state=_fake_state(rng), done=False)

    assert len(buf) == 5
    # Cursor wrapped; last write index = 12 % 5 = 2. Stored actions cover
    # the most-recent 5 pushes: k in {7, 8, 9, 10, 11}. Sample everything
    # and assert the multiset matches.
    batch = buf.sample(5)
    actions_stored = set(batch.actions.cpu().tolist())
    assert actions_stored == {7, 8, 9, 10, 11}


def test_sample_requires_enough_filled():
    buf = ReplayBuffer(capacity=100, observation_dim=OBS_DIM, seed=0)
    rng = np.random.default_rng(3)
    for _ in range(10):
        buf.push(_fake_state(rng), action=0, reward=0.0, next_state=_fake_state(rng), done=False)
    with pytest.raises(ValueError):
        buf.sample(64)


def test_done_flag_round_trips_as_float():
    buf = ReplayBuffer(capacity=10, observation_dim=OBS_DIM, seed=0)
    rng = np.random.default_rng(4)
    for k in range(8):
        buf.push(
            _fake_state(rng),
            action=k,
            reward=0.0,
            next_state=_fake_state(rng),
            done=bool(k % 2),
        )
    batch = buf.sample(8)
    # Every sampled done flag must be exactly 0.0 or 1.0.
    flags = set(batch.dones.cpu().tolist())
    assert flags.issubset({0.0, 1.0})
    # And both values appear since half of our pushes were done=True.
    assert flags == {0.0, 1.0}


def test_invalid_shapes_rejected():
    buf = ReplayBuffer(capacity=10, observation_dim=OBS_DIM, seed=0)
    bad = np.zeros(OBS_DIM - 1, dtype=np.float32)
    good = np.zeros(OBS_DIM, dtype=np.float32)
    with pytest.raises(ValueError):
        buf.push(bad, 0, 0.0, good, False)
    with pytest.raises(ValueError):
        buf.push(good, 0, 0.0, bad, False)


def test_capacity_and_dim_must_be_positive():
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0, observation_dim=OBS_DIM)
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=10, observation_dim=0)
