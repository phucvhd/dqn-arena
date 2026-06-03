# Gu-Arena

A Multi-Agent Reinforcement Learning sandbox where agents compete over scarce resources in a grid world until a single survivor remains. The design philosophy is **"Cổ Độc"** — no permanent equilibrium, no immortality, no permanent peace, resources always scarce. Every mechanic serves one goal: eliminate all but one agent.

---

## How to Run

### Prerequisites

This project uses [uv](https://github.com/astral-sh/uv) for dependency and environment management.

```bash
# Install all dependencies (including dev tools)
uv sync
```

### Watch a game (pygame renderer)

```bash
uv run python main.py
```

Spawns a pygame window showing 4 random agents competing on a 20×20 grid. Press **R** to start a new round, or close the window (X / ESC) to quit. Round logs are written to `logs/round_<YYYYMMDD>_<HHMMSS>_<NNN>.csv`.

### Train DQN agents (headless)

```bash
uv run python train.py                        # uses application.yaml
uv run python train.py --config my_run.yaml   # override config file
```

All hyperparameters are set in `application.yaml` — no CLI flags needed.

### Plot training curves

```bash
uv run python -m analysis.training_curves logs/training_metrics.csv
uv run python -m analysis.training_curves logs/training_metrics.csv --window 50 --out figs/run01.png
```

### Run tests

```bash
uv run pytest               # full suite
uv run pytest -k attack     # filter by name
uv run pytest -vv --tb=long # verbose with traceback
```

---

## Configuration

All game and training parameters live in `application.yaml`. Key sections:

| Section | Controls |
|---------|----------|
| `game` | Grid size, energy economy, vision, reward shaping, rendering |
| `training` | Learning rate, gamma, epsilon schedule, replay buffer, checkpointing |
| `run` | Number of rounds, checkpoint resume |

`application.yaml` maps 1-to-1 to the `GameConfig` and `TrainingConfig` dataclasses — edit the file, not the source.

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `numpy` | Grid storage (`int8`), agent state arrays, observation construction |
| `torch` | DQN policy and target networks, optimiser, tensor operations |
| `pygame` | Real-time grid renderer and UI |
| `pandas` | CSV round logging and training metrics |
| `matplotlib` | Training curve plots |
| `pyyaml` | Loading `application.yaml` config |
| `pytest` | Test suite (dev dependency) |

---

## Module Overview

### Entry Points

| File | Description |
|------|-------------|
| `main.py` | Runs the game loop with `RandomAgent`s and a pygame renderer. Logs each round to `logs/`. |
| `train.py` | Headless DQN training loop. Reads config from a YAML file, trains agents across many rounds, and saves checkpoints and metrics. |
| `application.yaml` | Single source of truth for all game and training hyperparameters. |

### `environment/`

| Module | Description |
|--------|-------------|
| `config.py` | `GameConfig` dataclass — every tunable game parameter. No magic numbers anywhere else in the codebase. |
| `arena.py` | The grid world. Implements `Arena.step(actions_dict)` returning `(observations, rewards, dones, info)`. Action priority: Attack → Eat → Move → Propose. Grid stored as `numpy.int8`. |
| `arbiter.py` | Hard-constraint validator for rule proposals. Ensures agents cannot propose parameters that break the game (e.g. zero survival tax, infinite vision). Accepted proposals are applied live to `GameConfig`. |
| `events.py` | `StepEvents` dataclass emitted by `Arena.step` each tick — decouples what happened (mechanics) from how much it scores (reward shaping). |

### `agents/`

| Module | Description |
|--------|-------------|
| `base_agent.py` | Abstract base class (`observe`, `act`, `learn`) that every agent must implement. |
| `random_agent.py` | Uniform-random baseline. Picks a random action every step with no learning — used for smoke-testing the environment. |
| `dqn_agent.py` | Deep Q-Network agent. Two-layer MLP (128→128→7 actions) with a policy net and a frozen target net. Epsilon-greedy exploration with configurable decay schedule. |

### `training/`

| Module | Description |
|--------|-------------|
| `replay_buffer.py` | Ring-buffer storing the last N transitions as pre-allocated numpy arrays. Converts to torch tensors only at sample time. Breaks temporal correlation so DQN training stays stable. |
| `reward.py` | `compute_rewards(events, config)` — single source of truth for the reward shaping matrix. Converts `StepEvents` into a per-agent `dict[int, float]`. |
| `trainer.py` | Orchestrates multi-round DQN training. Each agent owns independent weights, replay buffer, and epsilon schedule. Writes per-round metrics to CSV and saves checkpoints. |

### `visualization/`

| Module | Description |
|--------|-------------|
| `renderer.py` | Pygame renderer. Draws the grid, energy panel, step counter, and agent leaderboard. Returns `False` when the user closes the window so the caller can exit cleanly. |
| `logger.py` | Writes one CSV per round (`19` columns, one row per agent per step) plus a companion `.world.json` sidecar with food positions and rule-change events per step. |

### `analysis/`

| Module | Description |
|--------|-------------|
| `training_curves.py` | Reads the trainer's metrics CSV and produces four panels: cumulative returns, mean DQN loss, epsilon decay, and win counts per agent. |

### `tests/`

Pytest suite covering environment mechanics, agent contracts, reward shaping, replay buffer, DQN training, Arbiter validation, and end-to-end round integration.

---

## Game Mechanics (quick reference)

- **Grid**: 20×20, configurable. Food spawns randomly each step.
- **Agents**: 4 by default, each starting with 100 energy.
- **7 actions**: Move U/D/L/R (−1 energy), Eat (0), Attack (−5 cost, −15 to victim), Propose Rule (−3, requires ≥ 150 energy).
- **Survival tax**: −1 energy per step (escalates over time), floor 0 = dead.
- **Kill bonus**: +20 energy looted from a defeated opponent.
- **Observation**: 4-frame stack of a 3-channel 5×5 local view + a global vector (energy, position, alive count, step progress), flattened for DQN input.
- **Win condition**: last agent standing, or highest energy when `max_steps` is reached.
