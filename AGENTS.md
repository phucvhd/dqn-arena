# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Source of truth

`GU_ARENA_MASTER_PROMPT.md` is the authoritative spec — project philosophy, phase plan, architecture, full game mechanics (action space, energy system, observation, reward shaping), hyperparameters, and coding rules live there. Read it before doing any non-trivial work. AGENTS.md only summarizes; the master prompt wins where they conflict.

## Project

**Gu-Arena** — a Multi-Agent Reinforcement Learning sandbox: agents compete over scarce resources in a grid world until a single survivor remains. The design philosophy is **"Cổ Độc"** — no permanent equilibrium, no immortality, no permanent peace, resources always scarce. Every design decision must serve elimination of all but one agent.

The repository is currently a skeleton — `main.py` is empty, `src/` is empty. All code is yet to be written, following the phase plan below.

## Working with Steve

- **Language**: communicate in Vietnamese; code and comments in English.
- **Background**: strong in traditional ML and data engineering (Kafka, Spring Boot); new to Deep Learning. Explain DL concepts via ML / system-design analogies (e.g., DQN as regression on Q-values; replay buffer as an on-the-fly training dataset; epsilon-greedy as exploration regularization).
- **Hardware**: mid-range laptop. Neural-network code must auto-detect device: `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
- **Session opener**: at the start of a new session, ask which Phase we're on, what file/function is in progress, and whether there's a blocker — then code, no theorizing.

## Commands

Dependency + tooling is managed by **uv** (not pip / venv directly).

| Action | Command |
|--------|---------|
| Install / sync all deps (incl. dev) | `uv sync` |
| Add a runtime dep | `uv add <pkg>` |
| Add a dev dep (pytest, ruff, …) | `uv add --dev <pkg>` |
| Run the game with rendering | `uv run python main.py` |
| Run full test suite | `uv run pytest` |
| Run one test file | `uv run pytest tests/test_arena.py` |
| Run one test by name | `uv run pytest -k attack_kill` |
| Verbose with full traceback | `uv run pytest -vv --tb=long` |

`pyproject.toml` is canonical for deps; there is no `requirements.txt`. Validation lives in `tests/` as a pytest suite, not as one-off scripts.

## Phase-driven development

Work proceeds through six gated phases. Do not advance until the current phase's tests under `tests/` pass. Each phase lives on its own branch — use `feature/<name>` (git-flow style), e.g., `feature/init`, `feature/combat`, `feature/dqn`. Commit format: `[Phase N] short description`.

| Phase | Theme | Key deliverables |
|-------|-------|------------------|
| 1 | Foundation | `config.py`, `arena.py` (grid, step loop, Gym-style return), `base_agent.py`, `random_agent.py`, `renderer.py`, `main.py` |
| 2 | Combat | Attack + conflict resolution in `arena.py`, `reward.py`, CSV `logger.py` |
| 3 | Intelligence | `dqn_agent.py` (Linear 128→128→7), `replay_buffer.py`, `trainer.py`, `train.py` |
| 4 | Governance | Propose-rule action, `arbiter.py` (hard-constraint validator), dynamic config updates |
| 5 | Scenarios | `scenarios/` configs (Resource War, Dictator, Equal Start, Hunger Games), batch run scripts |
| 6 | Analysis | `report.py` (energy curves, action heatmaps, survival curves, rule-change timelines), markdown findings |

Full deliverables, hyperparameters, and validation criteria for each phase are in the master prompt.

## Architecture (planned)

```
gu_arena/
├── environment/   # arena.py, config.py, arbiter.py
├── agents/        # base_agent.py, random_agent.py, dqn_agent.py
├── training/      # replay_buffer.py, trainer.py, reward.py
├── visualization/ # renderer.py (pygame), logger.py
├── analysis/      # report.py
├── main.py        # gameplay entry point
└── train.py       # training entry point
```

**Tech stack**: numpy (grid/math), PyTorch (DQN), pygame (renderer), pandas + json (logging), matplotlib + seaborn (analysis), `@dataclass` (config).

**Hard contracts** that must hold across phases:
- `Arena.step(actions_dict)` returns `(observations, rewards, dones, info)` — Gym-like interface.
- Every game parameter lives in the `GameConfig` dataclass. No hard-coded magic numbers anywhere else.
- All agents inherit from `BaseAgent` (interface: `observe`, `act`, `learn`).
- Action resolution priority inside `step`: Attack → Eat → Move → Propose Rule.
- Grid stored as `numpy.int8` for memory.
- The Arbiter enforces hard constraints on rule proposals (e.g., `survival_tax ∈ [-5,-1]`, `food_spawn_rate ∈ [0.01, 0.2]`) — agents cannot vote themselves into immortality.

## Game spec quick reference

- **7 actions**: Move U/D/L/R (-1 energy), Eat (0), Attack (-5, deals -15), Propose Rule (-3, requires energy ≥ 150).
- **Energy**: start 100, survival tax -1/step, kill bonus +20, floor 0 = dead.
- **Observation**: 4-frame stack of (3 channels × 5×5 vision) + global vector (energy, position, agents alive, step progress), flattened for DQN input.
- **Reward shaping**: survive +1, eat +5, kill +10, rule change +3, die -10, attack miss -2, invalid -0.5.
- **DQN starting hyperparams**: lr 1e-4, batch 64, γ 0.99, ε 1.0→0.05 over 80% of rounds (decay 0.995), target update every 500 steps, buffer 50k, min-buffer 1k before learning starts.

## Coding rules

- Python 3.10+, type hints on every function signature.
- Google-style docstrings on every class and public method.
- snake_case, descriptive names (no `x`, `tmp`, `val`). Max line length 100.
- Imports ordered: stdlib → third-party → local, blank line between groups.
- No placeholders, no `# TODO`, no `...` in delivered code — it must run as-is.
- When delivering a file, follow it with the exact command to run its test/validation.
