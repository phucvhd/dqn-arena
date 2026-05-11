"""Entry point: run one Gu-Arena round with RandomAgents + pygame.

Usage::

    uv run python main.py

The loop stops when the Arena reports ``is_done()`` (one or zero survivors,
or ``max_steps`` reached) or the user closes the window. Every step is
appended to ``logs/round.csv`` for Phase 6 analysis.
"""
from __future__ import annotations

import time
from pathlib import Path

from agents.random_agent import RandomAgent
from environment.arena import Arena
from environment.config import GameConfig
from visualization.logger import StepLogger
from visualization.renderer import Renderer


def main() -> None:
    config = GameConfig(seed=42)
    arena = Arena(config)
    agents = [
        RandomAgent(agent_id=i, seed=(config.seed + i) if config.seed is not None else None)
        for i in range(config.n_agents)
    ]
    renderer = Renderer(config)
    log_path = Path("logs/round.csv")

    observations = arena._all_observations()
    running = True
    try:
        with StepLogger(log_path) as logger:
            while running and not arena.is_done():
                running = renderer.draw(arena)
                if not running:
                    break

                actions: dict[int, int] = {}
                for agent in agents:
                    if not arena.alive[agent.agent_id]:
                        continue
                    obs = observations.get(agent.agent_id)
                    agent.observe(obs)
                    actions[agent.agent_id] = agent.act(obs)

                observations, rewards, _dones, _info = arena.step(actions)
                logger.log_step(arena, actions, rewards)

            if running:
                renderer.draw(arena)
                time.sleep(2.0)
    finally:
        renderer.close()

    survivors = [i for i in range(config.n_agents) if arena.alive[i]]
    print(
        f"Round done. step={arena.step_count} "
        f"alive={len(survivors)} survivors={survivors} log={log_path}"
    )


if __name__ == "__main__":
    main()
