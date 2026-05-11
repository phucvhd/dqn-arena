"""Phase 1 entry point: run one Gu-Arena episode with RandomAgents + pygame.

Usage::

    python main.py

The loop stops as soon as the Arena reports ``is_done()`` (one or zero
survivors, or ``max_steps`` reached) or the user closes the window.
"""
from __future__ import annotations

import time

from agents.random_agent import RandomAgent
from environment.arena import Arena
from environment.config import GameConfig
from visualization.renderer import Renderer


def main() -> None:
    config = GameConfig(seed=42)
    arena = Arena(config)
    agents = [
        RandomAgent(agent_id=i, seed=(config.seed + i) if config.seed is not None else None)
        for i in range(config.n_agents)
    ]
    renderer = Renderer(config)

    observations = arena._all_observations()
    running = True
    try:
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

            observations, _rewards, _dones, _info = arena.step(actions)

        # Hold the final frame briefly so the survivor is visible.
        if running:
            renderer.draw(arena)
            time.sleep(2.0)
    finally:
        renderer.close()

    survivors = [i for i in range(config.n_agents) if arena.alive[i]]
    print(
        f"Episode done. step={arena.step_count} "
        f"alive={len(survivors)} survivors={survivors}"
    )


if __name__ == "__main__":
    main()
