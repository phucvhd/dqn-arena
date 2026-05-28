"""Entry point: run Gu-Arena rounds with RandomAgents + pygame.

Usage::

    uv run python main.py

The simulation steps until the Arena reports ``is_done()`` (one or zero
survivors, or ``max_steps`` reached). The pygame window then stays open
showing the final state — press ``R`` or click the **NEW ROUND (R)** button
to start another round, or close the window (X / ESC) to quit.

Logs land in ``logs/round_<YYYYMMDD>_<HHMMSS>_<NNN>.csv`` — one file per
round (the ``NNN`` index disambiguates restarts within the same second).
Phase 5 batch scripts and the Phase 6 analyzer can glob this directory to
process every round at once.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agents.random_agent import RandomAgent
from environment.arena import Arena
from environment.config import GameConfig
from visualization.logger import StepLogger
from visualization.renderer import Renderer


_LOG_DIR = Path("logs")


def _new_log_path(round_index: int) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return _LOG_DIR / f"round_{timestamp}_{round_index:03d}.csv"


def _spawn_agents(config: GameConfig) -> list[RandomAgent]:
    return [
        RandomAgent(agent_id=i, seed=(config.seed + i) if config.seed is not None else None)
        for i in range(config.n_agents)
    ]


def main() -> None:
    config = GameConfig(seed=42)
    arena = Arena(config)
    agents = _spawn_agents(config)
    renderer = Renderer(config)

    observations = arena._all_observations()
    round_index = 1
    log_path = _new_log_path(round_index)
    logger = StepLogger(log_path, log_path.stem)
    print(f"--- Round {round_index} start --- log={log_path}")

    final_printed = False
    running = True

    try:
        while running:
            done = arena.is_done()
            status = "PLAYING" if not done else "ROUND OVER"
            running = renderer.draw(arena, status=status)
            if not running:
                break

            if renderer.consume_restart():
                round_index += 1
                arena.reset()
                agents = _spawn_agents(config)
                logger.close()
                log_path = _new_log_path(round_index)
                logger = StepLogger(log_path, log_path.stem)
                observations = arena._all_observations()
                final_printed = False
                print(f"--- Round {round_index} start --- log={log_path}")
                continue

            if done:
                if not final_printed:
                    survivors = [i for i in range(config.n_agents) if arena.alive[i]]
                    print(
                        f"Round {round_index} done. step={arena.step_count} "
                        f"alive={len(survivors)} survivors={survivors} log={log_path}"
                    )
                    final_printed = True
                    logger.close()
                continue

            actions: dict[int, int] = {}
            for agent in agents:
                if not arena.alive[agent.agent_id]:
                    continue
                obs = observations.get(agent.agent_id)
                agent.observe(obs)
                actions[agent.agent_id] = agent.act(obs)

            observations, rewards, _dones, info = arena.step(actions)
            logger.log_step(arena, actions, rewards, info)
    finally:
        logger.close()
        renderer.close()


if __name__ == "__main__":
    main()
