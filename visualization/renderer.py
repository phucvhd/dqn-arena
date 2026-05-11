"""Pygame renderer for an :class:`environment.arena.Arena` instance.

Kept import-isolated from the rest of the package: validation scripts and the
Phase 3 training loop must never need pygame, so this module is only imported
by ``main.py``. Closing the pygame window cleanly returns ``False`` from
:meth:`Renderer.draw` so the caller can break out of its loop.
"""
from __future__ import annotations

import pygame

from environment.arena import Arena
from environment.config import GameConfig


_BG_COLOR = (24, 24, 32)
_GRID_COLOR = (40, 40, 52)
_WALL_COLOR = (90, 90, 100)
_FOOD_COLOR = (60, 200, 80)
_HUD_COLOR = (220, 220, 220)

_AGENT_COLORS = (
    (220,  80,  80),
    ( 80, 130, 220),
    (220, 200,  60),
    (180,  80, 220),
    ( 60, 220, 220),
    (240, 140,  60),
    (140, 220, 140),
    (240, 240, 240),
)


class Renderer:
    """Draws the Arena to a pygame window at ``config.render_fps``."""

    def __init__(self, config: GameConfig, caption: str = "Gu-Arena") -> None:
        self.config = config
        self.cell = config.cell_size
        pygame.init()
        self.window = pygame.display.set_mode(
            (
                config.grid_width * self.cell,
                config.grid_height * self.cell + config.hud_height,
            )
        )
        pygame.display.set_caption(caption)
        self.font = pygame.font.SysFont("monospace", 14)
        self.clock = pygame.time.Clock()

    def draw(self, arena: Arena) -> bool:
        """Draw one frame. Returns ``False`` if the user closed the window."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False

        cfg = self.config
        self.window.fill(_BG_COLOR)

        # Grid lines.
        for x in range(cfg.grid_width + 1):
            pygame.draw.line(
                self.window, _GRID_COLOR,
                (x * self.cell, 0),
                (x * self.cell, cfg.grid_height * self.cell),
            )
        for y in range(cfg.grid_height + 1):
            pygame.draw.line(
                self.window, _GRID_COLOR,
                (0, y * self.cell),
                (cfg.grid_width * self.cell, y * self.cell),
            )

        # Walls and food.
        for y in range(cfg.grid_height):
            for x in range(cfg.grid_width):
                rect = pygame.Rect(x * self.cell, y * self.cell, self.cell, self.cell)
                if arena.walls[y, x]:
                    pygame.draw.rect(self.window, _WALL_COLOR, rect)
                elif arena.food[y, x]:
                    pygame.draw.rect(self.window, _FOOD_COLOR, rect.inflate(-10, -10))

        # Agents.
        for i in range(cfg.n_agents):
            if not arena.alive[i]:
                continue
            y, x = int(arena.positions[i, 0]), int(arena.positions[i, 1])
            color = _AGENT_COLORS[i % len(_AGENT_COLORS)]
            center = (x * self.cell + self.cell // 2, y * self.cell + self.cell // 2)
            pygame.draw.circle(self.window, color, center, self.cell // 2 - 3)
            label = self.font.render(str(i), True, (0, 0, 0))
            self.window.blit(label, label.get_rect(center=center))

        # HUD strip.
        alive_count = int(arena.alive.sum())
        energies = " ".join(
            f"{i}:{int(arena.energies[i])}"
            for i in range(cfg.n_agents) if arena.alive[i]
        )
        hud_text = f"step {arena.step_count}  alive {alive_count}/{cfg.n_agents}  {energies}"
        surface = self.font.render(hud_text, True, _HUD_COLOR)
        self.window.blit(surface, (8, cfg.grid_height * self.cell + 8))

        pygame.display.flip()
        self.clock.tick(cfg.render_fps)
        return True

    def close(self) -> None:
        pygame.quit()
