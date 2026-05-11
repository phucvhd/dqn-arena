"""Pygame renderer for an :class:`environment.arena.Arena` instance.

Aesthetic borrowed from ``ui-template.png``: deep-dark background, hot-pink
accent, card-style panels with rounded borders, bold uppercase labels. The
grid sits in a pink-ringed card (the "vinyl"), the side panel reports round
state in big numerals + a thin progress bar, and the footer shows a
leaderboard of agents sorted by energy.

Kept import-isolated from the rest of the package: validation scripts and the
Phase 3 training loop must never need pygame, so this module is only imported
by ``main.py``. :meth:`Renderer.draw` returns ``False`` once the user closes
the window (X button or ESC) so the caller can break its loop. The renderer
itself never tears the window down on round end — that's the caller's choice.
"""
from __future__ import annotations

import pygame

from environment.arena import Arena
from environment.config import GameConfig


# ---- palette ----------------------------------------------------------------
_BG          = ( 24,  24,  32)
_PANEL       = ( 31,  31,  40)
_PANEL_DEEP  = ( 16,  16,  22)
_BORDER      = (255,  61,  90)   # hot pink accent
_BORDER_DIM  = ( 88,  30,  45)
_DIVIDER     = ( 50,  50,  60)
_TEXT        = (244, 244, 246)
_TEXT_DIM    = (160, 160, 170)
_TEXT_MUTED  = ( 96,  96, 110)
_GRID_LINE   = ( 38,  38,  50)
_WALL        = ( 74,  74,  86)
_FOOD        = (127, 235, 109)   # mint green — "scarce resource"

_AGENT_COLORS = (
    ( 79, 217, 244),   # cyan
    (157,  94, 230),   # purple
    (255, 169,  77),   # orange
    ( 45, 196, 160),   # teal
    (247, 208,  74),   # yellow
    (230, 108,  77),   # red-orange
    (244, 124, 200),   # light pink
    (200, 200, 220),   # silver
)

_CARD_RADIUS = 14
_BORDER_W = 2


class Renderer:
    """Draws the Arena. Construct once, call :meth:`draw` every tick."""

    def __init__(self, config: GameConfig, caption: str = "GU·ARENA") -> None:
        self.config = config
        self.cell = config.cell_size
        margin = config.margin

        grid_w = config.grid_width * self.cell
        grid_h = config.grid_height * self.cell
        win_w = grid_w + config.panel_width + margin * 3
        win_h = config.header_height + grid_h + config.footer_height + margin * 4

        pygame.init()
        self.window = pygame.display.set_mode((win_w, win_h))
        pygame.display.set_caption(caption)
        self.clock = pygame.time.Clock()
        self.is_open = True
        self._restart_requested = False
        # Set by :meth:`_draw_restart_button` on every frame so the event loop
        # can hit-test mouse clicks against the current button location.
        self._restart_btn_rect: pygame.Rect | None = None

        # Fonts: stack of common families so SDL picks the first installed one.
        self._f_title    = pygame.font.SysFont("arialblack,helvetica neue,arial", 30, bold=True)
        self._f_subtitle = pygame.font.SysFont("arial,helvetica", 13, bold=True)
        self._f_label    = pygame.font.SysFont("arial,helvetica", 11, bold=True)
        self._f_body     = pygame.font.SysFont("arial,helvetica", 14)
        self._f_big      = pygame.font.SysFont("arialblack,helvetica neue,arial", 44, bold=True)
        self._f_medium   = pygame.font.SysFont("arialblack,helvetica neue,arial", 22, bold=True)
        self._f_mono     = pygame.font.SysFont("menlo,monaco,monospace", 11)
        self._f_chip     = pygame.font.SysFont("arial,helvetica", 11, bold=True)

        # Layout rectangles, computed once.
        self._grid_rect = pygame.Rect(
            margin, config.header_height + margin, grid_w, grid_h
        )
        self._panel_rect = pygame.Rect(
            margin * 2 + grid_w,
            config.header_height + margin,
            config.panel_width,
            grid_h,
        )
        self._header_rect = pygame.Rect(
            margin, margin, win_w - 2 * margin, config.header_height - margin
        )
        self._footer_rect = pygame.Rect(
            margin,
            config.header_height + grid_h + margin * 2,
            win_w - 2 * margin,
            config.footer_height - margin,
        )

    # ------------------------------------------------------------------ public
    def draw(self, arena: Arena, status: str = "PLAYING") -> bool:
        """Render one frame. Returns ``False`` once the user closes the window.

        ``status`` is shown in the header pill. Pass ``"ROUND OVER"`` (or any
        non-``"PLAYING"`` string) to render the post-round screen — the
        renderer doesn't manage round state itself.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.is_open = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.is_open = False
                elif event.key == pygame.K_r:
                    self._restart_requested = True
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self._restart_btn_rect is not None and self._restart_btn_rect.collidepoint(event.pos):
                    self._restart_requested = True
        if not self.is_open:
            return False

        self.window.fill(_BG)
        self._draw_header(arena, status)
        self._draw_grid(arena)
        self._draw_side_panel(arena, status)
        self._draw_leaderboard(arena)

        pygame.display.flip()
        self.clock.tick(self.config.render_fps)
        return self.is_open

    def close(self) -> None:
        pygame.quit()
        self.is_open = False

    def consume_restart(self) -> bool:
        """Return ``True`` once if the user asked to restart since the last call.

        Resets the latch so the caller never sees the same request twice.
        """
        if self._restart_requested:
            self._restart_requested = False
            return True
        return False

    # ----------------------------------------------------------- draw helpers
    def _text(
        self,
        text: str,
        font: pygame.font.Font,
        color: tuple[int, int, int],
        pos: tuple[int, int],
        anchor: str = "topleft",
    ) -> pygame.Rect:
        surface = font.render(text, True, color)
        rect = surface.get_rect()
        setattr(rect, anchor, pos)
        self.window.blit(surface, rect)
        return rect

    def _pill(
        self,
        text: str,
        font: pygame.font.Font,
        fg: tuple[int, int, int],
        bg: tuple[int, int, int],
        center: tuple[int, int],
        pad_x: int = 14,
        pad_y: int = 6,
    ) -> pygame.Rect:
        surface = font.render(text, True, fg)
        w = surface.get_width() + pad_x * 2
        h = surface.get_height() + pad_y * 2
        rect = pygame.Rect(0, 0, w, h)
        rect.center = center
        pygame.draw.rect(self.window, bg, rect, border_radius=h // 2)
        self.window.blit(surface, surface.get_rect(center=center))
        return rect

    def _card(
        self,
        rect: pygame.Rect,
        fill: tuple[int, int, int] = _PANEL,
        border: tuple[int, int, int] = _BORDER,
        border_w: int = _BORDER_W,
        radius: int = _CARD_RADIUS,
    ) -> None:
        pygame.draw.rect(self.window, fill, rect, border_radius=radius)
        pygame.draw.rect(self.window, border, rect, width=border_w, border_radius=radius)

    # ------------------------------------------------------------ sub-regions
    def _draw_header(self, arena: Arena, status: str) -> None:
        h = self._header_rect
        # Title block, left. Vertically centred since the subtitle line was removed.
        title = self._f_title.render("GU·ARENA", True, _TEXT)
        title_rect = title.get_rect(midleft=(h.left, h.centery))
        self.window.blit(title, title_rect)

        # Status pill, right.
        pill_bg = _BORDER if status == "PLAYING" else _TEXT_MUTED
        self._pill(
            f"● {status}",
            self._f_chip, _TEXT, pill_bg,
            center=(h.right - 70, h.centery),
            pad_x=16, pad_y=7,
        )

    def _draw_grid(self, arena: Arena) -> None:
        cfg = self.config
        rect = self._grid_rect

        # Pink halo around the grid card (vinyl ring).
        halo = rect.inflate(14, 14)
        pygame.draw.rect(self.window, _BORDER_DIM, halo, border_radius=_CARD_RADIUS, width=2)
        pygame.draw.rect(self.window, _BORDER, rect.inflate(6, 6), border_radius=_CARD_RADIUS, width=2)
        pygame.draw.rect(self.window, _PANEL_DEEP, rect)

        # Grid lines.
        for col in range(cfg.grid_width + 1):
            x = rect.left + col * self.cell
            pygame.draw.line(self.window, _GRID_LINE, (x, rect.top), (x, rect.bottom))
        for row in range(cfg.grid_height + 1):
            y = rect.top + row * self.cell
            pygame.draw.line(self.window, _GRID_LINE, (rect.left, y), (rect.right, y))

        # Walls + food.
        for row in range(cfg.grid_height):
            for col in range(cfg.grid_width):
                if arena.walls[row, col]:
                    cell_rect = pygame.Rect(
                        rect.left + col * self.cell + 2,
                        rect.top + row * self.cell + 2,
                        self.cell - 4, self.cell - 4,
                    )
                    pygame.draw.rect(self.window, _WALL, cell_rect, border_radius=4)
                elif arena.food[row, col]:
                    cx = rect.left + col * self.cell + self.cell // 2
                    cy = rect.top + row * self.cell + self.cell // 2
                    pygame.draw.circle(self.window, _FOOD, (cx, cy), max(3, self.cell // 4))

        # Agents.
        for i in range(cfg.n_agents):
            if not arena.alive[i]:
                continue
            y = int(arena.positions[i, 0])
            x = int(arena.positions[i, 1])
            cx = rect.left + x * self.cell + self.cell // 2
            cy = rect.top + y * self.cell + self.cell // 2
            color = _AGENT_COLORS[i % len(_AGENT_COLORS)]
            r = max(5, self.cell // 2 - 3)
            pygame.draw.circle(self.window, color, (cx, cy), r + 2, width=2)
            pygame.draw.circle(self.window, color, (cx, cy), r)
            label = self._f_label.render(str(i), True, _PANEL_DEEP)
            self.window.blit(label, label.get_rect(center=(cx, cy)))

    def _draw_side_panel(self, arena: Arena, status: str) -> None:
        cfg = self.config
        rect = self._panel_rect
        self._card(rect)

        pad = 18
        x = rect.left + pad
        y = rect.top + pad

        # Meta line.
        self._text("ROUND", self._f_label, _TEXT_DIM, (x, y))
        y += 16
        seed_txt = f"SEED {cfg.seed}  •  {cfg.n_agents} AGENTS  •  {cfg.grid_width}×{cfg.grid_height}"
        self._text(seed_txt, self._f_mono, _TEXT_DIM, (x, y))
        y += 26

        # Big step counter + MAX on the right.
        self._text("STEP", self._f_label, _BORDER, (x, y))
        y += 18
        self._text(f"{arena.step_count:04d}", self._f_big, _TEXT, (x, y))
        self._text(
            f"MAX {cfg.max_steps}",
            self._f_mono, _TEXT_DIM,
            (rect.right - pad, y + 24),
            anchor="topright",
        )
        y += 58

        # Progress bar.
        bar_w = rect.width - pad * 2
        bar_h = 6
        bar_bg = pygame.Rect(x, y, bar_w, bar_h)
        pygame.draw.rect(self.window, _PANEL_DEEP, bar_bg, border_radius=bar_h // 2)
        ratio = min(1.0, arena.step_count / max(1, cfg.max_steps))
        if ratio > 0:
            bar_fg = pygame.Rect(x, y, int(bar_w * ratio), bar_h)
            pygame.draw.rect(self.window, _BORDER, bar_fg, border_radius=bar_h // 2)
        y += bar_h + 22

        # Divider.
        pygame.draw.line(self.window, _DIVIDER, (x, y), (rect.right - pad, y))
        y += 18

        # Stat rows.
        alive = int(arena.alive.sum())
        food_on_map = int(arena.food.sum())
        rows = [
            ("AGENTS ALIVE", f"{alive}/{cfg.n_agents}", _TEXT),
            ("FOOD ON GRID", str(food_on_map),         _FOOD),
            ("STEP / MAX",  f"{int(ratio * 100)}%",    _BORDER),
        ]
        for label, value, color in rows:
            self._text(label, self._f_label, _TEXT_DIM, (x, y + 4))
            self._text(value, self._f_medium, color, (rect.right - pad, y), anchor="topright")
            y += 30

        # Footer of side panel: status pill (winner banner if round over),
        # then a restart button just below it.
        status_y = rect.bottom - 78
        if status == "PLAYING":
            self._pill(
                "● ROUND IN PROGRESS",
                self._f_chip, _TEXT, _BORDER,
                center=(rect.centerx, status_y),
                pad_x=18, pad_y=8,
            )
        else:
            survivors = [i for i in range(cfg.n_agents) if arena.alive[i]]
            if len(survivors) == 1:
                color = _AGENT_COLORS[survivors[0] % len(_AGENT_COLORS)]
                self._pill(
                    f"WINNER  AGENT #{survivors[0]}",
                    self._f_chip, _PANEL_DEEP, color,
                    center=(rect.centerx, status_y),
                    pad_x=18, pad_y=8,
                )
            else:
                self._pill(
                    "NO SURVIVOR",
                    self._f_chip, _TEXT, _TEXT_MUTED,
                    center=(rect.centerx, status_y),
                    pad_x=18, pad_y=8,
                )

        self._draw_restart_button(highlight=(status != "PLAYING"))

    def _draw_restart_button(self, highlight: bool) -> None:
        """Draw the "▶ NEW ROUND (R)" button at the bottom of the side panel.

        ``highlight=True`` (round just ended) fills the button with the accent
        colour so it grabs attention; otherwise the button keeps a subtle
        outlined look that lights up on hover.
        """
        rect = self._panel_rect
        btn_w, btn_h = 200, 36
        btn_rect = pygame.Rect(0, 0, btn_w, btn_h)
        btn_rect.center = (rect.centerx, rect.bottom - 28)
        self._restart_btn_rect = btn_rect

        mouse_pos = pygame.mouse.get_pos()
        hovered = btn_rect.collidepoint(mouse_pos)

        if highlight or hovered:
            fill_color = _BORDER
            text_color = _PANEL_DEEP
        else:
            fill_color = _PANEL_DEEP
            text_color = _TEXT

        pygame.draw.rect(self.window, fill_color, btn_rect, border_radius=btn_h // 2)
        pygame.draw.rect(self.window, _BORDER, btn_rect, width=2, border_radius=btn_h // 2)

        label = self._f_chip.render("NEW ROUND  (R)", True, text_color)
        self.window.blit(label, label.get_rect(center=btn_rect.center))

    def _draw_leaderboard(self, arena: Arena) -> None:
        cfg = self.config
        rect = self._footer_rect
        self._card(rect)

        pad = 16
        x = rect.left + pad
        y = rect.top + pad
        self._text("LEADERBOARD", self._f_label, _BORDER, (x, y))
        y += 22

        # Alive first (by energy desc), then dead (by death order via id).
        order = sorted(
            range(cfg.n_agents),
            key=lambda i: (-int(arena.alive[i]), -int(arena.energies[i]), i),
        )

        col_w = (rect.width - pad * 2) // max(1, cfg.n_agents)
        for rank, agent_id in enumerate(order, start=1):
            col_x = x + (rank - 1) * col_w
            color = _AGENT_COLORS[agent_id % len(_AGENT_COLORS)]
            alive = bool(arena.alive[agent_id])
            energy = int(arena.energies[agent_id])

            # Rank number, faded.
            self._text(f"{rank:02d}", self._f_label, _TEXT_DIM, (col_x, y))

            # Color dot + agent id.
            dot_color = color if alive else _TEXT_MUTED
            pygame.draw.circle(self.window, dot_color, (col_x + 28, y + 7), 6)
            self._text(
                f"#{agent_id}",
                self._f_label,
                _TEXT if alive else _TEXT_MUTED,
                (col_x + 42, y),
            )

            # Energy text (or DEAD chip).
            if alive:
                self._text(f"E {energy}", self._f_mono, _TEXT, (col_x, y + 22))
            else:
                self._text("DEAD", self._f_mono, _TEXT_MUTED, (col_x, y + 22))

            # Energy bar — scaled against 2× start_energy so a high-energy lead is visible.
            bar_w = col_w - 12
            bar_h = 4
            bar_bg = pygame.Rect(col_x, y + 44, bar_w, bar_h)
            pygame.draw.rect(self.window, _PANEL_DEEP, bar_bg, border_radius=bar_h // 2)
            if alive:
                full_scale = max(1, cfg.start_energy * 2)
                fill_ratio = max(0.0, min(1.0, energy / full_scale))
                if fill_ratio > 0:
                    bar_fg = pygame.Rect(col_x, y + 44, int(bar_w * fill_ratio), bar_h)
                    pygame.draw.rect(self.window, color, bar_fg, border_radius=bar_h // 2)
