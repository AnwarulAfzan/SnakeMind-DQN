"""Pygame renderer. Drawing only: it never changes the game state.

Pygame is imported here (not in game.py) so headless training never needs a
display or even the pygame package to be importable.
"""

from __future__ import annotations

import os
from typing import Any, Optional

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from snakemind.config import RenderConfig
from snakemind.environment.game import SnakeGame

# Colours (RGB)
BACKGROUND = (24, 26, 33)
GRID = (34, 37, 46)
PANEL = (17, 19, 24)
SNAKE_HEAD = (51, 140, 237)
SNAKE_BODY = (37, 125, 224)
SNAKE_BODY_DARK = (27, 100, 190)
FOOD = (236, 70, 71)
TEXT = (239, 239, 239)
TEXT_DIM = (156, 156, 156)
ACCENT = (0, 184, 148)


class PygameRenderer:
    def __init__(self, grid_width: int, grid_height: int, config: RenderConfig,
                 headless: bool = False, title: str = "SnakeMind-DQN") -> None:
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        self.config = config
        self.cell = config.cell_size
        self.board_w = grid_width * self.cell
        self.board_h = grid_height * self.cell
        self.width = self.board_w + config.panel_width
        self.height = max(self.board_h, 420)
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont("consolas", 18)
        self.font_small = pygame.font.SysFont("consolas", 14)
        self.font_big = pygame.font.SysFont("consolas", 34, bold=True)
        self.clock = pygame.time.Clock()
        self.fps = config.fps
        self.overlay: Optional[tuple[str, str]] = None   # (title, subtitle)

    def draw(self, game: SnakeGame, hud: dict[str, Any],
             return_array: bool = False) -> Optional[np.ndarray]:
        self.screen.fill(BACKGROUND)
        self._draw_grid(game)
        self._draw_food(game)
        self._draw_snake(game)
        self._draw_panel(hud)
        if self.overlay:
            self._draw_overlay(*self.overlay)
        pygame.display.flip()
        if return_array:
            return np.transpose(pygame.surfarray.array3d(self.screen), (1, 0, 2))
        if self.fps > 0:
            self.clock.tick(self.fps)
        return None

    def _rect(self, x: int, y: int, inset: int = 1) -> pygame.Rect:
        return pygame.Rect(x * self.cell + inset, y * self.cell + inset,
                           self.cell - 2 * inset, self.cell - 2 * inset)

    def _draw_grid(self, game: SnakeGame) -> None:
        for x in range(game.width + 1):
            pygame.draw.line(self.screen, GRID, (x * self.cell, 0), (x * self.cell, self.board_h))
        for y in range(game.height + 1):
            pygame.draw.line(self.screen, GRID, (0, y * self.cell), (self.board_w, y * self.cell))

    def _draw_food(self, game: SnakeGame) -> None:
        if game.food is not None:
            pygame.draw.rect(self.screen, FOOD, self._rect(*game.food, inset=3), border_radius=6)

    def _draw_snake(self, game: SnakeGame) -> None:
        for i, segment in enumerate(game.body):
            if i == 0:
                colour = SNAKE_HEAD
            else:
                colour = SNAKE_BODY if i % 2 else SNAKE_BODY_DARK
            pygame.draw.rect(self.screen, colour, self._rect(*segment), border_radius=4)

    def _draw_panel(self, hud: dict[str, Any]) -> None:
        panel = pygame.Rect(self.board_w, 0, self.config.panel_width, self.height)
        pygame.draw.rect(self.screen, PANEL, panel)
        x, y = self.board_w + 16, 16
        title = hud.get("_title", "SnakeMind-DQN")
        self.screen.blit(self.font.render(title, True, ACCENT), (x, y))
        y += 34
        for key, value in hud.items():
            if key.startswith("_"):
                continue
            if isinstance(value, float):
                value = f"{value:.4f}" if abs(value) < 10 else f"{value:.1f}"
            self.screen.blit(self.font_small.render(str(key), True, TEXT_DIM), (x, y))
            self.screen.blit(self.font.render(str(value), True, TEXT), (x, y + 15))
            y += 40
        series = hud.get("_series")
        if series and len(series) > 1:
            self._draw_sparkline(series, x, y + 4, self.config.panel_width - 32, 60)
        help_text = hud.get("_help")
        if help_text:
            lines = str(help_text).split("\n")
            base = self.height - 18 * len(lines) - 10
            for i, line in enumerate(lines):
                self.screen.blit(self.font_small.render(line, True, TEXT_DIM), (x, base + 18 * i))

    def _draw_sparkline(self, values: list[float], x: int, y: int, w: int, h: int) -> None:
        """Tiny line chart of recent episode scores (performance visualisation)."""
        recent = list(values)[-60:]
        top = max(max(recent), 1)
        pygame.draw.rect(self.screen, GRID, pygame.Rect(x, y, w, h), 1)
        self.screen.blit(self.font_small.render(f"recent scores (max {top})", True, TEXT_DIM), (x, y - 16))
        points = [(x + int(i * (w - 2) / (len(recent) - 1)) + 1,
                   y + h - 2 - int(v / top * (h - 4))) for i, v in enumerate(recent)]
        pygame.draw.lines(self.screen, ACCENT, False, points, 2)

    def _draw_overlay(self, title: str, subtitle: str) -> None:
        shade = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 170))
        self.screen.blit(shade, (0, 0))
        t = self.font_big.render(title, True, TEXT)
        self.screen.blit(t, t.get_rect(center=(self.board_w // 2, self.board_h // 2 - 20)))
        s = self.font.render(subtitle, True, TEXT_DIM)
        self.screen.blit(s, s.get_rect(center=(self.board_w // 2, self.board_h // 2 + 20)))

    def close(self) -> None:
        pygame.display.quit()
        pygame.quit()
