"""Headless Pong physics. No pygame dependency, so it is fast and testable.

Coordinates: x right, y down, in pixels. Left paddle = player 0, right = player 1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

WIDTH, HEIGHT = 640, 480
PADDLE_W, PADDLE_H = 10, 80
PADDLE_SPEED = 6.0
BALL_R = 6
BALL_SPEED = 7.0
MAX_BALL_SPEED = 14.0
MAX_BOUNCE_ANGLE = math.radians(60)


@dataclass
class Pong:
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    paddle_y: list = field(default_factory=lambda: [HEIGHT / 2, HEIGHT / 2])
    ball: np.ndarray = field(default_factory=lambda: np.zeros(2))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    score: list = field(default_factory=lambda: [0, 0])
    rally_hits: int = 0
    last_hit_side: int | None = None
    last_hit_offset: float | None = None

    def reset(self, serve_dir: int | None = None) -> None:
        """Reset the paddles and serve the ball; scores are kept."""
        self.paddle_y = [HEIGHT / 2, HEIGHT / 2]
        self.ball = np.array([WIDTH / 2, HEIGHT / 2], dtype=float)
        angle = self.rng.uniform(-math.pi / 6, math.pi / 6)
        d = serve_dir if serve_dir is not None else int(self.rng.choice([-1, 1]))
        self.vel = np.array([d * BALL_SPEED * math.cos(angle), BALL_SPEED * math.sin(angle)])
        self.rally_hits = 0
        self.last_hit_side = None
        self.last_hit_offset = None

    def step(self, a0: int, a1: int) -> int:
        """Advance one tick. Actions: 0 stay, 1 up, 2 down.

        Returns +1 if the right player scored, -1 if the left scored, else 0.
        """
        self.last_hit_side = None
        self.last_hit_offset = None

        for i, a in enumerate((a0, a1)):
            dy = {0: 0.0, 1: -PADDLE_SPEED, 2: PADDLE_SPEED}[int(a)]
            self.paddle_y[i] = float(np.clip(self.paddle_y[i] + dy, PADDLE_H / 2, HEIGHT - PADDLE_H / 2))

        prev_x = float(self.ball[0])
        self.ball += self.vel
        if self.ball[1] < BALL_R:
            self.ball[1] = 2 * BALL_R - self.ball[1]
            self.vel[1] = abs(self.vel[1])
        elif self.ball[1] > HEIGHT - BALL_R:
            self.ball[1] = 2 * (HEIGHT - BALL_R) - self.ball[1]
            self.vel[1] = -abs(self.vel[1])

        # Paddle collisions (paddle faces are inset by PADDLE_W from each wall).
        # Guard with prev_x so a ball that already passed behind the paddle cannot be saved.
        left_face, right_face = PADDLE_W, WIDTH - PADDLE_W
        if self.vel[0] < 0 and prev_x >= left_face and self.ball[0] - BALL_R <= left_face:
            if abs(self.ball[1] - self.paddle_y[0]) <= PADDLE_H / 2 + BALL_R:
                self._bounce(0, left_face + BALL_R, 1)
        elif self.vel[0] > 0 and prev_x <= right_face and self.ball[0] + BALL_R >= right_face:
            if abs(self.ball[1] - self.paddle_y[1]) <= PADDLE_H / 2 + BALL_R:
                self._bounce(1, right_face - BALL_R, -1)

        if self.ball[0] < 0:
            self.score[1] += 1
            return 1
        if self.ball[0] > WIDTH:
            self.score[0] += 1
            return -1
        return 0

    def _bounce(self, side: int, x: float, direction: int) -> None:
        offset = float(np.clip((self.ball[1] - self.paddle_y[side]) / (PADDLE_H / 2), -1, 1))
        speed = min(float(np.linalg.norm(self.vel)) * 1.05, MAX_BALL_SPEED)
        angle = offset * MAX_BOUNCE_ANGLE
        self.ball[0] = x
        self.vel = np.array([direction * speed * math.cos(angle), speed * math.sin(angle)])
        self.rally_hits += 1
        self.last_hit_side = side
        self.last_hit_offset = offset
