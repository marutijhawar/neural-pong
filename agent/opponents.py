"""Diverse Pong opponents for curriculum training, self-play, and style mimicry."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from game import pong
from game.pong import HEIGHT, WIDTH


def predict_intercept_y(ball_x: float, ball_y: float, vx: float, vy: float, target_x: float) -> float:
    """Analytically predict ball y-coordinate when it reaches target_x, accounting for wall bounces."""
    if abs(vx) < 1e-6:
        return ball_y
    dt = (target_x - ball_x) / vx
    if dt <= 0:
        return HEIGHT / 2.0
    raw_y = ball_y + vy * dt
    # Reflect within [BALL_R, HEIGHT - BALL_R] using triangle wave folding
    span = HEIGHT - 2 * pong.BALL_R
    y_rel = (raw_y - pong.BALL_R) % (2 * span)
    if y_rel > span:
        y_rel = 2 * span - y_rel
    return float(y_rel + pong.BALL_R)


@dataclass
class ScriptedOpponent:
    """Configurable scripted left-paddle opponent with tunable playstyle."""

    skill: float = 0.8
    bias_y: float = 0.0        # -1 (top) .. +1 (bottom) resting preference
    edge_aim: float = 0.0      # -1..+1 paddle offset aim to produce angled returns
    reaction_x: float = 1.0    # track ball when mirrored ball_x <= reaction_x (1.0 = always)
    weak_zone_y: float | None = None  # normalized [-1, 1] y-zone where opponent reacts slower
    weak_zone_penalty: float = 0.0    # 0..0.6 reduction in reaction probability in weak zone

    def __call__(self, left_obs: np.ndarray, game: pong.Pong, rng: np.random.Generator) -> int:
        # left_obs: [ball_x, ball_y, vx, vy, my_y, other_y] from left-paddle perspective
        # Ball moving toward left paddle has vx < 0 in world coords -> left_obs[2] > 0?
        # Wait: mirror_obs flips x and vx: world ball at left (x=-1) becomes +1; moving left (vx<0) becomes vx>0.
        # In world coordinates, left paddle is at x=0, ball moving toward left has game.vel[0] < 0.
        eff_skill = self.skill
        if self.weak_zone_y is not None:
            ball_y_norm = game.ball[1] / HEIGHT * 2.0 - 1.0
            if abs(ball_y_norm - self.weak_zone_y) < 0.35:
                eff_skill = max(0.15, eff_skill - self.weak_zone_penalty)

        if rng.random() > eff_skill:
            return 0

        ball_approaching = game.vel[0] < 0
        ball_x_norm = game.ball[0] / WIDTH * 2.0 - 1.0  # -1 at left wall, +1 at right wall

        if ball_approaching and ball_x_norm <= self.reaction_x:
            target_y = game.ball[1] - self.edge_aim * (pong.PADDLE_H * 0.38)
        else:
            # Drift toward preferred resting zone when ball is moving away
            target_y = HEIGHT * (0.5 + 0.32 * self.bias_y)

        diff = target_y - game.paddle_y[0]
        if abs(diff) < pong.PADDLE_SPEED * 0.85:
            return 0
        return 2 if diff > 0 else 1


@dataclass
class PredictiveOpponent:
    """Strong left-paddle opponent that predicts bounce intercepts and aims for corners."""

    skill: float = 0.95
    noise_px: float = 12.0
    edge_aim: float = 0.55

    def __call__(self, left_obs: np.ndarray, game: pong.Pong, rng: np.random.Generator) -> int:
        if rng.random() > self.skill:
            return 0
        if game.vel[0] < 0:
            intercept = predict_intercept_y(
                float(game.ball[0]),
                float(game.ball[1]),
                float(game.vel[0]),
                float(game.vel[1]),
                float(pong.PADDLE_W + pong.BALL_R),
            )
            # Aim away from the right paddle's current position to force tough returns
            aim_sign = -1.0 if game.paddle_y[1] > HEIGHT / 2 else 1.0
            target_y = intercept - aim_sign * self.edge_aim * (pong.PADDLE_H * 0.38)
            target_y += float(rng.normal(0.0, self.noise_px))
        else:
            target_y = HEIGHT / 2.0

        diff = target_y - game.paddle_y[0]
        if abs(diff) < pong.PADDLE_SPEED * 0.85:
            return 0
        return 2 if diff > 0 else 1


class OpponentLeague:
    """Curriculum + diverse opponent pool + self-play snapshot pool."""

    def __init__(self, rng: np.random.Generator, max_snapshots: int = 6):
        self.rng = rng
        self.max_snapshots = max_snapshots
        self.snapshots: list[object] = []

    def add_snapshot(self, agent_copy: object) -> None:
        self.snapshots.append(agent_copy)
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)

    def sample(self, progress: float) -> tuple[str, object]:
        """Sample an opponent appropriate for training progress in [0, 1]."""
        progress = float(np.clip(progress, 0.0, 1.0))

        # Self-play probability ramps up once we have snapshots and progress > 0.25
        if self.snapshots and progress > 0.25 and self.rng.random() < 0.35 * progress:
            idx = int(self.rng.integers(len(self.snapshots)))
            return f"selfplay_{idx}", self.snapshots[idx]

        # Curriculum skill ramps from 0.55 -> 0.98
        base_skill = 0.55 + 0.43 * progress
        roll = float(self.rng.random())

        if progress > 0.35 and roll < 0.30 * progress:
            noise = max(4.0, 26.0 * (1.0 - progress))
            return "predictive", PredictiveOpponent(skill=min(0.98, base_skill + 0.05), noise_px=noise, edge_aim=0.5)

        if roll < 0.50:
            return "tracker", ScriptedOpponent(skill=base_skill)
        if roll < 0.67:
            aim = float(self.rng.choice([-0.65, 0.65]))
            return "edge_hitter", ScriptedOpponent(skill=base_skill, edge_aim=aim)
        if roll < 0.84:
            bias = float(self.rng.choice([-0.6, 0.6]))
            return "zone_camper", ScriptedOpponent(skill=base_skill, bias_y=bias, reaction_x=0.45)
        return "reactive", ScriptedOpponent(skill=min(1.0, base_skill + 0.08), reaction_x=0.25)
