"""Player playstyle profiler: learns a human's habits & weaknesses from live matches."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from agent.opponents import ScriptedOpponent
from game import pong
from game.pong import HEIGHT

ZONE_NAMES = ("top", "upper-mid", "center", "lower-mid", "bottom")
NUM_ZONES = len(ZONE_NAMES)


def _y_to_zone(y_px: float) -> int:
    idx = int(np.clip(y_px / HEIGHT, 0.0, 0.9999) * NUM_ZONES)
    return idx


def _zone_to_norm_y(zone: int) -> float:
    center_frac = (zone + 0.5) / NUM_ZONES
    return float(center_frac * 2.0 - 1.0)


@dataclass
class PlayerStyleProfile:
    """Tracks a human player's tendencies, reaction consistency, and vulnerable court zones."""

    player_name: str = "default"
    total_steps: int = 0
    total_games: int = 0
    points_scored: int = 0
    points_conceded: int = 0

    # Movement & positioning
    paddle_y_norm_sum: float = 0.0
    active_steps: int = 0
    tracking_opportunities: int = 0
    tracking_matches: int = 0

    # Shot-making (paddle hit offsets in [-1, 1])
    hit_count: int = 0
    abs_hit_offset_sum: float = 0.0
    signed_hit_offset_sum: float = 0.0

    # 5 vertical zones from top (0) to bottom (4)
    zone_visits: list[int] = field(default_factory=lambda: [0] * NUM_ZONES)
    zone_conceded: list[int] = field(default_factory=lambda: [0] * NUM_ZONES)

    def observe_step(
        self,
        game: pong.Pong,
        player_action: int,
        point_scored: int,
        last_hit_side: int | None,
        last_hit_offset: float | None,
        scored_ball_y: float | None,
        player_side: int = 0,
    ) -> None:
        """Update profile with one tick of live gameplay (player_side: 0=left, 1=right)."""
        self.total_steps += 1
        py = float(game.paddle_y[player_side])
        py_norm = py / HEIGHT * 2.0 - 1.0
        self.paddle_y_norm_sum += py_norm
        self.zone_visits[_y_to_zone(py)] += 1

        if player_action != 0:
            self.active_steps += 1

        # Measure tracking accuracy when ball is moving toward the human
        approaching = (game.vel[0] < 0) if player_side == 0 else (game.vel[0] > 0)
        if approaching:
            diff = float(game.ball[1]) - py
            if abs(diff) >= pong.PADDLE_SPEED:
                self.tracking_opportunities += 1
                expected = 2 if diff > 0 else 1
                if player_action == expected:
                    self.tracking_matches += 1

        # Record shot angle preference when the human hits the ball
        if last_hit_side == player_side and last_hit_offset is not None:
            self.hit_count += 1
            self.abs_hit_offset_sum += abs(last_hit_offset)
            self.signed_hit_offset_sum += last_hit_offset

        # Record scoring / conceding and which vertical zone beat the human
        if point_scored != 0:
            human_scored = (point_scored == -1) if player_side == 0 else (point_scored == 1)
            if human_scored:
                self.points_scored += 1
            else:
                self.points_conceded += 1
                if scored_ball_y is not None:
                    self.zone_conceded[_y_to_zone(scored_ball_y)] += 1

    def record_game_end(self) -> None:
        self.total_games += 1

    @property
    def estimated_skill(self) -> float:
        if self.tracking_opportunities < 10:
            # Start with a moderate skill after just a few rallies;
            # this prevents the digital twin from being too weak early on.
            return float(np.clip(0.70 + 0.03 * self.total_steps, 0.50, 0.95))
        raw = self.tracking_matches / self.tracking_opportunities
        return float(np.clip(raw, 0.35, 0.98))

    @property
    def bias_y(self) -> float:
        if self.total_steps == 0:
            return 0.0
        return float(np.clip(self.paddle_y_norm_sum / self.total_steps, -1.0, 1.0))

    @property
    def edge_aim(self) -> float:
        if self.hit_count < 3:
            return 0.0
        return float(np.clip(self.signed_hit_offset_sum / self.hit_count, -0.85, 0.85))

    @property
    def aggression(self) -> float:
        if self.hit_count < 3:
            return 0.0
        return float(np.clip(self.abs_hit_offset_sum / self.hit_count, 0.0, 1.0))

    def weakest_zone(self) -> tuple[int, float]:
        """Return (zone_index, normalized_y) where the player is most vulnerable."""
        if sum(self.zone_conceded) > 0:
            idx = int(np.argmax(self.zone_conceded))
        elif sum(self.zone_visits) > 0:
            # Fallback: least-visited zone
            idx = int(np.argmin(self.zone_visits))
        else:
            idx = 0
        return idx, _zone_to_norm_y(idx)

    def style_summary(self) -> str:
        """Short human-readable summary of the detected playstyle."""
        if self.total_steps < 30:
            return "analyzing playstyle..."
        pos = "top-biased" if self.bias_y < -0.18 else "bottom-biased" if self.bias_y > 0.18 else "centered"
        shot = "sharp-angle" if self.aggression > 0.45 else "flat-return"
        weak_idx, _ = self.weakest_zone()
        return f"{pos} | {shot} | skill {self.estimated_skill:.2f} | weak: {ZONE_NAMES[weak_idx]}"

    def to_mimic_opponent(self) -> ScriptedOpponent:
        """Build a digital-twin opponent matching this human's measured habits & weak zone."""
        _, weak_y = self.weakest_zone()
        penalty = 0.35 if sum(self.zone_conceded) >= 2 else 0.15
        return ScriptedOpponent(
            skill=self.estimated_skill,
            bias_y=self.bias_y,
            edge_aim=self.edge_aim,
            reaction_x=0.65,
            weak_zone_y=weak_y,
            weak_zone_penalty=penalty,
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "PlayerStyleProfile":
        data = json.loads(Path(path).read_text())
        return cls(**data)
