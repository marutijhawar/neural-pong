"""Gymnasium environment: the agent controls the right paddle against a pluggable left paddle."""
from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from game import pong
from game.pong import HEIGHT, WIDTH, Pong


def mirror_obs(obs: np.ndarray) -> np.ndarray:
    """Mirror a right-paddle observation into the left-paddle perspective."""
    return np.array(
        [-obs[0], obs[1], -obs[2], obs[3], obs[5], obs[4]],
        dtype=np.float32,
    )


class PongEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        render_mode=None,
        points_to_win=5,
        max_steps=5000,
        opponent_skill=0.7,
        opponent: Callable | object | None = None,
        left_label: str = "BOT",
        right_label: str = "AGENT",
        hud_status: str = "",
    ):
        self.render_mode = render_mode
        self.points_to_win = points_to_win
        self.max_steps = max_steps
        self.opponent_skill = opponent_skill  # 0..1, chance the default bot tracks the ball each tick
        self.opponent = opponent
        self.left_label = left_label
        self.right_label = right_label
        self.hud_status = hud_status
        self.action_space = spaces.Discrete(3)  # stay, up, down
        # [ball x, ball y, ball vx, ball vy, agent paddle y, opponent paddle y], all in [-1, 1]
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        self.game = Pong()
        self._steps = 0
        self._screen = None
        self._clock = None
        self._score_font = None
        self._label_font = None

    def set_opponent(self, opponent: Callable | object | None) -> None:
        """Swap the left-paddle opponent policy without recreating the environment."""
        self.opponent = opponent

    def set_hud_status(self, status: str) -> None:
        """Update the bottom HUD status text rendered in human/rgb_array modes."""
        self.hud_status = status

    def _obs(self) -> np.ndarray:
        g = self.game
        obs = np.array(
            [
                g.ball[0] / WIDTH * 2 - 1,
                g.ball[1] / HEIGHT * 2 - 1,
                g.vel[0] / pong.MAX_BALL_SPEED,
                g.vel[1] / pong.MAX_BALL_SPEED,
                g.paddle_y[1] / HEIGHT * 2 - 1,
                g.paddle_y[0] / HEIGHT * 2 - 1,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -1.0, 1.0)

    def _opponent_action(self) -> int:
        if self.opponent is not None:
            left_obs = mirror_obs(self._obs())
            if hasattr(self.opponent, "act"):
                return int(self.opponent.act(left_obs, 0.0))
            return int(self.opponent(left_obs, self.game, self.np_random))

        if self.np_random.random() > self.opponent_skill:
            return 0
        diff = self.game.ball[1] - self.game.paddle_y[0]
        if abs(diff) < pong.PADDLE_SPEED:
            return 0
        return 2 if diff > 0 else 1

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game = Pong(rng=self.np_random)
        self.game.reset()
        self._steps = 0
        if self.opponent is not None and hasattr(self.opponent, "reset"):
            self.opponent.reset()
        if self.render_mode == "human":
            self.render()
        return self._obs(), {"score": tuple(self.game.score), "rally_hits": 0}

    def step(self, action):
        self._steps += 1
        left_action = self._opponent_action()
        result = self.game.step(left_action, int(action))
        reward = float(result)  # +1 agent scored, -1 conceded
        rally_hits = self.game.rally_hits
        last_hit_side = self.game.last_hit_side
        last_hit_offset = self.game.last_hit_offset
        scored_ball_y = float(self.game.ball[1]) if result else None

        if result:
            self.game.reset(serve_dir=-result)  # serve toward the player who just conceded
        terminated = max(self.game.score) >= self.points_to_win
        truncated = not terminated and self._steps >= self.max_steps
        if self.render_mode == "human":
            self.render()
        info = {
            "score": tuple(self.game.score),
            "rally_hits": rally_hits,
            "point_scored": int(result),
            "last_hit_side": last_hit_side,
            "last_hit_offset": last_hit_offset,
            "scored_ball_y": scored_ball_y,
            "left_action": int(left_action),
        }
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode is None:
            return None
        import pygame

        if self._screen is None:
            pygame.init()
            if self.render_mode == "human":
                self._screen = pygame.display.set_mode((WIDTH, HEIGHT))
                pygame.display.set_caption("Neural Pong")
                self._clock = pygame.time.Clock()
            else:
                self._screen = pygame.Surface((WIDTH, HEIGHT))
            try:
                pygame.font.init()
                self._score_font = pygame.font.SysFont("monospace", 36, bold=True)
                self._label_font = pygame.font.SysFont("monospace", 14)
            except Exception:
                self._score_font = None
                self._label_font = None

        s, g = self._screen, self.game
        s.fill((12, 14, 20))

        # Dashed center line
        for y in range(12, HEIGHT - 12, 24):
            pygame.draw.rect(s, (55, 62, 78), (WIDTH // 2 - 2, y, 4, 12))

        # Paddles and ball
        paddle_colors = ((120, 200, 255), (255, 255, 255))
        for i, x in enumerate((0, WIDTH - pong.PADDLE_W)):
            pygame.draw.rect(
                s,
                paddle_colors[i],
                (x, g.paddle_y[i] - pong.PADDLE_H / 2, pong.PADDLE_W, pong.PADDLE_H),
            )
        pygame.draw.circle(s, (255, 230, 110), g.ball.astype(int), pong.BALL_R)

        # HUD: scores, player labels, optional status
        if self._score_font is not None:
            left_score = self._score_font.render(str(g.score[0]), True, (220, 230, 245))
            right_score = self._score_font.render(str(g.score[1]), True, (220, 230, 245))
            s.blit(left_score, (WIDTH // 2 - 56 - left_score.get_width(), 16))
            s.blit(right_score, (WIDTH // 2 + 56, 16))
        if self._label_font is not None:
            l_lbl = self._label_font.render(self.left_label, True, (130, 170, 210))
            r_lbl = self._label_font.render(self.right_label, True, (190, 200, 215))
            s.blit(l_lbl, (18, 12))
            s.blit(r_lbl, (WIDTH - 18 - r_lbl.get_width(), 12))
            if self.hud_status:
                st = self._label_font.render(self.hud_status, True, (140, 220, 160))
                s.blit(st, ((WIDTH - st.get_width()) // 2, HEIGHT - 24))

        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self._clock.tick(self.metadata["render_fps"])
            return None
        return np.transpose(np.array(pygame.surfarray.pixels3d(s)), (1, 0, 2))

    def close(self):
        if self._screen is not None:
            import pygame

            pygame.quit()
            self._screen = None
            self._score_font = None
            self._label_font = None
