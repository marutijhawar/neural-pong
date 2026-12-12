"""Watch a trained agent play against a scripted bot, pro predictive bot, or another agent.

Examples:
  python -m scripts.watch models/best.pt
  python -m scripts.watch models/best.pt --vs-pro
  python -m scripts.watch models/best.pt --vs-agent models/final.pt
"""
from __future__ import annotations

import argparse

import pygame

from agent.dqn import DQNAgent
from agent.opponents import PredictiveOpponent
from environment.pong_env import PongEnv


def should_quit() -> bool:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            return True
    return False


def main() -> None:
    p = argparse.ArgumentParser(description="Watch a trained Neural Pong agent play.")
    p.add_argument("model", nargs="?", default="models/best.pt", help="Right-paddle agent checkpoint")
    p.add_argument("--vs-pro", action="store_true", help="Match against the strong PredictiveOpponent")
    p.add_argument("--vs-agent", type=str, default=None, help="Match against another DQNAgent checkpoint")
    p.add_argument("--skill", type=float, default=0.8, help="Scripted bot skill (when not using --vs-pro/--vs-agent)")
    p.add_argument("--points", type=int, default=5, help="Points to win each game")
    p.add_argument("--games", type=int, default=5, help="Number of games to watch")
    args = p.parse_args()

    agent = DQNAgent.load(args.model)

    if args.vs_agent:
        opponent = DQNAgent.load(args.vs_agent)
        left_label = "AGENT L"
    elif args.vs_pro:
        opponent = PredictiveOpponent(skill=0.95, noise_px=10.0, edge_aim=0.5)
        left_label = "PRO BOT"
    else:
        opponent = None
        left_label = f"BOT ({args.skill:.1f})"

    env = PongEnv(
        render_mode="human",
        points_to_win=args.points,
        opponent_skill=args.skill,
        opponent=opponent,
        left_label=left_label,
        right_label="NEURAL AI",
        hud_status="ESC to quit",
    )

    try:
        for game in range(1, args.games + 1):
            obs, _ = env.reset()
            done = False
            info = {"score": (0, 0)}
            while not done:
                if should_quit():
                    return
                obs, _, term, trunc, info = env.step(agent.act(obs, 0.0))
                done = term or trunc
            print(f"Game {game} score ({left_label}, AI): {info['score']}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
