"""Train a Dueling Double DQN agent with curriculum, opponent league, and self-play.

Run: python -m training.train --steps 250000
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from agent.dqn import DQNAgent
from agent.opponents import OpponentLeague, PredictiveOpponent
from environment.pong_env import PongEnv


def evaluate(agent: DQNAgent, episodes: int, seed: int, **env_kwargs) -> dict:
    """Greedy play (no exploration). Returns win rate, mean point diff, and mean rally hits."""
    env = PongEnv(**env_kwargs)
    wins, diffs, rallies = 0, [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(agent.act(obs, 0.0))
            if info.get("point_scored"):
                rallies.append(info.get("rally_hits", 0))
            done = term or trunc
        opp, me = info["score"]
        wins += int(me > opp)
        diffs.append(me - opp)
    env.close()
    return {
        "win_rate": wins / episodes,
        "mean_diff": float(np.mean(diffs)),
        "mean_rally": float(np.mean(rallies)) if rallies else 0.0,
    }


def cosine_lr(step: int, total_steps: int, lr_start: float, lr_end: float) -> float:
    frac = min(1.0, max(0.0, step / max(1, total_steps)))
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))


def train(args: argparse.Namespace) -> dict:
    env_kwargs = {"opponent_skill": args.opponent_skill}
    env = PongEnv(**env_kwargs)

    if args.resume:
        agent = DQNAgent.load(args.resume, load_optimizer=True)
        agent.set_lr(args.lr)
    else:
        agent = DQNAgent(
            hidden=args.hidden,
            lr=args.lr,
            tau=args.tau,
            train_freq=args.train_freq,
            learn_start=args.learn_start,
            seed=args.seed,
        )

    league = OpponentLeague(rng=np.random.default_rng(args.seed + 1)) if args.league else None
    pro_opponent = PredictiveOpponent(skill=0.95, noise_px=10.0, edge_aim=0.5)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    best_score = -np.inf
    t0 = time.time()
    last_eval = {}

    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "step",
            "epsilon",
            "lr",
            "train_return",
            "mean_loss",
            "mean_q",
            "mean_rally",
            "eval_win_rate",
            "eval_mean_diff",
            "eval_pro_win_rate",
            "seconds",
        ])

        if league is not None:
            _, opp = league.sample(0.0)
            env.set_opponent(opp)

        obs, _ = env.reset(seed=args.seed)
        ep_return = 0.0
        recent_returns: list[float] = []
        recent_losses: list[float] = []
        recent_qs: list[float] = []
        recent_rallies: list[int] = []

        for step in range(1, args.steps + 1):
            progress = step / args.steps
            eps = max(args.eps_end, 1.0 - (1.0 - args.eps_end) * step / max(1, args.eps_decay_steps))
            lr = cosine_lr(step, args.steps, args.lr, args.lr_end)
            agent.set_lr(lr)

            a = agent.act(obs, eps)
            obs2, r, term, trunc, info = env.step(a)

            # Treat each point/rally as a terminal boundary for Q-learning so we do not
            # bootstrap across discontinuous center-serve resets.
            rally_done = term or (r != 0.0)
            loss = agent.observe(obs, a, r, obs2, rally_done)
            if loss is not None:
                recent_losses.append(loss)
                recent_qs.append(agent.last_q_mean)
            if info.get("point_scored"):
                recent_rallies.append(info.get("rally_hits", 0))

            obs = obs2
            ep_return += r

            if term or trunc:
                recent_returns.append(ep_return)
                if league is not None:
                    _, opp = league.sample(progress)
                    env.set_opponent(opp)
                obs, _ = env.reset()
                ep_return = 0.0

            if step % args.eval_every == 0:
                m_std = evaluate(agent, args.eval_episodes, seed=10_000, opponent_skill=args.opponent_skill)
                m_pro = evaluate(agent, max(4, args.eval_episodes // 2), seed=20_000, opponent=pro_opponent)

                tr = float(np.mean(recent_returns[-20:])) if recent_returns else 0.0
                ml = float(np.mean(recent_losses[-500:])) if recent_losses else 0.0
                mq = float(np.mean(recent_qs[-500:])) if recent_qs else 0.0
                mr = float(np.mean(recent_rallies[-50:])) if recent_rallies else 0.0
                elapsed = time.time() - t0

                w.writerow([
                    step,
                    f"{eps:.3f}",
                    f"{lr:.6f}",
                    f"{tr:.2f}",
                    f"{ml:.5f}",
                    f"{mq:.3f}",
                    f"{mr:.2f}",
                    f"{m_std['win_rate']:.3f}",
                    f"{m_std['mean_diff']:.2f}",
                    f"{m_pro['win_rate']:.3f}",
                    f"{elapsed:.0f}",
                ])
                f.flush()
                print(
                    f"step {step:>7}  eps {eps:.2f}  lr {lr:.1e}  loss {ml:.4f}  Q {mq:+.2f}  "
                    f"eval {m_std['win_rate']:.0%} ({m_std['mean_diff']:+.2f})  "
                    f"pro {m_pro['win_rate']:.0%}  ({elapsed:.0f}s)"
                )

                # Prefer agents that dominate both standard and pro opponents
                score = m_std["win_rate"] + 1.2 * m_pro["win_rate"] + 0.02 * (m_std["mean_diff"] + m_pro["mean_diff"])
                if score > best_score:
                    best_score = score
                    agent.save(
                        out_dir / "best.pt",
                        metadata={
                            "step": step,
                            "eval_win_rate": m_std["win_rate"],
                            "eval_pro_win_rate": m_pro["win_rate"],
                        },
                    )
                    if league is not None and m_std["win_rate"] >= 0.5:
                        league.add_snapshot(agent.clone_eval())
                elif league is not None and step % (args.eval_every * 2) == 0 and m_std["win_rate"] >= 0.5:
                    league.add_snapshot(agent.clone_eval())

                last_eval = {"std": m_std, "pro": m_pro}

    agent.save(out_dir / "final.pt", metadata={"step": args.steps})
    env.close()
    print(f"Saved {out_dir / 'best.pt'} and {out_dir / 'final.pt'}")
    return last_eval


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a Dueling Double DQN Pong agent.")
    p.add_argument("--steps", type=int, default=250_000)
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eps-decay-steps", type=int, default=80_000)
    p.add_argument("--eps-end", type=float, default=0.04)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-end", type=float, default=5e-5)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--train-freq", type=int, default=4)
    p.add_argument("--learn-start", type=int, default=2000)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--opponent-skill", type=float, default=0.8)
    p.add_argument("--league", action=argparse.BooleanOptionalAction, default=True,
                   help="Use curriculum + diverse opponent league + self-play (default: True)")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    p.add_argument("--out", default="models")
    p.add_argument("--log", default="logs/train.csv")
    return p


def main():
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
