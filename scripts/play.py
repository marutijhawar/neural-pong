"""Play Pong against an AI opponent with W/S or Arrow keys.

By default the AI learns to imitate *you* (imitation mode): every move is
recorded and behavior-cloned, then the clone faces you and improves each game.

Examples:
  python -m scripts.play                          # Play vs a clone that learns to be you
  python -m scripts.play --player alice           # Persist Alice's clone across sessions
  python -m scripts.play --no-mimic --player alice  # Old adversarial agent + style learning
  python -m scripts.play --vs-bot --skill 0.8     # Play vs scripted bot
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pygame

from agent.dqn import DQNAgent
from agent.imitation import HumanDataStore, ImitationAgent, evolve_clone, train_behavior_clone
from agent.player_model import PlayerStyleProfile
from environment.pong_env import PongEnv, mirror_obs


def read_human_action() -> tuple[int, bool]:
    """Read W/S or Arrow keys and check for QUIT/ESC."""
    quit_requested = False
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            quit_requested = True
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            quit_requested = True
    keys = pygame.key.get_pressed()
    if keys[pygame.K_w] or keys[pygame.K_UP]:
        return 1, quit_requested
    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
        return 2, quit_requested
    return 0, quit_requested


def play_vs_bot(args: argparse.Namespace) -> None:
    env = PongEnv(
        render_mode="human",
        points_to_win=args.points,
        opponent_skill=args.skill,
        left_label=f"BOT ({args.skill:.1f})",
        right_label="YOU",
        hud_status="W/S or Arrows to move | ESC to quit",
    )
    try:
        for game_idx in range(1, args.games + 1):
            env.reset()
            done = False
            info = {"score": (0, 0)}
            while not done:
                action, quit_req = read_human_action()
                if quit_req:
                    return
                _, _, term, trunc, info = env.step(action)
                done = term or trunc
            print(f"Game {game_idx} final score (bot, you): {info['score']}")
    finally:
        env.close()


def play_vs_agent(args: argparse.Namespace) -> None:
    profile_dir = Path("models/profiles")
    profile_path = profile_dir / f"{args.player}.json"
    adapted_model_path = profile_dir / f"{args.player}_agent.pt"

    if profile_path.exists():
        profile = PlayerStyleProfile.load(profile_path)
        print(f"Loaded player profile '{args.player}': {profile.style_summary()}")
    else:
        profile = PlayerStyleProfile(player_name=args.player)

    model_path = adapted_model_path if (args.adapt and adapted_model_path.exists() and not args.fresh) else Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {model_path}. Train one first with: python -m training.train"
        )
    agent = DQNAgent.load(model_path)
    print(f"Loaded agent from {model_path} (adapt={'ON' if args.adapt else 'OFF'}), agent skill={args.agent_skill:.2f}")

    quit_flag = {"quit": False}

    def human_left_opponent(_left_obs, _game, _rng) -> int:
        action, quit_req = read_human_action()
        if quit_req:
            quit_flag["quit"] = True
        return action

    env = PongEnv(
        render_mode="human",
        points_to_win=args.points,
        opponent=human_left_opponent,
        left_label=args.player.upper(),
        right_label="NEURAL AI",
        hud_status=profile.style_summary(),
    )

    try:
        for game_idx in range(1, args.games + 1):
            obs, _ = env.reset()
            done = False
            info = {"score": (0, 0)}
            step_in_game = 0

            while not done:
                agent_action = agent.act(obs, 0.0, skill=args.agent_skill)
                obs2, r, term, trunc, info = env.step(agent_action)
                if quit_flag["quit"]:
                    return

                step_in_game += 1
                profile.observe_step(
                    game=env.game,
                    player_action=info["left_action"],
                    point_scored=info["point_scored"],
                    last_hit_side=info["last_hit_side"],
                    last_hit_offset=info["last_hit_offset"],
                    scored_ball_y=info["scored_ball_y"],
                    player_side=0,
                )

                if args.adapt:
                    rally_done = term or (r != 0.0)
                    agent.observe_online(obs, agent_action, r, obs2, rally_done, lr=1e-4)

                if step_in_game % 30 == 0 or info["point_scored"]:
                    env.set_hud_status(profile.style_summary())

                obs = obs2
                done = term or trunc

            profile.record_game_end()
            human_score, ai_score = info["score"]
            print(f"Game {game_idx} score ({args.player}, AI): {human_score} - {ai_score}")
            print(f"  Detected style: {profile.style_summary()}")

            if args.adapt:
                profile.save(profile_path)
                if args.adapt_steps > 0:
                    env.set_hud_status("Adapting AI to your playing style...")
                    env.render()
                    stats = agent.adapt_to_profile(
                        profile,
                        steps=args.adapt_steps,
                        seed=game_idx,
                    )
                    print(
                        f"  Adapted AI in {stats['steps']} simulated steps "
                        f"(win rate vs your style twin: {stats['win_rate']:.0%})"
                    )
                agent.save(adapted_model_path, metadata={"player": args.player, "style": profile.style_summary()})
                print(f"  Saved personalized AI to {adapted_model_path}")
    finally:
        env.close()


def play_vs_clone(args: argparse.Namespace) -> None:
    """Imitation mode: the AI learns to play exactly like you and you face your own clone.

    The human plays the left paddle. Every tick we record the move they made in
    their own view. Because both paddles share the same normalized observation
    layout, a behavior-cloned policy trained on those moves can play the right
    paddle directly - reproducing the human's reactions, positioning, and shot
    selection. Each game retrains the clone on everything collected so far, so
    the opponent gradually becomes "the best version of you".
    """
    profile_dir = Path("models/profiles")
    data_path = profile_dir / f"{args.player}_moves.npz"
    clone_path = profile_dir / f"{args.player}_clone.pt"
    evolved_path = profile_dir / f"{args.player}_clone_evolved.pt"

    store = HumanDataStore.load_or_empty(data_path)
    clone = None
    if args.mimic_evolve and evolved_path.exists():
        try:
            clone = DQNAgent.load(evolved_path)
        except (OSError, RuntimeError):
            clone = None
    if clone is None and clone_path.exists():
        try:
            clone = ImitationAgent.load(clone_path)
        except (OSError, RuntimeError):
            clone = None

    # Show up already trained if we have past demonstrations.
    if clone is None and len(store) >= args.mimic_min_samples:
        clone, _ = train_behavior_clone(
            store, epochs=args.mimic_epochs, lr=args.mimic_lr, hidden=args.mimic_hidden, seed=0
        )
        if clone is not None:
            clone.save(clone_path, {"player": args.player, "samples": len(store)})

    # Cold-start opponent used until the clone is ready: a gentle tracker/agent.
    fallback_model = None
    if Path(args.model).exists():
        try:
            fallback_model = DQNAgent.load(args.model)
        except (OSError, RuntimeError):
            fallback_model = None

    def fallback_action(obs) -> int:
        if float(obs[2]) > 0.0:  # ball approaching the right paddle
            diff = float(obs[1]) - float(obs[4])
            if abs(diff) > 0.04:
                return 2 if diff > 0 else 1
        return 0

    quit_flag = {"quit": False}

    def human_left_opponent(_left_obs, _game, _rng) -> int:
        action, quit_req = read_human_action()
        if quit_req:
            quit_flag["quit"] = True
        return action

    env = PongEnv(
        render_mode="human",
        points_to_win=args.points,
        opponent=human_left_opponent,
        left_label=args.player.upper(),
        right_label="YOUR CLONE" if clone is not None else "WARMUP",
        hud_status="Learning your style..." if clone is None else "Cloning you",
    )

    last_metrics = None
    try:
        for game_idx in range(1, args.games + 1):
            obs, _ = env.reset()
            done = False
            info = {"score": (0, 0)}
            steps = 0

            while not done:
                if clone is not None:
                    agent_action = clone.act(obs, 0.0, skill=1.0)
                elif fallback_model is not None:
                    agent_action = fallback_model.act(obs, 0.0, skill=args.mimic_warmup_skill)
                else:
                    agent_action = fallback_action(obs)

                obs_before = obs
                obs2, r, term, trunc, info = env.step(agent_action)

                # Record the move the human just made, in the view they saw.
                store.add_step(mirror_obs(obs_before), info["left_action"])

                if r != 0.0:
                    if args.mimic_best:
                        weight = 1.5 if info["point_scored"] == -1 else 0.5
                    else:
                        weight = 1.0
                    store.end_rally(weight)

                if quit_flag["quit"]:
                    store.flush(1.0)
                    store.save(data_path)
                    return

                steps += 1
                if steps % 30 == 0 and clone is not None:
                    env.set_hud_status(f"Cloning you | {len(store)} moves")

                obs = obs2
                done = term or trunc

            store.flush(1.0)
            store.save(data_path)

            # Retrain on everything collected so far so the clone keeps improving.
            if len(store) >= args.mimic_min_samples:
                trained, metrics = train_behavior_clone(
                    store,
                    epochs=args.mimic_epochs,
                    lr=args.mimic_lr,
                    hidden=args.mimic_hidden,
                    seed=game_idx,
                )
                if trained is not None:
                    clone = trained
                    last_metrics = metrics
                    clone.save(
                        clone_path,
                        {"player": args.player, "samples": len(store), **metrics.as_dict()},
                    )

            human_score, ai_score = info["score"]
            print(f"Game {game_idx} score ({args.player}, clone): {human_score} - {ai_score}")
            print(f"  Collected moves: {len(store)}")
            if last_metrics is not None:
                print(
                    f"  Clone accuracy: train {last_metrics.train_accuracy:.1%} "
                    f"| val {last_metrics.val_accuracy:.1%} "
                    f"({last_metrics.epochs} epochs, {last_metrics.samples} samples)"
                )

            # Optional: evolve the clone into a stronger "best version" of you.
            if args.mimic_evolve and isinstance(clone, ImitationAgent):
                env.set_hud_status("Evolving your best version...")
                env.render()
                print(f"  Evolving clone for {args.mimic_evolve_steps} simulated steps...")
                evolved = evolve_clone(clone, steps=args.mimic_evolve_steps, seed=game_idx)
                evolved.save(evolved_path, {"player": args.player, "samples": len(store)})
                clone = evolved
                print(f"  Saved evolved 'best version' to {evolved_path}")

            if clone is not None:
                env.right_label = "YOUR CLONE"
                if last_metrics is not None:
                    env.set_hud_status(
                        f"Cloning you | {len(store)} moves | val {last_metrics.val_accuracy:.0%}"
                    )
                else:
                    env.set_hud_status(f"Cloning you | {len(store)} moves")
    finally:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Play Pong against the adaptive Neural AI or scripted bot.")
    p.add_argument("--model", default="models/best.pt", help="Base agent checkpoint path")
    p.add_argument("--vs-bot", action="store_true", help="Play against the scripted bot instead of the neural agent")
    p.add_argument("--skill", type=float, default=0.75, help="Scripted bot skill (only with --vs-bot)")
    p.add_argument("--agent-skill", type=float, default=0.7,
                   help="Neural agent skill (0=easy, 1=challenging, 1=superhuman; default=0.7 for competitive play)")
    p.add_argument("--player", default="default", help="Player profile name for persistent style learning")
    p.add_argument("--adapt", action=argparse.BooleanOptionalAction, default=True,
                   help="Learn your playing style and adapt the AI live & between matches (default: True)")
    p.add_argument("--adapt-steps", type=int, default=2500,
                   help="Fast simulated fine-tuning steps against your style twin between matches")
    p.add_argument("--fresh", action="store_true", help="Start from base --model instead of saved player-adapted model")
    p.add_argument("--points", type=int, default=5, help="Points to win each game")
    p.add_argument("--games", type=int, default=5, help="Number of games to play")
    p.add_argument("--mimic", action=argparse.BooleanOptionalAction, default=True,
                   help="Imitation mode (default): the AI learns to play exactly like you. Use --no-mimic for the adversarial agent")
    p.add_argument("--mimic-best", action=argparse.BooleanOptionalAction, default=True,
                   help="Weight rallies you won more heavily so the clone becomes your 'best version' (default: True)")
    p.add_argument("--mimic-epochs", type=int, default=40, help="Behavior-cloning epochs per retrain")
    p.add_argument("--mimic-lr", type=float, default=1e-3, help="Behavior-cloning learning rate")
    p.add_argument("--mimic-hidden", type=int, default=128, help="Behavior-clone hidden width")
    p.add_argument("--mimic-min-samples", type=int, default=200, help="Moves needed before training the clone")
    p.add_argument("--mimic-warmup-skill", type=float, default=0.65,
                   help="Skill of the DQN warmup opponent before the clone is ready")
    p.add_argument("--mimic-evolve", action=argparse.BooleanOptionalAction, default=False,
                   help="After each game, RL-fine-tune the clone into a stronger 'best version' (slower)")
    p.add_argument("--mimic-evolve-steps", type=int, default=2000,
                   help="Simulated RL steps for each evolve step")
    args = p.parse_args()

    if args.vs_bot:
        play_vs_bot(args)
    elif args.mimic:
        play_vs_clone(args)
    elif Path(args.model).exists():
        play_vs_agent(args)
    else:
        print(f"No model found at {args.model}; falling back to scripted bot.")
        play_vs_bot(args)


if __name__ == "__main__":
    main()
