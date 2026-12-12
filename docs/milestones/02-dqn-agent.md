# Milestone 2: DQN agent (done)
- `agent/dqn.py`: Q-network (6 -> 128 -> 128 -> 3), replay buffer, Double DQN update, target net, save/load.
- `training/train.py`: `python -m training.train --steps 200000` (about 2 min on CPU). Logs to `logs/train.csv`, saves `models/best.pt` and `models/final.pt`.
- `scripts/watch.py`: `python -m scripts.watch [models/best.pt]` to watch the agent play.
- Learning only happens during training. Saved weights are frozen when you watch or play.
- Known issue: eval win rate is noisy between checkpoints (training instability). Next: lr decay / soft target updates, plots, harder opponents, self-play.
