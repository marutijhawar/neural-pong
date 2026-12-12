# Milestone 1: game and environment (done)
- `game/pong.py`: headless physics. `environment/pong_env.py`: Gymnasium env (agent = right paddle, 3 actions, 6-dim obs, reward +1/-1 per point, first to 5).
- `scripts/play.py`: human play. Tests: `python -m pytest`.
- Next (Milestone 2): DQN agent in `agent/` and `training/` (add torch), train against the scripted opponent, log to `logs/`.
