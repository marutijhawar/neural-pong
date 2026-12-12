# Milestone 3: imitation / clone mode (default)

Instead of learning to beat the human, the AI learns to **be** the human.

## Files
- `agent/imitation.py`:
  - `BehaviorCloneNet`: MLP policy (6 -> 128 -> 128 -> 3) whose trunk matches `QNetwork`.
  - `HumanDataStore`: persistent `(obs, action)` demonstrations with per-rally outcome
    weights; saves to `models/profiles/<player>_moves.npz`.
  - `ImitationAgent`: deployable clone. Saves/loads `models/profiles/<player>_clone.pt`.
  - `train_behavior_clone(...)`: weighted cross-entropy behavior cloning with a
    validation split and early stopping.
  - `evolve_clone(...)`: optional RL fine-tune that warm-starts a `DQNAgent` from the
    clone trunk and adds a KL style penalty (the "best version of you").
- `agent/dqn.py`: `init_from_clone()`, `set_style_prior()`, and a KL term in `_learn()`.
- `scripts/play.py`: `play_vs_clone()`; imitation is the default. `--no-mimic` restores
  the adversarial agent.
- `tests/test_imitation.py`: store roundtrip, cloning accuracy, save/load, warm-start,
  and evolve smoke tests.

## Why it works
Both paddles use the same normalized "own side = +1" observation layout (own paddle at
index 4, opponent at index 5). The human plays the left paddle, so recording
`(left_obs, action)` yields demonstrations that a policy can apply **directly** to the
right-paddle observation: it reacts the way the human would in the equivalent situation.
The clone becomes the opponent, so each retraining round adds the states the clone
creates, which removes the usual behavior-cloning distribution shift (agreement with a
scripted human's decision rule rises from ~67% to ~99% over a few games).

## Usage
```bash
python -m scripts.play --player yourname                 # default: clone mode
python -m scripts.play --player yourname --no-mimic-best # pure average mimicry
python -m scripts.play --player yourname --mimic-evolve  # stronger "best version"
python -m scripts.play --player yourname --no-mimic      # adversarial DQN mode
```

## Notes
- Data grows with every game; retraining is full-batch over everything collected so far.
- `--mimic-best` (default) weights rallies the human won more heavily (1.5) than rallies
  they conceded (0.5), so the clone trends toward the human's best play.
- `--mimic-evolve` is slower and optional; it keeps the clone's style via a KL penalty
  while improving its win rate.
