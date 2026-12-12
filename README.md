# Neural Pong

A fast, headless Pong physics engine and Gymnasium environment paired with a **Dueling Double DQN** agent that trains via curriculum + opponent league + self-play and **learns your personal playing style** during live Human-vs-AI matches.

## Features
- **Headless Physics (`game/pong.py`)**: Fast NumPy simulation with bounce-angle control, swept paddle-face collision guards, and rally/hit telemetry.
- **Gymnasium Env (`environment/pong_env.py`)**: Pluggable left-paddle opponents, mirrored observations for self-play, and a Pygame HUD (live score, court markings, player labels, and detected style status).
- **Stable RL Agent (`agent/dqn.py`, `training/train.py`)**:
  - Dueling Double DQN with Polyak soft target updates (`tau=0.005`), cosine LR annealing, and rally-level terminal boundaries.
  - Curriculum + diverse opponent league (`agent/opponents.py`: trackers, edge-hitters, zone-campers, analytical bounce-predicting Pro bot, and self-play snapshots).
- **Personal Playstyle Learning (`agent/player_model.py`, `scripts/play.py`)**:
  - Profiles your positioning bias, tracking consistency, return-angle aggression, and vulnerable court zones (`models/profiles/<player>.json`).
  - Adapts live via conservative online Q-learning updates and runs a fast between-match adaptation burst against a digital twin of your playstyle (`models/profiles/<player>_agent.pt`).
- **Imitation / Clone Mode (`agent/imitation.py`, default in `scripts/play.py`)**:
  - Records your moves every tick and behavior-clones your policy (`models/profiles/<player>_moves.npz`, `<player>_clone.pt`).
  - Each game retrains the clone on everything collected so far, so the opponent becomes a faithful (and, with `--mimic-best`, stronger) version of you.
  - Optional RL evolution (`--mimic-evolve`) warm-starts from your clone and fine-tunes with a KL style penalty, producing a stronger "best version of you" that still plays like you.
- **Zero-Dependency Training Report (`visualization/plot_training.py`)**: Generates a standalone HTML/SVG dashboard from `logs/train.csv`.

## Browser demo (`index.html`)
The single-file browser version (deployed on Vercel) also defaults to **Clone** mode:
the AI keeps a competent neutral prior, then continuously behavior-clones where *you*
position your paddle and takes over as your mirror image. Use **Mode: Clone/Beat** to
switch back to the original adversarial AI, and **Reset AI memory** to clear its saved
model in `localStorage`.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Train a strong base agent
```bash
python -m training.train --steps 250000
```
Generate the HTML training dashboard:
```bash
python -m visualization.plot_training logs/train.csv
```

### 2. Play against a clone of yourself (default)
Instead of learning to *beat* you, the AI learns to *be* you. Every move you make is
recorded and behavior-cloned, and the clone is retrained after each game. After a few
games you are facing the best version of your own play.
```bash
python -m scripts.play --player yourname
```
- Pure average mimicry instead of "best version" weighting: `--no-mimic-best`
- Add an RL "evolve" pass that strengthens the clone while keeping your style:
  `--mimic-evolve --mimic-evolve-steps 2000`
- Control the training effort: `--mimic-epochs 40`, `--mimic-hidden 128`,
  `--mimic-min-samples 200`
- Data & models persist in `models/profiles/` (`<player>_moves.npz`,
  `<player>_clone.pt`, and `<player>_clone_evolved.pt` with `--mimic-evolve`).

How it works: the human plays the left paddle; the game observes each move in the
player's own view (`left_obs`). Both paddles share the same normalized "own side = +1"
observation layout, so the cloned policy can play the right paddle directly and reacts
the way the human would in the equivalent situation. Because the clone becomes the
opponent, the demonstrations progressively cover the states the clone creates, which
removes the usual behavior-cloning distribution shift.

### 3. Play against the adversarial agent (optional)
```bash
python -m scripts.play --no-mimic --player yourname
```
Controls: `W`/`S` or `Up`/`Down` arrows to move, `ESC` to quit.
- Play against the scripted bot instead: `python -m scripts.play --vs-bot --skill 0.8`
- Disable adaptation: `python -m scripts.play --no-mimic --no-adapt`

### 4. Watch the agent play
```bash
python -m scripts.watch models/best.pt
python -m scripts.watch models/best.pt --vs-pro
python -m scripts.watch models/best.pt --vs-agent models/final.pt
```

### 5. Run tests
```bash
python -m pytest -v
```
