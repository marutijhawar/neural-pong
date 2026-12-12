import numpy as np

from agent.dqn import DQNAgent
from environment.pong_env import PongEnv


def test_act_returns_valid_action():
    agent = DQNAgent()
    obs, _ = PongEnv().reset(seed=0)
    assert agent.act(obs, 0.0) in range(3)
    assert agent.act(obs, 1.0) in range(3)


def test_learning_updates_weights_and_returns_loss():
    agent = DQNAgent(learn_start=10, batch_size=8)
    env = PongEnv()
    obs, _ = env.reset(seed=0)
    before = agent.q.net[0].weight.detach().clone()
    loss = None
    for _ in range(30):
        a = agent.act(obs, 1.0)
        obs2, r, term, trunc, _ = env.step(a)
        loss = agent.observe(obs, a, r, obs2, term) or loss
        obs = obs2
    assert loss is not None and np.isfinite(loss)
    assert not (agent.q.net[0].weight == before).all()


def test_save_load_roundtrip(tmp_path):
    agent = DQNAgent()
    agent.save(str(tmp_path / "m.pt"))
    loaded = DQNAgent.load(str(tmp_path / "m.pt"))
    obs, _ = PongEnv().reset(seed=1)
    assert agent.act(obs) == loaded.act(obs)


def test_replay_buffer_wraparound():
    from agent.dqn import ReplayBuffer

    buf = ReplayBuffer(capacity=4, obs_dim=6, rng=np.random.default_rng(0))
    for i in range(7):
        s = np.full(6, float(i), dtype=np.float32)
        buf.push(s, i % 3, float(i), s, 0.0)
    assert len(buf) == 4
    assert buf.idx == 3
    s, a, r, s2, d = buf.sample(8)
    assert s.shape == (8, 6) and a.shape == (8,) and r.shape == (8,)


def test_polyak_target_updates():
    agent = DQNAgent(learn_start=4, batch_size=4, train_freq=1, tau=0.1)
    env = PongEnv()
    obs, _ = env.reset(seed=0)
    before_target = agent.target.net[0].weight.detach().clone()
    for _ in range(10):
        obs2, r, term, trunc, _ = env.step(agent.act(obs, 1.0))
        agent.observe(obs, 0, r, obs2, term or (r != 0.0))
        obs = obs2
    assert not (agent.target.net[0].weight == before_target).all()


def test_player_style_profile_and_adaptation(tmp_path):
    from agent.player_model import PlayerStyleProfile
    from game.pong import Pong

    profile = PlayerStyleProfile(player_name="tester")
    g = Pong(rng=np.random.default_rng(0))
    g.reset(serve_dir=-1)
    # Simulate a player who camps near the top and concedes at the bottom
    g.paddle_y[0] = 60.0
    for _ in range(40):
        profile.observe_step(g, player_action=1, point_scored=0, last_hit_side=None, last_hit_offset=None, scored_ball_y=None)
    for _ in range(3):
        profile.observe_step(g, player_action=0, point_scored=1, last_hit_side=None, last_hit_offset=None, scored_ball_y=440.0)
    profile.record_game_end()

    assert profile.bias_y < -0.5
    weak_idx, weak_y = profile.weakest_zone()
    assert weak_idx == 4 and weak_y > 0.5
    assert "top-biased" in profile.style_summary()
    assert "bottom" in profile.style_summary()

    # Save/load roundtrip
    p_path = tmp_path / "tester.json"
    profile.save(p_path)
    loaded = PlayerStyleProfile.load(p_path)
    assert loaded.zone_conceded == profile.zone_conceded

    # Fast adaptation burst works cleanly
    agent = DQNAgent(learn_start=16, batch_size=8, train_freq=2)
    stats = agent.adapt_to_profile(profile, steps=120, seed=0)
    assert stats["steps"] == 120


def test_training_and_report_smoke(tmp_path):
    from training.train import build_parser, train
    from visualization.plot_training import build_report

    out_dir = tmp_path / "models"
    log_csv = tmp_path / "logs" / "train.csv"
    args = build_parser().parse_args([
        "--steps", "120",
        "--eval-every", "60",
        "--eval-episodes", "2",
        "--learn-start", "16",
        "--train-freq", "2",
        "--out", str(out_dir),
        "--log", str(log_csv),
    ])
    train(args)
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "final.pt").exists()
    assert log_csv.exists()

    report_html = build_report(log_csv, tmp_path / "report.html")
    assert report_html.exists()
    assert "<svg" in report_html.read_text()
