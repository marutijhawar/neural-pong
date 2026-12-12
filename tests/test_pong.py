import numpy as np
from gymnasium.utils.env_checker import check_env

from environment.pong_env import PongEnv
from game import pong
from game.pong import Pong


def make(seed=0):
    g = Pong(rng=np.random.default_rng(seed))
    g.reset(serve_dir=1)
    return g


def test_wall_bounce_keeps_ball_in_bounds():
    g = make()
    g.ball[:] = [pong.WIDTH / 2, 8]
    g.vel[:] = [0.0, -7.0]
    g.step(0, 0)
    assert g.vel[1] > 0 and g.ball[1] >= pong.BALL_R


def test_paddle_returns_ball():
    g = make()
    g.ball[:] = [pong.WIDTH - pong.PADDLE_W - 8, g.paddle_y[1]]
    g.vel[:] = [7.0, 0.0]
    assert g.step(0, 0) == 0 and g.vel[0] < 0


def test_miss_scores_for_other_side():
    g = make()
    g.paddle_y[1] = 40
    g.ball[:] = [pong.WIDTH - 2, 400]
    g.vel[:] = [7.0, 0.0]
    assert g.step(0, 0) == -1 and g.score == [1, 0]


def test_paddle_clamped():
    g = make()
    for _ in range(200):
        g.step(1, 2)
    assert g.paddle_y[0] == pong.PADDLE_H / 2
    assert g.paddle_y[1] == pong.HEIGHT - pong.PADDLE_H / 2


def test_env_passes_gymnasium_checker():
    check_env(PongEnv(), skip_render_check=True)


def test_env_episode_terminates_and_is_seeded():
    def rollout(seed):
        env = PongEnv(max_steps=20000)
        obs, _ = env.reset(seed=seed)
        trace = [obs]
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(0)
            trace.append(obs)
            done = term or trunc
        return np.array(trace), info["score"]

    (a, sa), (b, sb) = rollout(3), rollout(3)
    assert np.array_equal(a, b) and sa == sb and max(sa) == 5


def test_rgb_render_shape():
    env = PongEnv(render_mode="rgb_array")
    env.reset(seed=0)
    assert env.render().shape == (pong.HEIGHT, pong.WIDTH, 3)
    env.close()


def test_cannot_save_ball_from_behind_paddle():
    g = make()
    # Ball has already passed behind the right paddle face (WIDTH - PADDLE_W = 630)
    g.paddle_y[1] = 240.0
    g.ball[:] = [pong.WIDTH - pong.PADDLE_W + 2.0, 240.0]
    g.vel[:] = [10.0, 0.0]
    res = g.step(0, 0)
    assert res == -1 and g.vel[0] > 0


def test_rally_hits_and_last_hit_tracked():
    g = make()
    g.ball[:] = [pong.WIDTH - pong.PADDLE_W - 8, g.paddle_y[1] + 20.0]
    g.vel[:] = [7.0, 0.0]
    assert g.step(0, 0) == 0
    assert g.rally_hits == 1
    assert g.last_hit_side == 1
    assert g.last_hit_offset is not None and g.last_hit_offset > 0


def test_mirror_obs_and_pluggable_opponent():
    from environment.pong_env import mirror_obs

    obs = np.array([0.5, -0.25, 0.4, -0.1, 0.3, -0.7], dtype=np.float32)
    m = mirror_obs(obs)
    assert np.allclose(m, [-0.5, -0.25, -0.4, -0.1, -0.7, 0.3])
    assert np.allclose(mirror_obs(m), obs)

    called = {"n": 0}

    def always_up(left_obs, game, rng):
        called["n"] += 1
        return 1

    env = PongEnv(opponent=always_up)
    env.reset(seed=0)
    _, _, _, _, info = env.step(0)
    assert called["n"] == 1
    assert info["left_action"] == 1
    env.close()
