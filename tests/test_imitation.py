import numpy as np
import pytest

from agent.dqn import DQNAgent
from agent.imitation import (
    BehaviorCloneNet,
    HumanDataStore,
    ImitationAgent,
    evolve_clone,
    train_behavior_clone,
)


def _human_policy(obs, rng):
    """A simple, learnable human: track the ball when it approaches own side."""
    ball_y, my_y, vx = float(obs[1]), float(obs[4]), float(obs[2])
    if vx > 0.02:
        diff = ball_y - my_y
        if abs(diff) > 0.08:
            return 2 if diff > 0 else 1
    return 0


def _make_store(n=2500, seed=0):
    rng = np.random.default_rng(seed)
    store = HumanDataStore()
    for _ in range(n):
        obs = rng.uniform(-1, 1, size=6).astype(np.float32)
        store.add_step(obs, _human_policy(obs, rng))
    store.flush(1.0)
    return store, rng


def test_human_data_store_rally_weights_and_roundtrip(tmp_path):
    store = HumanDataStore()
    for _ in range(5):
        store.add_step(np.zeros(6, np.float32), 1)
    store.end_rally(1.5)
    for _ in range(3):
        store.add_step(np.ones(6, np.float32), 2)
    store.end_rally(0.5)

    obs, actions, weights = store.arrays()
    assert len(store) == 8
    assert obs.shape == (8, 6)
    assert actions.tolist() == [1, 1, 1, 1, 1, 2, 2, 2]
    assert weights[:5].tolist() == [1.5] * 5 and weights[5:].tolist() == [0.5] * 3

    path = tmp_path / "moves.npz"
    store.save(path)
    loaded = HumanDataStore.load(path)
    assert len(loaded) == 8
    assert np.allclose(loaded.arrays()[2], weights)


def test_train_behavior_clone_learns_policy():
    store, _ = _make_store()
    clone, metrics = train_behavior_clone(store, epochs=20, seed=0)
    assert clone is not None
    assert metrics.samples == len(store)
    assert metrics.val_accuracy > 0.65


def test_train_behavior_clone_needs_enough_samples():
    store = HumanDataStore()
    store.add_step(np.zeros(6, np.float32), 0)
    store.flush()
    clone, metrics = train_behavior_clone(store, min_samples=32)
    assert clone is None and metrics.samples == 1


def test_imitation_agent_act_and_save_load(tmp_path):
    store, rng = _make_store(n=800)
    clone, _ = train_behavior_clone(store, epochs=10, seed=0)
    assert clone is not None

    obs = rng.uniform(-1, 1, size=6).astype(np.float32)
    assert clone.act(obs) in range(3)
    assert clone.probs(obs).shape == (3,)

    path = tmp_path / "clone.pt"
    clone.save(path, {"player": "tester"})
    loaded = ImitationAgent.load(path)
    assert loaded.act(obs) in range(3)


def test_dqn_warm_start_from_clone_and_style_prior():
    store, rng = _make_store(n=800)
    clone, _ = train_behavior_clone(store, epochs=8, seed=0)
    assert clone is not None

    agent = DQNAgent(hidden=clone.hidden, learn_start=8, batch_size=8, train_freq=1, seed=0)
    agent.init_from_clone(clone)
    agent.set_style_prior(clone.net, 0.2)

    obs = rng.uniform(-1, 1, size=6).astype(np.float32)
    loss = None
    for _ in range(30):
        a = agent.act(obs, 0.5)
        obs2 = rng.uniform(-1, 1, size=6).astype(np.float32)
        loss = agent.observe(obs, a, float(rng.choice([-1, 0, 1])), obs2, True) or loss
    assert loss is not None and np.isfinite(loss)


def test_evolve_clone_returns_playable_agent():
    store, rng = _make_store(n=800)
    clone, _ = train_behavior_clone(store, epochs=8, seed=0)
    assert clone is not None
    evolved = evolve_clone(clone, steps=200, seed=0)
    obs = rng.uniform(-1, 1, size=6).astype(np.float32)
    assert hasattr(evolved, "act")
    assert evolved.act(obs) in range(3)
