"""Behavioral cloning: learn to play exactly like a human from their live play.

The human controls the left paddle while we record ``(left_obs, action)`` every
tick. Both paddles share the same normalized "own side = +1" observation
convention (own paddle at index 4, opponent at index 5), so a policy trained on
the human's left-paddle view can be deployed directly as the right paddle: it
makes the same move the human would in the equivalent situation. The result is
that the human ends up playing against a clone of themselves which improves as
more demonstrations are collected.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

OBS_DIM = 6
N_ACTIONS = 3


class BehaviorCloneNet(nn.Module):
    """MLP policy: observation -> action logits.

    The trunk mirrors :class:`agent.dqn.QNetwork` (two hidden layers) so a clone
    can warm-start a Q-network for the optional "best version" evolution step.
    """

    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS, hidden: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HumanDataStore:
    """Persistent (observation, action) demonstrations grouped by rally outcome.

    Steps are buffered until :meth:`end_rally` is called, which lets us attach a
    single outcome weight to every move of a rally (e.g. reward moves that won a
    point more heavily when building the "best version" of the player).
    """

    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.obs: list[np.ndarray] = []
        self.actions: list[int] = []
        self.weights: list[float] = []
        self._pending: list[tuple[np.ndarray, int]] = []

    def add_step(self, obs, action: int) -> None:
        """Queue one demonstration move. Flushed into the store by :meth:`end_rally`."""
        self._pending.append((np.asarray(obs, dtype=np.float32).reshape(self.obs_dim), int(action)))

    def end_rally(self, weight: float = 1.0) -> None:
        """Commit all moves buffered during the last rally with the given outcome weight."""
        w = float(max(0.0, weight))
        for obs, action in self._pending:
            self.obs.append(obs)
            self.actions.append(action)
            self.weights.append(w)
        self._pending.clear()

    def flush(self, weight: float = 1.0) -> None:
        """Commit any in-progress rally moves (e.g. at game over)."""
        self.end_rally(weight)

    def extend(self, other: "HumanDataStore") -> None:
        other.flush()
        self.obs.extend(other.obs)
        self.actions.extend(other.actions)
        self.weights.extend(other.weights)

    def __len__(self) -> int:
        return len(self.obs)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.obs:
            return (
                np.zeros((0, self.obs_dim), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.float32),
            )
        return (
            np.stack(self.obs).astype(np.float32),
            np.asarray(self.actions, dtype=np.int64),
            np.asarray(self.weights, dtype=np.float32),
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        obs, actions, weights = self.arrays()
        np.savez_compressed(p, obs=obs, actions=actions, weights=weights)

    @classmethod
    def load(cls, path: str | Path) -> "HumanDataStore":
        data = np.load(Path(path), allow_pickle=False)
        obs = np.asarray(data["obs"], dtype=np.float32)
        actions = np.asarray(data["actions"], dtype=np.int64)
        weights = np.asarray(data["weights"], dtype=np.float32) if "weights" in data.files else np.ones(len(actions), np.float32)
        obs_dim = int(obs.shape[1]) if obs.ndim == 2 else OBS_DIM
        store = cls(obs_dim=obs_dim)
        store.obs = [row.astype(np.float32) for row in obs]
        store.actions = [int(a) for a in actions]
        store.weights = [float(w) for w in weights]
        return store

    @classmethod
    def load_or_empty(cls, path: str | Path) -> "HumanDataStore":
        p = Path(path)
        if p.exists():
            try:
                return cls.load(p)
            except (OSError, ValueError, KeyError):
                pass
        return cls()

    def stats(self) -> dict:
        obs, actions, weights = self.arrays()
        if len(obs) == 0:
            return {"samples": 0, "action_counts": [0] * self.n_actions, "mean_weight": 0.0}
        counts = np.bincount(actions, minlength=self.n_actions)
        return {
            "samples": int(len(obs)),
            "action_counts": [int(c) for c in counts],
            "mean_weight": float(np.mean(weights)),
        }


class ImitationAgent:
    """Deployable clone of a human player, acting as the right paddle.

    The network was trained on the human's left-paddle observations, which use
    the same role-relative layout, so it is fed the right-paddle observation
    directly.
    """

    def __init__(self, net: BehaviorCloneNet | None = None, seed: int = 0):
        self.net = net if net is not None else BehaviorCloneNet()
        self.obs_dim = self.net.obs_dim
        self.n_actions = self.net.n_actions
        self.hidden = self.net.hidden
        self.rng = np.random.default_rng(seed)
        self.net.eval()

    @torch.no_grad()
    def act(self, obs, epsilon: float = 0.0, skill: float = 1.0) -> int:
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        if self.rng.random() > skill:
            return int(self.rng.integers(self.n_actions))
        logits = self.net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(logits.argmax(1).item())

    @torch.no_grad()
    def probs(self, obs) -> np.ndarray:
        logits = self.net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return torch.softmax(logits, dim=1).squeeze(0).numpy()

    def q_values(self, obs) -> np.ndarray:
        """Logits exposed for compatibility with code that expects Q-values."""
        with torch.no_grad():
            return self.net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.net.state_dict(),
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "hidden": self.hidden,
            "metadata": metadata or {},
        }
        torch.save(payload, p)

    @classmethod
    def load(cls, path: str | Path, seed: int = 0) -> "ImitationAgent":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        net = BehaviorCloneNet(
            obs_dim=int(ckpt.get("obs_dim", OBS_DIM)),
            n_actions=int(ckpt.get("n_actions", N_ACTIONS)),
            hidden=int(ckpt.get("hidden", 128)),
        )
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, seed=seed)


@dataclass
class CloneMetrics:
    samples: int = 0
    train_accuracy: float = 0.0
    val_accuracy: float = 0.0
    loss: float = 0.0
    val_loss: float = 0.0
    epochs: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def train_behavior_clone(
    store: HumanDataStore,
    epochs: int = 40,
    lr: float = 1e-3,
    batch_size: int = 128,
    val_frac: float = 0.15,
    hidden: int = 128,
    seed: int = 0,
    min_samples: int = 32,
    device: str = "cpu",
) -> tuple[ImitationAgent | None, CloneMetrics]:
    """Supervised behavior cloning of the human policy.

    Uses outcome-weighted cross-entropy so the optional "best version" weighting
    (successful rallies weighted higher) is respected. Returns ``(None, metrics)``
    when there are not yet enough demonstrations.
    """
    obs, actions, weights = store.arrays()
    metrics = CloneMetrics(samples=int(len(obs)))
    if len(obs) < min_samples:
        return None, metrics

    rng = np.random.default_rng(seed)
    n = len(obs)
    perm = rng.permutation(n)
    n_val = int(max(1, round(n * val_frac))) if n >= 20 else 0
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    X = torch.from_numpy(obs)
    y = torch.from_numpy(actions)
    w = torch.from_numpy(weights)
    Xtr, ytr, wtr = X[train_idx], y[train_idx], w[train_idx]
    Xva, yva, wva = X[val_idx], y[val_idx], w[val_idx]

    torch.manual_seed(seed)
    net = BehaviorCloneNet(obs_dim=store.obs_dim, n_actions=store.n_actions, hidden=hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(reduction="none")

    best_state: dict[str, torch.Tensor] | None = None
    best_val = float("inf")
    best_val_acc = best_train_acc = best_loss = 0.0
    patience, stale = 8, 0
    m = len(train_idx)

    epoch = 0
    for epoch in range(max(1, epochs)):
        net.train()
        idx = torch.from_numpy(rng.permutation(m))
        total_loss, correct, seen = 0.0, 0, 0
        for start in range(0, m, batch_size):
            b = idx[start : start + batch_size]
            xb, yb, wb = Xtr[b].to(device), ytr[b].to(device), wtr[b].to(device)
            logits = net(xb)
            per = loss_fn(logits, yb)
            loss = (per * wb).sum() / wb.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(b)
            correct += int((logits.argmax(1) == yb).sum().item())
            seen += len(b)

        train_loss = total_loss / max(1, seen)
        train_acc = correct / max(1, seen)

        if n_val:
            net.eval()
            with torch.no_grad():
                logits = net(Xva.to(device))
                per = loss_fn(logits, yva.to(device))
                wva_d = wva.to(device)
                val_loss = float(((per * wva_d).sum() / wva_d.sum().clamp_min(1e-6)).item())
                val_acc = float((logits.argmax(1) == yva.to(device)).float().mean().item())
        else:
            val_loss, val_acc = train_loss, train_acc

        if val_loss < best_val - 1e-6:
            best_val, best_val_acc, best_train_acc, best_loss = val_loss, val_acc, train_acc, train_loss
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    metrics.train_accuracy = best_train_acc
    metrics.val_accuracy = best_val_acc
    metrics.loss = best_loss
    metrics.val_loss = best_val
    metrics.epochs = epoch + 1
    return ImitationAgent(net, seed=seed), metrics


def evolve_clone(
    clone: ImitationAgent,
    steps: int = 2000,
    lr: float = 1e-4,
    bc_coef: float = 0.25,
    seed: int = 0,
    opponent_skill: float = 0.8,
) -> object:
    """RL fine-tune a clone into a stronger "best version" that still plays like the human.

    Warm-starts a DQN from the clone's trunk and adds a KL penalty toward the
    frozen clone policy on visited states, so the agent improves its win rate
    without drifting far from the player's style. Returns a :class:`DQNAgent`.
    """
    from agent.dqn import DQNAgent
    from agent.opponents import OpponentLeague
    from environment.pong_env import PongEnv

    agent = DQNAgent(hidden=clone.hidden, lr=lr, tau=0.005, train_freq=4, learn_start=256, seed=seed)
    agent.init_from_clone(clone)
    agent.set_style_prior(clone.net, bc_coef)

    env = PongEnv(opponent_skill=opponent_skill)
    league = OpponentLeague(rng=np.random.default_rng(seed + 1))
    _, opp = league.sample(0.0)
    env.set_opponent(opp)
    obs, _ = env.reset(seed=seed)
    eps = 0.05
    try:
        for step in range(1, max(1, steps) + 1):
            progress = step / max(1, steps)
            if step % 2000 == 0:
                eps = max(0.02, eps * 0.9)
            action = agent.act(obs, eps)
            obs2, r, term, trunc, _ = env.step(action)
            rally_done = term or (r != 0.0)
            agent.observe(obs, action, r, obs2, rally_done)
            obs = obs2
            if term or trunc:
                _, opp = league.sample(progress)
                env.set_opponent(opp)
                obs, _ = env.reset()
    finally:
        env.close()
    return agent
