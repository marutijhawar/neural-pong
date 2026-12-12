"""Double/Dueling DQN agent with Polyak target updates, rich checkpoints, and online adaptation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int = 6, n_actions: int = 3, hidden: int = 128, dueling: bool = True):
        super().__init__()
        self.dueling = dueling
        if dueling:
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
            )
            self.value_head = nn.Linear(hidden, 1)
            self.adv_head = nn.Linear(hidden, n_actions)
        else:
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, n_actions),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        if not self.dueling:
            return h
        v = self.value_head(h)
        a = self.adv_head(h)
        return v + a - a.mean(dim=-1, keepdim=True)


class ReplayBuffer:
    """Fixed-size ring buffer of (s, a, r, s', done) transitions."""

    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity, self.rng = capacity, rng
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.idx = 0
        self.size = 0

    def push(self, s, a, r, s2, done):
        i = self.idx
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, done
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        ix = self.rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.s[ix]),
            torch.from_numpy(self.a[ix]),
            torch.from_numpy(self.r[ix]),
            torch.from_numpy(self.s2[ix]),
            torch.from_numpy(self.done[ix]),
        )

    def __len__(self):
        return self.size


class DQNAgent:
    def __init__(
        self,
        obs_dim: int = 6,
        n_actions: int = 3,
        hidden: int = 128,
        lr: float = 5e-4,
        gamma: float = 0.99,
        batch_size: int = 64,
        buffer_size: int = 100_000,
        target_update: int = 1000,
        tau: float = 0.005,
        train_freq: int = 4,
        learn_start: int = 2000,
        dueling: bool = True,
        seed: int = 0,
    ):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden = hidden
        self.dueling = dueling
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.tau = tau
        self.train_freq = max(1, int(train_freq))
        self.learn_start = learn_start
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.q = QNetwork(obs_dim, n_actions, hidden, dueling=dueling)
        self.target = QNetwork(obs_dim, n_actions, hidden, dueling=dueling)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, self.rng)
        self.updates = 0
        self._env_steps = 0
        self.last_q_mean: float = 0.0
        # Optional frozen behavior-clone policy used to keep RL fine-tuning on-style.
        self.style_prior = None
        self.style_coef: float = 0.0

    @staticmethod
    def _clone_trunk(clone) -> "nn.Sequential":
        """Return the MLP trunk of a BehaviorCloneNet / ImitationAgent."""
        net = getattr(clone, "net", clone)
        return getattr(net, "net", net)

    def init_from_clone(self, clone) -> None:
        """Warm-start the Q-network trunk from a behavior-cloned policy."""
        with torch.no_grad():
            try:
                trunk = self._clone_trunk(clone)
                self.q.net[0].weight.copy_(trunk[0].weight)
                self.q.net[0].bias.copy_(trunk[0].bias)
                self.q.net[2].weight.copy_(trunk[2].weight)
                self.q.net[2].bias.copy_(trunk[2].bias)
            except (AttributeError, IndexError):
                pass
            self.target.load_state_dict(self.q.state_dict())

    def set_style_prior(self, prior_net, coef: float = 0.1) -> None:
        """Regularize learning toward a frozen clone policy (KL penalty)."""
        self.style_prior = prior_net
        self.style_coef = float(coef)

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)
        for group in self.opt.param_groups:
            group["lr"] = self.lr

    @torch.no_grad()
    def act(self, obs, epsilon: float = 0.0, skill: float = 1.0) -> int:
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        # Skill-based: with probability (1 - skill), take a random action instead of the greedy one.
        # skill=1.0 means always take the best action (no change from default).
        # skill<1.0 introduces occasional imperfections.
        if self.rng.random() > skill:
            return int(self.rng.integers(self.n_actions))
        q_vals = self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q_vals.argmax(1).item())

    @torch.no_grad()
    def q_values(self, obs) -> np.ndarray:
        return self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()

    def observe(self, s, a, r, s2, done: bool) -> float | None:
        """Store a transition and periodically do one learning step. Returns the loss if one happened."""
        self.buffer.push(s, a, r, s2, float(done))
        self._env_steps += 1
        if len(self.buffer) < max(self.learn_start, self.batch_size):
            return None
        if self._env_steps % self.train_freq != 0:
            return None
        return self._learn()

    def _learn(self, batch_size: int | None = None) -> float:
        s, a, r, s2, done = self.buffer.sample(batch_size or self.batch_size)
        q_all = self.q(s)
        q_sa = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
        self.last_q_mean = float(q_all.detach().max(1).values.mean().item())
        with torch.no_grad():
            # Double DQN: online net picks the action, target net scores it.
            best = self.q(s2).argmax(1, keepdim=True)
            target = r + self.gamma * (1.0 - done) * self.target(s2).gather(1, best).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q_sa, target)
        if self.style_prior is not None and self.style_coef > 0.0:
            # KL(prior || policy): keep fine-tuning close to the human's cloned style.
            with torch.no_grad():
                prior_logits = self.style_prior(s)
            log_policy = torch.log_softmax(q_all, dim=1)
            log_prior = torch.log_softmax(prior_logits, dim=1)
            kl = (log_prior.exp() * (log_prior - log_policy)).sum(dim=1).mean()
            loss = loss + self.style_coef * kl
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.updates += 1
        if self.tau > 0.0:
            with torch.no_grad():
                for tp, p in zip(self.target.parameters(), self.q.parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
        elif self.updates % self.target_update == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def observe_online(self, s, a, r, s2, done: bool, lr: float = 1e-4, min_buffer: int = 128) -> float | None:
        """Conservative online learning step during live Human-vs-Agent play."""
        self.buffer.push(s, a, r, s2, float(done))
        self._env_steps += 1
        if len(self.buffer) < max(min_buffer, self.batch_size):
            return None
        if self._env_steps % self.train_freq != 0:
            return None
        prev_lr = self.lr
        self.set_lr(lr)
        try:
            return self._learn()
        finally:
            self.set_lr(prev_lr)

    def adapt_to_profile(
        self,
        profile,
        steps: int = 3000,
        lr: float = 1.5e-4,
        eps: float = 0.08,
        seed: int = 0,
    ) -> dict:
        """Fast simulated fine-tuning against a human's PlayerStyleProfile + strong defense anchor.

        Mixes 70% play against the player's digital twin (to exploit their detected habits & weak zones)
        with 30% play against a strong predictive bot (so the agent never forgets solid defense).
        """
        from agent.opponents import PredictiveOpponent
        from environment.pong_env import PongEnv

        mimic = profile.to_mimic_opponent()
        anchor = PredictiveOpponent(skill=0.95, noise_px=8.0, edge_aim=0.5)
        rng = np.random.default_rng(seed)

        env = PongEnv(points_to_win=5, opponent=mimic)
        prev_lr = self.lr
        self.set_lr(lr)
        losses: list[float] = []
        wins, games = 0, 0

        try:
            obs, _ = env.reset(seed=seed)
            for _ in range(steps):
                a = self.act(obs, eps)
                obs2, r, term, trunc, info = env.step(a)
                # Rally-level terminal boundary prevents bootstrapping across point resets
                rally_done = term or (r != 0.0)
                loss = self.observe(obs, a, r, obs2, rally_done)
                if loss is not None:
                    losses.append(loss)
                obs = obs2
                if term or trunc:
                    opp_s, me_s = info["score"]
                    wins += int(me_s > opp_s)
                    games += 1
                    use_mimic = rng.random() < 0.70
                    env.set_opponent(mimic if use_mimic else anchor)
                    obs, _ = env.reset()
        finally:
            self.set_lr(prev_lr)
            env.close()

        return {
            "steps": steps,
            "games": games,
            "win_rate": wins / games if games else 0.0,
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
        }

    def clone_eval(self) -> "DQNAgent":
        """Return a lightweight frozen copy of this agent for self-play or evaluation."""
        copy = DQNAgent(
            obs_dim=self.obs_dim,
            n_actions=self.n_actions,
            hidden=self.hidden,
            dueling=self.dueling,
            buffer_size=1,
        )
        copy.q.load_state_dict(self.q.state_dict())
        copy.target.load_state_dict(self.q.state_dict())
        copy.q.eval()
        return copy

    def save(self, path: str | Path, metadata: dict | None = None):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.q.state_dict(),
            "target_state_dict": self.target.state_dict(),
            "opt_state_dict": self.opt.state_dict(),
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "hidden": self.hidden,
            "dueling": self.dueling,
            "updates": self.updates,
            "metadata": metadata or {},
        }
        torch.save(payload, p)

    @classmethod
    def load(cls, path: str | Path, load_optimizer: bool = False) -> "DQNAgent":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        obs_dim = int(ckpt.get("obs_dim", 6))
        n_actions = int(ckpt.get("n_actions", 3))
        hidden = int(ckpt.get("hidden", 128))
        # Legacy Milestone-2 checkpoints did not have a 'dueling' key
        dueling = bool(ckpt.get("dueling", False))
        agent = cls(obs_dim=obs_dim, n_actions=n_actions, hidden=hidden, dueling=dueling)
        agent.q.load_state_dict(ckpt["state_dict"])
        agent.target.load_state_dict(ckpt.get("target_state_dict", ckpt["state_dict"]))
        agent.updates = int(ckpt.get("updates", 0))
        if load_optimizer and "opt_state_dict" in ckpt:
            agent.opt.load_state_dict(ckpt["opt_state_dict"])
        return agent
