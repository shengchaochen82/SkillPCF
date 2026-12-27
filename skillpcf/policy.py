"""Span-wise skill selection and PPO for an evolving skill bank."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def ordered_stats(logits: Tensor, actions: list[int]) -> tuple[Tensor, Tensor]:
    """Joint log probability and a chain-rule entropy estimate for a ranked draw.

    Each row conditions on the preceding picks. Summing the conditional entropies
    estimates joint entropy over sampled prefixes without enumerating permutations.
    """
    if len(set(actions)) != len(actions) or any(i < 0 or i >= len(logits) for i in actions):
        raise ValueError("Ordered actions must be distinct indices in the skill bank")
    if not actions:
        zero = logits.sum() * 0
        return zero, zero
    picks = torch.tensor(actions, device=logits.device)
    chosen = F.one_hot(picks, num_classes=len(logits))
    blocked = (chosen.cumsum(0) - chosen).bool()
    log_probs = logits.expand_as(blocked).masked_fill(blocked, -torch.inf).log_softmax(1)
    logp = log_probs.gather(1, picks[:, None]).sum()
    # Empty positions contribute zero to entropy, including in the backward pass.
    entropy = -(log_probs.exp() * log_probs.masked_fill(blocked, 0)).sum()
    return logp, entropy


class Policy(nn.Module):
    """Project concatenated span and memory embeddings into the skill space."""

    def __init__(self, width: int, hidden: int = 256):
        super().__init__()
        self.width = width
        self.context = nn.Sequential(nn.Linear(2 * width, hidden), nn.Tanh())
        self.project = nn.Linear(hidden, width)
        self.critic = nn.Linear(hidden, 1)

    def optimizer(self) -> torch.optim.AdamW:
        return torch.optim.AdamW(self.parameters(), lr=1e-4)

    def forward(self, state: Tensor, skills: Tensor, bias: Tensor | None = None):
        if state.shape != (2 * self.width,) or skills.ndim != 2 or skills.size(1) != self.width:
            raise ValueError("Expected state [2*width] and skills [n, width]")
        hidden = self.context(state.to(self.project.weight))
        logits = skills.to(hidden) @ self.project(hidden)
        if bias is not None:
            if bias.shape != logits.shape:
                raise ValueError("Expected one exploration bias per skill")
            logits = logits + bias.to(logits)
        return logits, self.critic(hidden).squeeze(-1)

    @torch.no_grad()
    def select(
        self, state: Tensor, skills: Tensor, k: int, *, training: bool, bias: Tensor | None = None
    ) -> tuple[list[int], float, float]:
        if k < 0:
            raise ValueError("k cannot be negative")
        logits, value = self(state, skills, bias)
        scores = logits
        if training:
            # For E ~ Exp(1), -log(E) is standard Gumbel noise.
            scores = logits - torch.empty_like(logits).exponential_().log()
        actions = scores.topk(min(k, len(scores))).indices.tolist()
        logp, _ = ordered_stats(logits, actions)
        return actions, logp.item(), value.item()


@dataclass
class Step:
    state: Tensor
    skills: Tensor
    actions: list[int]
    logp: float
    value: float
    reward: float
    bias: Tensor | None = None

    def __post_init__(self):
        # Preserve the behavior policy's bank and exploration schedule for replay.
        self.state = self.state.detach().clone()
        self.skills = self.skills.detach().clone()
        self.actions = list(self.actions)
        if self.bias is not None:
            self.bias = self.bias.detach().clone()


def redistribute(
    process: list[float], terminal: float, decay: float = 0.9, beta: float = 0.6
) -> list[float]:
    """Add normalized exponential credit and a direct final-span reward."""
    if not 0 < decay < 1 or not 0 <= beta <= 1:
        raise ValueError("Expected 0 < decay < 1 and 0 <= beta <= 1")
    if not process:
        return []
    weights = [decay**i for i in reversed(range(len(process)))]
    scale = (1 - beta) * terminal / sum(weights)
    rewards = [r + scale * w for r, w in zip(process, weights, strict=True)]
    rewards[-1] += beta * terminal
    return rewards


def gae(episode: list[Step], gamma: float = 0.99, lam: float = 0.95):
    """Return advantages and lambda-returns for one terminal trajectory."""
    advantages = [0.0] * len(episode)
    next_value = advantage = 0.0
    for i in reversed(range(len(episode))):
        step = episode[i]
        delta = step.reward + gamma * next_value - step.value
        advantage = delta + gamma * lam * advantage
        advantages[i] = advantage
        next_value = step.value
    returns = [a + step.value for a, step in zip(advantages, episode, strict=True)]
    return advantages, returns


def update(
    policy: Policy,
    optimizer: torch.optim.Optimizer,
    episodes: list[list[Step]],
    *,
    epochs: int = 4,
    minibatch: int = 32,
) -> dict[str, float]:
    """Optimize the clipped surrogate on fixed per-episode targets."""
    if epochs < 1 or minibatch < 1:
        raise ValueError("epochs and minibatch must be positive")
    steps, advantages, returns = [], [], []
    for episode in episodes:
        adv, ret = gae(episode)
        steps.extend(episode)
        advantages.extend(adv)
        returns.extend(ret)

    keys = ("loss", "policy_loss", "value_loss", "entropy")
    if not steps:
        return dict.fromkeys(keys, 0.0)
    ref = next(policy.parameters())
    old_logp = ref.new_tensor([s.logp for s in steps])
    targets = ref.new_tensor(returns)
    weights = ref.new_tensor(advantages)
    std = weights.std(unbiased=False)
    if std > 1e-8:
        weights = (weights - weights.mean()) / std

    totals = ref.new_zeros(len(keys))
    for _ in range(epochs):
        order = torch.randperm(len(steps)).tolist()
        for start in range(0, len(steps), minibatch):
            ids = order[start : start + minibatch]
            outputs = []
            for i in ids:
                step = steps[i]
                logits, value = policy(step.state, step.skills, step.bias)
                outputs.append((*ordered_stats(logits, step.actions), value))
            logp, entropy, values = map(torch.stack, zip(*outputs, strict=True))
            ratio = (logp - old_logp[ids]).exp()
            adv = weights[ids]
            actor = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            critic = F.mse_loss(values, targets[ids])
            loss = actor + 0.5 * critic - 0.01 * entropy.mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            totals += len(ids) * torch.stack((loss, actor, critic, entropy.mean())).detach()
    return dict(zip(keys, (totals / (epochs * len(steps))).tolist(), strict=True))
