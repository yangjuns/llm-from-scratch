from collections.abc import Callable
from math import isfinite
from statistics import fmean
from typing import Literal

import torch


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Score each response against its ground truth and summarize reward components."""
    if not rollout_responses or len(rollout_responses) != len(repeated_ground_truths):
        raise ValueError("Responses and ground truths must be nonempty and have equal length.")

    rewards = [
        reward_fn(response, ground_truth)
        for response, ground_truth in zip(rollout_responses, repeated_ground_truths)
    ]
    raw_rewards = torch.tensor([reward["reward"] for reward in rewards], dtype=torch.float32)
    metadata = {
        "mean_reward": fmean(reward["reward"] for reward in rewards),
        "mean_format_reward": fmean(reward["format_reward"] for reward in rewards),
        "mean_answer_reward": fmean(reward["answer_reward"] for reward in rewards),
    }
    return raw_rewards, metadata


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Normalize rewards within each group using the GRPO mean baseline."""
    if baseline != "mean" or advantage_normalizer != "std":
        raise NotImplementedError("Only the mean baseline and std normalizer are supported.")
    if raw_rewards.ndim != 1 or raw_rewards.numel() == 0:
        raise ValueError("raw_rewards must be a nonempty one-dimensional tensor.")
    if not raw_rewards.is_floating_point():
        raise ValueError("raw_rewards must have a floating-point dtype.")
    if group_size < 2 or raw_rewards.numel() % group_size != 0:
        raise ValueError("group_size must be at least 2 and divide the number of rewards.")
    if not isfinite(advantage_eps) or advantage_eps <= 0:
        raise ValueError("advantage_eps must be finite and positive.")

    grouped_rewards = raw_rewards.reshape(-1, group_size)
    group_means = grouped_rewards.mean(dim=-1, keepdim=True)
    group_stds = grouped_rewards.std(dim=-1, keepdim=True)
    advantages = (grouped_rewards - group_means) / (group_stds + advantage_eps)

    metadata = {
        "mean_reward": raw_rewards.mean().item(),
        "mean_group_std": group_stds.mean().item(),
    }
    return advantages.reshape(-1), metadata
