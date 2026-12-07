from collections.abc import Callable
from statistics import fmean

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
