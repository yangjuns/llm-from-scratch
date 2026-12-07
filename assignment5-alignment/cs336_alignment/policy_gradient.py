from typing import Literal

import torch


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the on-policy loss for each token without aggregating."""
    if importance_reweighting_method != "none":
        raise NotImplementedError("Only on-policy loss without importance reweighting is supported.")
    if policy_log_probs.ndim != 2:
        raise ValueError("policy_log_probs must have shape (batch_size, sequence_length).")
    batch_size = policy_log_probs.shape[0]
    if raw_rewards_or_advantages.shape not in ((batch_size,), (batch_size, 1)):
        raise ValueError("raw_rewards_or_advantages must have shape (batch_size,) or (batch_size, 1).")

    advantages = raw_rewards_or_advantages.reshape(batch_size, 1)
    return -advantages * policy_log_probs, {}


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """Average response-token losses per sequence, then across the batch."""
    if loss_normalization != "sequence":
        raise NotImplementedError("Only sequence loss normalization is supported.")
    if per_token_policy_gradient_loss.ndim != 2 or per_token_policy_gradient_loss.numel() == 0:
        raise ValueError("per_token_policy_gradient_loss must be a nonempty two-dimensional tensor.")
    if mask.shape != per_token_policy_gradient_loss.shape:
        raise ValueError("mask must have the same shape as per_token_policy_gradient_loss.")

    response_mask = mask.bool()
    token_counts = response_mask.sum(dim=-1)
    if torch.any(token_counts == 0):
        raise ValueError("Each sequence must have at least one response token.")
    token_losses = per_token_policy_gradient_loss.masked_fill(~response_mask, 0)
    return (token_losses.sum(dim=-1) / token_counts).mean()
