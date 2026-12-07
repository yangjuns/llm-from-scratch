from collections.abc import Callable
from math import isfinite
from typing import Literal

import torch
from transformers import PreTrainedTokenizerBase

from cs336_alignment.log_probs import get_response_log_probs
from cs336_alignment.policy_gradient import aggregate_loss_across_microbatch, compute_policy_gradient_loss
from cs336_alignment.rewards import compute_group_normalized_rewards, compute_rollout_rewards
from cs336_alignment.tokenization import tokenize_prompt_and_output


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Run one standard on-policy GRPO update over a rollout batch."""
    if (
        baseline != "mean"
        or advantage_normalizer != "std"
        or importance_reweighting_method != "none"
        or loss_normalization != "sequence"
    ):
        raise NotImplementedError("Only standard on-policy GRPO is supported.")
    batch_size = len(rollout_responses)
    if batch_size == 0 or len(repeated_prompts) != batch_size or len(repeated_ground_truths) != batch_size:
        raise ValueError("Prompts, responses, and ground truths must be nonempty and have equal length.")
    if not 1 <= gradient_accumulation_steps <= batch_size:
        raise ValueError("gradient_accumulation_steps must be between 1 and the batch size.")
    if max_grad_norm is not None and (not isfinite(max_grad_norm) or max_grad_norm < 0):
        raise ValueError("max_grad_norm must be finite and nonnegative.")

    raw_rewards, reward_metadata = compute_rollout_rewards(
        reward_fn, rollout_responses, repeated_ground_truths
    )
    advantages, advantage_metadata = compute_group_normalized_rewards(
        raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer
    )
    batch = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    if not batch["response_mask"].any(dim=-1).all():
        raise ValueError("Each sequence must have at least one response token.")

    parameters = list(model.parameters())
    if not parameters:
        raise ValueError("The model must have parameters.")
    device = parameters[0].device
    batch = {key: value.to(device) for key, value in batch.items()}
    advantages = advantages.to(device)

    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device)
    entropy_sum = torch.zeros((), device=device)
    token_count = batch["response_mask"].sum()
    microbatch_size, remainder = divmod(batch_size, gradient_accumulation_steps)
    start = 0
    for index in range(gradient_accumulation_steps):
        size = microbatch_size + (index < remainder)
        end = start + size
        microbatch_mask = batch["response_mask"][start:end]
        output = get_response_log_probs(
            model, batch["input_ids"][start:end], batch["labels"][start:end], return_token_entropy=True
        )
        token_loss, _ = compute_policy_gradient_loss(
            advantages[start:end], output["log_probs"], importance_reweighting_method
        )
        microbatch_loss = aggregate_loss_across_microbatch(token_loss, microbatch_mask)
        weighted_loss = microbatch_loss * (size / batch_size)
        weighted_loss.backward()
        total_loss = total_loss + weighted_loss.detach()
        entropy_sum = entropy_sum + output["token_entropy"].detach().masked_fill(~microbatch_mask, 0).sum()
        start = end

    grad_norm = torch.nn.utils.clip_grad_norm_(
        parameters, max_grad_norm if max_grad_norm is not None else float("inf"), error_if_nonfinite=True
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    metadata: dict[str, torch.Tensor | float] = {
        **reward_metadata,
        "mean_group_std": advantage_metadata["mean_group_std"],
        "loss": total_loss,
        "gradient_norm": grad_norm.detach(),
        "token_entropy": entropy_sum / token_count,
    }
    return total_loss, metadata
