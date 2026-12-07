from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from .adapters import (
    run_aggregate_loss_across_microbatch as aggregate_loss_across_microbatch,
    run_compute_group_normalized_rewards as compute_group_normalized_rewards,
    run_compute_policy_gradient_loss as compute_policy_gradient_loss,
    run_compute_rollout_rewards as compute_rollout_rewards,
    run_get_response_log_probs as get_response_log_probs,
    run_grpo_train_step as grpo_train_step,
    run_tokenize_prompt_and_output as tokenize_prompt_and_output,
)


def _train_step_snapshot(
    model: torch.nn.Module,
    loss: torch.Tensor,
    metadata: dict[str, torch.Tensor | float],
) -> dict[str, torch.Tensor]:
    del metadata
    output = {
        "loss": loss.detach(),
    }
    for name, param in model.named_parameters():
        output[f"param.{name}"] = param.detach()
    return output


def _train_step_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=1e-3)


def test_tokenize_prompt_and_output(numpy_snapshot, prompt_strs, output_strs, tokenizer):
    output = tokenize_prompt_and_output(
        prompt_strs=prompt_strs,
        output_strs=output_strs,
        tokenizer=tokenizer,
    )
    numpy_snapshot.assert_match(output)


def test_tokenize_prompt_and_output_masks_response_and_padding(tokenizer):
    output = tokenize_prompt_and_output(
        prompt_strs=["Hello", "This is", ""],
        output_strs=["world", "", "Hello world"],
        tokenizer=tokenizer,
    )

    assert output["input_ids"].tolist() == [[3], [5], [3]]
    assert output["labels"].tolist() == [[4], [6], [4]]
    assert output["response_mask"].tolist() == [[True], [False], [True]]


def test_tokenize_prompt_and_output_pads_shorter_sequences(tokenizer):
    output = tokenize_prompt_and_output(
        prompt_strs=["Hello", "This is"],
        output_strs=["world", "a test"],
        tokenizer=tokenizer,
    )

    assert output["input_ids"].tolist() == [[3, 4, 0], [5, 6, 7]]
    assert output["labels"].tolist() == [[4, 0, 0], [6, 7, 8]]
    assert output["response_mask"].tolist() == [[True, False, False], [False, True, True]]


def test_tokenize_prompt_and_output_rejects_mismatched_lists(tokenizer):
    with pytest.raises(ValueError, match="equal length"):
        tokenize_prompt_and_output(["Hello"], [], tokenizer)


def test_tokenize_prompt_and_output_uses_eos_when_padding_is_unset(tokenizer):
    tokenizer.pad_token = None
    output = tokenize_prompt_and_output(
        prompt_strs=["Hello", "This is"],
        output_strs=["world", "a test"],
        tokenizer=tokenizer,
    )

    assert output["labels"].tolist() == [[4, 1, 1], [6, 7, 8]]
    assert output["response_mask"].tolist() == [[True, False, False], [False, True, True]]


def test_tokenize_prompt_and_output_requires_padding_token_for_unequal_lengths(tokenizer):
    tokenizer.pad_token = None
    tokenizer.eos_token = None

    with pytest.raises(ValueError, match="pad or EOS"):
        tokenize_prompt_and_output(["Hello", "This is"], ["world", "a test"], tokenizer)


def test_get_response_log_probs(numpy_snapshot, model, input_ids, labels):
    output = get_response_log_probs(
        model=model,
        input_ids=input_ids,
        labels=labels,
        return_token_entropy=True,
    )
    numpy_snapshot.assert_match(output)


def test_get_response_log_probs_selects_labels_and_preserves_gradients():
    class FixedLogitsModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([[[0.0, 0.0], [0.0, 1000.0]]]))

        def forward(self, input_ids):
            return SimpleNamespace(logits=self.logits)

    model = FixedLogitsModel()
    output = get_response_log_probs(
        model=model,
        input_ids=torch.tensor([[0, 1]]),
        labels=torch.tensor([[1, 0]]),
        return_token_entropy=True,
    )

    torch.testing.assert_close(output["log_probs"], torch.tensor([[-torch.log(torch.tensor(2.0)), -1000.0]]))
    torch.testing.assert_close(output["token_entropy"], torch.tensor([[torch.log(torch.tensor(2.0)), 0.0]]))
    output["log_probs"].sum().backward()
    assert model.logits.grad is not None
    assert torch.isfinite(model.logits.grad).all()
    assert model.logits.grad.abs().sum() > 0


def test_get_response_log_probs_entropy_is_optional(model, input_ids, labels):
    with torch.no_grad():
        output = get_response_log_probs(model, input_ids, labels, return_token_entropy=False)

    assert set(output) == {"log_probs"}
    assert output["log_probs"].shape == labels.shape
    assert not output["log_probs"].requires_grad


def test_get_response_log_probs_entropy_handles_masked_tokens():
    class MaskedLogitsModel(torch.nn.Module):
        def forward(self, input_ids):
            return SimpleNamespace(logits=torch.tensor([[[0.0, -torch.inf]]]))

    output = get_response_log_probs(
        MaskedLogitsModel(), torch.tensor([[0]]), torch.tensor([[0]]), return_token_entropy=True
    )

    torch.testing.assert_close(output["log_probs"], torch.zeros(1, 1))
    torch.testing.assert_close(output["token_entropy"], torch.zeros(1, 1))


def test_compute_rollout_rewards(numpy_snapshot, reward_fn, rollout_responses, repeated_ground_truths):
    raw_rewards, _ = compute_rollout_rewards(
        reward_fn=reward_fn,
        rollout_responses=rollout_responses,
        repeated_ground_truths=repeated_ground_truths,
    )

    numpy_snapshot.assert_match(raw_rewards)


def test_compute_rollout_rewards_pairs_responses_and_reports_means():
    calls = []

    def reward_fn(response, ground_truth):
        calls.append((response, ground_truth))
        correct = float(response == ground_truth)
        return {"reward": correct, "format_reward": 1.0, "answer_reward": correct}

    rewards, metadata = compute_rollout_rewards(
        reward_fn, ["first", "wrong", "last"], ["first", "second", "last"]
    )

    assert calls == [("first", "first"), ("wrong", "second"), ("last", "last")]
    torch.testing.assert_close(rewards, torch.tensor([1.0, 0.0, 1.0]))
    assert metadata["mean_reward"] == pytest.approx(2 / 3)
    assert metadata["mean_format_reward"] == 1.0
    assert metadata["mean_answer_reward"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("responses", "ground_truths"),
    [([], []), (["response"], []), ([], ["answer"])],
)
def test_compute_rollout_rewards_rejects_empty_or_mismatched_lists(responses, ground_truths):
    with pytest.raises(ValueError, match="nonempty and have equal length"):
        compute_rollout_rewards(lambda response, ground_truth: {}, responses, ground_truths)


def test_compute_group_normalized_rewards_grpo(numpy_snapshot, advantage_eps):
    raw_rewards = torch.tensor([1.0, 0.0, 0.0, 1.0])
    advantages, _ = compute_group_normalized_rewards(
        raw_rewards=raw_rewards,
        group_size=2,
        baseline="mean",
        advantage_eps=advantage_eps,
        advantage_normalizer="std",
    )

    numpy_snapshot.assert_match(
        {
            "advantages": advantages,
        }
    )


def test_compute_group_normalized_rewards_grpo_constant_and_mixed_groups():
    rewards = torch.tensor([2.0, 2.0, 2.0, 1.0, 2.0, 3.0])
    advantages, metadata = compute_group_normalized_rewards(
        rewards, group_size=3, advantage_eps=0.1
    )

    torch.testing.assert_close(
        advantages, torch.tensor([0.0, 0.0, 0.0, -1 / 1.1, 0.0, 1 / 1.1])
    )
    assert metadata["mean_reward"] == pytest.approx(2.0)
    assert metadata["mean_group_std"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("rewards", "group_size", "epsilon"),
    [
        (torch.tensor([]), 2, 1e-6),
        (torch.tensor([[1.0, 2.0]]), 2, 1e-6),
        (torch.tensor([1, 2]), 2, 1e-6),
        (torch.tensor([1.0, 2.0]), 1, 1e-6),
        (torch.tensor([1.0, 2.0, 3.0]), 2, 1e-6),
        (torch.tensor([1.0, 2.0]), 2, 0.0),
    ],
)
def test_compute_group_normalized_rewards_grpo_rejects_invalid_input(rewards, group_size, epsilon):
    with pytest.raises(ValueError):
        compute_group_normalized_rewards(rewards, group_size, advantage_eps=epsilon)


def test_compute_group_normalized_rewards_grpo_rejects_unsupported_variants():
    with pytest.raises(NotImplementedError):
        compute_group_normalized_rewards(torch.tensor([1.0, 0.0]), 2, baseline="none")
    with pytest.raises(NotImplementedError):
        compute_group_normalized_rewards(torch.tensor([1.0, 0.0]), 2, advantage_normalizer="none")


def test_compute_group_normalized_rewards_drgrpo(numpy_snapshot):
    advantages, _ = compute_group_normalized_rewards(
        raw_rewards=torch.tensor([1.0, 0.0, 0.0, 1.0]),
        group_size=2,
        baseline="mean",
        advantage_normalizer="none",
    )
    no_baseline_advantages, _ = compute_group_normalized_rewards(
        raw_rewards=torch.tensor([1.0, 0.0, 0.0, 1.0]),
        group_size=2,
        baseline="none",
        advantage_normalizer="none",
    )

    numpy_snapshot.assert_match(
        {
            "advantages": advantages,
            "no_baseline_advantages": no_baseline_advantages,
        }
    )


def test_compute_group_normalized_rewards_maxrl(numpy_snapshot):
    advantages, _ = compute_group_normalized_rewards(
        raw_rewards=torch.tensor([1.0, 0.0, 0.0, 1.0]),
        group_size=2,
        baseline="mean",
        advantage_normalizer="mean",
    )

    numpy_snapshot.assert_match(advantages)


def test_compute_policy_gradient_loss_on_policy(numpy_snapshot, raw_rewards_or_advantages, policy_log_probs):
    loss, _ = compute_policy_gradient_loss(
        raw_rewards_or_advantages=raw_rewards_or_advantages,
        policy_log_probs=policy_log_probs,
        importance_reweighting_method="none",
    )

    numpy_snapshot.assert_match(loss)


@pytest.mark.parametrize("column_vector", [False, True])
def test_compute_policy_gradient_loss_on_policy_broadcasts_per_sequence_and_preserves_gradients(column_vector):
    log_probs = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]], requires_grad=True)
    advantages = torch.tensor([2.0, -1.0])
    if column_vector:
        advantages = advantages.unsqueeze(-1)

    loss, metadata = compute_policy_gradient_loss(advantages, log_probs)

    torch.testing.assert_close(loss, torch.tensor([[2.0, 4.0], [-3.0, -4.0]]))
    assert metadata == {}
    loss.sum().backward()
    torch.testing.assert_close(log_probs.grad, torch.tensor([[-2.0, -2.0], [1.0, 1.0]]))


def test_compute_policy_gradient_loss_on_policy_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="raw_rewards_or_advantages"):
        compute_policy_gradient_loss(torch.ones(3), torch.ones(2, 3))
    with pytest.raises(ValueError, match="policy_log_probs"):
        compute_policy_gradient_loss(torch.ones(2), torch.ones(2))


def test_compute_policy_gradient_loss_on_policy_rejects_off_policy_methods():
    with pytest.raises(NotImplementedError):
        compute_policy_gradient_loss(torch.ones(2), torch.ones(2, 3), importance_reweighting_method="grpo")


def test_compute_policy_gradient_loss_off_policy(
    numpy_snapshot,
    raw_rewards_or_advantages,
    policy_log_probs,
    old_log_probs,
):
    noclip_loss, _ = compute_policy_gradient_loss(
        raw_rewards_or_advantages=raw_rewards_or_advantages,
        policy_log_probs=policy_log_probs,
        importance_reweighting_method="noclip",
        old_log_probs=old_log_probs,
    )

    clipped_loss, _ = compute_policy_gradient_loss(
        raw_rewards_or_advantages=raw_rewards_or_advantages,
        policy_log_probs=policy_log_probs,
        importance_reweighting_method="grpo",
        old_log_probs=old_log_probs,
        cliprange=0.1,
    )

    numpy_snapshot.assert_match(
        {
            "noclip_loss": noclip_loss,
            "clipped_loss": clipped_loss,
        }
    )


def test_compute_policy_gradient_loss_off_policy_gspo(
    numpy_snapshot,
    raw_rewards_or_advantages,
    policy_log_probs,
    old_log_probs,
    response_mask,
):
    loss, _ = compute_policy_gradient_loss(
        raw_rewards_or_advantages=raw_rewards_or_advantages,
        policy_log_probs=policy_log_probs,
        importance_reweighting_method="gspo",
        old_log_probs=old_log_probs,
        cliprange=0.1,
        response_mask=response_mask,
    )

    numpy_snapshot.assert_match(loss)


def test_aggregate_loss_across_microbatch_sequence(numpy_snapshot, policy_log_probs, response_mask):
    loss = aggregate_loss_across_microbatch(
        per_token_policy_gradient_loss=policy_log_probs,
        mask=response_mask,
        loss_normalization="sequence",
    )

    numpy_snapshot.assert_match(loss)


def test_aggregate_loss_across_microbatch_sequence_weights_sequences_equally_and_masks_gradients():
    token_losses = torch.tensor([[2.0, 100.0, 100.0], [2.0, 4.0, 6.0]], requires_grad=True)
    mask = torch.tensor([[True, False, False], [True, True, True]])

    loss = aggregate_loss_across_microbatch(token_losses, mask)

    torch.testing.assert_close(loss, torch.tensor(3.0))
    loss.backward()
    torch.testing.assert_close(
        token_losses.grad, torch.tensor([[0.5, 0.0, 0.0], [1 / 6, 1 / 6, 1 / 6]])
    )


def test_aggregate_loss_across_microbatch_sequence_rejects_empty_response_or_invalid_shape():
    with pytest.raises(ValueError, match="at least one response token"):
        aggregate_loss_across_microbatch(torch.ones(2, 2), torch.tensor([[1, 0], [0, 0]]))
    with pytest.raises(ValueError, match="same shape"):
        aggregate_loss_across_microbatch(torch.ones(2, 2), torch.ones(2, 1))


def test_aggregate_loss_across_microbatch_sequence_rejects_constant_normalization():
    with pytest.raises(NotImplementedError):
        aggregate_loss_across_microbatch(torch.ones(1, 1), torch.ones(1, 1), loss_normalization="constant")


def test_aggregate_loss_across_microbatch_constant(numpy_snapshot, policy_log_probs, response_mask):
    loss = aggregate_loss_across_microbatch(
        per_token_policy_gradient_loss=policy_log_probs,
        mask=response_mask,
        loss_normalization="constant",
        normalization_constant=42,
    )

    numpy_snapshot.assert_match(loss)


def _train_step_inputs(tokenizer):
    prompts = ["Hello", "Hello", "This is", "This is"]
    responses = ["world", "test", "a test", "another test"]
    ground_truths = ["42"] * 4
    sequence_length = (
        max(
            len(tokenizer.encode(prompt)) + len(tokenizer.encode(response))
            for prompt, response in zip(prompts, responses)
        )
        - 1
    )
    old_log_probs = torch.zeros((len(prompts), sequence_length), dtype=torch.float32)
    return prompts, responses, ground_truths, old_log_probs


def _train_step_reward_fn(response: str, ground_truth: str) -> dict[str, float]:
    del ground_truth
    reward = {
        "world": 1.0,
        "test": 0.0,
        "a test": 0.5,
        "another test": 0.0,
    }[response]
    return {
        "reward": reward,
        "format_reward": float(reward > 0),
        "answer_reward": reward,
    }


def test_grpo_train_step_standard_on_policy(numpy_snapshot, tiny_train_model, tokenizer):
    prompts, responses, ground_truths, _ = _train_step_inputs(tokenizer)
    loss, metadata = grpo_train_step(
        model=tiny_train_model,
        tokenizer=tokenizer,
        optimizer=_train_step_optimizer(tiny_train_model),
        gradient_accumulation_steps=2,
        max_grad_norm=1.0,
        reward_fn=_train_step_reward_fn,
        repeated_prompts=prompts,
        rollout_responses=responses,
        repeated_ground_truths=ground_truths,
        group_size=2,
    )

    numpy_snapshot.assert_match(
        _train_step_snapshot(
            tiny_train_model,
            loss,
            metadata,
        ),
        rtol=1e-4,
        atol=1e-6,
    )
    assert all(param.grad is None for param in tiny_train_model.parameters())


@pytest.mark.parametrize("max_grad_norm", [None, 0.01])
def test_grpo_train_step_uneven_microbatches(tiny_train_model, tokenizer, max_grad_norm):
    prompts, responses, ground_truths, _ = _train_step_inputs(tokenizer)
    prompts += prompts[:2]
    responses += responses[:2]
    ground_truths += ground_truths[:2]
    full_model = deepcopy(tiny_train_model)
    initial_parameters = [param.detach().clone() for param in tiny_train_model.parameters()]

    tokenized = tokenize_prompt_and_output(prompts, responses, tokenizer)
    with torch.no_grad():
        entropy = get_response_log_probs(
            full_model, tokenized["input_ids"], tokenized["labels"], return_token_entropy=True
        )["token_entropy"]
        expected_entropy = entropy[tokenized["response_mask"]].mean()

    def run_step(model, steps):
        return grpo_train_step(
            model=model,
            tokenizer=tokenizer,
            optimizer=_train_step_optimizer(model),
            gradient_accumulation_steps=steps,
            max_grad_norm=max_grad_norm,
            reward_fn=_train_step_reward_fn,
            repeated_prompts=prompts,
            rollout_responses=responses,
            repeated_ground_truths=ground_truths,
            group_size=2,
        )

    full_loss, full_metadata = run_step(full_model, 1)
    accumulated_loss, metadata = run_step(tiny_train_model, 4)

    torch.testing.assert_close(accumulated_loss, full_loss, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(metadata["gradient_norm"], full_metadata["gradient_norm"], atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(metadata["token_entropy"], expected_entropy, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(metadata["loss"], accumulated_loss)
    assert metadata["mean_reward"] == pytest.approx(2.5 / 6)
    assert metadata["mean_format_reward"] == pytest.approx(0.5)
    assert all(param.grad is None for param in tiny_train_model.parameters())
    for actual, expected in zip(tiny_train_model.parameters(), full_model.parameters()):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)

    if max_grad_norm is not None:
        assert metadata["gradient_norm"] > max_grad_norm
        update_norm = torch.linalg.vector_norm(
            torch.stack([
                torch.linalg.vector_norm(param.detach() - initial)
                for param, initial in zip(tiny_train_model.parameters(), initial_parameters)
            ])
        )
        assert update_norm == pytest.approx(1e-3 * max_grad_norm, rel=1e-3)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"gradient_accumulation_steps": 0}, ValueError),
        ({"gradient_accumulation_steps": 5}, ValueError),
        ({"max_grad_norm": -1.0}, ValueError),
        ({"repeated_prompts": []}, ValueError),
        ({"rollout_responses": ["", "test", "a test", "another test"]}, ValueError),
        ({"baseline": "none"}, NotImplementedError),
        ({"advantage_normalizer": "none"}, NotImplementedError),
        ({"importance_reweighting_method": "grpo"}, NotImplementedError),
        ({"loss_normalization": "constant"}, NotImplementedError),
    ],
)
def test_grpo_train_step_rejects_invalid_or_unsupported_inputs(tiny_train_model, tokenizer, overrides, error):
    prompts, responses, ground_truths, _ = _train_step_inputs(tokenizer)
    kwargs = {
        "model": tiny_train_model,
        "tokenizer": tokenizer,
        "optimizer": _train_step_optimizer(tiny_train_model),
        "gradient_accumulation_steps": 2,
        "max_grad_norm": 1.0,
        "reward_fn": _train_step_reward_fn,
        "repeated_prompts": prompts,
        "rollout_responses": responses,
        "repeated_ground_truths": ground_truths,
        "group_size": 2,
    }
    kwargs.update(overrides)
    if responses != kwargs["rollout_responses"]:
        kwargs["reward_fn"] = lambda response, ground_truth: {
            "reward": 0.0, "format_reward": 0.0, "answer_reward": 0.0
        }
    with pytest.raises(error):
        grpo_train_step(**kwargs)


@pytest.mark.parametrize(
    "variant_kwargs",
    [
        pytest.param(
            {
                "baseline": "mean",
                "advantage_normalizer": "std",
                "loss_normalization": "constant",
                "normalization_constant": 32,
            },
            id="grpo_constant",
        ),
        pytest.param(
            {
                "baseline": "mean",
                "advantage_normalizer": "none",
                "loss_normalization": "constant",
                "normalization_constant": 32,
            },
            id="dr_grpo",
        ),
        pytest.param(
            {
                "baseline": "none",
                "advantage_normalizer": "none",
                "loss_normalization": "constant",
                "normalization_constant": 32,
            },
            id="rft",
        ),
        pytest.param(
            {
                "baseline": "mean",
                "advantage_normalizer": "mean",
                "loss_normalization": "constant",
                "normalization_constant": 32,
            },
            id="maxrl",
        ),
    ],
)
def test_grpo_train_step_variants_on_policy(numpy_snapshot, tiny_train_model, tokenizer, variant_kwargs):
    prompts, responses, ground_truths, _ = _train_step_inputs(tokenizer)
    loss, metadata = grpo_train_step(
        model=tiny_train_model,
        tokenizer=tokenizer,
        optimizer=_train_step_optimizer(tiny_train_model),
        gradient_accumulation_steps=2,
        max_grad_norm=1.0,
        reward_fn=_train_step_reward_fn,
        repeated_prompts=prompts,
        rollout_responses=responses,
        repeated_ground_truths=ground_truths,
        group_size=2,
        **variant_kwargs,
    )

    numpy_snapshot.assert_match(
        _train_step_snapshot(
            tiny_train_model,
            loss,
            metadata,
        ),
        rtol=1e-4,
        atol=1e-6,
    )
    assert all(param.grad is None for param in tiny_train_model.parameters())


@pytest.mark.parametrize(
    "importance_reweighting_method",
    [
        "noclip",
        "grpo",
        "gspo",
    ],
)
def test_grpo_train_step_off_policy(numpy_snapshot, tiny_train_model, tokenizer, importance_reweighting_method):
    prompts, responses, ground_truths, old_log_probs = _train_step_inputs(tokenizer)
    old_log_probs = torch.linspace(-1.5, 0.5, steps=old_log_probs.numel()).reshape_as(old_log_probs)
    loss, metadata = grpo_train_step(
        model=tiny_train_model,
        tokenizer=tokenizer,
        optimizer=_train_step_optimizer(tiny_train_model),
        gradient_accumulation_steps=2,
        max_grad_norm=1.0,
        reward_fn=_train_step_reward_fn,
        repeated_prompts=prompts,
        rollout_responses=responses,
        repeated_ground_truths=ground_truths,
        group_size=2,
        importance_reweighting_method=importance_reweighting_method,
        old_log_probs=old_log_probs,
        cliprange=0.1,
    )

    numpy_snapshot.assert_match(
        _train_step_snapshot(
            tiny_train_model,
            loss,
            metadata,
        ),
        rtol=1e-4,
        atol=1e-6,
    )
    assert all(param.grad is None for param in tiny_train_model.parameters())
