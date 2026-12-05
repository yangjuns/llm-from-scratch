import json
from types import SimpleNamespace

import pytest

from scripts.evaluate_prompting_baselines import (
    classify_rewards,
    evaluate_prompt,
    load_examples,
    load_prompt_templates,
    render_prompt,
    summarize_rows,
)


def test_load_examples_extracts_gsm8k_answer(tmp_path):
    dataset_path = tmp_path / "gsm8k.jsonl"
    dataset_path.write_text(
        json.dumps(
            {
                "question": "What is 2 + 2?",
                "answer": "Calculate it.\n#### 4",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert load_examples(dataset_path) == [
        {"question": "What is 2 + 2?", "ground_truth": "4"}
    ]


def test_load_examples_rejects_missing_ground_truth_separator(tmp_path):
    dataset_path = tmp_path / "gsm8k.jsonl"
    dataset_path.write_text(
        json.dumps({"question": "What is 2 + 2?", "answer": "4"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing the #### separator"):
        load_examples(dataset_path)


def test_render_prompt_fills_question_without_interpreting_question_braces():
    assert render_prompt("Question: {question}; final answer: \\boxed{{}}", "Use {x}.") == (
        "Question: Use {x}.; final answer: \\boxed{}"
    )


def test_assignment_prompt_templates_render_the_question():
    templates = load_prompt_templates()
    assert set(templates) == {"question_only", "r1_zero", "r1_zero_three_shot"}

    for template in templates.values():
        assert "GSM8K test question" in render_prompt(template, "GSM8K test question")


@pytest.mark.parametrize(
    ("format_reward", "answer_reward", "expected_category"),
    [
        (1.0, 1.0, "correct_format_and_answer"),
        (1.0, 0.0, "format_only"),
        (0.0, 0.0, "neither"),
    ],
)
def test_classify_rewards(format_reward, answer_reward, expected_category):
    rewards = {"format_reward": format_reward, "answer_reward": answer_reward}

    assert classify_rewards(rewards) == expected_category


def test_summarize_rows_counts_categories_and_limits_review_candidates():
    rows = [
        {
            "example_index": index,
            "question": f"Question {index}",
            "ground_truth": "42",
            "response": "Answer",
            "category": "format_only" if index < 3 else "neither",
        }
        for index in range(1, 5)
    ]

    summary = summarize_rows(rows, review_count=1)

    assert summary["total"] == 4
    assert summary["category_counts"] == {
        "correct_format_and_answer": 0,
        "format_only": 2,
        "neither": 2,
    }
    assert [row["example_index"] for row in summary["review_candidates"]["format_only"]] == [1]
    assert [row["example_index"] for row in summary["review_candidates"]["neither"]] == [3]


def test_summarize_rows_includes_up_to_ten_examples_from_each_category():
    rows = [
        {
            "example_index": index,
            "question": f"Question {index}",
            "ground_truth": "42",
            "response": "Answer",
            "category": category,
        }
        for category in ("correct_format_and_answer", "format_only", "neither")
        for index in range(1, 12)
    ]

    summary = summarize_rows(rows)

    assert summary["total"] == 33
    for category in ("correct_format_and_answer", "format_only", "neither"):
        assert summary["category_counts"][category] == 11
        assert [row["example_index"] for row in summary["review_candidates"][category]] == list(range(1, 11))


@pytest.mark.parametrize("review_count", [-1, 11])
def test_summarize_rows_rejects_review_counts_outside_allowed_range(review_count):
    with pytest.raises(ValueError, match="between 0 and 10"):
        summarize_rows([], review_count)


def test_evaluate_prompt_pairs_generated_responses_with_examples():
    class FakeServer:
        def generate_completions(self, prompts, sampling_params, batch_size):
            assert prompts == ["Q1", "Q2"]
            assert sampling_params["top_p"] == 1.0
            assert batch_size == 2
            return [
                SimpleNamespace(text="right", finish_reason="stop"),
                SimpleNamespace(text="wrong", finish_reason="stop"),
            ]

    examples = [
        {"question": "Q1", "ground_truth": "1"},
        {"question": "Q2", "ground_truth": "2"},
    ]

    def reward_fn(response, ground_truth):
        correct = response == "right" and ground_truth == "1"
        return {
            "format_reward": 1.0,
            "answer_reward": float(correct),
            "reward": float(correct),
        }

    rows = evaluate_prompt(
        server=FakeServer(),
        prompt_name="question_only",
        template="{question}",
        examples=examples,
        reward_fn=reward_fn,
        sampling_params={"top_p": 1.0},
        batch_size=2,
    )

    assert [row["category"] for row in rows] == [
        "correct_format_and_answer",
        "format_only",
    ]
    assert [row["example_index"] for row in rows] == [1, 2]
