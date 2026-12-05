"""Evaluate the GSM8K prompting baselines with OLMo-2-0425-1B."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from cs336_alignment.vllm_utils import VLLMServer

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = REPO_ROOT / "cs336_alignment" / "prompts"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "gsm8k" / "test.jsonl"
PROMPT_FILES = {
    "question_only": "question_only.prompt",
    "r1_zero": "r1_zero.prompt",
    "r1_zero_three_shot": "r1_zero_three_shot_gsm8k.prompt",
}
CATEGORIES = (
    "correct_format_and_answer",
    "format_only",
    "neither",
)


def load_examples(dataset_path: Path, limit: int | None = None) -> list[dict[str, str]]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive.")
    examples = []
    with dataset_path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                continue
            example = json.loads(line)
            if "question" not in example or "answer" not in example:
                raise ValueError(f"{dataset_path}:{line_number} must contain question and answer.")
            if "####" not in example["answer"]:
                raise ValueError(f"{dataset_path}:{line_number} answer is missing the #### separator.")
            ground_truth = example["answer"].rsplit("####", 1)[1].strip()
            if not ground_truth:
                raise ValueError(f"{dataset_path}:{line_number} answer after #### is empty.")
            examples.append(
                {
                    "question": example["question"],
                    "ground_truth": ground_truth,
                }
            )
            if limit is not None and len(examples) >= limit:
                break
    if not examples:
        raise ValueError(f"No GSM8K examples found in {dataset_path}.")
    return examples


def load_prompt_templates(prompt_dir: Path = PROMPT_DIR) -> dict[str, str]:
    return {
        prompt_name: (prompt_dir / prompt_file).read_text(encoding="utf-8")
        for prompt_name, prompt_file in PROMPT_FILES.items()
    }


def render_prompt(template: str, question: str) -> str:
    return template.format(question=question)


def classify_rewards(rewards: dict[str, float]) -> str:
    format_reward = rewards["format_reward"]
    answer_reward = rewards["answer_reward"]
    if format_reward == 1.0 and answer_reward == 1.0:
        return "correct_format_and_answer"
    if format_reward == 1.0 and answer_reward == 0.0:
        return "format_only"
    if format_reward == 0.0 and answer_reward == 0.0:
        return "neither"
    raise ValueError(f"Unexpected reward combination: {rewards}")


def summarize_rows(rows: list[dict], review_count: int = 10) -> dict:
    if not 0 <= review_count <= 10:
        raise ValueError("review_count must be between 0 and 10.")
    counts = Counter(row["category"] for row in rows)
    review_candidates = {
        category: [
            {
                "example_index": row["example_index"],
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "response": row["response"],
            }
            for row in rows
            if row["category"] == category
        ][:review_count]
        for category in CATEGORIES
    }
    return {
        "total": len(rows),
        "category_counts": {category: counts[category] for category in CATEGORIES},
        "review_candidates": review_candidates,
    }


def evaluate_prompt(
    server: VLLMServer,
    prompt_name: str,
    template: str,
    examples: list[dict[str, str]],
    reward_fn: Callable[[str, str], dict[str, float]],
    sampling_params: dict[str, object],
    batch_size: int,
) -> list[dict]:
    prompts = [render_prompt(template, example["question"]) for example in examples]
    completions = server.generate_completions(
        prompts=prompts,
        sampling_params=sampling_params,
        batch_size=batch_size,
    )
    if len(completions) != len(examples):
        raise RuntimeError(
            f"{prompt_name} returned {len(completions)} completions for {len(examples)} prompts."
        )

    rows = []
    for example_index, (example, prompt, completion) in enumerate(
        zip(examples, prompts, completions), start=1
    ):
        rewards = reward_fn(completion.text, example["ground_truth"])
        rows.append(
            {
                "prompt_name": prompt_name,
                "example_index": example_index,
                "question": example["question"],
                "ground_truth": example["ground_truth"],
                "prompt": prompt,
                "response": completion.text,
                "finish_reason": completion.finish_reason,
                "format_reward": rewards["format_reward"],
                "answer_reward": rewards["answer_reward"],
                "reward": rewards["reward"],
                "category": classify_rewards(rewards),
            }
        )
    return rows


def main(args: argparse.Namespace) -> None:
    from cs336_alignment.vllm_utils import VLLMServer
    from cs336_alignment.drgrpo_grader import (
        question_only_reward_fn,
        r1_zero_reward_fn,
    )

    examples = load_examples(args.dataset_path, args.limit)
    prompt_templates = load_prompt_templates()
    reward_fns = {
        "question_only": question_only_reward_fn,
        "r1_zero": r1_zero_reward_fn,
        "r1_zero_three_shot": r1_zero_reward_fn,
    }
    output_path = args.output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summaries = {}
    server = VLLMServer(
        model_id=args.model_id,
        gpu=args.gpu,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    server.start()
    try:
        with output_path.open("w", encoding="utf-8") as output_file:
            for prompt_name, template in prompt_templates.items():
                sampling_params = {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "max_tokens": args.max_tokens,
                    "n": 1,
                    "seed": args.seed,
                }
                if prompt_name != "question_only":
                    sampling_params["stop"] = ["</answer>"]
                    sampling_params["include_stop_str_in_output"] = True

                rows = evaluate_prompt(
                    server=server,
                    prompt_name=prompt_name,
                    template=template,
                    examples=examples,
                    reward_fn=reward_fns[prompt_name],
                    sampling_params=sampling_params,
                    batch_size=args.batch_size,
                )
                for row in rows:
                    output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                output_file.flush()

                summaries[prompt_name] = summarize_rows(rows, args.review_count)
                logger.info("%s: %s", prompt_name, summaries[prompt_name]["category_counts"])
    finally:
        server.stop()

    summary_path = output_path.with_name(f"{output_path.stem}_summary.json")
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Wrote generations to %s", output_path)
    logger.info("Wrote metrics and review candidates to %s", summary_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--review-count", type=int, default=10)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")
    if not 0 <= args.review_count <= 10:
        parser.error("--review-count must be between 0 and 10.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive.")
    return args


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(module)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    main(parse_args())
