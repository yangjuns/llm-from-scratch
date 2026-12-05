# Assignment 5: Prompting baselines

## What this experiment measures

`prompting_baselines` part (a) compares three ways of prompting the
OLMo-2-0425-1B base model on GSM8K. The model generates an answer; the
provided reward functions then check its format and compare the extracted
answer with the dataset's ground truth.

- **question_only:** asks the question and requests a boxed final answer.
- **r1_zero:** asks for reasoning between `<think>` tags and a final answer
  between `<answer>` tags. The prompt already supplies the opening
  `<think>` tag.
- **r1_zero_three_shot:** uses the same structure but includes three worked
  question-and-answer examples before the new question.

The [evaluation script](../assignment5-alignment/scripts/evaluate_prompting_baselines.py)
uses the assignment's prompt templates and
[graders](../assignment5-alignment/cs336_alignment/drgrpo_grader.py).
The `question_only` grader extracts a boxed answer. The R1 grader requires
the exact substring `</think> <answer>` and a closing `</answer>`; its
format check can therefore reject otherwise understandable answers.

## Run and results

I ran the full GSM8K test set on an RTX 4090: **1,319 questions per prompt**,
with one sampled response per question,
temperature 1.0, top-p 1.0, a maximum of 512 generated tokens, and seed 0.
The two R1 prompts stopped at `</answer>`; `question_only` did not use
that stop string.

| Prompt | Format 1, answer 1 | Format 1, answer 0 | Format 0, answer 0 |
| --- | ---: | ---: | ---: |
| question_only | 3 (0.23%) | 225 (17.06%) | 1,091 (82.71%) |
| r1_zero | 1 (0.08%) | 825 (62.55%) | 493 (37.38%) |
| r1_zero_three_shot | 242 (18.35%) | 997 (75.59%) | 80 (6.07%) |

These are **automatic grader counts**, not manually corrected accuracy.
Percentages are rounded independently. The three-shot prompt produced far
more graded correct answers and far fewer format failures in this run, but
most three-shot answers were still graded incorrect.

The server reported `length` as the finish reason for 469 question-only
responses, 10 zero-shot R1 responses, and 2 three-shot R1 responses. A
length stop means generation reached the token limit; the response may be
incomplete.

## Manual review of failed generations

For each prompt and each failure category, I inspected the **first ten**
examples from the original summary (60 responses in total). The current
summary includes up to ten examples per category; all responses remain in
the JSONL file. These samples are selected in dataset order, not randomly.
An isolated correct number in an
unrelated continuation or intermediate calculation does not count as an
answer to the question.

| Prompt | Format 1, answer 0: correct answers missed | Format 0, answer 0: correct answers missed |
| --- | ---: | ---: |
| question_only | 0 of 10 | 0 of 10 |
| r1_zero | 0 of 10 | 0 of 10 |
| r1_zero_three_shot | 0 of 10 | 2 of 10 with correct final numeric answers; one has incorrect reasoning |

For three-shot example **239**, the response correctly calculates the sum
of three ages as 68, but ends after `</think>` without an answer block. In
example **292**, the response ends with `<answer> 2 </answer>`, matching
the ground truth, but omits the required closing think tag and contains
incorrect reasoning. Thus it is a missed *numeric answer*, not a correct
solution. Under the stricter criterion of a correct answer supported by
valid reasoning, the three-shot format-failure sample has **1 of 10**.
These counts apply only to the 10 examples reviewed in each category, not
to all failed generations.

## Example prompts and responses

Example numbers below are 1-based test-set indices. The quotes are short
excerpts; the full prompt and response are in the saved generations.

1. **question_only, example 141 — graded correct.** The question asks what
   percentage of 20 rental cars remain after 12 automatic and 4 manual
   cars. Ground truth: `20`. The response ends: `The final answer is
   \boxed{20}.` This has both the requested format and the right answer.
2. **r1_zero, example 9 — format failure.** The question asks how far a
   driver remains from home; ground truth: `45`. The response uses
   `</think><answer>` without the space required by the grader. Its
   calculation is also wrong, so this is not a correct-answer parser miss.
3. **r1_zero_three_shot, example 2 — graded correct.** The question asks
   for the total when a robe needs two bolts of blue fiber and half as much
   white fiber. Ground truth: `3`. The model calculates `2 + 1 = 3` and
   outputs `</think> <answer> 3 </answer>`.
4. **r1_zero_three_shot, example 239 — correct answer missed.** The
   question asks for the combined ages of Jessa, Joan, and Mary. Ground
   truth: `68`. The response calculates `20 + 25 + 23 = 68 years`, but
   does not provide the required answer block.

The copied [summary](../assignment5-alignment/outputs/gsm8k_prompting_baselines_summary.json)
contains the review candidates and aggregate counts; the
[JSONL output](../assignment5-alignment/outputs/gsm8k_prompting_baselines.jsonl)
contains all prompts, responses, finish reasons, and rewards.

## Part (b): How the prompts shape behavior

Giving the base model just a question is not enough to reliably make it
answer. The question-only prompt also asks for a boxed answer, yet many
responses continue with unrelated questions or website-like text instead
of solving the original problem. For example, on the robe question
(example 2), it starts a different multiple-choice problem about bathroom
tiles. This is consistent with a base model continuing a plausible text
pattern rather than necessarily acting like an instruction-following
assistant.

The zero-shot R1 prompt more often produces reasoning-like text and answer
tags, but the model does not consistently follow the requested structure
or solve the problem. On the same robe question, it says the total is
4 bolts and emits a closing answer tag without an opening one. Its sole
automatically correct answer, example 487, gives the right value of
6 hours but includes confused reasoning about hours per day.

The three-shot prompt generally makes the model imitate the worked
examples: it more often produces a calculation followed by a tagged answer.
On the robe question, it correctly calculates `2 + 1 = 3` and supplies the
requested tags. Across the run, the R1 format check passed for 1,239 of
1,319 three-shot responses, versus 826 for zero-shot R1. But formatting
and plausible-looking reasoning do not guarantee correctness: on the
chicken-feed question (example 5), the three-shot response gives the
correct answer of 20 while using an invalid `80 - 60` calculation.

These are observations from one sampled run, not proof that the examples
alone caused every difference. The question-only prompt also uses a
different format and stopping rule, and the grader checks those formats
differently. Still, the comparison illustrates how a prompt can shift
the *style and structure* of a base model's continuation without making
its reasoning reliable.
