import torch
from transformers import PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    """Tokenize each prompt and response separately and mask shifted response labels."""
    if not prompt_strs or len(prompt_strs) != len(output_strs):
        raise ValueError("Prompt and output lists must be nonempty and have equal length.")

    prompt_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompt_strs]
    output_ids = [tokenizer.encode(output, add_special_tokens=False) for output in output_strs]
    sequences = [prompt + output for prompt, output in zip(prompt_ids, output_ids)]
    max_length = max(len(sequence) for sequence in sequences)
    if max_length == 0:
        raise ValueError("At least one prompt or output must contain a token.")

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    input_ids = torch.empty((len(sequences), max_length), dtype=torch.long)
    response_mask = torch.zeros((len(sequences), max_length), dtype=torch.bool)
    for row, (prompt, sequence) in enumerate(zip(prompt_ids, sequences)):
        length = len(sequence)
        input_ids[row, :length] = torch.tensor(sequence, dtype=torch.long)
        if length < max_length:
            if pad_id is None:
                raise ValueError("The tokenizer needs a pad or EOS token to pad unequal sequences.")
            input_ids[row, length:] = pad_id
        response_mask[row, len(prompt) : length] = True

    return {
        "input_ids": input_ids[:, :-1],
        "labels": input_ids[:, 1:],
        "response_mask": response_mask[:, 1:],
    }
