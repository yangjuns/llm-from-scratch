import torch
import torch.nn.functional as F


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute label log-probabilities and optionally the entropy at each position."""
    logits = model(input_ids).logits
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    token_log_probs = F.log_softmax(logits, dim=-1)
    result = {
        "log_probs": token_log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1),
    }
    if return_token_entropy:
        finite_log_probs = token_log_probs.masked_fill(token_log_probs == -torch.inf, 0.0)
        result["token_entropy"] = -(token_log_probs.exp() * finite_log_probs).sum(dim=-1)
    return result
