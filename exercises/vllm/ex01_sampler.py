"""Exercise 1 — the sampling logits processor (vLLM's `Sampler` core).

Given raw logits, apply, in this exact order, then softmax:
  1. temperature:  logits = logits / temperature      (temperature > 0)
  2. top_k:        keep the k highest logits, set the rest to -inf   (k=0 -> disabled)
  3. top_p:        nucleus. Sort desc; keep the smallest prefix whose cumulative
                   probability (softmax of the temp-scaled, top_k-filtered logits)
                   is >= top_p; set the rest to -inf.   (top_p=1.0 -> disabled)
Return the resulting probability distribution (softmax over the filtered logits).
Filtered-out positions have probability 0.

This is the deterministic pre-sampling transform. The actual random token draw
sits on top of these probs — vLLM keeps this part deterministic and testable,
which is why it's the exercise.

Signature:
  process_logits(logits: Tensor[batch, vocab], temperature: float,
                 top_k: int, top_p: float) -> Tensor[batch, vocab]  (probs)

Do NOT read the test — implement from the spec above.
"""
import torch


def process_logits(logits: torch.Tensor, temperature: float = 1.0,
                   top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    raise NotImplementedError("implement the temperature/top_k/top_p transform")
