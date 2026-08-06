"""Exercise 1 the sampling logits processor (vLLM's `Sampler` core).

Given raw logits, apply, in this exact order, then softmax:
  1. temperature:  logits = logits / temperature      (temperature > 0)
  2. top_k:        keep the k highest logits, set the rest to -inf   (k=0 -> disabled)
  3. top_p:        nucleus. Sort desc; keep the smallest prefix whose cumulative
                   probability (softmax of the temp-scaled, top_k-filtered logits)
                   is >= top_p; set the rest to -inf.   (top_p=1.0 -> disabled)
Return the resulting probability distribution (softmax over the filtered logits).
Filtered-out positions have probability 0.

This is the deterministic pre-sampling transform. The actual random token draw
sits on top of these probs vLLM keeps this part deterministic and testable,
which is why it's the exercise.

Signature:
  process_logits(logits: Tensor[batch, vocab], temperature: float,
                 top_k: int, top_p: float) -> Tensor[batch, vocab]  (probs)

Do NOT read the test implement from the spec above.

See:

1. vllm/v1/sample/sampler.py orchestration
  - Sampler.forward (L72) the whole pipeline; read this to see the order
  operations apply (your toy: temp → top_k → top_p). This answers
  code_reading.md task A q1.
  - apply_temperature (L228) your step 1.
  - greedy_sample (L240) the temperature == 0 path. Your toy divides by
  temperature; real vLLM branches to greedy instead. That's task A q3. 
  - apply_penalties (L423) repetition/presence penalties. Not in your toy,
  applied before top_k/top_p in the real order.

  2. vllm/v1/sample/ops/topk_topp_sampler.py your steps 2+3, the reference to diff against
  - apply_top_k_top_p (L345) → apply_top_k_top_p_pytorch (L363) the exact
  top_k/top_p masking. This is the closest match to your process_logits —
  compare its sort/cumsum/-inf masking to yours.
  - TopKTopPSampler.forward_native/cpu/cuda (L123/176/147) backend dispatch.
  - random_sample (L446) the random draw that sits on top of your probs
  (your toy stops before this, deliberately).

  Bonus tie-in: vllm/v1/sample/ops/topk_topp_triton.py (apply_top_k_top_p_triton, L856) is the Triton-kernel version of the same op
  bridges your vLLM track to your Triton track.
"""
import torch


def process_logits(logits: torch.Tensor, temperature: float = 1.0,
                   top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    assert temperature > 0, "Temperature must be 0 or positive."
    logits_temperature = torch.div(logits, temperature)
    # Top k top p.
    logits_sort, logits_idx = logits_temperature.sort(dim=-1, descending=False)
    if top_k is not None and top_k > 0:
      # index of the k-th largest value (same for every row)
      top_k_index = logits_sort.size(1) - top_k          # scalar int

      # the k-th largest value in each row, shape: (B, 1)
      top_k_threshold = logits_sort[:, top_k_index].unsqueeze(1)

      top_k_mask = logits_sort < top_k_threshold
      logits_sort.masked_fill_(top_k_mask, -float("inf"))
    
    if top_p is not None and top_p < 1.0:
      # Apply top-p.
      probs_sum = torch.cumsum(logits_sort.softmax(dim=-1, dtype=torch.float32), dim=-1)
      top_p_mask = probs_sum <= 1 - top_p
      # at least one
      top_p_mask[:, -1] = False
      logits_sort.masked_fill_(top_p_mask, -float("inf"))

    final_probs = logits_sort.softmax(dim=-1, dtype=torch.float32)
    probs = torch.empty_like(final_probs)
    probs.scatter_(dim=-1, index=logits_idx, src=final_probs)
    return probs