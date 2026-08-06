"""Exercise 3 continuous-batching scheduler step (vLLM's `Scheduler` core).

Every engine step, vLLM decides who runs under a fixed token budget. Decodes are
cheap (1 token each) and get priority so in-flight requests keep moving; leftover
budget admits new prompts (prefill) FCFS. Rebuild one step.

Spec implement `schedule`:

  schedule(waiting, running, token_budget) -> dict

  Inputs:
    waiting: list[(req_id: str, prompt_len: int)]  # new requests, FCFS order
    running: list[str]                              # ids currently decoding
    token_budget: int                               # max tokens this step

  Rules (apply in order):
    1. Decode first. Each running request costs 1 token. If token_budget < number
       of running requests, decode only the first `token_budget` of them (FCFS);
       the rest are NOT scheduled this step. Decoded ids stay in FCFS order.
    2. Prefill with the remaining budget. Walk `waiting` in order; admit a request
       only if its whole prompt_len fits in the remaining budget (no chunking).
       Stop at the first that doesn't fit (do not skip ahead to a smaller later one).

  Return:
    {
      "scheduled_decode":  list[str],   # running ids that got a decode slot
      "scheduled_prefill": list[str],   # waiting ids admitted this step
      "budget_used":       int,         # decode tokens + prefill tokens used
    }

Do NOT read the test implement from the spec.

See in real vLLM (upstream/vllm/vllm/v1/core/sched/scheduler.py):
  - schedule (L433)          -> the whole step. token_budget = max_num_scheduled_tokens;
                                phase 1 schedules RUNNING (decode), phase 2 admits WAITING (prefill)
  - _preempt_request (L1191) -> what your toy has none of: preemption resets
                                num_computed_tokens to 0 (see the SchedulerDoS post)
  Your toy is one simplified step: decode-first, whole-prompt prefill, no
  preemption and no chunked prefill.
"""


def schedule(waiting, running, token_budget):
    # --- Step 1: DECODE (each running request wants 1 token) ---
    # We can only advance as many running requests as the budget allows.
    # running[:token_budget] takes the first `token_budget` of them in FCFS order.
    # If there are fewer running than the budget, this just takes all of them.
    scheduled_decode = running[:token_budget]
    decode_tokens = len(scheduled_decode)          # 1 token each
    remaining = token_budget - decode_tokens       # budget left for prefill

    # --- Step 2: PREFILL (admit new prompts with the leftover budget) ---
    scheduled_prefill = []
    prefill_tokens = 0
    for req_id, prompt_len in waiting:             # FCFS: walk in order
        if prompt_len <= remaining:                # whole prompt must fit (no chunking)
            scheduled_prefill.append(req_id)
            remaining -= prompt_len
            prefill_tokens += prompt_len
        else:
            break                                  # stop at first that doesn't fit
                                                   # (do NOT skip ahead to a smaller one)

    return {
        "scheduled_decode": scheduled_decode,
        "scheduled_prefill": scheduled_prefill,
        "budget_used": decode_tokens + prefill_tokens,
    }
