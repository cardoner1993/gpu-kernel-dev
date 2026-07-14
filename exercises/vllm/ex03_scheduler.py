"""Exercise 3 — continuous-batching scheduler step (vLLM's `Scheduler` core).

Every engine step, vLLM decides who runs under a fixed token budget. Decodes are
cheap (1 token each) and get priority so in-flight requests keep moving; leftover
budget admits new prompts (prefill) FCFS. Rebuild one step.

Spec — implement `schedule`:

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

Do NOT read the test — implement from the spec.
"""


def schedule(waiting, running, token_budget):
    raise NotImplementedError("implement one continuous-batching scheduler step")
