"""M2 talk to your vLLM server with the OpenAI SDK.

vLLM speaks the OpenAI API, so the standard client works unchanged; you just point
`base_url` at your server. Reads BASE_URL / API_KEY / MODEL from .env.

    python client.py "Explain paged attention in one sentence."
"""
from __future__ import annotations

import os
import sys
import time
import functools

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIStatusError

load_dotenv()

def backoff(delay=2, retries=3):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            current_retry = 0
            current_delay = delay
            while current_retry < retries:
                try:
                    return func(*args, **kwargs)
                except (RateLimitError, APIStatusError) as e:
                    # Filter for 5xx status codes if it's an APIStatusError
                    if isinstance(e, APIStatusError) and e.status_code < 500:
                        # Re-throw 4xx client errors (400 Bad Request, 401 Unauthorized, etc.)
                        raise e

                    current_retry += 1
                    if current_retry >= retries:
                        raise e

                    print(
                        f"Attempt {current_retry}/{retries} failed for '{func.__name__}' "
                        f"({e.__class__.__name__}: {e}). Retrying in {current_delay}s..."
                    )
                    time.sleep(current_delay)
                    current_delay = delay * (2 ** (current_retry - 1))
        return wrapper
    return decorator


@backoff(delay=2, retries=3)
def create_completion(client, model, prompt, max_tokens=128, temperature=0.7):
    return client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )


def main() -> None:
    prompt = " ".join(sys.argv[1:]) or "Say hello in one short sentence."
    client = OpenAI(
        base_url=os.environ.get("BASE_URL", "http://localhost:8000/v1"),
        api_key=os.environ.get("API_KEY", "dev-key-change-me"),
    )
    model = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

    # Retried with exponential backoff (see @backoff): the gateway returns 429 when
    # rate-limited and the backend can return 5xx during cold start.
    resp = create_completion(client, model, prompt)
    print(resp.choices[0].message.content)


if __name__ == "__main__":
    main()
