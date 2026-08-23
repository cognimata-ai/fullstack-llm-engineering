"""A metered, multi-turn chat loop in one file.

Run it on any path -- the code does not change:

    FSLLM_PATH=fake     uv run python parts/part-01-foundations/worked_example.py
    FSLLM_PATH=local    uv run python parts/part-01-foundations/worked_example.py
    FSLLM_PATH=frontier uv run python parts/part-01-foundations/worked_example.py

This is the smallest thing that is honestly a *product* rather than a snippet:
it keeps a conversation, it stays inside a budget, and when it stops it tells
you why. Parts 02-05 grow it into v0.

Three details are load-bearing, and each is the thing a snippet leaves out.

1. The whole loop runs inside one ``budget``. The gate fires before a request is
   sent, so hitting the cap ends the session rather than discovering an
   overspend afterwards.
2. History grows without bound, and that is *deliberately* unfixed here. Part 05
   is about context engineering; watching the prompt-token count climb turn over
   turn is the motivation for it. The counter below makes that visible.
3. Failures are caught by category. ``BudgetExceeded`` is a clean stop.
   ``RetryExhausted`` means the ladder already tried and the service is down.
   A ``ProviderError`` that reaches here was never retryable in the first place.
"""

from __future__ import annotations

import sys

from fsllm import (
    BudgetExceeded,
    Completion,
    FsllmError,
    Message,
    ProviderError,
    RetryExhausted,
    budget,
    get_settings,
    llm_call,
)

SYSTEM = (
    "You are a terse assistant for software engineers. "
    "Answer in at most three sentences. Prefer concrete detail over hedging."
)

SESSION_BUDGET_USD = 0.25
MAX_TOKENS = 300


def turn(history: list[Message], prompt: str) -> Completion:
    """Send one turn and append both sides to the history.

    The history is passed whole on every call -- that is what makes it a
    conversation rather than a sequence of unrelated questions, and also what
    makes the cost grow superlinearly with turns.
    """
    history.append(Message("user", prompt))
    completion = llm_call(
        history,
        system=SYSTEM,
        max_tokens=MAX_TOKENS,
        tag="part-01/worked-example",
    )
    history.append(Message("assistant", completion.text))
    return completion


def main() -> int:
    settings = get_settings()
    print(f"path={settings.path.value}  model={settings.model}")
    print(f"budget=${SESSION_BUDGET_USD:.2f}   ctrl-d or 'quit' to stop\n")

    history: list[Message] = []

    with budget(SESSION_BUDGET_USD) as meter:
        while True:
            try:
                prompt = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not prompt:
                continue
            if prompt in {"quit", "exit"}:
                break

            try:
                completion = turn(history, prompt)
            except BudgetExceeded as exc:
                # The gate fired. Nothing was sent, so nothing was charged.
                print(f"\nstopped: {exc}", file=sys.stderr)
                break
            except RetryExhausted as exc:
                # The ladder already tried. This is upstream, not us.
                print(f"\nprovider unavailable after retries: {exc.last_error}", file=sys.stderr)
                break
            except ProviderError as exc:
                # Reached here means it was classified as never-retryable.
                print(f"\nrequest rejected: {exc}", file=sys.stderr)
                break
            except FsllmError as exc:
                # Misconfiguration: no key, unpriced model, rejected parameter.
                print(f"\n{exc}", file=sys.stderr)
                break

            print(f"\n{completion.text}\n")
            print(f"   {completion.summary()}")
            # Prompt tokens climb every turn because history is resent whole.
            # That climb is the argument for Part 05.
            print(f"   session: {meter.summary()}\n")

        print(f"\nfinal: {meter.summary()}")
        if meter.records:
            slowest = max(meter.records, key=lambda r: r.latency_s)
            retried = sum(1 for r in meter.records if r.attempts > 1)
            print(f"slowest turn: {slowest.latency_s:.2f}s   turns that retried: {retried}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
