"""The product, v0.1 — a metered chat session.

This is the first increment of the thing Parts 01–05 build into **v0**. It is
deliberately more structured than `worked_example.py`: the worked example shows
the smallest correct loop, while this is the shape the next four parts extend.

Run it:

    FSLLM_PATH=fake  uv run python parts/part-01-foundations/capstone/app.py
    FSLLM_PATH=local uv run python parts/part-01-foundations/capstone/app.py

What each later part changes is marked with ``# v0.N:`` below, so the seams are
visible before you need them.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

from fsllm import (
    BudgetExceeded,
    Completion,
    CostMeter,
    FsllmError,
    Message,
    ProviderError,
    RetryExhausted,
    get_settings,
    llm_call,
)

DEFAULT_LIMIT_USD = 0.25


def _default_meter() -> CostMeter:
    """A meter honouring ``FSLLM_BUDGET__LIMIT_USD``, falling back to a safe cap.

    Deliberately not a bare ``CostMeter(limit_usd=0.25)``: a hard-coded default
    would silently ignore the budget variable the README documents, and a
    documented setting that nothing reads is the exact defect this curriculum
    criticises elsewhere.
    """
    configured = get_settings().budget.limit_usd
    return CostMeter(limit_usd=configured if configured is not None else DEFAULT_LIMIT_USD)


@dataclass
class ChatSession:
    """A conversation with a budget and a ledger.

    The history is held here rather than in a module global because Part 05
    replaces the naive "keep everything" policy with a real context budget, and
    that is far easier when the history has an owner.

    Attributes:
        system: The system prompt. Byte-stable on purpose -- Part 05 explains
            why a timestamp in here silently destroys prompt caching.
        max_tokens: Output cap per turn. Also the worst case the budget gate
            prices, so lowering it lowers the reservation directly.
        meter: Budget gate and ledger for this session.
    """

    system: str = (
        "You are a terse assistant for software engineers. "
        "Answer in at most three sentences. Prefer concrete detail over hedging."
    )
    max_tokens: int = 300
    meter: CostMeter = field(default_factory=_default_meter)
    history: list[Message] = field(default_factory=list)

    # v0.2 (Part 02): sampling controls land here -- temperature, top_p, seed --
    #                 along with the local/frontier asymmetry they expose.
    # v0.3 (Part 03): the system prompt becomes a versioned, evaluated artifact
    #                 rather than a string literal.
    # v0.4 (Part 04): `tools` and a structured-output schema join the signature.
    # v0.5 (Part 05): `history` stops growing without bound.

    def ask(self, prompt: str) -> Completion:
        """Send one turn, record it, and return the completion.

        The whole history goes with every request -- that is what makes this a
        conversation rather than a series of unrelated questions, and it is also
        why the prompt-token count climbs turn over turn. Watching that climb is
        the argument for Part 05.
        """
        self.history.append(Message("user", prompt))
        completion = llm_call(
            self.history,
            system=self.system,
            max_tokens=self.max_tokens,
            meter=self.meter,
            tag="capstone/v0.1",
        )
        self.history.append(Message("assistant", completion.text))
        return completion

    @property
    def turns(self) -> int:
        return len(self.history) // 2


def run(session: ChatSession, *, stream: object = sys.stdin) -> int:
    """Drive the session until the user stops or the budget does.

    Returns a process exit code: ``0`` for a clean stop, ``1`` when the budget or
    the provider ended it. A chat that dies on an overspend and exits ``0`` has
    told the shell it succeeded.
    """
    settings = get_settings()
    print(f"path={settings.path.value}  model={settings.model}")
    limit = session.meter.limit_usd
    print(f"budget=${limit:.2f}" if limit else "budget=unlimited")
    print("ctrl-d or 'quit' to stop\n")

    code = 0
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
            completion = session.ask(prompt)
        except BudgetExceeded as exc:
            # The gate fired before the request. Nothing was sent or charged.
            print(f"\nbudget reached: {exc}", file=sys.stderr)
            code = 1
            break
        except RetryExhausted as exc:
            print(f"\nprovider unavailable after retries: {exc.last_error}", file=sys.stderr)
            code = 1
            break
        except ProviderError as exc:
            # Classified as never-retryable, so the ladder did not try again.
            print(f"\nrequest rejected: {exc}", file=sys.stderr)
            code = 1
            break
        except FsllmError as exc:
            # Misconfiguration -- a missing key, an unpriced model, a parameter
            # the chosen model rejects. Print the explanation, not a traceback.
            print(f"\n{exc}", file=sys.stderr)
            code = 1
            break

        print(f"\n{completion.text}\n")
        print(f"   {completion.summary()}")
        print(f"   session: {session.meter.summary()}\n")

    print(f"\n{session.turns} turns | {session.meter.summary()}")
    return code


def main() -> int:
    return run(ChatSession())


if __name__ == "__main__":
    raise SystemExit(main())
