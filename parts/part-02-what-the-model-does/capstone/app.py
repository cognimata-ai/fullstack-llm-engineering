"""The product, v0.2 — sampling controls, and the asymmetry they expose.

Changes from v0.1 (Part 01):

* a ``Sampling`` block on the session: temperature, top_p, seed
* ``/temp``, ``/topp``, ``/seed`` commands, so you can move a dial mid-session
  and watch the answers change
* a startup check that **refuses** rather than silently dropping a dial the
  configured model does not accept

That last one is the part worth arguing about, and it is why sampling lands in
the same version as the check. Current Claude models reject ``temperature`` with
a 400; local models honour it. The tempting move is to forward the dial where it
works and drop it where it does not, so the same code "works everywhere". That
leaves you tuning a parameter with no effect and drawing conclusions from noise,
which is worse than an error.

    FSLLM_PATH=local uv run python parts/part-02-what-the-model-does/capstone/app.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace

from fsllm import (
    BudgetExceeded,
    Completion,
    CostMeter,
    FsllmError,
    Message,
    Path,
    ProviderError,
    RetryExhausted,
    get_settings,
    llm_call,
)
from fsllm.pricing import spec_for

DEFAULT_LIMIT_USD = 0.25


def _default_meter() -> CostMeter:
    configured = get_settings().budget.limit_usd
    return CostMeter(limit_usd=configured if configured is not None else DEFAULT_LIMIT_USD)


@dataclass(frozen=True, slots=True)
class Sampling:
    """The dials, and whether they have been touched.

    ``temperature=None`` means "provider default" rather than "zero" -- an
    important distinction, because a harness that defaults to ``0.0`` sends a
    sampling parameter on every call and 400s against models that removed it.
    """

    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None

    @property
    def touched(self) -> bool:
        return any(v is not None for v in (self.temperature, self.top_p, self.seed))

    def describe(self) -> str:
        if not self.touched:
            return "provider defaults"
        parts = [
            f"{name}={value}"
            for name, value in (
                ("T", self.temperature),
                ("top_p", self.top_p),
                ("seed", self.seed),
            )
            if value is not None
        ]
        return " ".join(parts)


class UnsupportedDial(FsllmError):
    """The configured model rejects a dial the session has set."""


def check_dials(sampling: Sampling, *, path: Path, model: str) -> None:
    """Refuse at startup rather than 400 on the first turn.

    Raises:
        UnsupportedDial: A dial is set that this model does not accept.
    """
    if not sampling.touched or path is not Path.FRONTIER:
        return
    spec = spec_for(model, path=path.value)
    if spec.supports_sampling:
        return
    raise UnsupportedDial(
        f"{model} does not accept sampling parameters -- they were removed on "
        f"Opus 4.7 and later, and the API returns 400.\n"
        f"  set FSLLM_FRONTIER__EFFORT instead (low|medium|high|xhigh|max),\n"
        f"  or run the same session on FSLLM_PATH=local where the dials are real."
    )


@dataclass
class ChatSession:
    """A conversation with a budget, a ledger and a set of dials."""

    system: str = (
        "You are a terse assistant for software engineers. "
        "Answer in at most three sentences. Prefer concrete detail over hedging."
    )
    max_tokens: int = 300
    sampling: Sampling = field(default_factory=Sampling)
    meter: CostMeter = field(default_factory=_default_meter)
    history: list[Message] = field(default_factory=list)

    # v0.3 (Part 03): the system prompt becomes a versioned, evaluated artifact.
    # v0.4 (Part 04): tools and a structured-output schema join ask().
    # v0.5 (Part 05): history stops growing without bound.

    def ask(self, prompt: str) -> Completion:
        self.history.append(Message("user", prompt))
        completion = llm_call(
            self.history,
            system=self.system,
            max_tokens=self.max_tokens,
            temperature=self.sampling.temperature,
            seed=self.sampling.seed,
            meter=self.meter,
            tag="capstone/v0.2",
        )
        self.history.append(Message("assistant", completion.text))
        return completion

    @property
    def turns(self) -> int:
        return len(self.history) // 2


def _apply_command(session: ChatSession, line: str) -> str | None:
    """Handle a ``/dial value`` command. Returns a message, or None if not one."""
    if not line.startswith("/"):
        return None
    parts = line.split()
    name, raw = parts[0], (parts[1] if len(parts) > 1 else None)
    if raw is None:
        return f"usage: {name} <value>"
    try:
        if name == "/temp":
            session.sampling = replace(session.sampling, temperature=float(raw))
        elif name == "/topp":
            session.sampling = replace(session.sampling, top_p=float(raw))
        elif name == "/seed":
            session.sampling = replace(session.sampling, seed=int(raw))
        else:
            return f"unknown command {name}"
    except ValueError:
        return f"{name}: {raw!r} is not a number"
    return f"dials: {session.sampling.describe()}"


def run(session: ChatSession) -> int:
    settings = get_settings()

    try:
        check_dials(session.sampling, path=Path(settings.path), model=settings.model)
    except UnsupportedDial as exc:
        print(f"{exc}", file=sys.stderr)
        return 1

    print(f"path={settings.path.value}  model={settings.model}")
    limit = session.meter.limit_usd
    print(f"budget=${limit:.2f}" if limit else "budget=unlimited")
    print(f"dials={session.sampling.describe()}")
    print("/temp 0.7  /topp 0.9  /seed 42   ctrl-d or 'quit' to stop\n")

    code = 0
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in {"quit", "exit"}:
            break

        message = _apply_command(session, line)
        if message is not None:
            print(f"   {message}\n")
            continue

        try:
            completion = session.ask(line)
        except BudgetExceeded as exc:
            print(f"\nbudget reached: {exc}", file=sys.stderr)
            code = 1
            break
        except RetryExhausted as exc:
            print(f"\nprovider unavailable after retries: {exc.last_error}", file=sys.stderr)
            code = 1
            break
        except ProviderError as exc:
            print(f"\nrequest rejected: {exc}", file=sys.stderr)
            code = 1
            break
        except FsllmError as exc:
            print(f"\n{exc}", file=sys.stderr)
            code = 1
            break

        print(f"\n{completion.text}\n")
        print(f"   {completion.summary()}   dials: {session.sampling.describe()}")
        print(f"   session: {session.meter.summary()}\n")

    print(f"\n{session.turns} turns | {session.meter.summary()}")
    return code


def main() -> int:
    return run(ChatSession())


if __name__ == "__main__":
    raise SystemExit(main())
