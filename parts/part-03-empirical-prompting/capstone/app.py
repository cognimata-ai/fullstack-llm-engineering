"""The product, v0.3 — the system prompt becomes an artifact with a provenance.

Changes from v0.2 (Part 02):

* prompts are **versioned**: ``PromptVersion`` carries an id, the text, what
  changed, and the recorded :class:`Verdict` that justified it
* a ``PromptRegistry`` that **refuses to promote a version with no evidence**,
  refuses evidence from a different eval task, and requires a written reason
  before promoting a change the eval could not establish
* ``/prompt``, ``/prompt <id>`` and ``/evidence`` -- switch versions mid-session
  and read the numbers behind whichever one is active
* the startup banner names the active version and its verdict, including the
  override reason when one was needed

The refusals are the point. A prompt is the highest-churn, least-reviewed
artifact in an LLM product: it is edited in a text box, it never enters code
review, and the justification for the edit lives in somebody's memory of a
number they saw once. Everything else in this repository is versioned and
tested. This makes the prompt the same kind of object.

The verdict on ``sp-002`` below is a recorded example, so the app runs and shows
its own machinery; in your product it comes from your own eval set run through
this part's harness. The verdict on ``sp-003`` is the real one Part 03 derives
from ``data/router_eval.json``, and it is there to be refused -- it measures a
routing task, and this registry evaluates assistant answers.

    FSLLM_PATH=local uv run python parts/part-03-empirical-prompting/capstone/app.py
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


# --- v0.2, unchanged: the sampling dials and the startup refusal --------------


@dataclass(frozen=True, slots=True)
class Sampling:
    """The dials, and whether they have been touched."""

    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None

    @property
    def touched(self) -> bool:
        return any(v is not None for v in (self.temperature, self.top_p, self.seed))

    def describe(self) -> str:
        if not self.touched:
            return "provider defaults"
        return " ".join(
            f"{name}={value}"
            for name, value in (
                ("T", self.temperature),
                ("top_p", self.top_p),
                ("seed", self.seed),
            )
            if value is not None
        )


class UnsupportedDial(FsllmError):
    """The configured model rejects a dial the session has set."""


def check_dials(sampling: Sampling, *, path: Path, model: str) -> None:
    """Refuse at startup rather than 400 on the first turn."""
    if not sampling.touched or path is not Path.FRONTIER:
        return
    if spec_for(model, path=path.value).supports_sampling:
        return
    raise UnsupportedDial(
        f"{model} does not accept sampling parameters -- they were removed on "
        f"Opus 4.7 and later, and the API returns 400.\n"
        f"  set FSLLM_FRONTIER__EFFORT instead (low|medium|high|xhigh|max),\n"
        f"  or run the same session on FSLLM_PATH=local where the dials are real."
    )


# --- v0.3: prompts with a provenance ------------------------------------------


class UnprovenPrompt(FsllmError):
    """A prompt version cannot become the default on its current evidence."""


@dataclass(frozen=True, slots=True)
class Verdict:
    """What an eval concluded, recorded so it outlives the conversation it happened in.

    Every field here is something you would otherwise have to remember. The two
    that people drop first are ``repeats`` -- without which the delta is a
    single roll -- and ``ci_low``/``ci_high``, without which "not significant"
    gets read as "no difference".

    Attributes:
        task: What was measured. A verdict is evidence *about a task*, and
            attaching one task's numbers to another artifact is the failure
            :meth:`PromptRegistry.promote` exists to catch.
        source: Where the log lives, so the numbers can be re-derived.
        established: Whether the paired test cleared alpha *and* the interval
            agreed. Recorded rather than recomputed, because the eval ran
            somewhere else, at some other time, and this is its receipt.
    """

    task: str
    source: str
    n_cases: int
    repeats: int
    baseline_rate: float
    candidate_rate: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    established: bool

    def summary(self) -> str:
        call = "established" if self.established else "NOT established"
        return (
            f"{self.baseline_rate:.1%} -> {self.candidate_rate:.1%} "
            f"({self.delta:+.1%}, 95% CI [{self.ci_low:+.1%}, {self.ci_high:+.1%}], "
            f"p={self.p_value:.3f}) on {self.n_cases} cases x {self.repeats} -- {call}"
        )


@dataclass(frozen=True, slots=True)
class PromptVersion:
    """One system prompt, and the reason it exists."""

    version_id: str
    text: str
    changed: str
    parent: str | None = None
    verdict: Verdict | None = None

    def describe(self) -> str:
        if self.verdict is None:
            return f"{self.version_id}  (no eval on record)"
        return f"{self.version_id}  {self.verdict.summary()}"


@dataclass
class PromptRegistry:
    """The versions, which one is live, and what it took to get it there.

    ``task`` is the registry's declared measurement target. A verdict for any
    other task is not evidence about these prompts, however good its numbers
    look, and :meth:`promote` says so.
    """

    task: str
    versions: dict[str, PromptVersion] = field(default_factory=dict)
    default_id: str = ""
    override_reason: str | None = None

    def register(self, version: PromptVersion) -> None:
        self.versions[version.version_id] = version

    def get(self, version_id: str) -> PromptVersion:
        if version_id not in self.versions:
            known = ", ".join(sorted(self.versions))
            raise KeyError(f"unknown prompt version {version_id!r}; have {known}")
        return self.versions[version_id]

    @property
    def default(self) -> PromptVersion:
        return self.get(self.default_id)

    def promote(self, version_id: str, *, override_reason: str | None = None) -> None:
        """Make a version the default, or refuse and say why.

        Three gates, in the order they catch real mistakes:

        1. **No verdict, no promotion.** A prompt edited in a text box and
           shipped on a hunch is the single most common unreviewed change in an
           LLM product.
        2. **A verdict about a different task is not evidence.** Numbers get
           copied between decks; this is where that stops.
        3. **An unestablished result needs a written reason.** Not a block --
           sometimes you ship on judgement, and that is legitimate. But the
           reason is recorded and printed at every startup, which is the only
           control that survives contact with a deadline.

        Raises:
            UnprovenPrompt: One of the three gates refused.
        """
        version = self.get(version_id)
        if version.verdict is None:
            raise UnprovenPrompt(
                f"{version_id} has no eval on record.\n"
                f"  run it through the Part 03 harness and attach the verdict,\n"
                f"  or promote it with an explicit override_reason."
            )
        if version.verdict.task != self.task:
            raise UnprovenPrompt(
                f"{version_id} carries a verdict for {version.verdict.task!r}, "
                f"but this registry measures {self.task!r}.\n"
                f"  evidence about one task is not evidence about another."
            )
        if not version.verdict.established and override_reason is None:
            raise UnprovenPrompt(
                f"{version_id}: {version.verdict.summary()}\n"
                f"  the interval spans zero, so the change may be a regression.\n"
                f"  promote it anyway with override_reason=... and the reason\n"
                f"  will be printed at every startup."
            )
        self.default_id = version_id
        self.override_reason = override_reason if not version.verdict.established else None


# --- the prompts --------------------------------------------------------------

SP_001 = PromptVersion(
    version_id="sp-001",
    text=(
        "You are a terse assistant for software engineers. "
        "Answer in at most three sentences. Prefer concrete detail over hedging."
    ),
    changed="the v0.1 prompt, grandfathered in before any of this existed",
)

SP_002 = PromptVersion(
    version_id="sp-002",
    text=(
        "You are a terse assistant for software engineers. "
        "Answer in at most three sentences. Prefer concrete detail over hedging. "
        "When you are not confident, say so in the first sentence rather than "
        "the last. Never invent an API you have not seen."
    ),
    changed="added an uncertainty-first rule and a no-invented-APIs rule",
    parent="sp-001",
    # A recorded example, so the app has something to show. In your product this
    # object is what your own eval run returns.
    verdict=Verdict(
        task="assistant answer quality",
        source="evals/assistant_answers.json",
        n_cases=40,
        repeats=5,
        baseline_rate=0.715,
        candidate_rate=0.780,
        delta=0.065,
        ci_low=-0.021,
        ci_high=0.152,
        p_value=0.180,
        established=False,
    ),
)

SP_003 = PromptVersion(
    version_id="sp-003",
    text=SP_002.text + " Route billing questions to the billing team.",
    changed="added routing guidance -- and attached the wrong eval to justify it",
    parent="sp-002",
    # These numbers are real: they are what Part 03's compare() returns for
    # data/router_eval.json. They are also about a routing classifier, not
    # about this assistant, which is exactly why promote() refuses them.
    verdict=Verdict(
        task="support routing",
        source="parts/part-03-empirical-prompting/data/router_eval.json",
        n_cases=30,
        repeats=5,
        baseline_rate=0.7733,
        candidate_rate=0.8667,
        delta=0.0933,
        ci_low=-0.0533,
        ci_high=0.2533,
        p_value=1.0,
        established=False,
    ),
)


def build_registry() -> PromptRegistry:
    registry = PromptRegistry(task="assistant answer quality")
    for version in (SP_001, SP_002, SP_003):
        registry.register(version)
    registry.default_id = SP_001.version_id
    return registry


# --- the session ---------------------------------------------------------------


@dataclass
class ChatSession:
    """A conversation with a budget, a ledger, a set of dials and a prompt version."""

    registry: PromptRegistry = field(default_factory=build_registry)
    prompt_id: str = ""
    max_tokens: int = 300
    sampling: Sampling = field(default_factory=Sampling)
    meter: CostMeter = field(default_factory=_default_meter)
    history: list[Message] = field(default_factory=list)

    # v0.4 (Part 04): tools and a structured-output schema join ask().
    # v0.5 (Part 05): history stops growing without bound.

    def __post_init__(self) -> None:
        self.prompt_id = self.prompt_id or self.registry.default_id

    @property
    def prompt(self) -> PromptVersion:
        return self.registry.get(self.prompt_id)

    def ask(self, prompt: str) -> Completion:
        self.history.append(Message("user", prompt))
        completion = llm_call(
            self.history,
            system=self.prompt.text,
            max_tokens=self.max_tokens,
            temperature=self.sampling.temperature,
            seed=self.sampling.seed,
            meter=self.meter,
            # The prompt version rides on every ledger entry, so the cost of a
            # prompt change is attributable after the fact rather than argued
            # about. Part 26 turns this tag into a trace attribute.
            tag=f"capstone/v0.3/{self.prompt_id}",
        )
        self.history.append(Message("assistant", completion.text))
        return completion

    @property
    def turns(self) -> int:
        return len(self.history) // 2


def _apply_command(session: ChatSession, line: str) -> str | None:
    """Handle a slash command. Returns a message, or None if the line is not one."""
    if not line.startswith("/"):
        return None
    parts = line.split(maxsplit=1)
    name, raw = parts[0], (parts[1].strip() if len(parts) > 1 else None)

    if name == "/prompt":
        if raw is None:
            lines = [
                f"  {'*' if v.version_id == session.prompt_id else ' '} {v.describe()}"
                for v in session.registry.versions.values()
            ]
            return "prompt versions:\n" + "\n".join(lines)
        try:
            session.prompt_id = session.registry.get(raw).version_id
        except KeyError as exc:
            return str(exc)
        return f"now using {session.prompt.describe()}"

    if name == "/evidence":
        version = session.prompt
        if version.verdict is None:
            return f"{version.version_id}: no eval on record. That is the finding."
        return (
            f"{version.version_id} ({version.changed})\n"
            f"    task    {version.verdict.task}\n"
            f"    source  {version.verdict.source}\n"
            f"    result  {version.verdict.summary()}"
        )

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
    print(f"prompt={session.prompt.describe()}")
    if session.registry.override_reason:
        print(f"  promoted despite the eval: {session.registry.override_reason}")
    print(f"dials={session.sampling.describe()}")
    print("/prompt  /evidence  /temp 0.7  /topp 0.9  /seed 42   ctrl-d to stop\n")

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
        print(f"   {completion.summary()}   prompt: {session.prompt_id}")
        print(f"   session: {session.meter.summary()}\n")

    print(f"\n{session.turns} turns | prompt {session.prompt_id} | {session.meter.summary()}")
    return code


def demo_gates() -> None:
    """Show the three refusals without needing a model. Run with ``--gates``."""
    registry = build_registry()
    print(f"registry measures: {registry.task!r}\n")
    attempts: list[tuple[str, dict[str, str]]] = [
        ("sp-001", {}),
        ("sp-003", {}),
        ("sp-002", {}),
        ("sp-002", {"override_reason": "ships with the docs rewrite; revisit at 200 cases"}),
    ]
    for version_id, kwargs in attempts:
        label = f"promote({version_id}" + (", override_reason=...)" if kwargs else ")")
        try:
            registry.promote(version_id, **kwargs)  # type: ignore[arg-type]
        except UnprovenPrompt as exc:
            print(f"{label}\n  REFUSED: {exc}\n")
        else:
            print(f"{label}\n  OK: default is now {registry.default_id}")
            if registry.override_reason:
                print(f"  recorded: {registry.override_reason}")
            print()


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if "--gates" in args:
        demo_gates()
        return 0
    return run(ChatSession())


if __name__ == "__main__":
    raise SystemExit(main())
