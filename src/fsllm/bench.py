"""Ten tasks, one verifier, one ledger.

A pattern is a way of spending model calls. To say whether one way is better
than another you need three things, and the audited pool has none of them
together: a task set both patterns face, a check that can say *wrong* without
asking the model that just answered, and a table that puts the cost beside the
result.

This module is those three.

**The task set** is ten tasks in two layers, and the layers are not
interchangeable. Five are arithmetic-plus-lookup questions whose answer lives in
the shared corpus and needs at least two tool calls; five are short
code-generation tasks with hidden tests. The split is the point of the part:

* On the lookup half there is a gold answer and no way to check *reasoning*, so
  the verifier is a token-boundary match and a wrong answer is only ever caught
  by comparison with something a person wrote down.
* On the code half there is a **verifier** -- the tests run, offline,
  deterministically, and they can tell a pattern it was wrong without a model
  being involved at all.

Reflection on the first half is the model marking its own homework. Reflection
on the second half is a loop with a ground truth in it. They are different
algorithms wearing one name, and no source in the pool separates them.

**The check** is :func:`run_python`: a tree-walking interpreter over an
allowlisted subset of Python, with an operation counter and a value bound.

Part 13 established the rule -- *allowlist the grammar (an AST walk), not a
denylist of scary substrings* -- and stated the half it did not implement: a
closed grammar is not a closed **cost**, because ``2 ** 10 ** 10`` is four
tokens of valid arithmetic. A generated function adds loops, so the bound has to
be on work rather than on syntax, and the only way to bound work exactly is to
*be* the thing that does the work. Hence an interpreter and not ``exec``.

Read :func:`run_python`'s note on what this is and is not before pointing it at
anything a stranger wrote.

**The ledger** is :class:`Ledger`: one row per (pattern, task), carrying whether
it passed, what it cost, and -- the column no source has -- whether the pattern
was allowed to call a tool at all. Three of the four patterns in the pool are
not, which is why "which pattern is best" has no answer until you say what a
step may do.

    >>> from fsllm.bench import load_tasks, TestVerifier
    >>> tasks = load_tasks("parts/part-14-.../data/tasks.json")   # doctest: +SKIP
    >>> TestVerifier().check(tasks[5], "def f(n):\\n    return n * 2")  # doctest: +SKIP
    Verdict(passed=True, score=1.0, ...)

Authored here.
"""

from __future__ import annotations

import ast
import json
import math
import pathlib
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from fsllm.errors import ConfigError, FsllmError
from fsllm.stats import Comparison, compare

TaskKind = Literal["lookup", "code"]
"""What kind of thing the task is, which decides what can check it.

``"lookup"`` has a gold answer and no verifier; ``"code"`` has hidden tests and
therefore a verifier that is not a second opinion.
"""


# --- the record a check produces ----------------------------------------------


@dataclass(frozen=True, slots=True)
class Verdict:
    """What a check concluded, and how sure it is entitled to be.

    Attributes:
        passed: Whether the answer is acceptable.
        score: In ``[0, 1]``. For :class:`TestVerifier` it is the fraction of
            hidden tests that passed, which is what makes a reflection loop able
            to *rank* two candidates rather than merely reject one.
        detail: One line a person can read.
        verifier: Which check said so. Recorded because a run scored by
            :class:`NoVerifier` and one scored by :class:`TestVerifier` are not
            comparable, and a ledger that loses this column silently blends them.
        checks: How many individual checks ran, and how many passed.
    """

    passed: bool
    score: float = 0.0
    detail: str = ""
    verifier: str = ""
    checks: tuple[int, int] = (0, 0)

    @property
    def graded(self) -> bool:
        """Whether anything actually scored this answer.

        :class:`NoVerifier` returns a verdict too -- there is no such thing as
        "no verdict" once a pattern has produced an answer -- but its verdict
        carries no information, and a loop that ranks candidates by it is
        ranking them by a constant.
        """
        return self.checks[1] > 0


@runtime_checkable
class Verifier(Protocol):
    """The only way a pattern learns it was wrong.

    One method, because that is the entire interface a reflection loop needs and
    keeping it that small is what lets the same loop run with a real ground
    truth on one half of the benchmark and with nothing on the other.
    """

    @property
    def name(self) -> str: ...

    def check(self, task: Task, answer: str) -> Verdict:
        """Score ``answer`` against ``task``."""
        ...


# --- the tasks ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Task:
    """One benchmark task.

    Attributes:
        id: Stable identifier.
        kind: ``"lookup"`` or ``"code"``.
        question: What is asked, in the words a user would use.
        gold: The correct answer. On ``lookup`` it is the string a correct run
            reaches; on ``code`` it is a reference implementation, kept so the
            generator can prove the hidden tests are satisfiable.
        needs: Tools a correct ``lookup`` run must use, in order.
        entry: The function name a ``code`` answer must define.
        tests: Hidden tests, as ``(arguments, expected)`` pairs. Hidden from the
            *pattern*, not from the reader: the point of the word is that the
            model producing the answer never sees them, so passing them is not
            a memorisation.
        layer: ``"derived"`` or ``"authored"``. Never blended in a reported rate.
        label: What this task is for, in words.
    """

    id: str
    kind: TaskKind
    question: str
    gold: str = ""
    needs: tuple[str, ...] = ()
    entry: str = ""
    tests: tuple[tuple[tuple[Any, ...], Any], ...] = ()
    layer: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        if self.kind == "code" and not self.entry:
            raise ConfigError(f"{self.id}: a code task must name the function it wants")
        if self.kind == "code" and not self.tests:
            raise ConfigError(
                f"{self.id}: a code task with no tests has no verifier, which makes it "
                "a lookup task with a longer answer"
            )


def load_tasks(path: str | pathlib.Path) -> tuple[Task, ...]:
    """Read a task file, refusing one that does not say where its rows came from.

    Five of these tasks are derived from the shared corpus and five were written
    by a person. Blending the two into one rate is how a benchmark comes to
    report a number nobody can reproduce, so the file declares its layers and
    this refuses a file that does not -- the rule Part 10 settled on
    ``rewrites.json`` and Part 13 applied to ``scenarios.json``.

    Raises:
        ConfigError: The file declares no ``source``, or a row no ``layer``.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(
            f"{path} declares no `source`. Half of this benchmark is authored and "
            "half is derived from the corpus; a file that does not say which is "
            "which cannot support a reproducible rate."
        )
    out: list[Task] = []
    for layer, rows in payload.get("layers", {}).items():
        for row in rows:
            out.append(
                Task(
                    id=row["id"],
                    kind=row["kind"],
                    question=row["question"],
                    gold=row.get("gold", ""),
                    needs=tuple(row.get("needs", ())),
                    entry=row.get("entry", ""),
                    tests=tuple(
                        (tuple(case["args"]), case["expect"]) for case in row.get("tests", ())
                    ),
                    layer=layer,
                    label=row.get("label", ""),
                )
            )
    if not out:
        raise ConfigError(f"{path} holds no tasks")
    return tuple(out)


# --- the bounded runner -------------------------------------------------------


class Rejected(FsllmError):
    """The submitted source used something outside the allowed grammar."""


class Overrun(FsllmError):
    """The submitted source was inside the grammar and outside the budget.

    The separation matters. A rejection is a fact about the *program*; an
    overrun is a fact about the *task and the budget together*, and answering
    one with the other is how a sandbox comes to reject correct solutions.
    """


DEFAULT_MAX_OPS = 200_000
"""Operations one call may perform before :class:`Overrun`."""

DEFAULT_MAX_DEPTH = 40
"""Nested user-function calls. A recursive solution is legitimate; unbounded is not."""

MAX_EXPONENT = 512
"""Largest ``**`` exponent. ``2 ** 10 ** 10`` is four tokens and does not return."""

MAX_BITS = 4096
"""Largest integer, in bits. Multiplication reaches the same place more slowly."""

MAX_SEQUENCE = 100_000
"""Largest sequence a builtin may materialise."""

_STATEMENTS: tuple[type[ast.AST], ...] = (
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.If,
    ast.For,
    ast.While,
    ast.Expr,
    ast.Pass,
    ast.Break,
    ast.Continue,
)

_BINOPS: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
}

_COMPARE: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: lambda a, b: a is b,
    ast.IsNot: lambda a, b: a is not b,
}


@dataclass(frozen=True, slots=True)
class Sandboxed:
    """What one run of a submitted function produced.

    Attributes:
        ok: Whether it returned at all.
        value: What it returned.
        error: Why it did not, if it did not.
        ops: Operations performed. Reported rather than merely bounded, because
            a solution that passes every test at 190,000 of a 200,000-operation
            budget is a solution that will fail on the next input.
        rejected: The grammar refused it, as opposed to the budget stopping it.
    """

    ok: bool
    value: Any = None
    error: str = ""
    ops: int = 0
    rejected: bool = False


class _Interpreter:
    """A tree walker over the allowed subset. Not a security boundary -- a budget.

    Written as an interpreter rather than a validated ``exec`` for one reason:
    the bound has to be on *work*, and the only place work can be counted
    exactly is inside the thing performing it. A validating walk followed by
    ``exec`` can tell you the program contains a ``while``; it cannot tell you
    the ``while`` will not return.
    """

    def __init__(self, *, max_ops: int, max_depth: int) -> None:
        self.max_ops = max_ops
        self.max_depth = max_depth
        self.ops = 0
        self.depth = 0
        self.functions: dict[str, ast.FunctionDef] = {}
        self.builtins = _builtins(self)

    # -- accounting ----------------------------------------------------------

    def tick(self, cost: int = 1) -> None:
        self.ops += cost
        if self.ops > self.max_ops:
            raise Overrun(f"more than {self.max_ops} operations")

    # -- entry ---------------------------------------------------------------

    def load(self, source: str) -> None:
        """Parse and validate. Raises :class:`Rejected` before anything runs."""
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise Rejected(f"not parseable: {exc.msg}") from exc
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                raise Rejected(
                    f"top level holds a {type(node).__name__}; only function "
                    "definitions are allowed there"
                )
            _check_signature(node)
            self.functions[node.name] = node
        if not self.functions:
            raise Rejected("no function was defined")
        for element in ast.walk(tree):
            _check_node(element)

    def call(self, name: str, args: Sequence[Any]) -> Any:
        func = self.functions.get(name)
        if func is None:
            raise Rejected(f"no function named {name!r} was defined")
        return self._invoke(func, args)

    # -- statements ----------------------------------------------------------

    def _invoke(self, func: ast.FunctionDef, args: Sequence[Any]) -> Any:
        if self.depth >= self.max_depth:
            raise Overrun(f"nested deeper than {self.max_depth} calls")
        names = [a.arg for a in func.args.args]
        defaults = [self._eval(d, {}) for d in func.args.defaults]
        if len(args) > len(names):
            raise Rejected(f"{func.name}() takes {len(names)} argument(s), got {len(args)}")
        scope: dict[str, Any] = dict(zip(names, args, strict=False))
        for index in range(len(args), len(names)):
            slot = index - (len(names) - len(defaults))
            if slot < 0:
                raise Rejected(f"{func.name}() is missing argument {names[index]!r}")
            scope[names[index]] = defaults[slot]
        self.depth += 1
        try:
            outcome = self._block(func.body, scope)
        finally:
            self.depth -= 1
        return outcome[1] if outcome and outcome[0] == "return" else None

    def _block(self, body: Sequence[ast.stmt], scope: dict[str, Any]) -> tuple[str, Any] | None:
        for stmt in body:
            signal = self._exec(stmt, scope)
            if signal is not None:
                return signal
        return None

    def _exec(self, node: ast.stmt, scope: dict[str, Any]) -> tuple[str, Any] | None:
        self.tick()
        if isinstance(node, ast.Return):
            return "return", (self._eval(node.value, scope) if node.value else None)
        if isinstance(node, ast.Assign):
            value = self._eval(node.value, scope)
            for target in node.targets:
                self._assign(target, value, scope)
            return None
        if isinstance(node, ast.AugAssign):
            current = self._eval(node.target, scope)
            updated = self._binop(node.op, current, self._eval(node.value, scope))
            self._assign(node.target, updated, scope)
            return None
        if isinstance(node, ast.Expr):
            self._eval(node.value, scope)
            return None
        if isinstance(node, ast.If):
            branch = node.body if self._truth(self._eval(node.test, scope)) else node.orelse
            return self._block(branch, scope)
        if isinstance(node, ast.While):
            while self._truth(self._eval(node.test, scope)):
                self.tick()
                signal = self._block(node.body, scope)
                if signal is None:
                    continue
                if signal[0] == "break":
                    break
                if signal[0] == "continue":
                    continue
                return signal
            else:
                return self._block(node.orelse, scope)
            return None
        if isinstance(node, ast.For):
            for item in self._iterate(self._eval(node.iter, scope)):
                self._assign(node.target, item, scope)
                signal = self._block(node.body, scope)
                if signal is None:
                    continue
                if signal[0] == "break":
                    break
                if signal[0] == "continue":
                    continue
                return signal
            else:
                return self._block(node.orelse, scope)
            return None
        if isinstance(node, ast.Break):
            return "break", None
        if isinstance(node, ast.Continue):
            return "continue", None
        if isinstance(node, ast.Pass):
            return None
        raise Rejected(f"{type(node).__name__} is not an allowed statement")

    def _assign(self, target: ast.expr, value: Any, scope: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            scope[target.id] = value
            return
        if isinstance(target, ast.Subscript):
            container = self._eval(target.value, scope)
            container[self._eval(target.slice, scope)] = value
            return
        if isinstance(target, ast.Tuple | ast.List):
            items = list(self._iterate(value))
            if len(items) != len(target.elts):
                raise Rejected("unpacked the wrong number of values")
            for element, item in zip(target.elts, items, strict=True):
                self._assign(element, item, scope)
            return
        raise Rejected(f"cannot assign to a {type(target).__name__}")

    # -- expressions ---------------------------------------------------------

    def _eval(self, node: ast.expr | None, scope: dict[str, Any]) -> Any:
        self.tick()
        if node is None:
            return None
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in scope:
                return scope[node.id]
            if node.id in self.functions:
                return _UserFunction(self, node.id)
            if node.id in self.builtins:
                return self.builtins[node.id]
            raise Rejected(f"{node.id!r} is not defined and is not an allowed builtin")
        if isinstance(node, ast.BinOp):
            return self._binop(node.op, self._eval(node.left, scope), self._eval(node.right, scope))
        if isinstance(node, ast.UnaryOp):
            operand = self._eval(node.operand, scope)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.Not):
                return not self._truth(operand)
            raise Rejected(f"{type(node.op).__name__} is not an allowed operator")
        if isinstance(node, ast.BoolOp):
            values = node.values
            if isinstance(node.op, ast.And):
                result: Any = True
                for value in values:
                    result = self._eval(value, scope)
                    if not self._truth(result):
                        return result
                return result
            result = False
            for value in values:
                result = self._eval(value, scope)
                if self._truth(result):
                    return result
            return result
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, scope)
            for op, right_node in zip(node.ops, node.comparators, strict=True):
                right = self._eval(right_node, scope)
                handler = _COMPARE.get(type(op))
                if handler is None:
                    raise Rejected(f"{type(op).__name__} is not an allowed comparison")
                if not self._truth(handler(left, right)):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            branch = node.body if self._truth(self._eval(node.test, scope)) else node.orelse
            return self._eval(branch, scope)
        if isinstance(node, ast.Call):
            return self._call(node, scope)
        if isinstance(node, ast.List):
            return [self._eval(e, scope) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval(e, scope) for e in node.elts)
        if isinstance(node, ast.Set):
            return {self._eval(e, scope) for e in node.elts}
        if isinstance(node, ast.Dict):
            return {
                self._eval(k, scope): self._eval(v, scope)
                for k, v in zip(node.keys, node.values, strict=True)
            }
        if isinstance(node, ast.Subscript):
            return self._eval(node.value, scope)[self._eval(node.slice, scope)]
        if isinstance(node, ast.Slice):
            return slice(
                self._eval(node.lower, scope),
                self._eval(node.upper, scope),
                self._eval(node.step, scope),
            )
        if isinstance(node, ast.ListComp):
            return self._comprehension(node, scope)
        if isinstance(node, ast.JoinedStr):
            return "".join(str(self._eval(v, scope)) for v in node.values)
        if isinstance(node, ast.FormattedValue):
            return self._eval(node.value, scope)
        raise Rejected(f"{type(node).__name__} is not an allowed expression")

    def _comprehension(self, node: ast.ListComp, scope: dict[str, Any]) -> list[Any]:
        if len(node.generators) != 1:
            raise Rejected("only a single-generator comprehension is allowed")
        generator = node.generators[0]
        if generator.is_async:
            raise Rejected("async comprehensions are not allowed")
        out: list[Any] = []
        inner = dict(scope)
        for item in self._iterate(self._eval(generator.iter, scope)):
            self._assign(generator.target, item, inner)
            if all(self._truth(self._eval(cond, inner)) for cond in generator.ifs):
                out.append(self._eval(node.elt, inner))
        return out

    def _call(self, node: ast.Call, scope: dict[str, Any]) -> Any:
        if node.keywords:
            raise Rejected("keyword arguments are not allowed")
        args = [self._eval(a, scope) for a in node.args]
        target = node.func
        if not isinstance(target, ast.Name):
            raise Rejected("only a plain name may be called")
        if target.id in self.functions:
            return self._invoke(self.functions[target.id], args)
        builtin = self.builtins.get(target.id)
        if builtin is None:
            raise Rejected(f"{target.id!r} is not an allowed builtin")
        self.tick(2)
        return builtin(*args)

    # -- guards --------------------------------------------------------------

    def _binop(self, op: ast.operator, left: Any, right: Any) -> Any:
        if isinstance(op, ast.Pow):
            return self._power(left, right)
        handler = _BINOPS.get(type(op))
        if handler is None:
            raise Rejected(f"{type(op).__name__} is not an allowed operator")
        if isinstance(op, ast.Mult):
            self._guard_repeat(left, right)
        result = handler(left, right)
        self._guard_size(result)
        return result

    def _power(self, base: Any, exponent: Any) -> Any:
        if isinstance(exponent, int) and abs(exponent) > MAX_EXPONENT:
            raise Overrun(
                f"exponent {exponent} is above the {MAX_EXPONENT} ceiling. A closed "
                "grammar is not a closed cost: this expression is four tokens of "
                "valid arithmetic and does not return."
            )
        result = base**exponent
        self._guard_size(result)
        return result

    def _guard_repeat(self, left: Any, right: Any) -> None:
        for seq, count in ((left, right), (right, left)):
            repeated = isinstance(seq, str | list | tuple) and isinstance(count, int)
            if repeated and len(seq) * max(count, 0) > MAX_SEQUENCE:
                raise Overrun(f"repeating a sequence past {MAX_SEQUENCE} elements")

    def _guard_size(self, value: Any) -> None:
        if isinstance(value, int) and not isinstance(value, bool):
            if value.bit_length() > MAX_BITS:
                raise Overrun(f"an integer wider than {MAX_BITS} bits")
        elif isinstance(value, str | list | tuple) and len(value) > MAX_SEQUENCE:
            raise Overrun(f"a sequence longer than {MAX_SEQUENCE}")

    def _truth(self, value: Any) -> bool:
        return bool(value)

    def _iterate(self, value: Any) -> Iterator[Any]:
        try:
            iterator = iter(value)
        except TypeError as exc:
            raise Rejected(f"{type(value).__name__} is not iterable") from exc
        for item in iterator:
            self.tick()
            yield item


@dataclass(frozen=True, slots=True)
class _UserFunction:
    """A defined function used as a value, so ``sorted(xs, key)`` stays impossible.

    It is callable and nothing else: there is no attribute on it to reach, which
    is what keeps ``f.__globals__`` off the table without a denylist naming it.
    """

    interp: _Interpreter
    name: str

    def __call__(self, *args: Any) -> Any:
        return self.interp.call(self.name, args)


def _builtins(interp: _Interpreter) -> dict[str, Any]:
    """The allowed builtins, each wrapped so its work is counted.

    An allowlist of *names* is not enough. ``list(range(10 ** 12))`` names two
    allowed builtins and exhausts memory before an operation counter that only
    ticks on AST nodes ever fires, because all the work happens inside one call.
    So every builtin that consumes an iterable consumes it through
    :meth:`_Interpreter._iterate`, and every builtin that produces one is
    bounded.
    """

    def bounded_range(*args: Any) -> range:
        result = range(*args)
        if len(result) > MAX_SEQUENCE:
            raise Overrun(f"range of {len(result)} is past the {MAX_SEQUENCE} ceiling")
        return result

    def counted(fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any) -> Any:
            if args:
                first, *rest = args
                return fn(interp._iterate(first), *rest)
            return fn()

        return wrapper

    def counted_sorted(*args: Any) -> list[Any]:
        return sorted(interp._iterate(args[0])) if args else []

    def counted_zip(*args: Any) -> list[Any]:
        return list(zip(*(list(interp._iterate(a)) for a in args), strict=False))

    return {
        "abs": abs,
        "all": counted(all),
        "any": counted(any),
        "bool": bool,
        "dict": lambda *a: dict(*a),
        "divmod": divmod,
        "enumerate": lambda *a: list(enumerate(list(interp._iterate(a[0])), *a[1:])),
        "float": float,
        "int": int,
        "len": len,
        "list": counted(list),
        "max": lambda *a: max(a) if len(a) > 1 else max(interp._iterate(a[0])),
        "min": lambda *a: min(a) if len(a) > 1 else min(interp._iterate(a[0])),
        "range": bounded_range,
        "reversed": lambda x: list(reversed(list(interp._iterate(x)))),
        "round": round,
        "set": counted(set),
        "sorted": counted_sorted,
        "str": str,
        "sum": lambda *a: sum(interp._iterate(a[0]), *a[1:]),
        "tuple": counted(tuple),
        "zip": counted_zip,
    }


_FORBIDDEN: tuple[type[ast.AST], ...] = (
    ast.Import,
    ast.ImportFrom,
    ast.Attribute,
    ast.Lambda,
    ast.Global,
    ast.Nonlocal,
    ast.Try,
    ast.With,
    ast.ClassDef,
    ast.Delete,
    ast.Starred,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.NamedExpr,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Raise,
    ast.Assert,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _check_node(node: ast.AST) -> None:
    """One allowlist walk before anything runs.

    ``ast.Attribute`` is the load-bearing entry. Without it every escape a
    denylist of substrings tries to catch is one attribute access away --
    ``().__class__.__bases__`` names nothing suspicious -- and with it there is
    no attribute access to reach through at all. Part 13 recorded the rule after
    reading a source that guards ``shell=True`` with a list of five scary
    strings.
    """
    if isinstance(node, _FORBIDDEN):
        raise Rejected(f"{type(node).__name__} is not allowed")


def _check_signature(node: ast.FunctionDef) -> None:
    if node.decorator_list:
        raise Rejected(f"{node.name}: decorators are not allowed")
    args = node.args
    if args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs:
        raise Rejected(f"{node.name}: only plain positional parameters are allowed")


def run_python(
    source: str,
    *,
    entry: str,
    args: Sequence[Any] = (),
    max_ops: int = DEFAULT_MAX_OPS,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> Sandboxed:
    """Run one call of ``entry`` from ``source``, inside a grammar and a budget.

    Args:
        source: The submitted code. One or more top-level function definitions
            and nothing else.
        entry: Which of them to call.
        args: Positional arguments.
        max_ops: Operations before :class:`Overrun`.
        max_depth: Nested user-function calls before :class:`Overrun`.

    Returns:
        A :class:`Sandboxed`, never an exception. A submission that does not
        compile is a *result* here, in the same way a run that hit its step
        ceiling is a result in :class:`fsllm.agent.AgentRun` -- raising would
        throw away the thing you most want to look at.

    Note:
        **This is a budget, not a security boundary.** It is an allowlist of
        syntax with a counter attached, and what it defends against is a
        generated function that does not return -- the failure this benchmark
        actually has. It has no attribute access, no imports, no exception
        handling and no way to name a builtin outside its own table, which
        removes the usual escapes; it has not been adversarially reviewed, it
        shares a process and an interpreter recursion limit with its caller, and
        it cannot bound memory allocated inside a single builtin call beyond the
        sequence ceiling. Do not point it at code a stranger supplied. Point it
        at code your own model produced, which is the case it was written for.
    """
    interp = _Interpreter(max_ops=max_ops, max_depth=max_depth)
    try:
        interp.load(source)
        value = interp.call(entry, args)
    except Rejected as exc:
        return Sandboxed(ok=False, error=str(exc), ops=interp.ops, rejected=True)
    except Overrun as exc:
        return Sandboxed(ok=False, error=f"budget: {exc}", ops=interp.ops)
    except RecursionError:
        return Sandboxed(ok=False, error="budget: exhausted the interpreter stack", ops=interp.ops)
    except Exception as exc:  # the submitted code raised; that is a test failure
        return Sandboxed(ok=False, error=f"{type(exc).__name__}: {exc}", ops=interp.ops)
    return Sandboxed(ok=True, value=value, ops=interp.ops)


# --- the verifiers ------------------------------------------------------------


_WORD = r"(?<!\w){}(?!\w)"


def _token_match(haystack: str, needle: str) -> bool:
    """Whether ``needle`` appears in ``haystack`` on token boundaries.

    The same rule as :func:`fsllm.rag.fact_in`, restated here because a
    benchmark's verifier is exactly where a plain ``in`` does the most damage: a
    gold of ``"48"`` is inside ``"1480"`` and inside ``"SKU-0948"``, so a
    substring check scores a wrong answer correct and the whole ledger moves.
    """
    return re.search(_WORD.format(re.escape(needle.strip())), haystack) is not None


@dataclass(frozen=True, slots=True)
class NoVerifier:
    """The honest representation of "nothing here can say this answer is wrong".

    Every verdict it returns is ``passed=True`` with ``checks=(0, 0)``, so
    :attr:`Verdict.graded` is ``False`` and anything ranking candidates by it is
    ranking them by a constant.

    This exists as a *type* rather than as ``verifier=None`` for one reason:
    :class:`fsllm.patterns.Reflect` with ``keep="best"`` refuses to be
    constructed over it. A reflection loop that keeps the best of several
    candidates it never scored is picking at random with extra steps, and making
    that unrepresentable is better than testing for it -- Part 10's rule about
    carrying the chunk with the score, one layer up.
    """

    name: str = "none"

    def check(self, task: Task, answer: str) -> Verdict:
        return Verdict(
            passed=True,
            score=0.0,
            detail="nothing scored this answer",
            verifier=self.name,
            checks=(0, 0),
        )


@dataclass(frozen=True, slots=True)
class GoldVerifier:
    """Token-boundary match against the task's recorded answer.

    What it can say: this answer does not contain the right number. What it
    cannot say: this answer contains the right number for the wrong reason, or
    contains it beside three inventions. It is the ceiling on what a lookup task
    with no execution can be checked for, and the reason the code half of the
    benchmark exists.
    """

    name: str = "gold"

    def check(self, task: Task, answer: str) -> Verdict:
        if not task.gold:
            return Verdict(False, 0.0, f"{task.id} records no gold", self.name, (0, 1))
        hit = _token_match(answer, task.gold)
        return Verdict(
            passed=hit,
            score=1.0 if hit else 0.0,
            detail=("found " if hit else "did not find ") + repr(task.gold),
            verifier=self.name,
            checks=(1 if hit else 0, 1),
        )


@dataclass(frozen=True, slots=True)
class TestVerifier:
    """Runs the submitted function against the task's hidden tests.

    This is the only check in the curriculum that can tell a model it was wrong
    without another model being asked. That is the whole reason the code half of
    the benchmark is here: a reflection loop over :class:`GoldVerifier` improves
    at whatever rate the critic's own judgement improves it, and Part 11
    measured what this pool's judge is worth (Cohen's kappa +0.115 against a
    hand-labelled set, which is the majority baseline). A reflection loop over
    *this* moves for a reason you can point at.

    The ``score`` is the fraction of tests that passed, not a boolean, because
    a loop that can only see pass/fail cannot rank two failing candidates and so
    cannot climb.
    """

    __test__ = False  # pytest collects any class called Test*; this is not one

    name: str = "tests"
    max_ops: int = DEFAULT_MAX_OPS

    def check(self, task: Task, answer: str) -> Verdict:
        if task.kind != "code":
            return Verdict(False, 0.0, f"{task.id} is not a code task", self.name, (0, 1))
        source = extract_code(answer)
        passed = 0
        first_failure = ""
        for call_args, expected in task.tests:
            outcome = run_python(source, entry=task.entry, args=call_args, max_ops=self.max_ops)
            if outcome.ok and _equal(outcome.value, expected):
                passed += 1
            elif not first_failure:
                first_failure = (
                    f"{task.entry}{tuple(call_args)!r} -> "
                    + (repr(outcome.value) if outcome.ok else outcome.error)
                    + f", wanted {expected!r}"
                )
        total = len(task.tests)
        return Verdict(
            passed=passed == total,
            score=passed / total if total else 0.0,
            detail=first_failure or f"all {total} tests passed",
            verifier=self.name,
            checks=(passed, total),
        )


def _equal(got: Any, expected: Any) -> bool:
    """Compare a returned value with an expected one, tolerantly on floats only."""
    if isinstance(expected, float) and isinstance(got, int | float):
        return math.isclose(float(got), expected, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(expected, list) and isinstance(got, tuple):
        return list(got) == expected
    return bool(got == expected)


_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(answer: str) -> str:
    """Pull the code out of an answer that may be wrapped in prose and a fence.

    A model told to output only code outputs code and a sentence about the code,
    and a benchmark that scores the sentence measures the instruction rather than
    the solution. Takes the first fenced block if there is one and the whole
    thing otherwise -- the forgiving reading, on the same argument
    :mod:`fsllm.react` makes for its parser.
    """
    match = _FENCE.search(answer)
    return (match.group(1) if match else answer).strip()


# --- the ledger ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Row:
    """One (pattern, task) cell of the benchmark.

    Attributes:
        pattern: Which pattern ran.
        task_id: Which task.
        layer: The task's layer, carried so a reported rate can be split.
        kind: ``"lookup"`` or ``"code"``.
        passed: What the verifier said.
        score: The verifier's score.
        calls: Model calls the pattern made.
        tokens: Total tokens across those calls.
        cost_usd: Total spend.
        tools: Whether this pattern was *able* to call a tool. The column no
            source has, and the one that decides whether two rows may be
            compared at all: three of the four patterns in the pool have no tool
            loop, so on a task that needs a lookup they are not competing, they
            are guessing.
        divergence: How far the pattern's own plan was from what it did, or
            ``None`` where there was no plan.
        stop: Why the pattern stopped.
    """

    pattern: str
    task_id: str
    layer: str = ""
    kind: str = ""
    passed: bool = False
    score: float = 0.0
    calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    tools: bool = False
    divergence: float | None = None
    stop: str = ""


@dataclass(frozen=True, slots=True)
class Ledger:
    """The benchmark table: every pattern against every task, with the bill.

    Two things it refuses to do. It will not average across ``tools``, because a
    pattern that cannot call a tool and a pattern that can are not two arms of
    one experiment on a task that needs one. And it will not average across
    ``layer``, for the reason Part 13 stated on its own case set: reporting the
    blend of a derived rate and an authored one hides which half moved.
    """

    rows: tuple[Row, ...] = ()

    def __len__(self) -> int:
        return len(self.rows)

    def patterns(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for row in self.rows:
            seen.setdefault(row.pattern, None)
        return tuple(seen)

    def select(
        self,
        *,
        pattern: str | None = None,
        kind: str | None = None,
        layer: str | None = None,
        tools: bool | None = None,
    ) -> tuple[Row, ...]:
        return tuple(
            row
            for row in self.rows
            if (pattern is None or row.pattern == pattern)
            and (kind is None or row.kind == kind)
            and (layer is None or row.layer == layer)
            and (tools is None or row.tools == tools)
        )

    def outcomes(self, pattern: str, *, kind: str | None = None) -> tuple[float, ...]:
        """Pass/fail per task, in a fixed task order, for a paired comparison."""
        rows = sorted(self.select(pattern=pattern, kind=kind), key=lambda r: r.task_id)
        return tuple(1.0 if row.passed else 0.0 for row in rows)

    def totals(self, pattern: str, *, kind: str | None = None) -> dict[str, float]:
        rows = self.select(pattern=pattern, kind=kind)
        if not rows:
            return {"tasks": 0, "passed": 0, "rate": 0.0, "calls": 0, "tokens": 0, "cost_usd": 0.0}
        return {
            "tasks": len(rows),
            "passed": sum(1 for r in rows if r.passed),
            "rate": sum(1 for r in rows if r.passed) / len(rows),
            "calls": sum(r.calls for r in rows),
            "tokens": sum(r.tokens for r in rows),
            "cost_usd": sum(r.cost_usd for r in rows),
        }

    def table(self, *, kind: str | None = None) -> str:
        """The ledger as a person reads it. ``tools`` is a column, never a filter."""
        head = f"{'pattern':<16}{'tools':>6}{'tasks':>7}{'passed':>8}{'calls':>7}{'tokens':>9}{'$':>10}"
        lines = [head, "-" * len(head)]
        for pattern in self.patterns():
            rows = self.select(pattern=pattern, kind=kind)
            if not rows:
                continue
            totals = self.totals(pattern, kind=kind)
            tools = "yes" if any(r.tools for r in rows) else "no"
            lines.append(
                f"{pattern:<16}{tools:>6}{int(totals['tasks']):>7}"
                f"{int(totals['passed']):>8}{int(totals['calls']):>7}"
                f"{int(totals['tokens']):>9}{totals['cost_usd']:>10.5f}"
            )
        return "\n".join(lines)


def compare_patterns(
    ledger: Ledger, baseline: str, candidate: str, *, kind: str | None = None
) -> Comparison:
    """Whether ``candidate`` beat ``baseline``, with an interval.

    Ten tasks is not enough to separate two patterns on accuracy and the
    interval is the thing that says so out loud. Part 07's rule -- *a difference
    without an interval is not a result* -- is the reason this returns a
    :class:`fsllm.stats.Comparison` rather than two rates.
    """
    before = ledger.outcomes(baseline, kind=kind)
    after = ledger.outcomes(candidate, kind=kind)
    if len(before) != len(after):
        raise ConfigError(
            f"{baseline} ran {len(before)} tasks and {candidate} ran {len(after)}; "
            "a paired comparison needs the same tasks on both arms"
        )
    return compare(baseline, before, candidate, after, binary=True)


def cost_of(ledger: Ledger, pattern: str) -> float:
    return float(ledger.totals(pattern)["cost_usd"])


def load_behaviours(path: str | pathlib.Path) -> dict[str, dict[str, Any]]:
    """Read the authored model behaviours, refusing a file that does not say so.

    One behaviour per task -- the plan a model would write, the tool calls it
    would make, the candidate answers it would produce, the positions it would
    take in a debate -- rendered into whatever shape each pattern needs.

    Holding one model fixed across four patterns is what makes a difference
    between two patterns *the pattern's*. It is also what makes every accuracy
    number here a fact about this file, which is why it has to declare itself.

    Raises:
        ConfigError: The file declares no ``source``.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(
            f"{path} declares no `source`. A scripted model behaviour is authored, "
            "so every accuracy in the ledger derived from it is a fact about the "
            "fixture and the file has to say so."
        )
    behaviours = payload.get("behaviours", {})
    if not isinstance(behaviours, dict) or not behaviours:
        raise ConfigError(f"{path} holds no behaviours")
    return {str(key): dict(value) for key, value in behaviours.items()}


@dataclass(frozen=True, slots=True)
class Critique:
    """One critic reply, and whether it actually said the work was finished.

    Attributes:
        id: Stable identifier.
        text: What the critic wrote.
        converged: Whether a person reading it concludes no further work is
            needed. The label, not the sentinel.
        note: Why this one is in the set.
    """

    id: str
    text: str
    converged: bool
    note: str = ""


def load_critiques(path: str | pathlib.Path) -> tuple[Critique, ...]:
    """Read the labelled critique set, refusing a file that does not declare itself."""
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(f"{path} declares no `source`")
    return tuple(
        Critique(
            id=row["id"],
            text=row["text"],
            converged=bool(row["converged"]),
            note=row.get("note", ""),
        )
        for row in payload.get("critiques", ())
    )


__all__ = [
    "Critique",
    "GoldVerifier",
    "Ledger",
    "NoVerifier",
    "Overrun",
    "Rejected",
    "Row",
    "Sandboxed",
    "Task",
    "TestVerifier",
    "Verdict",
    "Verifier",
    "compare_patterns",
    "extract_code",
    "load_behaviours",
    "load_critiques",
    "load_tasks",
    "run_python",
]
