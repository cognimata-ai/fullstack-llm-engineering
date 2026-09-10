"""The benchmark: what may check an answer, and what stops a generated function."""

from __future__ import annotations

import json
import pathlib

import pytest

from fsllm.bench import (
    DEFAULT_MAX_OPS,
    GoldVerifier,
    Ledger,
    NoVerifier,
    Row,
    Task,
    TestVerifier,
    Verdict,
    compare_patterns,
    extract_code,
    load_behaviours,
    load_critiques,
    load_tasks,
    run_python,
)
from fsllm.errors import ConfigError

DOUBLE = Task(
    id="double",
    kind="code",
    question="Write double(n).",
    entry="double",
    tests=(((3,), 6), ((0,), 0), ((-4,), -8), ((7,), 14)),
    layer="authored",
)
PRICE = Task(
    id="price",
    kind="lookup",
    question="What do two cost?",
    gold="179.98",
    needs=("lookup", "calculate"),
    layer="derived",
)


# --- the bounded runner --------------------------------------------------------


def test_a_correct_function_runs_and_reports_its_work() -> None:
    outcome = run_python("def f(n):\n    return n * 2", entry="f", args=(21,))
    assert outcome.ok
    assert outcome.value == 42
    assert outcome.ops > 0


def test_loops_accumulate_and_the_op_count_reflects_the_work() -> None:
    source = "def f(n):\n    t = 0\n    for i in range(1, n + 1):\n        t = t + i\n    return t"
    small = run_python(source, entry="f", args=(5,))
    large = run_python(source, entry="f", args=(50,))
    assert (small.value, large.value) == (15, 1275)
    assert large.ops > small.ops


def test_recursion_works_and_is_bounded() -> None:
    source = "def f(n):\n    return 1 if n < 2 else f(n - 1) + f(n - 2)"
    assert run_python(source, entry="f", args=(10,)).value == 89
    runaway = run_python("def f(n):\n    return f(n + 1)", entry="f", args=(1,))
    assert not runaway.ok
    assert "budget" in runaway.error


def test_a_loop_that_never_ends_is_a_result_rather_than_a_hang() -> None:
    outcome = run_python(
        "def f(n):\n    while True:\n        n += 1", entry="f", args=(1,), max_ops=500
    )
    assert not outcome.ok
    assert not outcome.rejected  # the grammar was fine; the work was not
    assert outcome.ops > 500


def test_a_closed_grammar_is_not_a_closed_cost() -> None:
    """Part 13's rule, at the next size. Four tokens of valid arithmetic."""
    outcome = run_python("def f():\n    return 2 ** 10 ** 10", entry="f")
    assert not outcome.ok
    assert "exponent" in outcome.error
    assert outcome.ops < 20  # it never started computing


def test_the_sequence_ceiling_catches_the_other_two_ways_to_the_same_place() -> None:
    for source in (
        "def f():\n    return [0] * (10 ** 9)",
        "def f():\n    return list(range(10 ** 12))",
        "def f():\n    return 'a' * (10 ** 8)",
    ):
        outcome = run_python(source, entry="f")
        assert not outcome.ok, source
        assert "budget" in outcome.error, source


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef f():\n    return 1",
        "from os import path\ndef f():\n    return 1",
        "def f():\n    return ().__class__",
        "def f():\n    return [].append",
        "def f():\n    return (lambda: 1)()",
        "def f():\n    global x\n    return 1",
        "def f():\n    try:\n        return 1\n    except Exception:\n        return 2",
        "def f():\n    with open('x') as fh:\n        return fh",
        "class C:\n    pass\ndef f():\n    return 1",
        "def f():\n    return eval('1')",
        "def f(*args):\n    return args",
        "def f():\n    return (x := 1)",
    ],
)
def test_the_grammar_is_an_allowlist_not_a_denylist(source: str) -> None:
    """No entry here is named in the code. They are refused for being absent."""
    outcome = run_python(source, entry="f")
    assert not outcome.ok, source
    assert outcome.rejected, source


def test_a_rejection_and_an_overrun_are_different_facts() -> None:
    rejected = run_python("import os\ndef f():\n    return 1", entry="f")
    overrun = run_python("def f():\n    while True:\n        pass", entry="f", max_ops=200)
    assert rejected.rejected and not overrun.rejected


def test_a_missing_entry_point_is_reported_rather_than_raised() -> None:
    outcome = run_python("def g():\n    return 1", entry="f")
    assert not outcome.ok
    assert "f" in outcome.error


def test_a_syntax_error_is_a_result() -> None:
    outcome = run_python("def f(:\n    return", entry="f")
    assert not outcome.ok and outcome.rejected


def test_the_supported_subset_is_wide_enough_to_write_the_benchmark_in() -> None:
    source = (
        "def helper(x):\n"
        "    return x + 1\n"
        "def f(xs, threshold):\n"
        "    out = []\n"
        "    for i in range(len(xs)):\n"
        "        if xs[i] < threshold:\n"
        "            out = out + [helper(i)]\n"
        "        elif xs[i] == threshold:\n"
        "            continue\n"
        "        else:\n"
        "            pass\n"
        "    total = sum([x for x in xs if x > 0])\n"
        "    return (out, total, sorted(xs), len(xs), f'{total}')\n"
    )
    outcome = run_python(source, entry="f", args=([3, 1, 5], 4))
    assert outcome.ok
    assert outcome.value == ([1, 2], 9, [1, 3, 5], 3, "9")


def test_runtime_errors_in_the_submission_are_data() -> None:
    outcome = run_python("def f(xs):\n    return xs[9]", entry="f", args=([1],))
    assert not outcome.ok
    assert "IndexError" in outcome.error


# --- the verifiers -------------------------------------------------------------


def test_the_test_verifier_scores_the_fraction_that_passed() -> None:
    verdict = TestVerifier().check(DOUBLE, "def double(n):\n    return n * 2")
    assert verdict.passed
    assert verdict.score == 1.0
    assert verdict.checks == (4, 4)


def test_a_partly_right_answer_gets_a_partial_score_so_a_loop_can_climb() -> None:
    verdict = TestVerifier().check(DOUBLE, "def double(n):\n    return n + n if n > 0 else 0")
    assert not verdict.passed
    assert 0.0 < verdict.score < 1.0


def test_the_verifier_reads_code_out_of_prose_and_a_fence() -> None:
    answer = "Here you go:\n\n```python\ndef double(n):\n    return n * 2\n```\n\nHope that helps."
    assert TestVerifier().check(DOUBLE, answer).passed


def test_extract_code_takes_the_fence_when_there_is_one() -> None:
    assert extract_code("blah\n```python\nx = 1\n```\nmore") == "x = 1"
    assert extract_code("x = 1") == "x = 1"


def test_the_gold_verifier_matches_on_token_boundaries() -> None:
    """A substring check finds 179.98 inside 1179.985 and scores a wrong answer right."""
    assert GoldVerifier().check(PRICE, "That comes to 179.98 pounds.").passed
    assert not GoldVerifier().check(PRICE, "That comes to 1179.985 pounds.").passed


def test_no_verifier_returns_a_verdict_that_says_it_graded_nothing() -> None:
    verdict = NoVerifier().check(PRICE, "anything at all")
    assert verdict.passed
    assert not verdict.graded
    assert verdict.checks == (0, 0)


def test_a_graded_verdict_says_so() -> None:
    assert GoldVerifier().check(PRICE, "179.98").graded
    assert TestVerifier().check(DOUBLE, "def double(n):\n    return n").graded


def test_the_test_verifier_refuses_a_lookup_task() -> None:
    assert not TestVerifier().check(PRICE, "179.98").passed


def test_a_code_task_with_no_tests_is_refused_at_construction() -> None:
    """A code task with no verifier is a lookup task with a longer answer."""
    with pytest.raises(ConfigError):
        Task(id="x", kind="code", question="q", entry="f")
    with pytest.raises(ConfigError):
        Task(id="x", kind="code", question="q", tests=(((1,), 1),))


def test_the_verifier_tolerates_float_noise_but_not_a_wrong_number() -> None:
    task = Task(
        id="t",
        kind="code",
        question="q",
        entry="f",
        tests=(((), 0.30000000000000004), ((), 0.3)),
    )
    assert TestVerifier().check(task, "def f():\n    return 0.1 + 0.2").passed


# --- loading -------------------------------------------------------------------


def test_a_task_file_must_declare_where_its_rows_came_from(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"layers": {"derived": []}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_tasks(path)


def test_a_behaviour_file_must_declare_itself_authored(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "behaviours.json"
    path.write_text(json.dumps({"behaviours": {"a": {}}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_behaviours(path)


def test_a_critique_file_must_declare_itself(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "critiques.json"
    path.write_text(json.dumps({"critiques": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_critiques(path)


def test_loading_keeps_the_layer_on_every_row(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps(
            {
                "source": "derived+authored",
                "layers": {
                    "derived": [{"id": "a", "kind": "lookup", "question": "q", "gold": "1"}],
                    "authored": [
                        {
                            "id": "b",
                            "kind": "code",
                            "question": "q",
                            "entry": "f",
                            "tests": [{"args": [1], "expect": 1}],
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    tasks = load_tasks(path)
    assert {t.layer for t in tasks} == {"derived", "authored"}
    assert tasks[1].tests == (((1,), 1),)


# --- the ledger ----------------------------------------------------------------


def _rows() -> tuple[Row, ...]:
    return (
        Row("direct", "t1", "derived", "lookup", passed=False, calls=1, tokens=100),
        Row("direct", "t2", "authored", "code", passed=True, calls=1, tokens=120),
        Row("react", "t1", "derived", "lookup", passed=True, calls=3, tokens=300, tools=True),
        Row("react", "t2", "authored", "code", passed=True, calls=1, tokens=90, tools=True),
    )


def test_the_ledger_totals_per_pattern() -> None:
    ledger = Ledger(_rows())
    assert ledger.patterns() == ("direct", "react")
    assert ledger.totals("direct")["passed"] == 1
    assert ledger.totals("react")["calls"] == 4


def test_outcomes_are_ordered_by_task_so_a_comparison_is_paired() -> None:
    ledger = Ledger(_rows()[::-1])
    assert ledger.outcomes("direct") == (0.0, 1.0)
    assert ledger.outcomes("react") == (1.0, 1.0)


def test_the_table_carries_the_tools_column() -> None:
    table = Ledger(_rows()).table()
    assert "tools" in table
    assert "yes" in table and "no" in table


def test_selecting_by_kind_keeps_the_halves_apart() -> None:
    ledger = Ledger(_rows())
    assert len(ledger.select(kind="code")) == 2
    assert ledger.totals("direct", kind="lookup")["passed"] == 0


def test_comparing_two_arms_that_ran_different_tasks_is_refused() -> None:
    rows = (*_rows(), Row("react", "t3", "derived", "lookup", tools=True))
    with pytest.raises(ConfigError, match="paired"):
        compare_patterns(Ledger(rows), "direct", "react")


def test_a_comparison_comes_back_with_an_interval() -> None:
    result = compare_patterns(Ledger(_rows()), "direct", "react")
    assert result.delta == pytest.approx(0.5)
    assert result.low <= result.delta <= result.high


# --- the committed fixtures ----------------------------------------------------

FIXTURES = (
    pathlib.Path(__file__).resolve().parents[1] / "parts" / "part-14-agentic-patterns" / "data"
)


def test_the_committed_tasks_are_ten_in_two_layers() -> None:
    tasks = load_tasks(FIXTURES / "tasks.json")
    assert len(tasks) == 10
    assert sum(1 for t in tasks if t.kind == "lookup") == 5
    assert sum(1 for t in tasks if t.kind == "code") == 5


def test_every_committed_code_task_is_solvable_by_its_own_reference() -> None:
    """An exercise whose reference answer no longer passes has rotted."""
    verifier = TestVerifier()
    for task in load_tasks(FIXTURES / "tasks.json"):
        if task.kind == "code":
            verdict = verifier.check(task, task.gold)
            assert verdict.passed, f"{task.id}: {verdict.detail}"


def test_every_committed_lookup_task_declares_more_than_one_tool() -> None:
    for task in load_tasks(FIXTURES / "tasks.json"):
        if task.kind == "lookup":
            assert len(task.needs) >= 2, task.id


def test_the_committed_critiques_carry_both_error_cases() -> None:
    """A stop rule is a classifier, so the set has to contain both mistakes."""
    critiques = load_critiques(FIXTURES / "critiques.json")
    phrase = "no need for improvement"
    assert any(not c.converged and phrase in c.text.lower() for c in critiques)
    assert any(c.converged and phrase not in c.text.lower() for c in critiques)


def test_the_default_budget_is_generous_enough_for_the_committed_tasks() -> None:
    for task in load_tasks(FIXTURES / "tasks.json"):
        if task.kind != "code":
            continue
        for args, _ in task.tests:
            outcome = run_python(task.gold, entry=task.entry, args=args)
            assert outcome.ok
            assert outcome.ops < DEFAULT_MAX_OPS // 10, f"{task.id} is close to the ceiling"


def test_a_verdict_is_frozen() -> None:
    verdict = Verdict(True, 1.0)
    with pytest.raises(AttributeError):
        verdict.passed = False  # type: ignore[misc]
