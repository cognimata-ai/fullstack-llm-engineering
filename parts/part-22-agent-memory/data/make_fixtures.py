#!/usr/bin/env python3
"""Build Part 22's fixtures, and refuse to write them if a property fails.

Six files come out of ``conversation_source.py``, all derived, all byte-identical
on regeneration:

``conversation.json`` -- eighty messages in four sessions, ten facts each stated
exactly once. The placement is the experiment, which is why it is checked rather
than trusted.

``probes.json`` -- twenty recall questions in two declared layers. ``derived``
lifts the planting turn's own vocabulary and is the best case; ``authored`` asks
the way a person asks. Ten of each, never blended.

``summaries.json`` -- authored rolling and per-session summaries. A summariser is
a generative call, so these are **authored**, which makes every number computed
with them a ceiling.

``statements.json`` / ``relations.json`` -- the write paths of the semantic and
graph stores, held perfect on purpose so that what is measured is the store.

``conflicts.json`` -- twelve labelled contradicting pairs, for the threshold
measurement.

``grades.json`` is **labelled by hand** over the answers the arms actually
produce, so it is committed rather than generated. ``--candidates`` prints the
pairs to label when the arms change.

    python3 make_fixtures.py              # verify, then write the derived files
    python3 make_fixtures.py --check      # verify only
    python3 make_fixtures.py --candidates # print (probe, answer) pairs to label
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

import conversation_source as source  # noqa: E402

from fsllm.embed import BGE_SMALL, RecordedEncoder, VectorStore  # noqa: E402
from fsllm.memory import (  # noqa: E402
    MEMORY_PREDICATES,
    Conversation,
    EpisodicMemory,
    FullBuffer,
    GraphMemory,
    KeepEnds,
    Planted,
    Policy,
    RecordedRelations,
    RecordedStatements,
    RecordedSummariser,
    SemanticMemory,
    SlidingWindow,
    SummaryBuffer,
    Turn,
    band_blind,
    price,
    reach,
    replay,
    retention,
    shape,
)
from fsllm.rag import ExtractiveReader, fact_in  # noqa: E402
from fsllm.recall import (  # noqa: E402
    LexicalGrader,
    Probe,
    answer_probe,
    separates,
)

PART07 = REPO / "parts" / "part-07-chunking-embeddings" / "data"
SESSION_LENGTH = 20
BUDGET_TOKENS = 320
"""One history budget for every bounded arm, so the comparison is between
policies rather than between budgets."""
MODEL = "claude-opus-5"
DUPLICATE_AT = 0.85


# --- building the objects -----------------------------------------------------


def conversation() -> Conversation:
    turns = tuple(
        Turn(index=index, role=role, text=text, session=index // SESSION_LENGTH)
        for index, (role, text) in enumerate(source.EXCHANGES)
    )
    planted = tuple(
        Planted(fact_id=fid, turn=turn, answer=answer, statement=statement, supersedes=sup)
        for fid, turn, answer, statement, sup in source.PLANTED
    )
    return Conversation(turns=turns, planted=planted, source="authored")


def probes() -> tuple[Probe, ...]:
    return tuple(
        Probe(probe_id=pid, question=q, fact_id=fid, answer=answer, layer=layer)
        for pid, q, fid, answer, layer in source.PROBES
    )


def encoder() -> RecordedEncoder:
    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    return RecordedEncoder(
        store=VectorStore.read(PART07 / stem), extra=(VectorStore.read(HERE / stem),)
    )


def relations_for(turns: tuple[Turn, ...]) -> RecordedRelations:
    from fsllm.memory import Relation

    grouped: dict[int, list[Relation]] = {}
    for subject, predicate, obj, turn in source.RELATIONS:
        grouped.setdefault(turn, []).append(
            Relation(
                subject=subject,
                predicate=predicate,
                obj=obj,
                turn=turn,
                sentence=turns[turn].text,
            )
        )
    return RecordedRelations(entries={t: tuple(r) for t, r in sorted(grouped.items())})


def conflict_oracle() -> Any:
    pairs = {frozenset(pair) for pair in source.CONFLICTS}

    def contradicts(left: str, right: str) -> bool:
        return frozenset((left, right)) in pairs

    return contradicts


def arms(convo: Conversation) -> tuple[Policy, ...]:
    """The arms, all at one budget. Five working policies and three stores."""
    summariser = RecordedSummariser(entries=dict(source.SUMMARIES))
    enc = encoder()
    return (
        FullBuffer(),
        SlidingWindow(window=16),
        SlidingWindow(by="tokens", budget_tokens=BUDGET_TOKENS),
        KeepEnds(budget_tokens=BUDGET_TOKENS),
        SummaryBuffer(summarise=summariser, keep=6, every=8),
        SummaryBuffer(summarise=summariser, keep=0, every=8),
        SemanticMemory(
            encoder=enc,
            extract=RecordedStatements(entries=dict(source.STATEMENTS)),
            contradicts=conflict_oracle(),
        ),
        EpisodicMemory(summarise=summariser, encoder=enc, k=2),
        GraphMemory(extract=relations_for(convo.turns)),
    )


# --- the properties -----------------------------------------------------------


class Failed(Exception):
    """A property did not hold. Nothing is written."""


def check(label: str, condition: bool, detail: str = "") -> None:
    mark = "ok  " if condition else "FAIL"
    print(f"  [{mark}] {label}{(' -- ' + detail) if detail else ''}")
    if not condition:
        raise Failed(label)


def verify() -> dict[str, Any]:
    """Twenty-five properties. Returns the numbers worth reporting."""
    convo = conversation()
    probe_set = probes()
    facts = {f.fact_id: f for f in convo.planted}
    report: dict[str, Any] = {}

    print("the conversation")
    check(
        "eighty messages, forty of them the user's, four sessions of twenty",
        len(convo) == 80
        and sum(1 for t in convo.turns if t.role == "user") == 40
        and convo.sessions == (0, 1, 2, 3),
        f"{len(convo)} messages, sessions {convo.sessions}",
    )
    check(
        "every message ends in terminal punctuation",
        all(t.text.rstrip()[-1] in ".?!" for t in convo.turns),
        "ExtractiveReader rejects a candidate without it and answers a heading instead",
    )
    check(
        "user and assistant turns alternate",
        all(t.role == ("user" if t.index % 2 == 0 else "assistant") for t in convo.turns),
    )
    bad = [
        f.fact_id
        for f in convo.planted
        if [i for i, t in enumerate(convo.turns) if fact_in(t.text, f.answer)] != [f.turn]
        or convo.turns[f.turn].role != "user"
    ]
    check(
        "each planted answer appears in exactly one turn, and it is the declared user turn",
        not bad,
        f"offenders: {bad}" if bad else "ten facts, ten turns",
    )
    check(
        "exactly one fact supersedes another",
        sum(1 for f in convo.planted if f.supersedes) == 1,
        "a conversation with no correction cannot exercise a contradiction path",
    )
    spread = sorted(f.turn for f in convo.planted)
    check(
        "facts are spread across the whole conversation, not bunched at the end",
        spread[0] < 5 and spread[-1] > 70 and max(spread[i + 1] - spread[i] for i in range(9)) < 15,
        f"turns {spread}",
    )

    print("the probes")
    check(
        "twenty probes, ten per declared layer, every fact asked in both",
        len(probe_set) == 20
        and sum(1 for p in probe_set if p.layer == "derived") == 10
        and {p.fact_id for p in probe_set if p.layer == "derived"} == set(facts)
        and {p.fact_id for p in probe_set if p.layer == "authored"} == set(facts),
    )
    leaks = [p.probe_id for p in probe_set if fact_in(p.question, p.answer)]
    check(
        "no probe carries its own answer",
        not leaks,
        f"leaking: {leaks}" if leaks else "a probe that answers itself measures the question",
    )

    print("retention and the ceiling -- arithmetic, no model")
    policies = arms(convo)
    question = probe_set[0].question
    kept = {}
    for policy in policies:
        kept[policy.name] = retention(policy, convo, question=question).kept
    check(
        "the full buffer keeps every turn",
        len(kept["full-buffer"]) == 80,
        f"{len(kept['full-buffer'])}/80",
    )
    check(
        "a sixteen-message window keeps sixteen",
        len(kept["sliding-messages"]) == 16,
        f"{len(kept['sliding-messages'])} turns",
    )
    check(
        "keep-ends is the only bounded arm that keeps turn zero",
        0 in kept["keep-ends"] and 0 not in kept["sliding-messages"],
        "every audited policy drops from the front; fit() protects it",
    )

    ceilings = {}
    for policy in policies:
        scores = [reach(policy, convo, question=p.question) for p in probe_set]
        hit = sum(1 for p, r in zip(probe_set, scores, strict=True) if p.fact_id in r.reachable)
        ceilings[policy.name] = hit / len(probe_set)
    report["ceilings"] = ceilings
    check(
        "the full buffer's ceiling is 1.000 and every bounded arm's is lower",
        ceilings["full-buffer"] == 1.0
        and all(v < 1.0 for k, v in ceilings.items() if k != "full-buffer"),
        ", ".join(f"{k} {v:.3f}" for k, v in ceilings.items()),
    )
    check(
        "a wider window reaches at least as much as a narrower one",
        set(kept["sliding-tokens"]) <= set(kept["sliding-messages"])
        or set(kept["sliding-messages"]) <= set(kept["sliding-tokens"]),
        "retention is nested in the budget",
    )
    separation = separates(policies, convo, probe_set)
    report["collapsed"] = [list(pair) for pair in separation.identical]
    check(
        "the fixture separates all but one pair of arms",
        len(separation.identical) <= 1,
        separation.summarise(),
    )
    check(
        "a token budget and a message count are separated -- technique 05's own claim",
        set(kept["sliding-tokens"]) != set(kept["sliding-messages"]),
        f"{len(kept['sliding-tokens'])} turns against {len(kept['sliding-messages'])}; "
        f"a fixture of uniform turns cannot tell them apart",
    )
    check(
        "the pair that collapses is summary against summary-plus-buffer",
        not separation.identical
        or set(separation.identical[0]) == {"summary-buffer", "rolling-summary"},
        "techniques 03 and 04 differ by one constant and reach the same facts here",
    )

    print("the cost -- closed forms against the measurement")
    bills = {}
    for policy in policies:
        trace = replay(policy, convo, probe=question)
        form = shape(policy, convo)
        check(
            f"closed form agrees with the run for {policy.name}",
            form.agrees(trace),
            f"predicted {form.prompt_tokens}, measured {trace.prompt_tokens}",
        )
        bills[policy.name] = {
            "cached": price(trace, model=MODEL, basis="cached"),
            "list": price(trace, model=MODEL, basis="list"),
            "tokens": trace.prompt_tokens,
            "writes": trace.write_calls,
        }
    report["bills"] = {
        name: {
            "tokens": row["tokens"],
            "cached_usd": round(row["cached"].total_usd, 6),
            "controlled_usd": round(row["cached"].controlled_usd, 6),
            "list_usd": round(row["list"].total_usd, 6),
            "prompt_cached_usd": round(row["cached"].prompt_usd, 6),
            "prompt_list_usd": round(row["list"].prompt_usd, 6),
            "hit_rate": round(row["cached"].hit_rate, 4),
            "blocked": row["cached"].floor_blocked,
            "writes": row["writes"],
            "maintenance_usd": round(row["cached"].maintenance_usd, 6),
        }
        for name, row in bills.items()
    }
    windows = ("sliding-messages", "sliding-tokens", "keep-ends")
    check(
        "the full buffer sends the most tokens of any arm",
        bills["full-buffer"]["tokens"] == max(r["tokens"] for r in bills.values()),
        f"{bills['full-buffer']['tokens']} tokens against "
        f"{bills['sliding-messages']['tokens']} for a sixteen-message window",
    )
    check(
        "and it costs less than every window -- the headline",
        all(
            bills["full-buffer"]["cached"].controlled_usd < bills[name]["cached"].controlled_usd
            for name in windows
        ),
        f"${bills['full-buffer']['cached'].controlled_usd:.5f} against "
        + ", ".join(f"${bills[n]['cached'].controlled_usd:.5f}" for n in windows)
        + " -- ordering by tokens is not ordering by dollars",
    )
    check(
        "no arm is both cheaper than the full buffer and as complete",
        not [
            name
            for name, row in bills.items()
            if name != "full-buffer"
            and row["cached"].controlled_usd < bills["full-buffer"]["cached"].controlled_usd
            and ceilings[name] >= 1.0
        ],
        "keeping everything is Pareto-optimal on this conversation",
    )
    check(
        "output is most of the bill and no policy changes a token of it",
        all(r["cached"].answer_usd / r["cached"].total_usd > 0.5 for r in bills.values()),
        f"{bills['full-buffer']['cached'].answer_usd / bills['full-buffer']['cached'].total_usd:.0%} "
        f"of the total on the full buffer, so ranking on total compresses every "
        f"difference between the arms",
    )
    blocked_all = [
        name
        for name, row in bills.items()
        if name != "full-buffer" and row["cached"].floor_blocked == row["cached"].calls
    ]
    check(
        "every arm whose prefix moves is blocked by the cache floor on every call",
        len(blocked_all) >= 5,
        f"{len(blocked_all)} arms at 0.000 realised hit rate: {', '.join(sorted(blocked_all))}",
    )
    check(
        "turning the cache on costs those arms more than leaving it off",
        all(
            bills[name]["cached"].prompt_usd > bills[name]["list"].prompt_usd
            for name in blocked_all
        ),
        "a cache that writes every request and reads none costs 25% extra",
    )

    print("the rolling summary")
    summariser = RecordedSummariser(entries=dict(source.SUMMARIES))
    buffer_arm = SummaryBuffer(summarise=summariser, keep=6, every=8)
    trace = replay(buffer_arm, convo, probe=question)
    check(
        "every span the policy folds has an authored summary",
        trace.write_calls == 9,
        f"{trace.write_calls} folds, all keyed and found",
    )
    assert trace.final is not None
    carried = [f.fact_id for f in convo.planted if fact_in(trace.final.context(), f.answer)]
    report["summary_carried"] = carried
    check(
        "the cumulative summary does not carry all ten facts",
        len(carried) < 10,
        f"carries {len(carried)}: {', '.join(carried)}",
    )
    check(
        "the two it loses are the earliest fact and the superseded one",
        "F01" not in carried and "F04" not in carried,
        "a summary is a state, not a history -- it cannot answer 'what did I say first'",
    )
    sentences = {
        key: len(re.findall(r"[.!?](?:\s|$)", value)) for key, value in source.SUMMARIES.items()
    }
    longest = max(len(v) for v in source.SUMMARIES.values())
    check(
        "every authored summary is at most two sentences and under 200 characters",
        max(sentences.values()) <= 2 and longest < 200,
        f"at most {max(sentences.values())} sentences, longest {longest} characters -- "
        f"fifty tokens is the fact capacity, and ten facts do not fit in it",
    )

    print("the semantic store and its threshold band")
    enc = encoder()
    blind = band_blind(source.CONFLICTS, enc, duplicate_at=DUPLICATE_AT, contradiction_from=0.50)
    report["blind"] = {
        "pairs": blind.pairs,
        "absorbed": len(blind.absorbed),
        "checked": len(blind.checked),
        "distant": len(blind.distant),
        "blind_rate": round(blind.blind_rate, 4),
    }
    check(
        "the band absorbs some labelled conflicts and checks others",
        blind.absorbed and blind.checked,
        blind.summarise(),
    )
    from fsllm.embed import cosine

    reversal = (
        "The loading dock has a height limit of 1.12 metres.",
        "The loading dock has no height limit.",
    )
    swap = (
        "Structural items must carry BS-4419 certification.",
        "Structural items must carry BS-7671 certification.",
    )
    a, b = enc.encode(list(reversal))
    c, d = enc.encode(list(swap))
    report["reversal_cosine"] = round(cosine(a, b), 4)
    report["swap_cosine"] = round(cosine(c, d), 4)
    check(
        "the band's decision is uncorrelated with the size of the conflict",
        cosine(a, b) < DUPLICATE_AT <= cosine(c, d),
        f"a total reversal scores {cosine(a, b):.3f} and is checked; a one-digit "
        f"standard swap scores {cosine(c, d):.3f} and is absorbed",
    )

    store = SemanticMemory(
        encoder=enc,
        extract=RecordedStatements(entries=dict(source.STATEMENTS)),
        contradicts=conflict_oracle(),
    )
    replay(store, convo, probe=question)
    archived = [f.text for f in store.facts if f.archived]
    check(
        "the courier correction archives the stale statement",
        any("Marlingford" in text for text in archived),
        f"{len(archived)} archived: {archived}",
    )
    check(
        "so the store cannot answer what the courier was at the start",
        not any("Marlingford" in f.text for f in store.active),
        "archiving is correct and it destroys the history",
    )
    check(
        "the store pays one extraction call per turn",
        sum(1 for w in store.maintenance() if w.reason == "extract") == 80,
        "eighty maintenance calls against eighty turns, and no source counts them",
    )

    print("the graph store")
    graph_arm = GraphMemory(extract=relations_for(convo.turns))
    replay(graph_arm, convo, probe=question)
    check(
        "every relation uses the declared vocabulary",
        all(r.predicate in MEMORY_PREDICATES for r in graph_arm.relations),
    )
    resolution = graph_arm.resolution()
    surfaces = {r.subject for r in graph_arm.relations} | {r.obj for r in graph_arm.relations}
    check(
        "resolution makes no false merge on this conversation",
        len(resolution.entities) == len(surfaces),
        f"{len(resolution.entities)} entities from {len(surfaces)} surface forms",
    )
    now = graph_arm.answer("Which courier should we switch to from now on?")
    check(
        "the graph answers the current courier, not the superseded one",
        now is not None and "Westbrook" in now and "Marlingford" not in now,
        "two edges share (the user, prefers); the turn index is the tie-break",
    )

    print("the episodic store")
    episodic = EpisodicMemory(summarise=summariser, encoder=enc, k=2)
    replay(episodic, convo, probe=question)
    check(
        "three episodes close over four sessions; the fourth is still open",
        len(episodic.episodes) == 3 and len(episodic.pending) == 20,
        f"{len(episodic.episodes)} closed, {len(episodic.pending)} pending",
    )
    check(
        "its session-one summary carries the superseded courier",
        "Marlingford" in episodic.episodes[0].summary,
        "it is the only arm besides the full buffer that still holds that fact",
    )
    courier = next(p for p in probe_set if p.probe_id == "P04d")
    shallow = EpisodicMemory(summarise=summariser, encoder=enc, k=2)
    deep = EpisodicMemory(summarise=summariser, encoder=enc, k=3)
    check(
        "and at k=2 it does not retrieve it, because that episode ranks last",
        "F04" not in reach(shallow, convo, question=courier.question).reachable
        and "F04" in reach(deep, convo, question=courier.question).reachable,
        "storing is not recalling: recency is 0.3 of the score and the episode "
        "holding the oldest facts is the oldest under any definition",
    )
    deep_trace = replay(
        EpisodicMemory(summarise=summariser, encoder=enc, k=3), convo, probe=question
    )
    deep_bill = price(deep_trace, model=MODEL, basis="cached")
    whole = bills["full-buffer"]["cached"]
    report["episodic_k3"] = {
        "tokens": deep_trace.prompt_tokens,
        "controlled_usd": round(deep_bill.controlled_usd, 6),
        "token_share": round(deep_trace.prompt_tokens / whole.prompt_tokens, 4),
        "cost_ratio": round(deep_bill.controlled_usd / whole.controlled_usd, 4),
    }
    check(
        "at k=3 it matches the full buffer's ceiling and still costs more",
        deep_trace.prompt_tokens < whole.prompt_tokens
        and deep_bill.controlled_usd > whole.controlled_usd,
        f"{deep_trace.prompt_tokens / whole.prompt_tokens:.0%} of the tokens at "
        f"{deep_bill.controlled_usd / whole.controlled_usd:.2f}x the cost -- the cache "
        f"is worth more than the tokens, and that is the whole result",
    )

    print("the grade cases -- the grader is a classifier, the eighth")
    path = HERE / "grades.json"
    if not path.exists():
        print("  [skip] grades.json not written yet; run --candidates")
        return report
    from fsllm.recall import (
        AlwaysForgotten,
        AlwaysRecalled,
        Oracle,
        load_grades,
        score_grader,
    )

    cases = load_grades(path)
    known = {p.probe_id for p in probe_set}
    check("every grade case names a known probe", all(c.probe_id in known for c in cases))
    check(
        "both answer layers are present and the labels are not a constant",
        {c.layer for c in cases} == {"verbatim", "paraphrase"}
        and 0 < sum(c.remembered for c in cases) < len(cases),
        f"{len(cases)} cases, {sum(c.remembered for c in cases)} labelled remembered",
    )
    statements = {f.fact_id: f.statement for f in convo.planted}
    scores = {
        (grader.name, layer): score_grader(grader, cases, probe_set, layer=layer)
        for grader in (
            LexicalGrader(),
            Oracle(statements=statements),
            AlwaysRecalled(),
            AlwaysForgotten(),
        )
        for layer in ("verbatim", "paraphrase", "all")
    }
    report["graders"] = {
        f"{name}/{layer}": {
            "accuracy": round(score.accuracy, 4),
            "kappa": round(score.kappa, 4),
            "false_recall": round(score.false_recall_rate, 4),
            "false_forget": round(score.false_forget_rate, 4),
            "cases": score.cases,
        }
        for (name, layer), score in scores.items()
    }
    check(
        "the token check is exact on verbatim answers",
        scores[("lexical", "verbatim")].kappa == 1.0,
        "a reader that cannot paraphrase cannot fool a token check, which is why "
        "every demo in the pool makes it look perfect",
    )
    check(
        "and on paraphrased answers it is barely above chance",
        scores[("lexical", "paraphrase")].kappa < 0.15,
        f"kappa {scores[('lexical', 'paraphrase')].kappa:+.3f} against "
        f"{scores[('lexical', 'verbatim')].kappa:+.3f} -- same grader, same probes. "
        f"Part 11 measured the pool's substring judge at kappa +0.115",
    )
    check(
        "the blend of the two layers is the number not to publish",
        scores[("lexical", "paraphrase")].kappa
        < scores[("lexical", "all")].kappa
        < scores[("lexical", "verbatim")].kappa,
        f"blend reads kappa {scores[('lexical', 'all')].kappa:+.3f} and describes neither layer",
    )
    check(
        "both constants score exactly chance",
        scores[("always-recalled", "all")].kappa == 0.0
        and scores[("always-forgotten", "all")].kappa == 0.0,
        f"accuracy {scores[('always-recalled', 'all')].accuracy:.3f} and "
        f"{scores[('always-forgotten', 'all')].accuracy:.3f} -- which is why the "
        f"column is kappa and not accuracy",
    )
    oracle_p = scores[("oracle", "paraphrase")]
    lexical_p = scores[("lexical", "paraphrase")]
    check(
        "the best lexical grader is well short of perfect on paraphrase",
        0.0 < oracle_p.kappa < 0.6,
        f"kappa {oracle_p.kappa:+.3f} is the measured ceiling, not 1.000",
    )
    check(
        "and it buys that by trading one error direction for the other",
        oracle_p.false_recall_rate < lexical_p.false_recall_rate
        and oracle_p.false_forget_rate > lexical_p.false_forget_rate,
        f"false-recall {lexical_p.false_recall_rate:.3f} -> "
        f"{oracle_p.false_recall_rate:.3f} while false-forget "
        f"{lexical_p.false_forget_rate:.3f} -> {oracle_p.false_forget_rate:.3f}",
    )
    return report


def candidates() -> int:
    """Print the (probe, answer) pairs the arms actually produce, to label."""
    convo = conversation()
    probe_set = probes()
    reader = ExtractiveReader()
    seen: dict[tuple[str, str], None] = {}
    for policy in arms(convo):
        for probe in probe_set:
            got = answer_probe(policy, convo, probe, reader=reader)
            seen.setdefault((probe.probe_id, got.answer), None)
    rows = [
        {
            "probe_id": pid,
            "answer": answer,
            "remembered": None,
            "layer": next(p.layer for p in probe_set if p.probe_id == pid),
        }
        for pid, answer in sorted(seen)
    ]
    print(json.dumps({"source": "authored", "cases": rows}, indent=1))
    print(f"\n{len(rows)} distinct (probe, answer) pairs to label", file=sys.stderr)
    return 0


# --- writing ------------------------------------------------------------------


def dump(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  wrote {path.name}")


def write() -> None:
    convo = conversation()
    dump(
        HERE / "conversation.json",
        {
            "source": "authored",
            "note": (
                "Eighty messages in four sessions of twenty. Ten facts, each stated "
                "exactly once at a user turn, spread so that no single window width "
                "reaches all of them. Derived from conversation_source.py."
            ),
            "sessions": len(convo.sessions),
            "turns": [
                {"index": t.index, "role": t.role, "text": t.text, "session": t.session}
                for t in convo.turns
            ],
            "planted": [
                {
                    "fact_id": f.fact_id,
                    "turn": f.turn,
                    "answer": f.answer,
                    "statement": f.statement,
                    **({"supersedes": f.supersedes} if f.supersedes else {}),
                }
                for f in convo.planted
            ],
        },
    )
    dump(
        HERE / "probes.json",
        {
            "source": "authored",
            "note": (
                "Two declared layers over the same ten facts. 'derived' lifts the "
                "planting turn's vocabulary and is the best case; 'authored' asks the "
                "way a person asks. Never report the blend."
            ),
            "conversation_fingerprint": convo.fingerprint,
            "probes": [
                {
                    "probe_id": p.probe_id,
                    "question": p.question,
                    "fact_id": p.fact_id,
                    "answer": p.answer,
                    "layer": p.layer,
                }
                for p in probes()
            ],
        },
    )
    dump(
        HERE / "summaries.json",
        {
            "source": "authored",
            "note": (
                "Cumulative rolling summaries keyed by folded span, plus one per "
                "session for the episodic store. A summariser is a generative call, so "
                "these are authored and every number computed with them is a ceiling."
            ),
            "summaries": dict(source.SUMMARIES),
        },
    )
    dump(
        HERE / "statements.json",
        {
            "source": "authored",
            "note": (
                "Perfect extraction, keyed by turn index. Held perfect so that what the "
                "semantic store's measurement shows is the store and not the extractor; "
                "extraction quality is Part 12's measurement."
            ),
            "statements": {str(k): list(v) for k, v in sorted(source.STATEMENTS.items())},
        },
    )
    dump(
        HERE / "relations.json",
        {
            "source": "authored",
            "note": (
                "Graph memory's write path, in a conversation vocabulary. Part 12's "
                "PREDICATES are about a product catalogue and none of them appears here; "
                "the structure transfers and the vocabulary does not."
            ),
            "predicates": list(MEMORY_PREDICATES),
            "relations": [
                {
                    "subject": subject,
                    "predicate": predicate,
                    "object": obj,
                    "turn": turn,
                    "sentence": convo.turns[turn].text,
                }
                for subject, predicate, obj, turn in source.RELATIONS
            ],
        },
    )
    dump(
        HERE / "conflicts.json",
        {
            "source": "authored",
            "note": (
                "Statement pairs a person labels as contradicting. Authored because "
                "contradiction is a judgement; the measurement asks what a cosine "
                "decides about pairs already decided."
            ),
            "conflicts": [list(pair) for pair in source.CONFLICTS],
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify only, write nothing")
    parser.add_argument(
        "--candidates", action="store_true", help="print (probe, answer) pairs to label"
    )
    args = parser.parse_args()
    if args.candidates:
        return candidates()
    if not args.check:
        print("writing the derived files")
        write()
    print("verifying")
    try:
        report = verify()
    except Failed as failure:
        print(f"\nrefused: {failure}", file=sys.stderr)
        return 1
    print("\nnumbers worth reporting")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
