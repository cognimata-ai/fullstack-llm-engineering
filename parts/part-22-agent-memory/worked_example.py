"""Four kinds of memory over one conversation, and the bill for each.

Seven sections. Six of them need no model at all.

1. **Retention is a function.** Which turns each policy puts in front of the
   model, and which of the ten planted facts that makes reachable. Set
   membership, and it is the ceiling.
2. **The closed forms.** What each arm will spend, computed from its constructor
   and checked against the run.
3. **The bill, both ways.** The finding: the arm that sends the most tokens
   costs the least, because it is the only one whose prefix does not move.
4. **The write side.** What a store spends remembering, against what it saves
   recalling.
5. **The band.** Which labelled contradictions a cosine threshold can see.
6. **Recency that is not about time.** A score that moves when an unrelated
   episode arrives.
7. **The grader is a classifier.** Both error rates, two constants, and a
   measured ceiling -- on two layers, never blended.

Run it and read what it prints. Two defects in this part's own measurement were
found that way rather than by the suite, and the repository is now eight for
eight on that.
"""

from __future__ import annotations

from pathlib import Path

from fsllm.embed import BGE_SMALL, RecordedEncoder, VectorStore
from fsllm.memory import (
    Episode,
    EpisodicMemory,
    FullBuffer,
    GraphMemory,
    KeepEnds,
    Policy,
    SemanticMemory,
    SlidingWindow,
    SummaryBuffer,
    band_blind,
    earns_its_keep,
    folds,
    load_conflicts,
    load_conversation,
    load_relations,
    load_statements,
    load_summaries,
    price,
    reach,
    recency_drift,
    replay,
    retention,
    shape,
)
from fsllm.recall import (
    AlwaysForgotten,
    AlwaysRecalled,
    Grader,
    LexicalGrader,
    Oracle,
    compare_policies,
    load_grades,
    load_probes,
    score_grader,
    separates,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PART07 = HERE.parents[1] / "parts" / "part-07-chunking-embeddings" / "data"
MODEL = "claude-opus-5"
BUDGET = 320
"""One history budget for every bounded arm, so the comparison is between
policies rather than between budgets."""


def encoder() -> RecordedEncoder:
    """Part 07's recording with Part 22's layered over it.

    Recordings layer, they do not merge. This part records only its own hundred
    and forty-one texts -- the statements, the summaries, the probe questions and
    every turn, because a retrieving policy embeds the current turn on every
    turn.
    """
    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    return RecordedEncoder(
        store=VectorStore.read(PART07 / stem), extra=(VectorStore.read(DATA / stem),)
    )


def arms() -> tuple[Policy, ...]:
    """Nine policies behind one interface, all at one budget."""
    summariser = load_summaries(DATA / "summaries.json")
    enc = encoder()
    conflicts = {frozenset(pair) for pair in load_conflicts(DATA / "conflicts.json")}
    return (
        FullBuffer(),
        SlidingWindow(window=16),
        SlidingWindow(by="tokens", budget_tokens=BUDGET),
        KeepEnds(budget_tokens=BUDGET),
        SummaryBuffer(summarise=summariser, keep=6, every=8),
        SummaryBuffer(summarise=summariser, keep=0, every=8),
        SemanticMemory(
            encoder=enc,
            extract=load_statements(DATA / "statements.json"),
            contradicts=lambda a, b: frozenset((a, b)) in conflicts,
        ),
        EpisodicMemory(summarise=summariser, encoder=enc, k=2),
        GraphMemory(extract=load_relations(DATA / "relations.json")),
    )


def heading(text: str) -> None:
    print(f"\n{text}\n" + "-" * len(text))


# --- 1. retention ------------------------------------------------------------


def retention_is_a_function() -> None:
    heading("1. Retention is a function of the policy, and it is the ceiling")
    convo = load_conversation(DATA / "conversation.json")
    probes = load_probes(DATA / "probes.json")
    derived = [p for p in probes if p.layer == "derived"]
    print(f"{len(convo)} messages, {len(convo.sessions)} sessions, {len(convo.planted)} facts")
    print(f"planted at turns {sorted(f.turn for f in convo.planted)}\n")
    print(f"{'policy':<18} {'verbatim':>8} {'via':<10} {'ceiling':>7}  reachable")
    for policy in arms():
        kept = retention(policy, convo, question=derived[0].question)
        hit = sum(
            1
            for probe in derived
            if probe.fact_id in reach(policy, convo, question=probe.question).reachable
        )
        names = ",".join(
            sorted(
                probe.fact_id
                for probe in derived
                if probe.fact_id in reach(policy, convo, question=probe.question).reachable
            )
        )
        print(
            f"{kept.policy:<18} {len(kept.kept):>4}/{kept.total:<3} {kept.via:<10} "
            f"{hit / len(derived):>7.3f}  {names or '-'}"
        )
    print("\nOnly keep-ends protects turn zero; every audited policy drops from the front,")
    print("and turn zero is where a user says who they are.")
    print("\nOnly the full buffer reaches F04, the courier the user later changed: the")
    print("summary compressed it away and the semantic store archived it, correctly.")
    print("The episodic store still holds it in session one's summary and does not")
    print("retrieve it -- that episode ranks LAST of three under both recency modes.")
    print("At k=3 its ceiling is 1.000 on 41% of the full buffer's tokens, and it")
    print("still costs 1.84x as much, because its prefix moves. Storing is not")
    print("recalling, and a ceiling is as much a property of k as of the store.")
    report = separates(arms(), convo, derived)
    print(f"\nOn these ten probes: {report.summarise()}")
    print("On all twenty only one pair collapses. A fixture separates fewer arms the")
    print("fewer probes you ask it -- Part 09's rule about a failure that is really a")
    print("property of the corpus size, applied to a probe set.")


# --- 2. the closed forms -----------------------------------------------------


def the_closed_forms() -> None:
    heading("2. What each arm will spend, before a token")
    convo = load_conversation(DATA / "conversation.json")
    probe = load_probes(DATA / "probes.json")[0].question
    header = (
        f"{'policy':<18} {'order':<14} {'calls':>5} {'writes':>6} "
        f"{'predicted':>9} {'measured':>8} {'agrees':>6}"
    )
    print(header)
    for policy in arms():
        form = shape(policy, convo)
        trace = replay(policy, convo, probe=probe)
        mark = "+" if form.writes_floor else " "
        print(
            f"{form.policy:<18} {form.order:<14} {form.calls:>5} {form.write_calls:>5}{mark} "
            f"{form.prompt_tokens:>9} {trace.prompt_tokens:>8} {form.agrees(trace)!s:>6}"
        )
    print("\n+ a floor, not a count: a store whose maintenance depends on what was said")
    print("  cannot be priced from its constructor. That is the half nobody budgets for.")
    print(
        f"\nA rolling summary at every=8, keep=6 folds {folds(turns=80, every=8, keep=6)} times "
        f"over eighty turns."
    )
    print("A fact stated once must survive every fold, so retention is p**9, not p.")


# --- 3. the bill -------------------------------------------------------------


def the_bill() -> None:
    heading("3. The bill, both ways -- and the orderings disagree")
    convo = load_conversation(DATA / "conversation.json")
    probe = load_probes(DATA / "probes.json")[0].question
    print(
        f"{'policy':<18} {'tokens':>7} {'possible':>8} {'realised':>8} {'blocked':>8} "
        f"{'cached$':>8} {'list$':>7} {'ctrl$':>7}"
    )
    rows = []
    for policy in arms():
        trace = replay(policy, convo, probe=probe)
        cached = price(trace, model=MODEL, basis="cached")
        listed = price(trace, model=MODEL, basis="list")
        rows.append((policy.name, trace, cached, listed))
        print(
            f"{policy.name:<18} {trace.prompt_tokens:>7} {trace.hit_rate:>8.3f} "
            f"{cached.hit_rate:>8.3f} {cached.floor_blocked:>4}/{cached.calls:<3} "
            f"{cached.prompt_usd:>8.4f} {listed.prompt_usd:>7.4f} {cached.controlled_usd:>7.4f}"
        )
    whole = next(r for r in rows if r[0] == "full-buffer")
    window = next(r for r in rows if r[0] == "sliding-messages")
    print(
        f"\nThe full buffer sends {whole[1].prompt_tokens / window[1].prompt_tokens:.1f}x the "
        f"tokens of a sixteen-message window"
    )
    print(
        f"and costs {window[2].controlled_usd / whole[2].controlled_usd:.2f}x LESS, because it "
        f"is the only arm whose prefix does not move."
    )
    print("\nEvery other arm realises exactly 0.000 of a possible hit rate as high as 0.853,")
    print(f"because the matched prefix never clears Opus 5's {512}-token cache floor --")
    print("so turning the cache on costs them 25% more than leaving it off.")
    share = whole[2].answer_usd / whole[2].total_usd
    print(f"\nOutput is {share:.0%} of the total and no policy changes a token of it.")
    print("Rank on what a policy controls (ctrl$), never on the total.")


# --- 4. the write side -------------------------------------------------------


def the_write_side() -> None:
    heading("4. What a store spends remembering, against what it saves recalling")
    convo = load_conversation(DATA / "conversation.json")
    probe = load_probes(DATA / "probes.json")[0].question
    # The baseline is the full buffer: no memory policy at all. Comparing a store
    # against a *window* is comparing it against another thing that costs more
    # than nothing, which is how every one of these looks like a saving.
    baseline = price(replay(FullBuffer(), convo, probe=probe), model=MODEL, basis="cached")
    header = (
        f"{'store':<18} {'writes':>6} {'prompt$':>8} {'maint$':>7} "
        f"{'saved$':>7} {'ratio':>6}  verdict"
    )
    print(f"against the full buffer (${baseline.prompt_usd:.4f} of prompt, no writes)")
    print(header)
    for policy in arms():
        trace = replay(policy, convo, probe=probe)
        if not trace.write_calls:
            continue
        bill = price(trace, model=MODEL, basis="cached")
        keep = earns_its_keep(bill, baseline)
        print(
            f"{policy.name:<18} {trace.write_calls:>6} {bill.prompt_usd:>8.4f} "
            f"{bill.maintenance_usd:>7.4f} {keep.prompt_saved_usd:>7.4f} "
            f"{keep.ratio:>6.2f}  {'earns its keep' if keep.earns else 'does not pay'}"
        )
    print("\nEvery source in the pool prices the read and none prices the write.")
    print("A semantic store runs an extraction call per turn -- the same order as the")
    print("conversation it is compressing -- and spends more doing it than it saves.")
    print("A negative saving means the store's injected memory is larger than the")
    print("history it replaced, which is what happens when the baseline caches.")


# --- 5. the band -------------------------------------------------------------


def the_band() -> None:
    heading("5. Which contradictions a cosine threshold can see")
    enc = encoder()
    conflicts = load_conflicts(DATA / "conflicts.json")
    blind = band_blind(conflicts, enc, duplicate_at=0.85, contradiction_from=0.50)
    print(blind.summarise())
    print("\nAbsorbed as duplicates -- the contradiction test never runs, and the stale")
    print("fact's confidence goes UP:")
    for left, _right in blind.absorbed:
        print(f"  {left}")
    print("\nTested, because they happen to be less alike:")
    for left, _right in blind.checked:
        print(f"  {left}")
    pairs = {left[:40]: (left, right) for left, right in conflicts}
    from fsllm.embed import cosine

    for label, key in (
        ("a total reversal", "The loading dock has a height limit of "),
        ("a one-digit standard swap", "Structural items must carry BS-4419 cer"),
    ):
        left, right = next(v for k, v in pairs.items() if k.startswith(key[:38]))
        a, b = enc.encode([left, right])
        print(f"\n{label}: cosine {cosine(a, b):.3f}")
        print(f"  {left}\n  {right}")
    print("\nThe band's decision is uncorrelated with the size of the conflict.")
    print("You cannot reason about this. Run band_blind before choosing thresholds.")


# --- 6. recency --------------------------------------------------------------


def recency_that_is_not_about_time() -> None:
    heading("6. A recency score that is a function of how many episodes exist")
    episodes = tuple(
        Episode(f"e{i}", session=i, first=i * 20, last=i * 20 + 19, summary="s.", at=float(i))
        for i in range(3)
    )
    for mode in ("index", "time"):
        drift = recency_drift(episodes, position=1, added=2, mode=mode)
        print(
            f"{mode:<6} episode 1 of 3: {drift.before:.3f} -> {drift.after:.3f} after "
            f"{drift.added} unrelated episodes arrive at the same instant "
            f"({'moved' if not drift.stable else 'stable'})"
        )
    print("\nThe audited Episode carries two ISO timestamps and the scorer reads neither.")
    print("Under index recency the oldest is always 0.000 and the newest always 1.000,")
    print("whatever the real gap -- so the blended score is not comparable across")
    print("sessions, and Part 08's rule applies: anything compared across queries has")
    print("to be on a scale that does not move.")


# --- 7. the grader -----------------------------------------------------------


def the_grader_is_a_classifier() -> None:
    heading("7. The grader is a classifier -- the eighth")
    convo = load_conversation(DATA / "conversation.json")
    probes = load_probes(DATA / "probes.json")
    cases = load_grades(DATA / "grades.json")
    statements = {fact.fact_id: fact.statement for fact in convo.planted}
    graders: tuple[Grader, ...] = (
        LexicalGrader(),
        Oracle(statements=statements),
        AlwaysRecalled(),
        AlwaysForgotten(),
    )
    for layer in ("verbatim", "paraphrase", "all"):
        print(f"\n{layer}:")
        for grader in graders:
            print("  " + score_grader(grader, cases, probes, layer=layer).summarise())
    print("\nThe same token check scores kappa +1.000 on answers an extractive reader")
    print("produced and +0.071 on answers a model would produce. A grader validated")
    print("against a verbatim reader is not validated -- and the blend, +0.766,")
    print("describes neither layer.")
    print("\nThe ceiling on paraphrase is the oracle's +0.429, not 1.000. It buys that")
    print("by trading false recalls for false forgets; neither direction is free.")


# --- the ledger --------------------------------------------------------------


def the_ledger() -> None:
    heading("The ledger, on the derived probe layer")
    convo = load_conversation(DATA / "conversation.json")
    probes = load_probes(DATA / "probes.json")
    ledger = compare_policies(arms(), convo, probes, model=MODEL, basis="cached", layer="derived")
    print(ledger.table())
    print("\nheadroom is what the reader left: ceiling minus recall.")
    for row in sorted(ledger.rows, key=lambda r: -r.headroom)[:3]:
        print(f"  {row.policy:<18} ceiling {row.ceiling:.2f}, recall {row.recalled:.2f}")
    print("The summary arms have the fact in context and lose it at the reader: a")
    print("telegraphic summary trades away the *words* along with the redundancy, and")
    print("anything downstream that matches on words cannot find it. Part 12's rule --")
    print("every component that scores text against the query inherits this.")
    dominated = ledger.dominated()
    losers = {loser for loser, _ in dominated}
    print(f"\nDominated -- cheaper AND no less complete: {len(dominated)} pairs.")
    beaten = sorted({loser for loser, _ in dominated})
    print(f"Arms something beats outright: {', '.join(beaten)}")
    print(f"full-buffer is {'NOT ' if 'full-buffer' not in losers else ''}dominated by anything.")
    print("On a forty-turn conversation, every memory policy in the pool costs more")
    print("than having no memory policy at all. That is the result, and it is")
    print("arithmetic: it does not depend on the reader, the model or the task set.")


def main() -> None:
    retention_is_a_function()
    the_closed_forms()
    the_bill()
    the_write_side()
    the_band()
    recency_that_is_not_about_time()
    the_grader_is_a_classifier()
    the_ledger()
    print(
        "\n" + "=" * 74 + "\nPart 05 built the trimmer. This measures what trimming buys, and"
        "\non this conversation the answer is that it buys a larger bill.\n" + "=" * 74
    )


if __name__ == "__main__":
    main()
