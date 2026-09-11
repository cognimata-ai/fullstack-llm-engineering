"""Grades Exercise 21. Passes or fails; never self-assessment.

Every check takes the facts it needs as arguments or from ``fixtures.py``. No
network, no subprocess, nothing installed, no real environment read.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from fixtures import (
    DECISION_FIELDS,
    DIALECTS,
    MEASURED_COSTS,
    OUTCOMES,
    REPO_NOTES_TOOLS,
    SLOTS,
    WEATHER_BREAKAGE,
    WEATHER_FLOOR,
    Breakage,
    Cost,
    Listing,
    Need,
    Statement,
    hugging_face_statements,
    needs,
    registry_catalogue,
)


def _listing(**kwargs: object) -> Listing:
    base: dict[str, object] = {"dialect": "server.json", "name": "io.example/thing"}
    base.update(kwargs)
    return Listing(**base)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# 1. missing_slots
# --------------------------------------------------------------------------


def test_missing_slots_and_the_slots_partition_the_decision_fields(ex: ModuleType) -> None:
    for dialect in DIALECTS:
        gap = set(ex.missing_slots(dialect, SLOTS))
        assert gap | set(SLOTS[dialect]) == set(DECISION_FIELDS)
        assert not gap & set(SLOTS[dialect])


def test_missing_slots_returns_decision_order(ex: ModuleType) -> None:
    got = ex.missing_slots("server.json", SLOTS)
    assert list(got) == [n for n in DECISION_FIELDS if n in set(got)]


def test_every_dialect_is_missing_the_interface(ex: ModuleType) -> None:
    for dialect in DIALECTS:
        assert "interface" in ex.missing_slots(dialect, SLOTS)


def test_server_json_is_missing_exactly_four(ex: ModuleType) -> None:
    assert ex.missing_slots("server.json", SLOTS) == ("interface", "reach", "cost", "licence")


def test_skill_md_is_the_only_dialect_that_keeps_reach(ex: ModuleType) -> None:
    keeps = [d for d in DIALECTS if "reach" not in ex.missing_slots(d, SLOTS)]
    assert keeps == ["SKILL.md"]


def test_an_unknown_dialect_raises_rather_than_reporting_ten_gaps(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.missing_slots("package.json", SLOTS)


def test_missing_slots_reads_the_table_it_is_given(ex: ModuleType) -> None:
    invented = {"one.json": ("identity",)}
    assert ex.missing_slots("one.json", invented) == tuple(
        n for n in DECISION_FIELDS if n != "identity"
    )


# --------------------------------------------------------------------------
# 2. nobody_carries
# --------------------------------------------------------------------------


def test_nobody_carries_the_interface_or_the_cost(ex: ModuleType) -> None:
    assert ex.nobody_carries(SLOTS) == ("interface", "cost")


def test_nobody_carries_is_computed_from_the_table(ex: ModuleType) -> None:
    patched = dict(SLOTS)
    patched["invented.json"] = ("cost",)
    assert ex.nobody_carries(patched) == ("interface",)


def test_nobody_carries_over_an_empty_table_is_every_field(ex: ModuleType) -> None:
    assert ex.nobody_carries({}) == DECISION_FIELDS


def test_nobody_carries_returns_decision_order(ex: ModuleType) -> None:
    got = ex.nobody_carries({"a": ("identity",)})
    assert list(got) == [n for n in DECISION_FIELDS if n in set(got)]


# --------------------------------------------------------------------------
# 3. populated
# --------------------------------------------------------------------------


def test_a_bare_listing_populates_only_what_it_carries(ex: ModuleType) -> None:
    assert ex.populated(_listing(description="A thing."), SLOTS) == ("identity", "capability")


def test_an_empty_listing_populates_nothing(ex: ModuleType) -> None:
    assert ex.populated(Listing(dialect="server.json", name=""), SLOTS) == ()


def test_populated_never_credits_a_field_the_dialect_cannot_standardise(ex: ModuleType) -> None:
    skill = Listing(dialect="SKILL.md", name="a-skill", description="x", version="1.0.0")
    assert "version" not in ex.populated(skill, SLOTS)


def test_populated_credits_launch_from_launchable(ex: ModuleType) -> None:
    assert "launch" in ex.populated(_listing(launchable=True), SLOTS)
    assert "launch" not in ex.populated(_listing(launchable=False), SLOTS)


def test_populated_credits_credentials_only_when_some_are_declared(ex: ModuleType) -> None:
    assert "credentials" in ex.populated(_listing(credentials=("TOKEN",)), SLOTS)
    assert "credentials" not in ex.populated(_listing(credentials=()), SLOTS)


def test_populated_credits_reach_and_licence_where_the_dialect_allows(ex: ModuleType) -> None:
    skill = Listing(dialect="SKILL.md", name="s", reach=("Bash",), licence="Apache-2.0")
    got = ex.populated(skill, SLOTS)
    assert "reach" in got
    assert "licence" in got


def test_populated_returns_decision_order(ex: ModuleType) -> None:
    full = _listing(
        description="d", version="1", repository="r", launchable=True, credentials=("K",)
    )
    got = ex.populated(full, SLOTS)
    assert list(got) == [n for n in DECISION_FIELDS if n in set(got)]


def test_populated_on_the_real_catalogue_never_exceeds_the_dialect_s_slots(ex: ModuleType) -> None:
    for item in registry_catalogue():
        assert set(ex.populated(item, SLOTS)) <= set(SLOTS[item.dialect])


# --------------------------------------------------------------------------
# 4 & 5. over_claimed / under_stated
# --------------------------------------------------------------------------


def test_a_claim_the_tools_serve_is_not_over_claimed(ex: ModuleType) -> None:
    assert "search" not in ex.over_claimed("Search files.", ["file_search Search files."])


def test_a_claim_nothing_serves_is_over_claimed(ex: ModuleType) -> None:
    got = ex.over_claimed(
        "Deletes branches and deploys to production.", ["branch_delete Delete a branch."]
    )
    assert "deploy" in got
    assert "production" in got


def test_over_claimed_is_sorted(ex: ModuleType) -> None:
    got = ex.over_claimed("zebra apple monkey", [])
    assert list(got) == sorted(got)


def test_over_claimed_of_an_empty_description_is_empty(ex: ModuleType) -> None:
    assert ex.over_claimed("", REPO_NOTES_TOOLS) == ()


def test_over_claimed_with_no_tools_is_every_claim(ex: ModuleType) -> None:
    assert set(ex.over_claimed("search and rename files", [])) == {"search", "rename", "file"}


def test_a_plural_claim_reaches_a_singular_tool(ex: ModuleType) -> None:
    """The stemmer is given; using it on both sides is the point."""
    assert "file" not in ex.over_claimed("Reads files.", ["read_one Read a file."])


def test_under_stated_names_what_the_tools_do_and_the_prose_does_not(ex: ModuleType) -> None:
    got = ex.under_stated(
        "Search notes.", ["notes_search Search notes.", "notes_delete Erase everything."]
    )
    assert "erase" in got
    assert "search" not in got


def test_under_stated_is_sorted(ex: ModuleType) -> None:
    got = ex.under_stated("", ["zebra apple monkey"])
    assert list(got) == sorted(got)


def test_under_stated_with_no_tools_is_empty(ex: ModuleType) -> None:
    assert ex.under_stated("anything at all", []) == ()


def test_the_two_directions_are_disjoint(ex: ModuleType) -> None:
    desc = "Search and write notes pinned to files and line ranges in a git repository."
    over = set(ex.over_claimed(desc, REPO_NOTES_TOOLS))
    under = set(ex.under_stated(desc, REPO_NOTES_TOOLS))
    assert not over & under


def test_our_own_server_over_claims_write(ex: ModuleType) -> None:
    """The description says write; the tool is called notes_add."""
    desc = "Search and write notes pinned to files and line ranges in a git repository."
    assert "write" in ex.over_claimed(desc, REPO_NOTES_TOOLS)


# --------------------------------------------------------------------------
# 6. diverging
# --------------------------------------------------------------------------


def test_a_fact_one_file_states_is_not_returned(ex: ModuleType) -> None:
    assert ex.diverging([Statement("a.json", "name", "x")]) == ()


def test_agreement_is_reported_as_well_as_divergence(ex: ModuleType) -> None:
    got = ex.diverging(
        [
            Statement("a.json", "name", "x"),
            Statement("b.md", "name", " x "),
            Statement("a.json", "desc", "one"),
            Statement("b.md", "desc", "two"),
        ]
    )
    assert [d.key for d in got] == ["name", "desc"]
    assert got[0].agree
    assert not got[1].agree


def test_every_statement_of_a_fact_is_carried(ex: ModuleType) -> None:
    got = ex.diverging(
        [Statement("a", "k", "1"), Statement("b", "k", "2"), Statement("c", "k", "3")]
    )
    assert len(got[0].statements) == 3


def test_the_thinnest_source_is_the_one_with_least_to_say(ex: ModuleType) -> None:
    got = ex.diverging(
        [
            Statement("marketplace.json", "d", "does stuff"),
            Statement("SKILL.md", "d", "scrapes websites and extracts structured data"),
        ]
    )
    assert got[0].thinnest == "marketplace.json"


def test_a_tie_on_length_breaks_on_the_source_name(ex: ModuleType) -> None:
    got = ex.diverging([Statement("zed", "d", "same"), Statement("abe", "d", "same")])
    assert got[0].thinnest == "abe"


def test_diverging_preserves_first_appearance_order(ex: ModuleType) -> None:
    got = ex.diverging(
        [
            Statement("a", "z", "1"),
            Statement("b", "a", "1"),
            Statement("b", "z", "2"),
            Statement("a", "a", "2"),
        ]
    )
    assert [d.key for d in got] == ["z", "a"]


def test_eight_of_nine_hugging_face_descriptions_diverge(ex: ModuleType) -> None:
    got = ex.diverging(hugging_face_statements())
    assert len(got) == 9
    assert sum(1 for d in got if not d.agree) == 8


def test_the_catalogue_copy_is_the_thinner_one_every_time(ex: ModuleType) -> None:
    got = [d for d in ex.diverging(hugging_face_statements()) if not d.agree]
    assert all(d.thinnest == "marketplace.json" for d in got)


# --------------------------------------------------------------------------
# 7. admits
# --------------------------------------------------------------------------


def test_a_lower_bound_admits_everything_above_it(ex: ModuleType) -> None:
    assert ex.admits(">=1.26.0", "2.2.0")
    assert ex.admits(">=1.26.0", "1.26.0")
    assert not ex.admits(">=1.26.0", "1.25.9")


def test_a_bare_specifier_admits_everything(ex: ModuleType) -> None:
    assert ex.admits("", "0.0.1")
    assert ex.admits("", "99.0.0")


def test_an_upper_bound_excludes(ex: ModuleType) -> None:
    assert ex.admits(">=1.26.0,<2", "1.99.0")
    assert not ex.admits(">=1.26.0,<2", "2.0.0")


def test_equality_and_inequality(ex: ModuleType) -> None:
    assert ex.admits("==1.26.0", "1.26.0")
    assert not ex.admits("==1.26.0", "1.26.1")
    assert not ex.admits("!=1.26.0", "1.26.0")
    assert ex.admits("!=1.26.0", "1.26.1")


def test_a_compatible_release_bounds_above(ex: ModuleType) -> None:
    assert ex.admits("~=1.26", "1.99.0")
    assert not ex.admits("~=1.26", "2.0.0")
    assert not ex.admits("~=1.26", "1.25.0")


def test_components_compare_as_numbers_not_strings(ex: ModuleType) -> None:
    assert ex.admits(">=1.9.0", "1.10.0")
    assert not ex.admits(">=1.10.0", "1.9.0")


# --------------------------------------------------------------------------
# 8. keeps_promise
# --------------------------------------------------------------------------


def test_the_published_floor_does_not_keep_its_promise(ex: ModuleType) -> None:
    spec = WEATHER_FLOOR.removeprefix("mcp")
    assert not ex.keeps_promise("mcp", spec, [WEATHER_BREAKAGE])


def test_a_bounded_floor_does(ex: ModuleType) -> None:
    assert ex.keeps_promise("mcp", ">=1.26.0,<2", [WEATHER_BREAKAGE])
    assert ex.keeps_promise("mcp", "~=1.26", [WEATHER_BREAKAGE])


def test_a_bare_dependency_keeps_no_promise_at_all(ex: ModuleType) -> None:
    assert not ex.keeps_promise("mcp", "", [WEATHER_BREAKAGE])


def test_another_package_s_breakage_is_not_this_specifier_s_problem(ex: ModuleType) -> None:
    assert ex.keeps_promise("anyio", ">=4", [WEATHER_BREAKAGE])


def test_no_known_breakages_means_the_promise_holds(ex: ModuleType) -> None:
    assert ex.keeps_promise("mcp", ">=1.26.0", [])


def test_several_breakages_all_have_to_be_excluded(ex: ModuleType) -> None:
    breaks = [Breakage("mcp", "2.0.0", ""), Breakage("mcp", "1.30.0", "")]
    assert not ex.keeps_promise("mcp", ">=1.26.0,<2", breaks)
    assert ex.keeps_promise("mcp", ">=1.26.0,<1.30", breaks)


# --------------------------------------------------------------------------
# 9. resurrectable
# --------------------------------------------------------------------------


def test_a_repository_without_its_id_is_resurrectable(ex: ModuleType) -> None:
    assert ex.resurrectable(_listing(repository="https://example.test/r"))


def test_a_repository_with_its_id_is_not(ex: ModuleType) -> None:
    assert not ex.resurrectable(_listing(repository="https://example.test/r", repository_id="R_1"))


def test_no_repository_at_all_is_a_different_gap(ex: ModuleType) -> None:
    assert not ex.resurrectable(_listing())


def test_most_of_the_real_catalogue_is_exposed(ex: ModuleType) -> None:
    rows = registry_catalogue()
    exposed = [item for item in rows if ex.resurrectable(item)]
    assert len(exposed) > len(rows) / 2


# --------------------------------------------------------------------------
# 10. cheapest
# --------------------------------------------------------------------------


def test_the_two_cost_columns_name_different_channels(ex: ModuleType) -> None:
    assert ex.cheapest(MEASURED_COSTS) == ("pypi", "npm")


def test_cheapest_of_nothing_is_empty_rather_than_an_exception(ex: ModuleType) -> None:
    assert ex.cheapest([]) == ("", "")


def test_one_channel_wins_both_columns(ex: ModuleType) -> None:
    assert ex.cheapest([Cost("npm", 1.0, 1.0), Cost("pypi", 2.0, 2.0)]) == ("npm", "npm")


def test_a_tie_breaks_on_the_channel_name(ex: ModuleType) -> None:
    assert ex.cheapest([Cost("pypi", 1.0, 1.0), Cost("npm", 1.0, 1.0)]) == ("npm", "npm")


# --------------------------------------------------------------------------
# 11. outcome
# --------------------------------------------------------------------------


def test_the_five_outcomes(ex: ModuleType) -> None:
    assert ex.outcome("a", "a") == "correct"
    assert ex.outcome("", "") == "abstained"
    assert ex.outcome("a", "") == "missed"
    assert ex.outcome("a", "b") == "wrong"
    assert ex.outcome("", "b") == "spurious"


def test_every_outcome_is_one_of_the_five(ex: ModuleType) -> None:
    for expect in ("", "a", "b"):
        for got in ("", "a", "b"):
            assert ex.outcome(expect, got) in OUTCOMES


def test_abstaining_on_an_unserved_need_is_a_right_answer(ex: ModuleType) -> None:
    """Not a shrug. A catalogue of thirty thousand produces this outcome most."""
    assert ex.outcome("", "") == "abstained"


# --------------------------------------------------------------------------
# 12. error_rates
# --------------------------------------------------------------------------


def _three() -> list[Need]:
    return [Need("s1", "p", "a"), Need("s2", "p", "a"), Need("u1", "p", "")]


def test_rates_use_the_populations_they_belong_to(ex: ModuleType) -> None:
    got = ex.error_rates(_three(), ["a", "", "b"])
    assert got.miss == pytest.approx(0.5)
    assert got.wrong == pytest.approx(0.0)
    assert got.spurious == pytest.approx(1.0)


def test_a_wrong_selection_is_not_a_miss(ex: ModuleType) -> None:
    got = ex.error_rates(_three(), ["b", "b", ""])
    assert got.wrong == pytest.approx(1.0)
    assert got.miss == pytest.approx(0.0)


def test_outcomes_are_carried_in_order(ex: ModuleType) -> None:
    got = ex.error_rates(_three(), ["a", "", "b"])
    assert got.outcomes == ("correct", "missed", "spurious")


def test_a_rate_over_an_empty_population_is_zero(ex: ModuleType) -> None:
    got = ex.error_rates([Need("s", "p", "a")], ["a"])
    assert got.spurious == 0.0


def test_no_needs_at_all_is_three_zeroes(ex: ModuleType) -> None:
    got = ex.error_rates([], [])
    assert (got.miss, got.wrong, got.spurious) == (0.0, 0.0, 0.0)


def test_a_misaligned_pair_raises_rather_than_producing_a_plausible_number(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.error_rates(_three(), ["a", "b"])


def test_abstaining_everywhere_misses_every_served_need(ex: ModuleType) -> None:
    real = needs("registry")
    got = ex.error_rates(real, [""] * len(real))
    assert got.miss == pytest.approx(1.0)
    assert got.spurious == 0.0


def test_naming_the_same_listing_everywhere_is_wrong_and_spurious(ex: ModuleType) -> None:
    real = needs("registry")
    pick = registry_catalogue()[0].name
    got = ex.error_rates(real, [pick] * len(real))
    assert got.spurious == pytest.approx(1.0)
    assert got.wrong > 0.8


# --------------------------------------------------------------------------
# 13. tied_groups
# --------------------------------------------------------------------------


def _cat(*pairs: tuple[str, str]) -> list[Listing]:
    return [Listing(dialect="server.json", name=n, description=d) for n, d in pairs]


def test_identical_descriptions_are_a_group(ex: ModuleType) -> None:
    assert ex.tied_groups(_cat(("a", "Same words."), ("b", "same   WORDS."))) == (("a", "b"),)


def test_different_descriptions_are_not(ex: ModuleType) -> None:
    assert ex.tied_groups(_cat(("a", "kubernetes"), ("b", "recipes"))) == ()


def test_an_empty_description_is_not_a_tie(ex: ModuleType) -> None:
    assert ex.tied_groups(_cat(("a", ""), ("b", ""))) == ()


def test_groups_and_their_members_are_sorted(ex: ModuleType) -> None:
    got = ex.tied_groups(_cat(("z", "one"), ("a", "one"), ("m", "two"), ("b", "two")))
    assert got == (("a", "z"), ("b", "m"))


def test_a_group_of_three(ex: ModuleType) -> None:
    got = ex.tied_groups(_cat(("a", "x y"), ("b", "x y"), ("c", "x y")))
    assert got == (("a", "b", "c"),)


def test_the_real_catalogue_carries_two_tied_groups(ex: ModuleType) -> None:
    assert len(ex.tied_groups(registry_catalogue())) == 2


def test_one_tied_group_spans_two_unrelated_namespaces(ex: ModuleType) -> None:
    groups = ex.tied_groups(registry_catalogue())
    spans = [g for g in groups if len({n.split("/")[0] for n in g}) > 1]
    assert spans


# --------------------------------------------------------------------------
# 14. ceiling
# --------------------------------------------------------------------------


def test_a_catalogue_with_no_ties_has_a_ceiling_of_one(ex: ModuleType) -> None:
    cat = _cat(("a", "kubernetes"), ("b", "recipes"))
    assert ex.ceiling(cat, [Need("x", "p", "a")]) == pytest.approx(1.0)


def test_a_tied_pair_halves_the_need_it_blocks(ex: ModuleType) -> None:
    cat = _cat(("a", "same"), ("b", "same"))
    assert ex.ceiling(cat, [Need("x", "p", "a")]) == pytest.approx(0.5)


def test_a_tied_triple_thirds_it(ex: ModuleType) -> None:
    cat = _cat(("a", "same"), ("b", "same"), ("c", "same"))
    assert ex.ceiling(cat, [Need("x", "p", "a")]) == pytest.approx(1 / 3)


def test_an_unserved_need_never_lowers_the_ceiling(ex: ModuleType) -> None:
    cat = _cat(("a", "same"), ("b", "same"))
    assert ex.ceiling(cat, [Need("x", "p", "")]) == pytest.approx(1.0)


def test_the_ceiling_is_the_mean_over_needs(ex: ModuleType) -> None:
    cat = _cat(("a", "same"), ("b", "same"), ("c", "different"))
    got = ex.ceiling(cat, [Need("x", "p", "a"), Need("y", "p", "c")])
    assert got == pytest.approx(0.75)


def test_no_needs_is_a_ceiling_of_one(ex: ModuleType) -> None:
    assert ex.ceiling(_cat(("a", "same"), ("b", "same")), []) == pytest.approx(1.0)


def test_the_real_catalogue_has_a_ceiling_below_one(ex: ModuleType) -> None:
    got = ex.ceiling(registry_catalogue(), needs("registry"))
    assert 0.9 < got < 1.0


def test_the_ceiling_bounds_every_selector_that_reads_only_descriptions(ex: ModuleType) -> None:
    """A perfect oracle is allowed to beat it -- it is not reading descriptions."""
    cat = registry_catalogue()
    real = needs("registry")
    top = ex.ceiling(cat, real)
    chosen = [n.expect for n in real]
    perfect = ex.error_rates(real, chosen)
    assert perfect.miss == 0.0
    assert top < 1.0
