"""Choosing from a catalogue, scored the way any other classifier is."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.discover import (
    DEFAULT_MARGIN,
    AlwaysAbstain,
    AlwaysPopular,
    Catalogue,
    KeywordSelector,
    LexicalSelector,
    Need,
    Oracle,
    budget,
    ceiling,
    collisions,
    indistinguishable,
    lexical,
    load_needs,
    score_selector,
    tokens,
)
from fsllm.manifest import Listing, load_listings

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-21-shipping" / "data"


def _cat(*pairs: tuple[str, str]) -> Catalogue:
    return Catalogue(tuple(Listing(dialect="server.json", name=n, description=d) for n, d in pairs))


def _need(prompt: str, expect: str = "", **kwargs: object) -> Need:
    return Need(id="n", prompt=prompt, expect=expect, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# The lexical instrument
# --------------------------------------------------------------------------


def test_tokens_drops_stop_words_and_short_words() -> None:
    got = tokens("The cat is on a very big mat")
    assert "cat" in got
    assert "mat" in got
    assert "the" not in got
    assert "very" not in got


def test_tokens_keeps_the_words_a_catalogue_search_needs() -> None:
    """``server`` and ``tool`` are signal here and noise in :func:`claims`."""
    got = tokens("find me a weather server with tools")
    assert {"weather", "server", "tool"} <= got


def test_lexical_is_zero_for_an_empty_prompt_rather_than_raising() -> None:
    assert lexical("", "anything at all") == 0.0


def test_lexical_normalises_by_the_prompt_not_the_description() -> None:
    """Otherwise no short description could ever score against a long request."""
    short = lexical("kubernetes", "kubernetes cluster management for GKE and EKS")
    long_prompt = lexical(
        "kubernetes cluster restarting pods deployment staging namespace",
        "kubernetes cluster management for GKE and EKS",
    )
    assert short > long_prompt
    assert long_prompt > 0.0


def test_the_naive_mode_changes_the_score_where_a_plural_meets_a_singular() -> None:
    assert lexical("list my files", "file listing", naive=True) < lexical(
        "list my files", "file listing"
    )


# --------------------------------------------------------------------------
# The catalogue
# --------------------------------------------------------------------------


def test_a_catalogue_reports_its_length_and_its_names() -> None:
    cat = _cat(("a", "one"), ("b", "two"))
    assert len(cat) == 2
    assert cat.names == ("a", "b")
    assert cat.get("a") is not None
    assert cat.get("z") is None


def test_a_budget_labels_its_estimate_as_one() -> None:
    got = budget(_cat(("a", "x" * 100)))
    assert not got.count.exact
    assert got.chars == 101
    assert got.tokens == 25


def test_an_empty_catalogue_costs_nothing_rather_than_raising() -> None:
    assert budget(Catalogue()).tokens == 0


# --------------------------------------------------------------------------
# Selectors
# --------------------------------------------------------------------------


def test_the_lexical_selector_abstains_when_the_winner_does_not_clear_the_field() -> None:
    cat = _cat(("a", "weather forecast lookup"), ("b", "weather forecast lookup service"))
    assert LexicalSelector().select(_need("weather forecast"), cat) == ""


def test_the_lexical_selector_names_a_clear_winner() -> None:
    cat = _cat(("a", "kubernetes cluster management"), ("b", "recipe and shopping lists"))
    assert LexicalSelector().select(_need("manage my kubernetes cluster"), cat) == "a"


def test_the_lexical_selector_abstains_when_nothing_scores_at_all() -> None:
    cat = _cat(("a", "kubernetes cluster management"))
    assert LexicalSelector().select(_need("bake a victoria sponge"), cat) == ""


def test_the_lexical_selector_abstains_on_an_empty_catalogue() -> None:
    assert LexicalSelector().select(_need("anything"), Catalogue()) == ""


def test_raising_the_margin_can_only_turn_a_selection_into_an_abstention() -> None:
    cat = _cat(("a", "kubernetes cluster management"), ("b", "kubernetes recipes"))
    picky = LexicalSelector(margin=99.0).select(_need("kubernetes cluster"), cat)
    relaxed = LexicalSelector(margin=1.0).select(_need("kubernetes cluster"), cat)
    assert picky == ""
    assert relaxed == "a"


def test_the_keyword_selector_reads_the_name_and_not_the_description() -> None:
    cat = _cat(("io.x/weather-mcp", "totally unrelated prose"), ("io.x/other", "weather forecast"))
    assert KeywordSelector().select(_need("weather please"), cat) == "io.x/weather-mcp"


def test_the_keyword_selector_matches_on_token_boundaries() -> None:
    """A specialist called ``one`` is inside "done" and "phone"."""
    cat = _cat(
        ("io.x/one", "a thing"),
    )
    assert KeywordSelector().select(_need("I am done with my phone"), cat) == ""


def test_the_constants_do_what_they_say() -> None:
    cat = _cat(("a", "x"), ("b", "y"))
    assert AlwaysAbstain().select(_need("anything"), cat) == ""
    assert AlwaysPopular().select(_need("anything"), cat) == "a"
    assert AlwaysPopular(pick="b").select(_need("anything"), cat) == "b"
    assert AlwaysPopular().select(_need("anything"), Catalogue()) == ""


def test_the_oracle_answers_from_the_label() -> None:
    assert Oracle().select(_need("anything", expect="b"), _cat(("a", "x"), ("b", "y"))) == "b"


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def _needs() -> list[Need]:
    return [
        Need("hit", "kubernetes cluster management", "a", "c", "authored"),
        Need("miss", "something else entirely nobody says", "a", "c", "authored"),
        Need("none", "bake a victoria sponge", "", "c", "authored"),
    ]


def test_the_five_outcomes_are_counted_separately() -> None:
    cat = _cat(("a", "kubernetes cluster management"), ("b", "recipes and shopping"))
    got = score_selector(LexicalSelector(), _needs(), cat)
    assert got.cases == 3
    assert got.correct + got.abstained + got.missed + got.wrong + got.spurious == 3


def test_the_two_error_rates_use_the_populations_they_belong_to() -> None:
    cat = _cat(("a", "kubernetes cluster management"), ("b", "recipes and shopping"))
    got = score_selector(AlwaysAbstain(), _needs(), cat)
    assert got.miss_rate == 1.0
    assert got.spurious_rate == 0.0
    assert got.wrong_rate == 0.0


def test_a_selector_that_always_picks_gets_both_the_wrong_and_spurious_columns() -> None:
    cat = _cat(("a", "kubernetes cluster management"), ("b", "recipes and shopping"))
    got = score_selector(AlwaysPopular(pick="b"), _needs(), cat)
    assert got.wrong_rate == 1.0
    assert got.spurious_rate == 1.0


def test_error_rates_over_an_empty_population_are_zero_not_an_exception() -> None:
    cat = _cat(("a", "x"))
    only_served = [Need("s", "x", "a", "c", "authored")]
    got = score_selector(Oracle(), only_served, cat)
    assert got.negatives == 0
    assert got.spurious_rate == 0.0


def test_kappa_is_computed_over_the_multi_class_label() -> None:
    cat = _cat(("a", "kubernetes cluster management"), ("b", "recipes and shopping"))
    assert score_selector(Oracle(), _needs(), cat).kappa == pytest.approx(1.0)
    assert score_selector(AlwaysAbstain(), _needs(), cat).kappa == pytest.approx(0.0, abs=1e-9)


def test_a_score_with_no_cases_carries_no_agreement() -> None:
    got = score_selector(Oracle(), [], _cat(("a", "x")))
    assert got.agreement is None
    assert got.kappa == 0.0
    assert got.accuracy == 0.0


def test_lexical_only_drops_the_cases_the_harness_excludes() -> None:
    cat = _cat(("a", "kubernetes cluster management"))
    mixed = [
        Need("l", "kubernetes cluster", "a", "c", "authored", True),
        Need("r", "my pods are unwell", "a", "c", "authored", False),
    ]
    assert score_selector(LexicalSelector(), mixed, cat, lexical_only=True).cases == 1
    assert score_selector(LexicalSelector(), mixed, cat).cases == 2


# --------------------------------------------------------------------------
# What the catalogue makes impossible
# --------------------------------------------------------------------------


def test_identical_descriptions_are_reported_as_identical() -> None:
    cat = _cat(("a", "Small public utility."), ("b", "small   PUBLIC utility."))
    got = collisions(cat)
    assert got[0].identical
    assert indistinguishable(cat) == (("a", "b"),)


def test_an_empty_description_is_not_a_collision() -> None:
    assert indistinguishable(_cat(("a", ""), ("b", ""))) == ()


def test_a_near_collision_is_reported_with_its_overlap() -> None:
    cat = _cat(
        ("a", "kubernetes cluster management and monitoring"),
        ("b", "kubernetes cluster management"),
    )
    got = collisions(cat)
    assert got and got[0].overlap > 0.5 and not got[0].identical


def test_raising_the_threshold_reports_fewer_collisions() -> None:
    cat = _cat(
        ("a", "kubernetes cluster monitoring dashboards"),
        ("b", "kubernetes recipes shopping baskets"),
    )
    assert len(collisions(cat, threshold=0.99)) < len(collisions(cat, threshold=0.2))


def test_the_ceiling_falls_to_one_over_the_size_of_the_tied_group() -> None:
    cat = _cat(("a", "same words"), ("b", "same words"))
    got = ceiling(cat, [Need("x", "whatever", "a", "c", "authored")])
    assert got.ceiling == pytest.approx(0.5)
    assert got.blocked == ("x",)


def test_a_need_the_catalogue_cannot_serve_never_lowers_the_ceiling() -> None:
    """Abstaining is always available, so an unserved need is always winnable."""
    cat = _cat(("a", "same words"), ("b", "same words"))
    got = ceiling(cat, [Need("x", "whatever", "", "c", "authored")])
    assert got.ceiling == 1.0
    assert got.blocked == ()


def test_a_catalogue_with_no_ties_has_a_ceiling_of_one() -> None:
    cat = _cat(("a", "kubernetes"), ("b", "recipes"))
    assert ceiling(cat, [Need("x", "k8s", "a", "c", "authored")]).ceiling == 1.0


def test_the_ceiling_of_no_needs_is_one_rather_than_a_division_by_zero() -> None:
    assert ceiling(_cat(("a", "x")), []).ceiling == 1.0


# --------------------------------------------------------------------------
# The fixture
# --------------------------------------------------------------------------


def test_load_needs_refuses_a_row_with_no_declared_layer(tmp_path: Path) -> None:
    path = tmp_path / "needs.json"
    path.write_text(json.dumps({"needs": [{"id": "a", "prompt": "x"}]}))
    with pytest.raises(ValueError, match="declares layer"):
        load_needs(path)


def test_the_committed_needs_carry_both_layers_and_both_polarities() -> None:
    needs = load_needs(DATA / "needs.json")
    assert {n.layer for n in needs} == {"derived", "authored"}
    assert any(n.expect for n in needs)
    assert any(not n.expect for n in needs)
    assert any(not n.lexical for n in needs)


def test_every_committed_label_names_a_listing_in_its_own_catalogue() -> None:
    needs = load_needs(DATA / "needs.json")
    for name in sorted({n.catalogue for n in needs}):
        have = {item.name for item in load_listings(DATA / "listings.json", catalogue=name)}
        assert {n.expect for n in needs if n.catalogue == name and n.expect} <= have


def test_the_lexical_selector_sits_between_its_constants_on_the_real_catalogue() -> None:
    cat = Catalogue(load_listings(DATA / "listings.json", catalogue="registry"))
    needs = [n for n in load_needs(DATA / "needs.json") if n.catalogue == "registry"]
    real = score_selector(LexicalSelector(), needs, cat, lexical_only=True)
    flat = score_selector(AlwaysAbstain(), needs, cat, lexical_only=True)
    assert flat.accuracy < real.accuracy < 1.0


def test_the_registry_catalogue_has_a_ceiling_below_one() -> None:
    cat = Catalogue(load_listings(DATA / "listings.json", catalogue="registry"))
    needs = [n for n in load_needs(DATA / "needs.json") if n.catalogue == "registry"]
    assert ceiling(cat, needs).ceiling < 1.0


def test_the_two_surfaces_for_the_same_nine_plugins_fail_differently() -> None:
    """Identical accuracy, disjoint errors -- so a single rate calls them equal."""
    needs = [n for n in load_needs(DATA / "needs.json") if n.catalogue == "marketplace"]
    shown = Catalogue(load_listings(DATA / "listings.json", catalogue="marketplace"))
    shipped = Catalogue(load_listings(DATA / "listings.json", catalogue="marketplace-skill"))
    a = score_selector(LexicalSelector(), needs, shown, lexical_only=True)
    b = score_selector(LexicalSelector(), needs, shipped, lexical_only=True)
    assert a.accuracy == b.accuracy
    assert (a.wrong, a.missed) != (b.wrong, b.missed)


def test_the_default_margin_is_the_source_harness_s() -> None:
    assert DEFAULT_MARGIN == 1.15
