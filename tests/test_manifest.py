"""What a published thing declares, and the instruments that read it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.manifest import (
    CHANNELS,
    DECISION_FIELDS,
    DESCRIPTION_CAP,
    DIALECTS,
    SLOTS,
    Breakage,
    Census,
    EnvVar,
    Install,
    Listing,
    Package,
    Statement,
    admits,
    cheapest,
    claims,
    compare_channels,
    coverage,
    drift,
    keeps_promise,
    load_census,
    load_installs,
    load_listings,
    parse_floor,
    provenance,
    rate,
    resurrectable,
    slots,
    stem,
    structural,
    tool_filled,
    unbounded,
    universal_gap,
)

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-21-shipping" / "data"


# --------------------------------------------------------------------------
# The dialect table
# --------------------------------------------------------------------------


def test_every_dialect_has_a_slot_table() -> None:
    assert set(SLOTS) == set(DIALECTS)


def test_slots_and_structural_partition_the_decision_fields() -> None:
    for dialect in DIALECTS:
        assert set(slots(dialect)) | set(structural(dialect)) == set(DECISION_FIELDS)
        assert not set(slots(dialect)) & set(structural(dialect))


def test_slots_are_returned_in_decision_order() -> None:
    for dialect in DIALECTS:
        got = slots(dialect)
        assert list(got) == [n for n in DECISION_FIELDS if n in got]


def test_an_unknown_dialect_raises_rather_than_returning_nothing() -> None:
    with pytest.raises(ValueError, match="unknown dialect"):
        slots("package.json")
    with pytest.raises(ValueError, match="unknown dialect"):
        structural("package.json")


def test_no_dialect_has_a_slot_for_the_interface() -> None:
    """The headline. Four independent designs, and none carries the tool list."""
    assert "interface" in universal_gap()
    for dialect in DIALECTS:
        assert "interface" in structural(dialect)


def test_nobody_has_a_slot_for_what_it_costs_either() -> None:
    assert set(universal_gap()) == {"interface", "cost"}


def test_the_slot_tables_cannot_be_mutated_by_a_caller() -> None:
    """A module-level table a test can clear is a table the next test inherits."""
    with pytest.raises(TypeError):
        SLOTS["invented.json"] = ("cost",)  # type: ignore[index]
    with pytest.raises(TypeError):
        DESCRIPTION_CAP["invented.json"] = 10  # type: ignore[index]


def test_the_description_cap_differs_tenfold_for_the_same_job() -> None:
    assert DESCRIPTION_CAP["server.json"] == 100
    assert DESCRIPTION_CAP["SKILL.md"] == 1024
    assert DESCRIPTION_CAP["plugin.json"] is None


# --------------------------------------------------------------------------
# Listings
# --------------------------------------------------------------------------


def _listing(**kwargs: object) -> Listing:
    base: dict[str, object] = {"dialect": "server.json", "name": "io.example/thing"}
    base.update(kwargs)
    return Listing(**base)  # type: ignore[arg-type]


def test_populated_counts_what_was_filled_not_what_the_type_allows() -> None:
    bare = _listing(description="A thing.")
    assert set(bare.populated) == {"identity", "capability"}


def test_populated_never_credits_a_field_the_dialect_has_no_slot_for() -> None:
    """A ``SKILL.md`` carrying a version in its metadata still scores no version."""
    skill = Listing(dialect="SKILL.md", name="a-skill", description="x", version="1.0.0")
    assert "version" not in skill.populated


def test_credentials_are_populated_only_when_a_package_declares_one() -> None:
    without = _listing(packages=(Package("pypi", "thing"),))
    with_env = _listing(packages=(Package("pypi", "thing", env=(EnvVar("TOKEN", secret=True),)),))
    assert "credentials" not in without.populated
    assert "credentials" in with_env.populated


def test_over_cap_uses_the_dialect_s_own_limit() -> None:
    assert _listing(description="x" * 101).over_cap
    assert not _listing(description="x" * 100).over_cap
    assert not Listing(dialect="plugin.json", name="p", description="x" * 5000).over_cap


def test_a_listing_round_trips_through_json() -> None:
    item = _listing(
        description="d",
        version="1.0.0",
        repository="https://example.test/r",
        packages=(Package("npm", "@a/b", env=(EnvVar("K", secret=True, required=True),)),),
        remotes=("streamable-http",),
        source="authored",
    )
    assert Listing.from_json(item.to_json()) == item


def test_load_listings_refuses_a_row_with_no_declared_source(tmp_path: Path) -> None:
    path = tmp_path / "listings.json"
    path.write_text(json.dumps({"listings": [{"dialect": "server.json", "name": "a"}]}))
    with pytest.raises(ValueError, match="does not declare a source"):
        load_listings(path)


def test_load_listings_refuses_an_invented_source(tmp_path: Path) -> None:
    path = tmp_path / "listings.json"
    path.write_text(
        json.dumps({"listings": [{"dialect": "server.json", "name": "a", "source": "probably"}]})
    )
    with pytest.raises(ValueError, match="declares source"):
        load_listings(path)


def test_a_catalogue_file_names_its_catalogues_when_asked_for_the_wrong_one() -> None:
    with pytest.raises(ValueError, match="registry"):
        load_listings(DATA / "listings.json", catalogue="nope")
    with pytest.raises(ValueError, match="name one"):
        load_listings(DATA / "listings.json")


# --------------------------------------------------------------------------
# The stemmer -- the instrument under the lexical checks
# --------------------------------------------------------------------------


def test_a_plural_reaches_its_own_singular() -> None:
    """The whole job, and the source harness's version does not do it."""
    for plural, singular in (("files", "file"), ("notes", "note"), ("ranges", "range")):
        assert stem(plural) == stem(singular)
        assert stem(plural, naive=True) != stem(singular, naive=True)


def test_a_doubled_consonant_is_collapsed() -> None:
    assert stem("pinned") == stem("pin")
    assert stem("running") == stem("run")
    assert stem("pinned", naive=True) != stem("pin", naive=True)


def test_es_is_only_a_plural_after_a_sibilant() -> None:
    assert stem("boxes") == "box"
    assert stem("matches") == "match"
    assert stem("process") == "process"


def test_a_double_s_is_never_a_plural() -> None:
    assert stem("less") == "less"
    assert stem("less", naive=True) == "les"


def test_the_naive_mode_is_the_source_harness_verbatim() -> None:
    for word, want in (("finished", "finish"), ("projects", "project"), ("files", "fil")):
        assert stem(word, naive=True) == want


# --------------------------------------------------------------------------
# Declared against served
# --------------------------------------------------------------------------


def test_claims_stops_the_words_every_listing_carries() -> None:
    got = claims(_listing(description="An MCP server providing tools for weather lookups."))
    assert "weather" in got
    assert "server" not in got
    assert "tool" not in got


def test_coverage_counts_both_directions_on_the_claim() -> None:
    item = _listing(description="Search and rename files in a project.")
    got = coverage(item, ["file_search Search files by name."])
    assert "search" in got.matched
    assert "rename" in got.overclaimed
    assert got.rate == len(got.matched) / len(got.claimed)


def test_a_claim_nothing_serves_is_an_overclaim_not_a_loss() -> None:
    """The instrument Part 17 had no need of: a manifest can assert."""
    item = _listing(description="Deletes branches and deploys to production.")
    got = coverage(item, ["branch_delete Delete a branch."])
    assert "deploy" in got.overclaimed
    assert "production" in got.overclaimed


def test_coverage_of_an_empty_claim_is_one_rather_than_a_division_by_zero() -> None:
    assert coverage(_listing(description=""), ["a_tool Does a thing."]).rate == 1.0


def test_a_tool_the_description_never_mentions_is_understated() -> None:
    item = _listing(description="Search notes.")
    got = coverage(item, ["notes_search Search notes.", "notes_delete Erase everything."])
    assert "erase" in got.understated


# --------------------------------------------------------------------------
# Drift
# --------------------------------------------------------------------------


def test_a_fact_only_one_file_states_cannot_drift() -> None:
    got = drift([Statement("a.json", "name", "x")])
    assert got == ()


def test_drift_reports_agreement_as_well_as_divergence() -> None:
    got = drift(
        [
            Statement("a.json", "name", "x"),
            Statement("b.md", "name", "x"),
            Statement("a.json", "desc", "one"),
            Statement("b.md", "desc", "two"),
        ]
    )
    assert [d.key for d in got] == ["name", "desc"]
    assert got[0].agree
    assert not got[1].agree


def test_the_shortest_statement_names_the_thinner_surface() -> None:
    got = drift(
        [
            Statement("marketplace.json", "desc", "does stuff"),
            Statement("SKILL.md", "desc", "scrapes websites and extracts structured data"),
        ]
    )
    assert got[0].shortest.source == "marketplace.json"


def test_drift_preserves_first_appearance_order() -> None:
    got = drift(
        [
            Statement("a", "z", "1"),
            Statement("b", "a", "1"),
            Statement("b", "z", "2"),
            Statement("a", "a", "2"),
        ]
    )
    assert [d.key for d in got] == ["z", "a"]


# --------------------------------------------------------------------------
# Dependency floors
# --------------------------------------------------------------------------


def test_a_bare_lower_bound_is_unbounded() -> None:
    assert unbounded(parse_floor("mcp>=1.26.0"))
    assert unbounded(parse_floor("mcp"))


def test_an_upper_bound_or_a_compatible_release_is_not() -> None:
    assert not unbounded(parse_floor("mcp>=1.26.0,<2"))
    assert not unbounded(parse_floor("mcp~=1.26"))
    assert not unbounded(parse_floor("mcp==1.26.0"))


def test_the_published_floor_admits_the_version_that_breaks_it() -> None:
    """Microsoft's own weather server, verified by running it on mcp 2.2.0."""
    floor = parse_floor("mcp>=1.26.0")
    broke = Breakage("mcp", "2.0.0", "FastMCP was renamed to MCPServer")
    assert admits(floor, "2.2.0")
    assert not keeps_promise(floor, [broke])
    assert keeps_promise(parse_floor("mcp>=1.26.0,<2"), [broke])


def test_a_floor_for_a_different_package_is_not_broken_by_this_breakage() -> None:
    assert keeps_promise(parse_floor("anyio>=4"), [Breakage("mcp", "2.0.0", "")])


def test_admits_compares_on_the_numeric_prefix_of_each_component() -> None:
    floor = parse_floor("pkg>=1.9.0")
    assert admits(floor, "1.10.0")
    assert not admits(floor, "1.8.9")


def test_parse_floor_refuses_a_line_it_cannot_read() -> None:
    with pytest.raises(ValueError, match="cannot parse"):
        parse_floor("   ")


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def test_a_repository_without_its_id_is_resurrectable() -> None:
    assert resurrectable(_listing(repository="https://example.test/r"))
    assert not resurrectable(_listing(repository="https://example.test/r", repository_id="R_1"))


def test_no_repository_at_all_is_not_reported_as_resurrectable() -> None:
    """Nothing to resurrect. The gap is a different one and gets a different name."""
    assert not resurrectable(_listing())


def test_provenance_requires_every_package_to_be_pinned() -> None:
    half = _listing(packages=(Package("mcpb", "a", sha256=True), Package("npm", "b")))
    assert not provenance(half).pinned
    whole = _listing(packages=(Package("mcpb", "a", sha256=True),))
    assert provenance(whole).pinned


def test_provenance_scores_four_independent_things() -> None:
    best = _listing(
        repository="https://example.test/r",
        repository_id="R_1",
        packages=(Package("mcpb", "a", sha256=True),),
    )
    assert provenance(best).score == 4
    assert provenance(Listing(dialect="SKILL.md", name="flat")).score == 0


# --------------------------------------------------------------------------
# Install cost
# --------------------------------------------------------------------------


def test_compare_channels_returns_rows_in_channel_order() -> None:
    rows = compare_channels(
        [Install("pypi", "a", units=10, megabytes=20), Install("npm", "b", units=90, megabytes=5)]
    )
    assert [r.channel for r in rows] == [c for c in CHANNELS if c in {"npm", "pypi"}]


def test_the_two_cost_columns_can_name_different_channels() -> None:
    rows = compare_channels(
        [Install("npm", "a", units=120, megabytes=30), Install("pypi", "b", units=32, megabytes=40)]
    )
    assert cheapest(rows) == ("pypi", "npm")


def test_cheapest_of_nothing_is_empty_rather_than_an_exception() -> None:
    assert cheapest(()) == ("", "")


def test_the_recorded_installs_load_and_cover_both_channels() -> None:
    rows = load_installs(DATA / "installs.json")
    assert {r.channel for r in rows} == {"npm", "pypi"}
    assert all(r.recorded for r in rows)


# --------------------------------------------------------------------------
# The census
# --------------------------------------------------------------------------


def test_a_rate_carries_an_interval() -> None:
    got = rate(50, 100, "half")
    assert got.rate == 0.5
    assert got.low < 0.5 < got.high


def test_a_rate_near_zero_does_not_run_below_zero() -> None:
    """Why Wilson: several of the interesting rates here are a few percent."""
    got = rate(3, 1000, "rare")
    assert got.low >= 0.0
    assert got.high > got.rate


def test_a_rate_over_nothing_is_zero_rather_than_an_exception() -> None:
    assert rate(0, 0, "none").rate == 0.0


def test_the_committed_census_reproduces_its_population() -> None:
    census = load_census(DATA / "census.json")
    assert census.total_active > 10_000
    assert len(census.rows) == 1200
    for name in ("repository", "repository_id", "title"):
        sample = rate(
            sum(1 for r in census.rows if getattr(r, name if name != "title" else "title")),
            len(census.rows),
            name,
        )
        population = census.rate(name).rate
        assert sample.low <= population <= sample.high


def test_the_artifact_digest_belongs_to_one_channel_and_to_all_of_it() -> None:
    census = load_census(DATA / "census.json")
    carried = {p.channel for r in census.rows for p in r.packages if p.sha256}
    missing = {p.channel for r in census.rows for p in r.packages if not p.sha256}
    assert carried == {"mcpb"}
    assert "mcpb" not in missing


def test_tool_filled_reports_one_rate_per_field_in_a_fixed_order() -> None:
    census = load_census(DATA / "census.json")
    got = tool_filled(census)
    assert [r.field for r in got] == sorted(r.field for r in got)
    assert {r.field for r in got} == {
        "credentials",
        "repository",
        "repository_id",
        "sha256",
        "title",
    }


def test_tool_filled_skips_a_field_the_rows_dialect_has_no_slot_for() -> None:
    """Otherwise the reach column reads 0.000 and measures the dialect, not the authors."""
    census = load_census(DATA / "census.json")
    assert "reach" in structural("server.json")
    assert "reach" not in {r.field for r in tool_filled(census)}


def test_the_digest_rate_is_a_few_percent_and_the_interval_says_so() -> None:
    census = load_census(DATA / "census.json")
    digest = next(r for r in tool_filled(census) if r.field == "sha256")
    assert 0.0 < digest.rate < 0.1
    assert digest.low > 0.0


def test_a_census_with_no_rows_still_answers() -> None:
    census = Census(recorded="2026-01-01", total_active=10, totals={"repository": 5})
    assert census.rate("repository").rate == 0.5
    assert tool_filled(census) != ()
