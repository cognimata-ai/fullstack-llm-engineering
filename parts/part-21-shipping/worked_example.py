"""Ship one server, then measure the surface everybody else has to choose it from.

Seven sections, all offline, no model:

1. **The gap.** Four manifest dialects, and what each has no slot for.
2. **The cap.** How much room each gives the one field that carries capability,
   and what that costs as a prompt.
3. **Declared against served.** What this part's own server claims, against the
   four tools it actually has.
4. **Drift.** Nine plugins described twice -- and the two copies route
   differently.
5. **Selection is a classifier.** Both error rates, two constants, a kappa and a
   ceiling the catalogue computes for itself.
6. **The floor.** A published dependency range that admits the release which
   breaks the package, demonstrated on a real one.
7. **The bill.** What each distribution channel costs, measured.

Run it and read what it prints. Two of this part's findings were found that way
and not by the suite.
"""

from __future__ import annotations

import json
from pathlib import Path

from fsllm.discover import (
    AlwaysAbstain,
    AlwaysPopular,
    Catalogue,
    KeywordSelector,
    LexicalSelector,
    Oracle,
    Selector,
    budget,
    ceiling,
    indistinguishable,
    load_needs,
    score_selector,
)
from fsllm.manifest import (
    DESCRIPTION_CAP,
    DIALECTS,
    Breakage,
    Statement,
    admits,
    cheapest,
    compare_channels,
    coverage,
    drift,
    keeps_promise,
    load_census,
    load_installs,
    load_listings,
    parse_floor,
    provenance,
    resurrectable,
    slots,
    structural,
    tool_filled,
    unbounded,
    universal_gap,
)

DATA = Path(__file__).resolve().parent / "data"

# The four tools this part's own server serves. The only listing in the whole
# fixture whose interface is known, because no manifest dialect has a slot for
# one -- which is the finding, not an oversight.
REPO_NOTES_TOOLS = (
    "notes_search Search notes by text, file path or line range.",
    "notes_add Pin a note to a file and an inclusive line range.",
    "notes_list List notes for one file, newest first.",
    "notes_remove Delete a note by its identifier.",
)


def rule(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


def the_gap() -> None:
    rule("1. What four manifest dialects have no slot for")
    print(f"{'dialect':18s} {'slots':>5s}  missing")
    for dialect in DIALECTS:
        print(f"{dialect:18s} {len(slots(dialect)):>3d}/10  {', '.join(structural(dialect))}")
    print(f"\nNo dialect has a slot for: {', '.join(universal_gap())}")
    print(
        "The interface is the field Part 20 spent a part measuring, and the one\n"
        "nobody publishes. `cost` is the other: not one of the four says what\n"
        "installing it will drag in."
    )


def the_cap() -> None:
    rule("2. How much room the capability field gets")
    census = load_census(DATA / "census.json")
    raw = json.loads((DATA / "census.json").read_text(encoding="utf-8"))
    mean = raw["totals"]["description_chars"] / census.total_active
    print(f"{'dialect':18s} {'cap':>6s}   measured")
    for dialect in DIALECTS:
        cap = DESCRIPTION_CAP[dialect]
        shown = "none" if cap is None else str(cap)
        print(f"{dialect:18s} {shown:>6s}", end="   ")
        if dialect == "server.json":
            print(f"mean {mean:.1f} chars over {census.total_active:,} active servers")
        elif dialect == "plugin.json":
            recorded = json.loads((DATA / "recorded.json").read_text(encoding="utf-8"))
            one = recorded["plugin_json"]["description"]
            print(f"{len(one)} chars, on the one real plugin.json in the fixture")
        else:
            rows = load_listings(
                DATA / "listings.json",
                catalogue="skills" if dialect == "SKILL.md" else "marketplace",
            )
            lengths = [len(r.description) for r in rows]
            print(f"mean {sum(lengths) / len(lengths):.1f} chars over {len(rows)} listings")
    whole = census.total_active * mean / 4
    print(f"\nThe cap is a prompt budget: {census.total_active:,} x {mean:.0f} chars is about")
    print(f"{whole:,.0f} tokens of description, before a single tool schema. Nobody puts")
    print("that in a prompt, so discovery at registry scale is retrieval -- over")
    print("documents shorter than any chunk Parts 07 to 11 measured.")

    registry = Catalogue(load_listings(DATA / "listings.json", catalogue="registry"))
    print(f"\nThis part's working catalogue: {budget(registry).describe()}")


def declared_against_served() -> None:
    rule("3. What our own server claims, against what it serves")
    listings = load_listings(DATA / "listings.json", catalogue="registry")
    ours = next(item for item in listings if item.source == "authored")
    print(f"{ours.name} v{ours.version}")
    print(f'  description ({len(ours.description)} chars): "{ours.description}"')
    print(f"  populated decision fields: {', '.join(ours.populated)}")
    got = coverage(ours, REPO_NOTES_TOOLS)
    print(f"\n  {got.describe()}")
    print(f"  claimed and served : {', '.join(got.matched)}")
    print(f"  claimed, not served: {', '.join(got.overclaimed)}")
    print(
        "\n  `write` is the one to read twice. The description says write; the tool\n"
        "  is called notes_add. Nothing is wrong and nothing is missing -- the two\n"
        "  surfaces simply chose different verbs, and the description is the only\n"
        "  bridge a consumer gets. `git` and `repository` are context rather than\n"
        "  capability, which is this lexical check's domain of validity, stated."
    )
    thin = coverage(ours, REPO_NOTES_TOOLS[:1])
    print(f"\n  drop three tools and nothing else changes: {thin.describe()}")
    print("  Part 17's `losses` cannot produce that row: it subtracts a derived")
    print("  contract from an authored one, and a manifest has no parameters to")
    print("  subtract. A manifest can *assert*. That is why `coverage` exists.")


def the_drift() -> None:
    rule("4. Nine plugins, described twice, by two people who never met")
    recorded = json.loads((DATA / "recorded.json").read_text(encoding="utf-8"))
    by_name = {row["name"]: row for row in recorded["hf_skills"]}
    statements: list[Statement] = []
    for entry in recorded["marketplace"]["plugins"]:
        statements.append(
            Statement("marketplace.json", f"{entry['name']}:description", entry["description"])
        )
        statements.append(
            Statement(
                "SKILL.md", f"{entry['name']}:description", by_name[entry["name"]]["description"]
            )
        )
    facts = drift(statements)
    diverging = [fact for fact in facts if not fact.agree]
    thinner = sum(1 for fact in diverging if fact.shortest.source == "marketplace.json")
    print(f"{len(facts)} descriptions stated in two files; {len(diverging)} disagree.")
    print(f"In {thinner} of {len(diverging)}, the copy the catalogue shows is the shorter one.")
    worst = min(diverging, key=lambda f: len(f.shortest.value))
    name = worst.key.split(":")[0]
    print(f"\nThe thinnest, {name}:")
    for statement in worst.statements:
        print(f'  {statement.source:18s} ({len(statement.value):3d}) "{statement.value[:96]}"')


def selection_is_a_classifier() -> None:
    rule("5. Selection is a classifier, and the catalogue sets its ceiling")
    needs = load_needs(DATA / "needs.json")
    selectors: tuple[Selector, ...] = (
        LexicalSelector(),
        KeywordSelector(),
        AlwaysAbstain(),
        AlwaysPopular(),
        Oracle(),
    )
    for name in ("registry", "marketplace", "skills"):
        catalogue = Catalogue(load_listings(DATA / "listings.json", catalogue=name))
        mine = [need for need in needs if need.catalogue == name]
        scored = [need for need in mine if need.lexical]
        print(f"\n-- {name}: {len(catalogue)} listings, {len(scored)} scorable needs")
        print(f"   {ceiling(catalogue, scored).describe()}")
        for selector in selectors:
            print(f"   {score_selector(selector, mine, catalogue, lexical_only=True).describe()}")
        for layer in ("derived", "authored"):
            subset = [need for need in mine if need.layer == layer]
            row = score_selector(LexicalSelector(), subset, catalogue, lexical_only=True)
            print(f"     lexical on {layer:9s} acc {row.accuracy:.3f} over {row.cases} needs")

    registry = Catalogue(load_listings(DATA / "listings.json", catalogue="registry"))
    print("\nThe derived layer is the description's own words handed back, and it")
    print("scores 1.000 everywhere. The authored layer is what a person says. Report")
    print("the blend and you have published a number about neither.")
    tied = indistinguishable(registry)
    print(f"\nListings nothing reading a description can separate: {len(tied)} groups")
    for group in tied:
        print(f"   {' == '.join(group)}")

    print("\nAnd the same nine plugins, from the two surfaces that describe them:")
    shared = [need for need in needs if need.catalogue == "marketplace"]
    for name in ("marketplace", "marketplace-skill"):
        catalogue = Catalogue(load_listings(DATA / "listings.json", catalogue=name))
        chars = sum(len(item.description) for item in catalogue.listings)
        row = score_selector(LexicalSelector(), shared, catalogue, lexical_only=True)
        print(f"   {name:18s} {chars:5d} chars  {row.describe()}")
    print("   Identical accuracy. One sends a need to the wrong plugin, the other")
    print("   sends two nowhere. A single rate calls them equivalent.")


def the_floor() -> None:
    rule("6. A published dependency range that admits the release that breaks it")
    recorded = json.loads((DATA / "recorded.json").read_text(encoding="utf-8"))
    weather = recorded["weather_mcp"]
    broke = Breakage(
        weather["breakage"]["package"],
        weather["breakage"]["version"],
        weather["breakage"]["symptom"],
    )
    print(f"{weather['pyproject_name']} declares: dependencies = {weather['dependencies']}")
    print(f"and its code opens with: {weather['import_line']}")
    print(f"\n{broke.package} {broke.version} onwards: {broke.symptom}")
    print(f"verified {weather['breakage']['verified_at']}\n")
    print(f"{'specifier':22s} {'unbounded':>9s}  {'admits 2.2.0':>12s}  keeps its promise")
    for spec in (
        weather["dependencies"][0],
        "mcp>=1.26.0,<2",
        "mcp~=1.26",
        "mcp==1.26.0",
        "mcp",
    ):
        floor = parse_floor(spec)
        print(
            f"{spec:22s} {unbounded(floor)!s:>9s}  {admits(floor, '2.2.0')!s:>12s}  "
            f"{keeps_promise(floor, [broke])}"
        )
    print("\nA lock file does not save you: a library publishes a range, and the range")
    print("is what the next consumer resolves against. The author's own environment")
    print("resolved to something older months ago and still works.")


def the_bill() -> None:
    rule("7. What each channel costs, and what the registry actually uses")
    installs = load_installs(DATA / "installs.json")
    print(f"{'channel':8s} {'n':>3s}  {'median units':>12s}  {'median MB':>9s}")
    for row in compare_channels(installs):
        print(
            f"{row.channel:8s} {row.packages:>3d}  {row.median_units:>12.1f}  "
            f"{row.median_megabytes:>9.1f}"
        )
    by_units, by_bytes = cheapest(compare_channels(installs))
    print(f"\ncheapest by units: {by_units}    cheapest by megabytes: {by_bytes}")
    print("Two columns, two answers. Whichever your cost model counts is the one")
    print("your decision rule sorts on -- Part 08's centroid pass, one layer out.")

    census = load_census(DATA / "census.json")
    raw = json.loads((DATA / "census.json").read_text(encoding="utf-8"))
    kinds = raw["registry_types"]
    total = sum(kinds.values())
    print(f"\nWhat {census.total_active:,} published servers actually distribute through:")
    for channel, count in kinds.items():
        print(f"  {channel:7s} {count:6,d}  {count / total:.1%}")

    print("\nAnd which fields get filled (only ones server.json has a slot for):")
    for row in tool_filled(census):
        print(f"  {row.describe()}")
    skills = load_listings(DATA / "listings.json", catalogue="skills")
    using = sum(1 for item in skills if item.reach)
    print("\nSKILL.md is the one dialect with a slot for reach (`allowed-tools`).")
    print(f"{using} of {len(skills)} real skills fill it.")
    listings = load_listings(DATA / "listings.json", catalogue="registry")
    exposed = [item for item in listings if resurrectable(item)]
    print(f"\n{len(exposed)} of {len(listings)} listings link a repository with no immutable id.")
    best = max(listings, key=lambda item: provenance(item).score)
    print(f"The best-evidenced listing here is {best.name} at {provenance(best).score}/4.")


def main() -> None:
    the_gap()
    the_cap()
    declared_against_served()
    the_drift()
    selection_is_a_classifier()
    the_floor()
    the_bill()
    print(
        "\n" + "=" * 74 + "\nPart 20 measured three boundaries, all of them after the install."
        "\nThis is the one before it, and it is a hundred characters wide.\n" + "=" * 74
    )


if __name__ == "__main__":
    main()
