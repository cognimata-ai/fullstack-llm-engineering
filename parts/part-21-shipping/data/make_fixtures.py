#!/usr/bin/env python3
"""Build Part 21's fixtures, and refuse to write them if a property fails.

Four files come out of here.

``listings.json`` -- four named catalogues, flattened into
:class:`fsllm.manifest.Listing`. Three of them are read off published files and
one is authored, and every row says which. ``registry`` is eighteen real
entries from the official MCP registry; ``marketplace`` and
``marketplace-skill`` are the **same nine plugins** described twice, once by the
catalogue and once by the skill's own frontmatter, which is the drift
measurement; ``skills`` is seven real agent skills.

``needs.json`` -- fifty-five labelled requests in two declared layers.
``derived`` lifts its vocabulary from the listing's own description and is the
best case; ``authored`` says what a person would say. Reporting the blend of
those two is the mistake Part 13 recorded, so the file keeps them apart.

``installs.json`` -- what each package cost in a throwaway environment, on the
date recorded. Measured, not looked up.

``census.json`` and ``recorded.json`` are **recordings** of live services and
are refreshed only with ``--refresh``. The registry is not a file and this
cannot regenerate byte-identically; what it can do, and does on every run, is
check that the committed sample still reproduces the population's rates.

    python3 make_fixtures.py            # verify, then regenerate the derived files
    python3 make_fixtures.py --refresh  # re-read the registry and GitHub first
    python3 make_fixtures.py --check    # verify only, write nothing
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from fsllm.discover import (  # noqa: E402
    AlwaysAbstain,
    Catalogue,
    LexicalSelector,
    Need,
    ceiling,
    indistinguishable,
    score_selector,
)
from fsllm.manifest import (  # noqa: E402
    DIALECTS,
    SLOTS,
    Breakage,
    Install,
    Listing,
    Statement,
    admits,
    cheapest,
    compare_channels,
    drift,
    keeps_promise,
    load_census,
    parse_floor,
    universal_gap,
)

RECORDED = HERE / "recorded.json"
CENSUS = HERE / "census.json"
LISTINGS = HERE / "listings.json"
NEEDS = HERE / "needs.json"
INSTALLS = HERE / "installs.json"


# --------------------------------------------------------------------------
# Authored: the server this part ships, and what a consumer would ask for
# --------------------------------------------------------------------------

REPO_NOTES: dict[str, Any] = {
    "dialect": "server.json",
    "name": "io.github.cognimata/repo-notes",
    "description": "Search and write notes pinned to files and line ranges in a git repository.",
    "version": "0.1.0",
    "title": "Repo Notes",
    "repository": "https://github.com/cognimata/repo-notes",
    "repository_id": "R_kgDOExample",
    "licence": "Apache-2.0",
    "reach": [],
    "packages": [
        {
            "channel": "pypi",
            "identifier": "repo-notes-mcp",
            "version": "0.1.0",
            "transport": "stdio",
            "sha256": False,
            "env": [{"name": "REPO_NOTES_ROOT", "secret": False, "required": True}],
            "entrypoint": "repo-notes-mcp",
        },
        {
            "channel": "npm",
            "identifier": "@cognimata/repo-notes-mcp",
            "version": "0.1.0",
            "transport": "stdio",
            "sha256": False,
            "env": [{"name": "REPO_NOTES_ROOT", "secret": False, "required": True}],
            "entrypoint": "repo-notes-mcp",
        },
    ],
    "remotes": [],
    "source": "authored",
}
"""The worked example's own server, as it would be published.

Authored, and it is the only listing here that is. It exists so the part has one
listing whose tools are known exactly, which is what :func:`fsllm.manifest.coverage`
needs -- every other row in the file is a description with no tool list attached,
which is the finding rather than an oversight.
"""

REPO_NOTES_TOOLS: tuple[tuple[str, str], ...] = (
    ("notes_search", "Search notes by text, file path or line range."),
    ("notes_add", "Pin a note to a file and an inclusive line range."),
    ("notes_list", "List notes for one file, newest first."),
    ("notes_remove", "Delete a note by its identifier."),
)

# (id, catalogue, prompt, expect, layer, lexical)
NEED_ROWS: tuple[tuple[str, str, str, str, str, bool], ...] = (
    # ---- registry, derived: the description's own words, handed back ----
    (
        "r-d1",
        "registry",
        "kubernetes GKE AKS EKS RBAC audit logging",
        "io.github.apatilgtn/k8scortex-mcp",
        "derived",
        True,
    ),
    (
        "r-d2",
        "registry",
        "jira with scoped api tokens via atlassian",
        "io.github.deepwired/mcp-jira-scoped",
        "derived",
        True,
    ),
    (
        "r-d3",
        "registry",
        "read send and organize email on an imap mailbox",
        "com.anymailmcp/mail",
        "derived",
        True,
    ),
    (
        "r-d4",
        "registry",
        "extract structured json from pdfs images and docx",
        "io.github.ClicheFactory/clichefactory-mcp",
        "derived",
        True,
    ),
    (
        "r-d5",
        "registry",
        "build run and monitor browser automations",
        "com.puppetflow/mcp",
        "derived",
        True,
    ),
    (
        "r-d6",
        "registry",
        "docker host inspection ssh logs and file operations",
        "ai.dinglebear/synapse-rmcp",
        "derived",
        True,
    ),
    (
        "r-d7",
        "registry",
        "invoices expenses customers analytics tax estimates",
        "app.miniaccountant/mini-accountant",
        "derived",
        True,
    ),
    (
        "r-d8",
        "registry",
        "text to speech transcription and translation",
        "ai.kooma/kooma",
        "derived",
        True,
    ),
    # ---- registry, authored: what a person would actually type ----
    (
        "r-a1",
        "registry",
        "my pods keep restarting on the staging cluster, take a look",
        "io.github.apatilgtn/k8scortex-mcp",
        "authored",
        True,
    ),
    (
        "r-a2",
        "registry",
        "raise a ticket on the board for this bug",
        "io.github.deepwired/mcp-jira-scoped",
        "authored",
        True,
    ),
    (
        "r-a3",
        "registry",
        "clear the newsletters out of my inbox",
        "com.anymailmcp/mail",
        "authored",
        True,
    ),
    (
        "r-a4",
        "registry",
        "pull the line items off this scanned receipt",
        "io.github.ClicheFactory/clichefactory-mcp",
        "authored",
        False,
    ),
    (
        "r-a5",
        "registry",
        "fill in the signup form on that page for me",
        "com.puppetflow/mcp",
        "authored",
        False,
    ),
    (
        "r-a6",
        "registry",
        "tail the container logs on the box",
        "ai.dinglebear/synapse-rmcp",
        "authored",
        True,
    ),
    (
        "r-a7",
        "registry",
        "how much did we spend last quarter and what tax do we owe",
        "app.miniaccountant/mini-accountant",
        "authored",
        True,
    ),
    (
        "r-a8",
        "registry",
        "what did we decide about pricing, somebody said it in a channel",
        "io.github.BuilderIO/agent-native-brain",
        "authored",
        False,
    ),
    (
        "r-a9",
        "registry",
        "take a card payment for this order",
        "io.github.codespar/mcp-adyen",
        "authored",
        False,
    ),
    (
        "r-a10",
        "registry",
        "find me a track I can licence for the trailer",
        "io.ainsof/mcp",
        "authored",
        False,
    ),
    (
        "r-a11",
        "registry",
        "what is bitcoin doing today",
        "ai.saascloud/cryptopulse",
        "authored",
        False,
    ),
    (
        "r-a12",
        "registry",
        "which frequency carries the emergency broadcast round here",
        "com.dxtra/dxtra-radio",
        "authored",
        True,
    ),
    (
        "r-a13",
        "registry",
        "look up a published bicycle guide in the registry",
        "com.aiengineerprofessional/guide-registry",
        "authored",
        True,
    ),
    (
        "r-a14",
        "registry",
        "call the small public utility for autonomous clients",
        "io.github.sadri-dridi/util-019",
        "authored",
        True,
    ),
    # ---- registry, needs this catalogue does not serve ----
    ("r-u1", "registry", "convert this mov to a gif", "", "authored", True),
    ("r-u2", "registry", "book me a flight to lisbon", "", "authored", True),
    ("r-u3", "registry", "run terraform plan against our aws account", "", "authored", True),
    ("r-u4", "registry", "what is the weather forecast for tomorrow", "", "authored", True),
    ("r-u5", "registry", "generate a qr code for this url", "", "authored", True),
    # ---- marketplace, derived ----
    (
        "m-d1",
        "marketplace",
        "train or fine-tune language models using trl",
        "hugging-face-model-trainer",
        "derived",
        True,
    ),
    (
        "m-d2",
        "marketplace",
        "create and manage datasets on the hugging face hub",
        "hugging-face-datasets",
        "derived",
        True,
    ),
    (
        "m-d3",
        "marketplace",
        "add evaluation results to a model card",
        "hugging-face-evaluation",
        "derived",
        True,
    ),
    (
        "m-d4",
        "marketplace",
        "publish a research paper page and link it to models",
        "hugging-face-paper-publisher",
        "derived",
        True,
    ),
    # ---- marketplace, authored ----
    (
        "m-a1",
        "marketplace",
        "fine-tune a small model on preference pairs",
        "hugging-face-model-trainer",
        "authored",
        True,
    ),
    (
        "m-a2",
        "marketplace",
        "push my training set up so the team can pull it",
        "hugging-face-datasets",
        "authored",
        False,
    ),
    (
        "m-a3",
        "marketplace",
        "record the benchmark numbers next to the checkpoint",
        "hugging-face-evaluation",
        "authored",
        False,
    ),
    (
        "m-a4",
        "marketplace",
        "put our preprint up and claim authorship",
        "hugging-face-paper-publisher",
        "authored",
        False,
    ),
    (
        "m-a5",
        "marketplace",
        "download a checkpoint from the terminal",
        "hugging-face-cli",
        "authored",
        False,
    ),
    (
        "m-a6",
        "marketplace",
        "run this python script on their gpus",
        "hugging-face-jobs",
        "authored",
        True,
    ),
    (
        "m-a7",
        "marketplace",
        "chart the loss curve while it trains",
        "hugging-face-trackio",
        "authored",
        True,
    ),
    (
        "m-a8",
        "marketplace",
        "scrape the product pages off a website",
        "brightdata-web-mcp",
        "authored",
        True,
    ),
    (
        "m-a9",
        "marketplace",
        "write a small reusable script that calls the hub api",
        "hugging-face-tool-builder",
        "authored",
        True,
    ),
    ("m-u1", "marketplace", "deploy the model to sagemaker", "", "authored", True),
    ("m-u2", "marketplace", "annotate these images by hand", "", "authored", True),
    # ---- skills, derived ----
    (
        "s-d1",
        "skills",
        "reconstruct why code exists from local git history",
        "commit-archaeologist",
        "derived",
        True,
    ),
    (
        "s-d2",
        "skills",
        "check requirements.txt and pyproject.toml for dependency footguns",
        "dependency-doctor",
        "derived",
        True,
    ),
    (
        "s-d3",
        "skills",
        "analyze a git diff against a stated intent for scope creep",
        "scope-creep-detector",
        "derived",
        True,
    ),
    (
        "s-d4",
        "skills",
        "scan the machine for dead side projects and autopsy them",
        "project-graveyard",
        "derived",
        True,
    ),
    # ---- skills, authored ----
    (
        "s-a1",
        "skills",
        "why is this cache class here, who put it in and what for",
        "commit-archaeologist",
        "authored",
        True,
    ),
    (
        "s-a2",
        "skills",
        "is this pull request doing more than its title says",
        "scope-creep-detector",
        "authored",
        True,
    ),
    (
        "s-a3",
        "skills",
        "my pins look dodgy, take a look before I ship",
        "dependency-doctor",
        "authored",
        False,
    ),
    (
        "s-a4",
        "skills",
        "which of my half-finished repos is worth reviving",
        "project-graveyard",
        "authored",
        False,
    ),
    (
        "s-a5",
        "skills",
        "will anyone actually finish reading this draft",
        "first-reader",
        "authored",
        True,
    ),
    (
        "s-a6",
        "skills",
        "I dictated a long ramble, read it back before you touch anything",
        "thinking-out-loud",
        "authored",
        True,
    ),
    (
        "s-a7",
        "skills",
        "this is too big for one pass, spread it over cheap workers",
        "advisor-orchestrator-worker",
        "authored",
        True,
    ),
    ("s-u1", "skills", "rename every variable in this file", "", "authored", True),
    ("s-u2", "skills", "write me a commit message", "", "authored", True),
)

# Measured on 2026-09-11 by installing each into an empty environment and
# counting what landed. `units` is distributions on disk -- wheels for PyPI,
# packages for npm -- and `megabytes` is the tree those distributions occupy.
INSTALL_ROWS: tuple[dict[str, Any], ...] = (
    {
        "channel": "npm",
        "identifier": "@modelcontextprotocol/sdk",
        "version": "1.30.0",
        "units": 97,
        "megabytes": 29,
        "entrypoint": "",
    },
    {
        "channel": "npm",
        "identifier": "@modelcontextprotocol/server-everything",
        "version": "2026.8.31",
        "units": 123,
        "megabytes": 31,
        "entrypoint": "mcp-server-everything",
    },
    {
        "channel": "npm",
        "identifier": "@modelcontextprotocol/server-memory",
        "version": "2026.8.31",
        "units": 111,
        "megabytes": 29,
        "entrypoint": "mcp-server-memory",
    },
    {
        "channel": "npm",
        "identifier": "@modelcontextprotocol/server-filesystem",
        "version": "2026.8.31",
        "units": 135,
        "megabytes": 36,
        "entrypoint": "mcp-server-filesystem",
    },
    {
        "channel": "npm",
        "identifier": "@modelcontextprotocol/server-sequential-thinking",
        "version": "2026.8.31",
        "units": 129,
        "megabytes": 30,
        "entrypoint": "mcp-server-sequential-thinking",
    },
    {
        "channel": "pypi",
        "identifier": "mcp",
        "version": "2.2.0",
        "units": 28,
        "megabytes": 32,
        "entrypoint": "",
    },
    {
        "channel": "pypi",
        "identifier": "mcp-server-fetch",
        "version": "2026.8.18",
        "units": 43,
        "megabytes": 50,
        "entrypoint": "mcp-server-fetch",
    },
    {
        "channel": "pypi",
        "identifier": "mcp-server-time",
        "version": "2026.8.18",
        "units": 32,
        "megabytes": 35,
        "entrypoint": "mcp-server-time",
    },
    {
        "channel": "pypi",
        "identifier": "mcp-server-git",
        "version": "2026.8.18",
        "units": 33,
        "megabytes": 33,
        "entrypoint": "mcp-server-git",
    },
)


# --------------------------------------------------------------------------
# Deriving the catalogues
# --------------------------------------------------------------------------


def build_catalogues(rec: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Turn the raw recording into four named catalogues of listings."""
    registry = [dict(row) for row in rec["registry_rows"]]
    registry.append(dict(REPO_NOTES))

    marketplace = [
        {
            "dialect": "marketplace.json",
            "name": entry["name"],
            "description": entry["description"],
            "version": rec["marketplace"]["metadata"].get("version", ""),
            "title": "",
            "repository": "",
            "repository_id": "",
            "licence": "",
            "reach": [],
            "packages": [],
            "remotes": [],
            "source": "derived",
        }
        for entry in rec["marketplace"]["plugins"]
    ]

    by_name = {row["name"]: row for row in rec["hf_skills"]}
    marketplace_skill = [
        {
            "dialect": "SKILL.md",
            "name": entry["name"],
            "description": by_name[entry["name"]]["description"],
            "version": "",
            "title": "",
            "repository": "",
            "repository_id": "",
            "licence": by_name[entry["name"]]["license"],
            "reach": [],
            "packages": [],
            "remotes": [],
            "source": "derived",
        }
        for entry in rec["marketplace"]["plugins"]
    ]

    skills = [
        {
            "dialect": "SKILL.md",
            "name": row["name"],
            "description": row["description"],
            "version": "",
            "title": "",
            "repository": "",
            "repository_id": "",
            "licence": row["license"],
            "reach": [],
            "packages": [],
            "remotes": [],
            "source": "derived",
        }
        for row in rec["sab_skills"]
        if row["has_skill_md"]
    ]

    return {
        "registry": registry,
        "marketplace": marketplace,
        "marketplace-skill": marketplace_skill,
        "skills": skills,
    }


def drift_statements(rec: dict[str, Any]) -> list[Statement]:
    """Every fact the two hugging-face surfaces both state, as statements."""
    by_name = {row["name"]: row for row in rec["hf_skills"]}
    out: list[Statement] = []
    for entry in rec["marketplace"]["plugins"]:
        name = entry["name"]
        out.append(Statement("marketplace.json", f"{name}:description", entry["description"]))
        out.append(Statement("SKILL.md", f"{name}:description", by_name[name]["description"]))
        out.append(Statement("marketplace.json", f"{name}:name", name))
        out.append(Statement("SKILL.md", f"{name}:name", by_name[name]["skill_name"]))
    return out


# --------------------------------------------------------------------------
# Properties. Nothing is written until all of these hold.
# --------------------------------------------------------------------------


def _wilson(count: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = count / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def verify(rec: dict[str, Any], books: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Check every property this part's claims rest on. Returns the report lines."""
    lines: list[str] = []

    def ok(label: str, condition: bool, detail: str = "") -> None:
        lines.append(
            f"{'PASS' if condition else 'FAIL'}  {label}" + (f" -- {detail}" if detail else "")
        )
        if not condition:
            raise AssertionError(f"{label}: {detail}")

    # 1 -- the dialect table is complete and its keys are the dialects.
    ok("every dialect has a slot table", set(SLOTS) == set(DIALECTS), f"{sorted(SLOTS)}")

    # 2 -- the headline structural claim.
    gap = universal_gap()
    ok("no dialect has a slot for the interface", "interface" in gap, f"universal gap {gap}")

    # 3 -- every listing loads, and declares a source.
    listings = {name: [Listing.from_json(row) for row in rows] for name, rows in books.items()}
    ok(
        "every listing declares a source",
        all(item.source in ("derived", "authored") for rows in listings.values() for item in rows),
    )

    # 4 -- the drift fixture actually drifts.
    diverging = [d for d in drift(drift_statements(rec)) if not d.agree]
    described = [d for d in diverging if d.key.endswith(":description")]
    ok(
        "the two hugging-face surfaces disagree",
        len(described) >= 5,
        f"{len(described)} of 9 descriptions diverge",
    )

    # 5 -- and the catalogue copy is the thinner one.
    shorter = sum(1 for d in described if d.shortest.source == "marketplace.json")
    ok(
        "the catalogue copy is usually the shorter one",
        shorter > len(described) / 2,
        f"{shorter} of {len(described)}",
    )

    # 6 -- the committed sample reproduces the population's rates.
    census = load_census(CENSUS)
    rows = census.rows
    checks = {
        "repository": sum(1 for r in rows if r.repository),
        "repository_id": sum(1 for r in rows if r.repository_id),
        "title": sum(1 for r in rows if r.title),
        "has_packages": sum(1 for r in rows if r.packages),
        "has_remotes": sum(1 for r in rows if r.remotes),
    }
    for name, count in sorted(checks.items()):
        low, high = _wilson(count, len(rows))
        population = census.totals[name] / census.total_active
        ok(
            f"sample reproduces population rate for {name}",
            low <= population <= high,
            f"population {population:.4f} in [{low:.4f}, {high:.4f}]",
        )

    # 7 -- fileSha256 belongs to one channel and to all of it.
    with_sha = {p.channel for r in rows for p in r.packages if p.sha256}
    without = {p.channel for r in rows for p in r.packages if not p.sha256}
    ok(
        "the artifact digest is a property of one channel",
        with_sha == {"mcpb"} and "mcpb" not in without,
        f"carried by {sorted(with_sha)}, missing from {sorted(without)}",
    )

    # 8 -- the needs set has the shape every claim about it assumes.
    needs = [Need(i, p, e, c, layer, lex) for i, c, p, e, layer, lex in NEED_ROWS]
    layers = {n.layer for n in needs}
    ok("needs come in two declared layers", layers == {"derived", "authored"}, f"{sorted(layers)}")
    ok("needs include ones the catalogue cannot serve", any(not n.expect for n in needs))
    ok("needs include ones no vocabulary can settle", any(not n.lexical for n in needs))

    # 9 -- every label names a listing that exists.
    for name, rows_ in listings.items():
        have = {item.name for item in rows_}
        mine = [n for n in needs if n.catalogue == name]
        unknown = sorted({n.expect for n in mine if n.expect and n.expect not in have})
        ok(f"every {name} label names a listing", not unknown, f"unknown: {unknown}")

    # 10 -- the fixture is not trivial: the lexical selector gets things wrong.
    registry = Catalogue(tuple(listings["registry"]))
    registry_needs = [n for n in needs if n.catalogue == "registry"]
    score = score_selector(LexicalSelector(), registry_needs, registry, lexical_only=True)
    ok(
        "the lexical selector is not perfect on the registry",
        score.accuracy < 1.0,
        f"accuracy {score.accuracy:.3f}, miss {score.miss_rate:.3f}, wrong {score.wrong_rate:.3f}",
    )
    constant = score_selector(AlwaysAbstain(), registry_needs, registry, lexical_only=True)
    ok(
        "and it beats the constant that abstains",
        score.accuracy > constant.accuracy,
        f"{score.accuracy:.3f} against {constant.accuracy:.3f}",
    )

    # 11 -- the catalogue contains a tie, so the ceiling is below 1.
    tied = indistinguishable(registry)
    top = ceiling(registry, registry_needs)
    ok(
        "the registry catalogue has listings nothing can separate",
        bool(tied) and top.ceiling < 1.0,
        f"{len(tied)} tied groups, ceiling {top.ceiling:.3f}",
    )

    # 12 -- the dependency floor admits the version that breaks the package.
    weather = rec["weather_mcp"]
    floor = parse_floor(weather["dependencies"][0])
    breakage = Breakage(
        weather["breakage"]["package"],
        weather["breakage"]["version"],
        weather["breakage"]["symptom"],
    )
    ok(
        "the published floor admits the version that breaks it",
        admits(floor, breakage.version) and not keeps_promise(floor, [breakage]),
        f"{floor.package}{floor.specifier} admits {breakage.version}",
    )
    bounded = parse_floor("mcp>=1.26.0,<2")
    ok(
        "and a bounded floor would not have",
        keeps_promise(bounded, [breakage]),
        f"{bounded.package}{bounded.specifier}",
    )

    # 13 -- the two cost columns disagree about which channel is cheaper.
    rows_i = [Install.from_json(dict(row, recorded=rec["recorded"])) for row in INSTALL_ROWS]
    by_units, by_bytes = cheapest(compare_channels(rows_i))
    ok(
        "units and megabytes name different channels",
        by_units != by_bytes,
        f"cheapest by units {by_units}, by megabytes {by_bytes}",
    )

    return lines


# --------------------------------------------------------------------------


def write(books: dict[str, list[dict[str, Any]]], rec: dict[str, Any]) -> None:
    LISTINGS.write_text(
        json.dumps(
            {
                "note": (
                    "Four catalogues. `marketplace` and `marketplace-skill` describe the "
                    "same nine plugins from two surfaces, which is the drift measurement. "
                    "Every row declares its source; exactly one is authored."
                ),
                "recorded": rec["recorded"],
                "catalogues": books,
            },
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    NEEDS.write_text(
        json.dumps(
            {
                "note": (
                    "Labelled requests, authored for this part. `derived` lifts vocabulary "
                    "from the listing's own description and is the best case; `authored` is "
                    "what a person would say. `lexical: false` marks a need no vocabulary "
                    "overlap could settle."
                ),
                "needs": [
                    Need(i, p, e, c, layer, lex).to_json() for i, c, p, e, layer, lex in NEED_ROWS
                ],
            },
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    INSTALLS.write_text(
        json.dumps(
            {
                "note": (
                    "Measured by installing each package into an empty environment and "
                    "counting what landed. A size is a claim about a date."
                ),
                "installs": [dict(row, recorded=rec["recorded"]) for row in INSTALL_ROWS],
            },
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------
# Re-recording. Network, and therefore not the default path.
# --------------------------------------------------------------------------

REGISTRY_API = "https://registry.modelcontextprotocol.io/v0/servers"
RAW = "https://raw.githubusercontent.com"


def _get(url: str) -> Any:
    import urllib.request

    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def _text(url: str) -> str:
    import urllib.request

    with urllib.request.urlopen(url, timeout=60) as response:
        body: bytes = response.read()
    return body.decode("utf-8")


def _frontmatter(text: str) -> dict[str, Any]:
    import re

    match = re.search(r"^---\n(.*?)\n---", text, re.S)
    block = match.group(1) if match else ""
    keys = re.findall(r"^([a-zA-Z-]+):", block, re.M)

    def field(name: str) -> str:
        found = re.search(rf"^{name}:\s*(?:>-\s*\n)?((?:.|\n)*?)(?=\n[a-zA-Z-]+:|\Z)", block, re.M)
        return " ".join((found.group(1) if found else "").split()).strip("\"' ")

    return {
        "keys": keys,
        "name": field("name"),
        "description": field("description"),
        "license": field("license"),
    }


def refresh() -> None:
    """Re-read both live services and rewrite ``recorded.json`` and ``census.json``.

    Kept behind a flag because it is a network operation whose result changes
    every day: the registry is a service, not a file. Everything downstream of
    the recording regenerates byte-identically without it, which is the
    property that matters -- the recording carries its own date and the default
    run checks that the sample it committed still reproduces the population.
    """
    import collections
    import datetime

    print(f"reading {REGISTRY_API} ...", flush=True)
    rows: list[dict[str, Any]] = []
    cursor = ""
    while True:
        url = f"{REGISTRY_API}?limit=100&version=latest" + (f"&cursor={cursor}" if cursor else "")
        page = _get(url)
        got = page.get("servers", [])
        rows.extend(got)
        cursor = page.get("metadata", {}).get("nextCursor", "")
        if not cursor or not got:
            break
    key = "io.modelcontextprotocol.registry/official"
    active = sorted(
        (
            r["server"]
            for r in rows
            if (r.get("_meta", {}).get(key, {}) or {}).get("status") == "active"
        ),
        key=lambda s: str(s["name"]),
    )
    print(f"  {len(rows)} listed, {len(active)} active", flush=True)

    def reduce(server: dict[str, Any]) -> dict[str, Any]:
        return {
            "dialect": "server.json",
            "name": server["name"],
            "description": server.get("description", ""),
            "version": server.get("version", ""),
            "title": server.get("title", ""),
            "repository": (server.get("repository") or {}).get("url", ""),
            "repository_id": (server.get("repository") or {}).get("id", ""),
            "licence": "",
            "reach": [],
            "packages": [
                {
                    "channel": pkg.get("registryType", ""),
                    "identifier": pkg.get("identifier", ""),
                    "version": pkg.get("version", ""),
                    "transport": (pkg.get("transport") or {}).get("type", ""),
                    "sha256": bool(pkg.get("fileSha256")),
                    "env": [
                        {
                            "name": e.get("name", ""),
                            "secret": bool(e.get("isSecret")),
                            "required": bool(e.get("isRequired")),
                        }
                        for e in (pkg.get("environmentVariables") or [])
                    ],
                    "entrypoint": "",
                }
                for pkg in server.get("packages") or []
            ],
            "remotes": [r.get("type", "") for r in server.get("remotes") or []],
            "source": "derived",
        }

    totals: collections.Counter[str] = collections.Counter()
    kinds: collections.Counter[str] = collections.Counter()
    ptr: collections.Counter[str] = collections.Counter()
    rtr: collections.Counter[str] = collections.Counter()
    seen: collections.Counter[str] = collections.Counter()
    for server in active:
        totals["servers"] += 1
        for name, present in (
            ("title", server.get("title")),
            ("repository", server.get("repository")),
            ("repository_id", (server.get("repository") or {}).get("id")),
            ("website", server.get("websiteUrl")),
            ("icons", server.get("icons")),
            ("has_packages", server.get("packages")),
            ("has_remotes", server.get("remotes")),
        ):
            if present:
                totals[name] += 1
        if not server.get("packages") and not server.get("remotes"):
            totals["unusable"] += 1
        text = server.get("description", "")
        totals["description_chars"] += len(text)
        if len(text) >= 100:
            totals["description_at_cap"] += 1
        seen[" ".join(text.lower().split())] += 1
        for pkg in server.get("packages") or []:
            totals["packages"] += 1
            kinds[pkg.get("registryType", "")] += 1
            if pkg.get("fileSha256"):
                totals["sha256"] += 1
            env = pkg.get("environmentVariables") or []
            if env:
                totals["credentials"] += 1
            if any(e.get("isSecret") for e in env):
                totals["secrets"] += 1
            ptr[(pkg.get("transport") or {}).get("type", "")] += 1
        for remote in server.get("remotes") or []:
            rtr[remote.get("type", "")] += 1
    totals["shared_description"] = sum(v for v in seen.values() if v > 1)
    totals["distinct_descriptions"] = len(seen)

    stride = max(1, len(active) // 1200)
    sample = [reduce(active[i]) for i in range(0, len(active), stride)][:1200]
    today = datetime.date.today().isoformat()
    CENSUS.write_text(
        json.dumps(
            {
                "recorded": today,
                "registry": f"{REGISTRY_API}?version=latest",
                "schema": (
                    "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
                ),
                "note": (
                    "A dated recording of a live service. `totals` are counted over every "
                    "active server; `rows` is a deterministic stride sample, committed so "
                    "the rates can be recomputed."
                ),
                "total_listed": len(rows),
                "total_active": len(active),
                "stride": stride,
                "totals": dict(sorted(totals.items())),
                "registry_types": dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
                "package_transports": dict(sorted(ptr.items(), key=lambda kv: -kv[1])),
                "remote_transports": dict(sorted(rtr.items(), key=lambda kv: -kv[1])),
                "rows": sample,
            },
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"  wrote {CENSUS.name}: {len(sample)} of {len(active)} at stride {stride}", flush=True)

    rec = json.loads(RECORDED.read_text(encoding="utf-8"))
    by_name = {row["name"]: row for row in sample}
    kept = [by_name[row["name"]] for row in rec["registry_rows"] if row["name"] in by_name]
    if len(kept) == len(rec["registry_rows"]):
        rec["registry_rows"] = kept
    else:
        missing = {r["name"] for r in rec["registry_rows"]} - set(by_name)
        print(
            f"  WARNING: {len(missing)} catalogue rows no longer in the sample: {sorted(missing)}"
        )

    hub = f"{RAW}/patchy631/ai-engineering-hub/main/hugging-face-skills"
    market = json.loads(_text(f"{hub}/.claude-plugin/marketplace.json"))
    rec["marketplace"] = {
        "name": market["name"],
        "metadata": market["metadata"],
        "plugins": [
            {"name": p["name"], "source": p["source"], "description": p["description"]}
            for p in market["plugins"]
        ],
    }
    rec["plugin_json"] = json.loads(_text(f"{hub}/.claude-plugin/plugin.json"))
    rec["hf_skills"] = []
    for entry in rec["marketplace"]["plugins"]:
        front = _frontmatter(_text(f"{hub}/skills/{entry['name']}/SKILL.md"))
        rec["hf_skills"].append(
            {
                "name": entry["name"],
                "skill_name": front["name"],
                "description": front["description"],
                "keys": front["keys"],
                "license": front["license"],
            }
        )

    apps = f"{RAW}/Shubhamsaboo/awesome-llm-apps/main/agent_skills"
    fresh: list[dict[str, Any]] = []
    for name in rec["sab_catalogue"]:
        try:
            front = _frontmatter(_text(f"{apps}/{name}/SKILL.md"))
        except Exception:
            fresh.append(
                {
                    "name": name,
                    "skill_name": "",
                    "description": "",
                    "keys": [],
                    "license": "",
                    "has_skill_md": False,
                }
            )
            continue
        fresh.append(
            {
                "name": name,
                "skill_name": front["name"],
                "description": front["description"],
                "keys": front["keys"],
                "license": front["license"],
                "has_skill_md": True,
            }
        )
    rec["sab_skills"] = fresh
    rec["recorded"] = today
    RECORDED.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {RECORDED.name}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify only, write nothing")
    parser.add_argument("--refresh", action="store_true", help="re-read the live services first")
    args = parser.parse_args()

    if args.refresh:
        refresh()

    rec = json.loads(RECORDED.read_text(encoding="utf-8"))
    books = build_catalogues(rec)
    for line in verify(rec, books):
        print(line)
    if args.check:
        print("\nchecked only; nothing written")
        return 0
    write(books, rec)
    print(f"\nwrote {LISTINGS.name}, {NEEDS.name}, {INSTALLS.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
