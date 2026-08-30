"""Ingestion: messy sources to clean text.

The front door for Stage 2. Everything downstream -- chunking in Part 07,
embeddings and retrieval in Parts 08 and 09, citations in Part 31 -- eats what
this produces, so what it produces has to be honest about how good it is.

    >>> from fsllm.ingest import ingest
    >>> doc = ingest("report.pdf")                     # doctest: +SKIP
    >>> doc.ok, doc.extractor, doc.pages, doc.cost_usd # doctest: +SKIP

Three ideas, and the third is the one nothing in the audited pool has:

* a **router** that picks the extractor from the bytes rather than the file
  extension,
* a **ladder** that starts with the free rung and climbs only when it must,
* a **quality gate** that decides when it must -- because an extractor cannot
  judge its own output, and the two failures that matter most are invisible in
  the text it returns.

``import fsllm.ingest`` costs nothing: the whole package is the standard
library. The rung that wants a layout model imports it lazily and reports itself
unavailable until it is installed, the same way neither provider SDK is imported
until its path is selected.
"""

from __future__ import annotations

from fsllm.ingest.ladder import (
    LAYOUT_FIXES,
    OCR_FIXES,
    VLM_PAGE_USD,
    Attempt,
    Economics,
    LadderRun,
    Rung,
    docling_available,
    docling_rung,
    earns_its_keep,
    recorded_ocr,
    run_ladder,
    transcriber_ocr,
)
from fsllm.ingest.quality import (
    FUNCTION_WORDS,
    ExtractPolicy,
    Quality,
    Verdict,
    assess,
    columns_of,
    decide,
    group_lines,
    interleave_of,
    lines_of,
)
from fsllm.ingest.router import Document, default_rungs, ingest, sniff, why
from fsllm.ingest.types import Block, BlockKind, Format, Reading, Source, Span

__all__ = [
    "FUNCTION_WORDS",
    "LAYOUT_FIXES",
    "OCR_FIXES",
    "VLM_PAGE_USD",
    "Attempt",
    "Block",
    "BlockKind",
    "Document",
    "Economics",
    "ExtractPolicy",
    "Format",
    "LadderRun",
    "Quality",
    "Reading",
    "Rung",
    "Source",
    "Span",
    "Verdict",
    "assess",
    "columns_of",
    "decide",
    "default_rungs",
    "docling_available",
    "docling_rung",
    "earns_its_keep",
    "group_lines",
    "ingest",
    "interleave_of",
    "lines_of",
    "recorded_ocr",
    "run_ladder",
    "sniff",
    "transcriber_ocr",
    "why",
]
