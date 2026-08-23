#!/usr/bin/env python3
"""Build Cognimata-branded chapter and slide documents.

Three commands:

* ``templates`` — regenerate ``docs/templates/reference.{docx,pptx}`` from
  pandoc's defaults, restyled to the brand in ``docs/brand/brand.toml``.
* ``chapter PART`` — ``chapter.md`` → branded DOCX → PDF.
* ``slides PART`` — ``slides.md`` → branded PPTX → PDF preview.

Why the work is split the way it is
-----------------------------------
Pandoc's ``--reference-doc`` reliably carries **styles and theme** into its
output, so typography and colour live in the reference file. It does *not* carry
the ``sectPr`` that binds a header and footer to the page — it copies the header
part but drops the reference to it, leaving an orphan. So the wordmark, the rule
under it, and the page footer are injected into the **output** document instead.
That keeps the branding independent of pandoc's internal copying rules.

PPTX is the easier half: slide masters and layouts survive intact, so the logo
goes on the master once and appears on every slide.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BRAND_FILE = REPO / "docs" / "brand" / "brand.toml"
TEMPLATES = REPO / "docs" / "templates"
BUILD = REPO / "build-artifacts"

EMU_PER_INCH = 914_400
TWIP_PER_INCH = 1440


# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Brand:
    name: str
    legal: str
    product: str
    wordmark: Path
    mark: Path
    colour: dict[str, str]
    sans: str
    mono: str

    @property
    def primary(self) -> str:
        return self.colour["orange"]

    def line(self) -> str:
        return f"{self.name} · {self.product}"


def load_brand() -> Brand:
    data = tomllib.loads(BRAND_FILE.read_text(encoding="utf-8"))
    return Brand(
        name=data["identity"]["name"],
        legal=data["identity"]["legal"],
        product=data["identity"]["product"],
        wordmark=REPO / data["logo"]["wordmark"],
        mark=REPO / data["logo"]["mark"],
        colour={k: v.upper() for k, v in data["colour"].items()},
        sans=data["type"]["sans"],
        mono=data["type"]["mono"],
    )


# --------------------------------------------------------------------------
def _pandoc_default(name: str, dest: Path) -> None:
    dest.write_bytes(
        subprocess.run(
            ["pandoc", "--print-default-data-file", name], check=True, capture_output=True
        ).stdout
    )


def _unzip(archive: Path, into: Path) -> None:
    if into.exists():
        shutil.rmtree(into)
    into.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(into)


def _rezip(folder: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(folder).as_posix())


def retheme(xml: str, brand: Brand) -> str:
    """Rewrite an OOXML theme part: scheme colours and the two font faces.

    Both the docx and pptx themes use the identical ``a:clrScheme`` /
    ``a:fontScheme`` shape, so one function serves both.
    """
    c = brand.colour
    mapping = {
        "dk1": c["ink"],
        "lt1": c["paper"],
        "dk2": c["rust"],
        "lt2": c["paper_warm"],
        "accent1": c["orange"],
        "accent2": c["sienna"],
        "accent3": c["amber"],
        "accent4": c["ember"],
        "accent5": c["slate"],
        "accent6": c["graphite"],
        "hlink": c["ember"],
        "folHlink": c["sienna"],
    }
    for slot, value in mapping.items():
        # dk1/lt1 are often sysClr (windowText/window); replace those too.
        xml = re.sub(
            rf"(<a:{slot}>\s*)<a:(?:srgbClr val=\"[0-9A-Fa-f]{{6}}\"\s*/>|sysClr[^/]*/>)",
            rf'\1<a:srgbClr val="{value}"/>',
            xml,
            count=1,
        )
    for slot in ("majorFont", "minorFont"):
        xml = re.sub(
            rf'(<a:{slot}>\s*<a:latin typeface=")[^"]*(")',
            rf"\1{brand.sans}\2",
            xml,
            count=1,
        )
    return xml


# --------------------------------------------------------------------------
def build_docx_template(brand: Brand) -> Path:
    """Restyle pandoc's reference.docx: brand theme, DM Sans, orange headings."""
    work = BUILD / "_tpl" / "docx"
    work.parent.mkdir(parents=True, exist_ok=True)
    raw = BUILD / "_tpl" / "pandoc-reference.docx"
    _pandoc_default("reference.docx", raw)
    _unzip(raw, work)

    theme = work / "word" / "theme" / "theme1.xml"
    theme.write_text(retheme(theme.read_text(encoding="utf-8"), brand), encoding="utf-8")

    c = brand.colour
    styles_path = work / "word" / "styles.xml"
    s = styles_path.read_text(encoding="utf-8")

    # LibreOffice prefers the cached literal over w:themeColor, so the literal
    # has to move too — patching only the theme leaves the old blue in place.
    heading_colour = {
        "Title": c["rust"],
        "Subtitle": c["slate"],
        "Heading1": c["orange"],
        "Heading2": c["sienna"],
        "Heading3": c["rust"],
        "Heading4": c["graphite"],
        "Heading5": c["graphite"],
        "Heading6": c["slate"],
        "TOCHeading": c["rust"],
        "AbstractTitle": c["rust"],
    }
    heading_size = {"Title": 52, "Subtitle": 28, "Heading1": 34, "Heading2": 28, "Heading3": 24}

    def restyle(match: re.Match[str]) -> str:
        block = match.group(0)
        style_id = match.group(1)
        if style_id in heading_colour:
            block = re.sub(
                r'<w:color w:val="[0-9A-Fa-f]{6}"',
                f'<w:color w:val="{heading_colour[style_id]}"',
                block,
            )
        if style_id in heading_size:
            size = heading_size[style_id]
            block = re.sub(r'<w:sz w:val="\d+"\s*/>', f'<w:sz w:val="{size}"/>', block)
            block = re.sub(r'<w:szCs w:val="\d+"\s*/>', f'<w:szCs w:val="{size}"/>', block)
        return block

    s = re.sub(r'<w:style [^>]*w:styleId="([A-Za-z0-9]+)".*?</w:style>', restyle, s, flags=re.S)

    # Body copy: DM Sans at 11pt with comfortable leading, ink rather than black.
    s = s.replace(
        '<w:rFonts w:asciiTheme="minorHAnsi" w:eastAsiaTheme="minorHAnsi" w:hAnsiTheme="minorHAnsi" w:cstheme="minorBidi" />\n        <w:sz w:val="24" />\n        <w:szCs w:val="24" />',
        f'<w:rFonts w:ascii="{brand.sans}" w:hAnsi="{brand.sans}" w:cs="{brand.sans}" />\n'
        f'<w:color w:val="{c["ink"]}" />\n<w:sz w:val="22" />\n<w:szCs w:val="22" />',
    )
    s = s.replace(
        '<w:spacing w:after="200" />', '<w:spacing w:after="180" w:line="288" w:lineRule="auto" />'
    )

    # Inline code and code blocks in the mono face on warm paper.
    s = re.sub(
        r'(<w:style w:type="character" w:styleId="VerbatimChar">.*?<w:rPr>)',
        rf'\1<w:rFonts w:ascii="{brand.mono}" w:hAnsi="{brand.mono}" w:cs="{brand.mono}"/>'
        rf'<w:color w:val="{c["rust"]}"/><w:sz w:val="19"/>'
        rf'<w:shd w:val="clear" w:color="auto" w:fill="{c["paper_warm"]}"/>',
        s,
        flags=re.S,
        count=1,
    )
    # Block quotes get an accent bar rather than the default indent alone.
    s = re.sub(
        r'(<w:style w:type="paragraph" w:styleId="BlockText">.*?<w:pPr>)',
        rf'\1<w:pBdr><w:left w:val="single" w:sz="18" w:space="10" w:color="{c["orange"]}"/></w:pBdr>'
        rf'<w:shd w:val="clear" w:color="auto" w:fill="{c["paper_warm"]}"/>',
        s,
        flags=re.S,
        count=1,
    )
    # Tables: an orange header row over a hairline grid, rather than the
    # default's undifferentiated rules.
    s = re.sub(
        r'(<w:style w:type="table" w:styleId="Table">.*?)(</w:style>)',
        rf'\1<w:tblStylePr w:type="firstRow"><w:rPr>'
        rf'<w:b/><w:color w:val="{c["orange"]}"/></w:rPr>'
        rf"<w:tblPr/><w:tcPr><w:tcBorders>"
        rf'<w:bottom w:val="single" w:sz="12" w:color="{c["orange"]}"/>'
        rf"</w:tcBorders></w:tcPr></w:tblStylePr>\2",
        s,
        flags=re.S,
        count=1,
    )
    styles_path.write_text(s, encoding="utf-8")

    dest = TEMPLATES / "reference.docx"
    _rezip(work, dest)
    return dest


# --------------------------------------------------------------------------
NS_W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
NS_R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
NS_DRAW = (
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)


def _docx_picture(rel_id: str, cx: int, cy: int, pid: int, name: str) -> str:
    return (
        f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{pid}" name="{name}"/>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{pid}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
        f"</a:graphicData></a:graphic></wp:inline></w:drawing>"
    )


def _brand_table_headers(xml: str, brand: Brand) -> str:
    """Fill table header rows with the accent and set their text in white.

    Done here rather than in the reference document's ``Table`` style: the
    conditional-formatting route (``w:tblStylePr`` with ``w:type="firstRow"``)
    is honoured inconsistently by LibreOffice's headless converter, so the same
    file renders branded in Word and plain in the PDF we actually ship. Pandoc
    marks each header row with ``w:tblHeader``, which makes a direct rewrite
    exact.
    """
    c = brand.colour
    shading = f'<w:tcPr><w:shd w:val="clear" w:color="auto" w:fill="{c["orange"]}"/></w:tcPr>'
    run_props = f'<w:rPr><w:b/><w:color w:val="{c["paper"]}"/></w:rPr>'

    def rewrite(match: re.Match[str]) -> str:
        row = match.group(0)
        row = row.replace("<w:tcPr />", shading).replace("<w:tcPr/>", shading)
        row = row.replace("<w:r><w:t", f"<w:r>{run_props}<w:t")
        return row

    return re.sub(
        r"<w:tr><w:trPr><w:tblHeader[^>]*/></w:trPr>.*?</w:tr>",
        rewrite,
        xml,
        flags=re.S,
    )


def brand_docx_output(docx: Path, brand: Brand) -> None:
    """Inject the header, footer and page setup into a document pandoc produced.

    Pandoc drops the reference document's ``sectPr``, so a header copied from
    the reference is an orphan that never renders. Everything the page furniture
    needs is therefore added here, in place.
    """
    work = BUILD / "_post" / docx.stem
    _unzip(docx, work)
    c = brand.colour

    (work / "word" / "media").mkdir(parents=True, exist_ok=True)
    shutil.copy(brand.wordmark, work / "word" / "media" / "cognimata-wordmark.png")

    # Header: wordmark right-aligned above an accent rule.
    logo_w = int(1.65 * EMU_PER_INCH)
    logo_h = int(logo_w * 100 / 400)  # the wordmark is 400x100
    header = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f"<w:hdr {NS_W} {NS_R} {NS_DRAW}>"
        f'<w:p><w:pPr><w:jc w:val="right"/><w:spacing w:after="60"/>'
        f'<w:pBdr><w:bottom w:val="single" w:sz="12" w:space="6" w:color="{c["orange"]}"/></w:pBdr>'
        f"</w:pPr><w:r>{_docx_picture('rIdLogo', logo_w, logo_h, 101, 'Cognimata')}</w:r></w:p>"
        f"</w:hdr>"
    )
    (work / "word" / "header1.xml").write_text(header, encoding="utf-8")
    (work / "word" / "_rels" / "header1.xml.rels").write_text(
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdLogo" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        'Target="media/cognimata-wordmark.png"/></Relationships>',
        encoding="utf-8",
    )

    # Footer: brand line left, page number right.
    footer = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f"<w:ftr {NS_W} {NS_R}>"
        f'<w:p><w:pPr><w:tabs><w:tab w:val="right" w:pos="9026"/></w:tabs>'
        f'<w:pBdr><w:top w:val="single" w:sz="6" w:space="6" w:color="{c["rule"]}"/></w:pBdr>'
        f"</w:pPr>"
        f'<w:r><w:rPr><w:rFonts w:ascii="{brand.sans}" w:hAnsi="{brand.sans}"/>'
        f'<w:color w:val="{c["slate"]}"/><w:sz w:val="16"/></w:rPr>'
        f'<w:t xml:space="preserve">{brand.line()}</w:t></w:r>'
        f"<w:r><w:tab/></w:r>"
        f'<w:fldSimple w:instr=" PAGE "><w:r><w:rPr><w:rFonts w:ascii="{brand.sans}" w:hAnsi="{brand.sans}"/>'
        f'<w:color w:val="{c["orange"]}"/><w:b/><w:sz w:val="16"/></w:rPr><w:t>1</w:t></w:r></w:fldSimple>'
        f"</w:p></w:ftr>"
    )
    (work / "word" / "footer1.xml").write_text(footer, encoding="utf-8")

    rels = work / "word" / "_rels" / "document.xml.rels"
    s = rels.read_text(encoding="utf-8")
    for rid, target, kind in (
        ("rIdHdr1", "header1.xml", "header"),
        ("rIdFtr1", "footer1.xml", "footer"),
    ):
        if f'Id="{rid}"' not in s:
            s = s.replace(
                "</Relationships>",
                f'<Relationship Id="{rid}" '
                f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/{kind}" '
                f'Target="{target}"/></Relationships>',
            )
    rels.write_text(s, encoding="utf-8")

    ct = work / "[Content_Types].xml"
    s = ct.read_text(encoding="utf-8")
    if 'Extension="png"' not in s:
        s = re.sub(
            r"(<Types[^>]*>)", r'\1<Default Extension="png" ContentType="image/png"/>', s, count=1
        )
    for part, kind in (("header1.xml", "header"), ("footer1.xml", "footer")):
        override = (
            f'<Override PartName="/word/{part}" ContentType="application/vnd.openxmlformats-'
            f'officedocument.wordprocessingml.{kind}+xml"/>'
        )
        if override not in s:
            s = s.replace("</Types>", override + "</Types>")
    ct.write_text(s, encoding="utf-8")

    doc = work / "word" / "document.xml"
    s = doc.read_text(encoding="utf-8")
    s = _brand_table_headers(s, brand)
    s = re.sub(r"<w:sectPr.*?</w:sectPr>", "", s, flags=re.S)
    sect = (
        '<w:sectPr><w:headerReference w:type="default" r:id="rIdHdr1"/>'
        '<w:footerReference w:type="default" r:id="rIdFtr1"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        f'<w:pgMar w:top="{int(1.15 * TWIP_PER_INCH)}" w:right="{int(1.05 * TWIP_PER_INCH)}" '
        f'w:bottom="{int(1.0 * TWIP_PER_INCH)}" w:left="{int(1.05 * TWIP_PER_INCH)}" '
        'w:header="510" w:footer="510" w:gutter="0"/></w:sectPr>'
    )
    s = s.replace("</w:body>", sect + "</w:body>")
    doc.write_text(s, encoding="utf-8")

    _rezip(work, docx)


# --------------------------------------------------------------------------
# Standard widescreen. Pandoc's reference deck is 10 x 5.625in, which is 16:9 but
# unusually small: at the same point sizes it holds far less text, and dense
# slides overflow the canvas and are clipped at the bottom edge. Scaling the
# whole deck by 4/3 keeps the aspect ratio and the type sizes while giving each
# slide ~78% more area.
SLIDE_W_EMU = 12_192_000  # 13.333in
SLIDE_H_EMU = 6_858_000  # 7.5in


def _resize_deck(work: Path) -> tuple[int, int]:
    """Rescale the master and layouts to a standard widescreen canvas.

    Every shape offset and extent in the slide master and layouts is multiplied
    by the same factor, so the layout is identical and only the scale changes.
    Font sizes are in points and are deliberately left alone -- that is what buys
    the extra room.

    Returns:
        The new ``(width, height)`` in EMU.
    """
    presentation = work / "ppt" / "presentation.xml"
    xml = presentation.read_text(encoding="utf-8")
    match = re.search(r'<p:sldSz cx="(\d+)" cy="(\d+)"', xml)
    if match is None:  # pragma: no cover - pandoc always writes one
        return SLIDE_W_EMU, SLIDE_H_EMU
    old_w, old_h = int(match.group(1)), int(match.group(2))
    if (old_w, old_h) == (SLIDE_W_EMU, SLIDE_H_EMU):
        return old_w, old_h
    scale = SLIDE_W_EMU / old_w

    xml = re.sub(
        r'<p:sldSz cx="\d+" cy="\d+"',
        f'<p:sldSz cx="{SLIDE_W_EMU}" cy="{SLIDE_H_EMU}"',
        xml,
        count=1,
    )
    presentation.write_text(xml, encoding="utf-8")

    parts = [work / "ppt" / "slideMasters" / "slideMaster1.xml"]
    parts += sorted((work / "ppt" / "slideLayouts").glob("slideLayout*.xml"))
    for part in parts:
        body = part.read_text(encoding="utf-8")
        body = re.sub(
            r'<a:off x="(-?\d+)" y="(-?\d+)"',
            lambda m: (
                f'<a:off x="{round(int(m.group(1)) * scale)}" y="{round(int(m.group(2)) * scale)}"'
            ),
            body,
        )
        body = re.sub(
            r'<a:ext cx="(\d+)" cy="(\d+)"',
            lambda m: (
                f'<a:ext cx="{round(int(m.group(1)) * scale)}" cy="{round(int(m.group(2)) * scale)}"'
            ),
            body,
        )
        part.write_text(body, encoding="utf-8")
    return SLIDE_W_EMU, SLIDE_H_EMU


def build_pptx_template(brand: Brand) -> Path:
    """Restyle pandoc's reference.pptx and put the mark on the slide master."""
    work = BUILD / "_tpl" / "pptx"
    work.parent.mkdir(parents=True, exist_ok=True)
    raw = BUILD / "_tpl" / "pandoc-reference.pptx"
    _pandoc_default("reference.pptx", raw)
    _unzip(raw, work)

    theme = work / "ppt" / "theme" / "theme1.xml"
    theme.write_text(retheme(theme.read_text(encoding="utf-8"), brand), encoding="utf-8")

    slide_w, slide_h = _resize_deck(work)

    (work / "ppt" / "media").mkdir(parents=True, exist_ok=True)
    shutil.copy(brand.mark, work / "ppt" / "media" / "cognimata-mark.png")

    ct = work / "[Content_Types].xml"
    s = ct.read_text(encoding="utf-8")
    if 'Extension="png"' not in s:
        s = re.sub(
            r"(<Types[^>]*>)", r'\1<Default Extension="png" ContentType="image/png"/>', s, count=1
        )
    ct.write_text(s, encoding="utf-8")

    master = work / "ppt" / "slideMasters" / "slideMaster1.xml"
    master.write_text(
        _colour_pptx_titles(master.read_text(encoding="utf-8"), brand), encoding="utf-8"
    )

    _brand_pptx_part(
        master,
        work / "ppt" / "slideMasters" / "_rels" / "slideMaster1.xml.rels",
        brand,
        slide_w,
        slide_h,
        scale=0.030,
        margin=0.30,
        with_rule=True,
    )
    # The title slide gets a cover treatment: the mark at cover size, and the
    # master's own furniture suppressed so the small corner mark it would
    # otherwise inherit does not appear alongside the large one.
    _brand_pptx_part(
        work / "ppt" / "slideLayouts" / "slideLayout1.xml",
        work / "ppt" / "slideLayouts" / "_rels" / "slideLayout1.xml.rels",
        brand,
        slide_w,
        slide_h,
        scale=0.070,
        margin=0.45,
        with_rule=True,
        suppress_master=True,
    )

    dest = TEMPLATES / "reference.pptx"
    _rezip(work, dest)
    return dest


def _colour_pptx_titles(xml: str, brand: Brand) -> str:
    """Put slide titles in the brand orange.

    Pandoc's master fills the title from ``schemeClr tx1``, which the brand
    theme maps to near-black ink -- a deck in DM Sans with an orange rule but
    black headings does not read as branded.

    The fill inside the existing ``a:defRPr`` is rewritten in place. Inserting a
    second ``defRPr`` does not work: OOXML fixes the child order inside
    ``a:lvl1pPr``, so the out-of-order element is ignored and the original still
    wins -- which looks exactly like the patch having done nothing.
    """
    match = re.search(r"<p:titleStyle>.*?</p:titleStyle>", xml, re.S)
    if match is None:
        return xml
    block = match.group(0)
    patched = re.sub(
        r"<a:solidFill>\s*<a:(?:schemeClr val=\"[^\"]*\"|srgbClr val=\"[0-9A-Fa-f]{6}\")\s*/>\s*</a:solidFill>",
        f'<a:solidFill><a:srgbClr val="{brand.colour["orange"]}"/></a:solidFill>',
        block,
    )
    return xml.replace(block, patched, 1)


def brand_pptx_output(pptx: Path, brand: Brand) -> None:
    """Restore what pandoc drops from the reference deck.

    Pandoc carries the slide master, the layouts and their relationships into
    its output, but **not** media that no slide references -- so the logo
    relationship survives with nothing on the other end of it. The image and its
    content-type default are put back here.
    """
    work = BUILD / "_post" / pptx.stem
    _unzip(pptx, work)

    (work / "ppt" / "media").mkdir(parents=True, exist_ok=True)
    shutil.copy(brand.mark, work / "ppt" / "media" / "cognimata-mark.png")

    ct = work / "[Content_Types].xml"
    s = ct.read_text(encoding="utf-8")
    if 'Extension="png"' not in s:
        s = re.sub(
            r"(<Types[^>]*>)", r'\1<Default Extension="png" ContentType="image/png"/>', s, count=1
        )
        ct.write_text(s, encoding="utf-8")

    _rezip(work, pptx)


def _brand_pptx_part(
    part: Path,
    rels: Path,
    brand: Brand,
    slide_w: int,
    slide_h: int,
    *,
    scale: float,
    margin: float,
    with_rule: bool,
    suppress_master: bool = False,
) -> None:
    """Add the mark (and optionally an accent rule) to a master or layout.

    Args:
        suppress_master: Set ``showMasterSp="0"`` on the part. A layout inherits
            the master's shapes by default, so a layout that draws its own logo
            without this ends up with two.
    """
    rel_id = "rIdBrandMark"
    s = rels.read_text(encoding="utf-8")
    if rel_id not in s:
        # Masters and layouts both sit one level under ppt/, so the relative
        # target is the same for either.
        s = s.replace(
            "</Relationships>",
            f'<Relationship Id="{rel_id}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="../media/cognimata-mark.png"/></Relationships>',
        )
        rels.write_text(s, encoding="utf-8")

    # cognimata-logo.png is 670x140.
    logo_w = int(slide_w * scale * (670 / 140) / 2)
    logo_h = int(logo_w * 140 / 670)
    gap = int(margin * EMU_PER_INCH)
    x = slide_w - logo_w - gap
    y = slide_h - logo_h - gap

    shapes = (
        f'<p:pic><p:nvPicPr><p:cNvPr id="900" name="Cognimata"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
        f'<p:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{logo_w}" cy="{logo_h}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
    )
    if with_rule:
        bar_h = int(0.05 * EMU_PER_INCH)
        shapes += (
            f'<p:sp><p:nvSpPr><p:cNvPr id="901" name="Accent"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="0" y="{slide_h - bar_h}"/>'
            f'<a:ext cx="{slide_w}" cy="{bar_h}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'<a:solidFill><a:srgbClr val="{brand.colour["orange"]}"/></a:solidFill>'
            f"</p:spPr></p:sp>"
        )

    s = part.read_text(encoding="utf-8")
    if 'name="Cognimata"' not in s:
        s = s.replace("</p:spTree>", shapes + "</p:spTree>")
        if suppress_master:
            s = re.sub(r"(<p:sldLayout\b[^>]*?)\s*showMasterSp=\"[^\"]*\"", r"\1", s, count=1)
            s = re.sub(r"(<p:sldLayout\b)", r'\1 showMasterSp="0"', s, count=1)
        part.write_text(s, encoding="utf-8")


# --------------------------------------------------------------------------
def _slide_shapes(pptx: Path) -> list[tuple[str | None, list[str]]]:
    """For each slide: its title placeholder text (or None), and its body runs."""
    out: list[tuple[str | None, list[str]]] = []
    with zipfile.ZipFile(pptx) as z:
        names = sorted(
            (n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
            key=lambda n: int(re.findall(r"\d+", n)[-1]),
        )
        for name in names:
            xml = z.read(name).decode("utf-8")
            title: str | None = None
            body: list[str] = []
            for shape in re.findall(
                r"<p:sp>.*?</p:sp>|<p:graphicFrame>.*?</p:graphicFrame>", xml, re.S
            ):
                runs = [
                    t.strip() for t in re.findall(r"<a:t>(.*?)</a:t>", shape, re.S) if t.strip()
                ]
                if not runs:
                    continue
                if re.search(r'<p:ph[^>]*type="(?:ctr)?[Tt]itle"', shape):
                    title = " ".join(runs)
                else:
                    body.extend(runs)
            out.append((title, body))
    return out


def _slide_layouts(pptx: Path) -> list[str]:
    """The layout name each slide is built on, in slide order."""
    with zipfile.ZipFile(pptx) as z:
        found = {
            n.split("/")[-1]: re.search(r'name="([^"]+)"', z.read(n).decode("utf-8"))
            for n in z.namelist()
            if re.fullmatch(r"ppt/slideLayouts/slideLayout\d+\.xml", n)
        }
        layouts = {k: (v.group(1) if v else "?") for k, v in found.items()}
        slides = sorted(
            (n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
            key=lambda n: int(re.findall(r"\d+", n)[-1]),
        )
        out = []
        for slide in slides:
            rels = z.read(f"ppt/slides/_rels/{slide.split('/')[-1]}.rels").decode("utf-8")
            match = re.search(r'Target="\.\./slideLayouts/(slideLayout\d+\.xml)"', rels)
            out.append(layouts.get(match.group(1), "?") if match else "?")
        return out


def check_slides(pptx: Path, source: Path) -> None:
    """Fail the build on content pandoc silently rearranged or dropped.

    Pandoc's pptx writer exits 0 while quietly mangling two things, so a deck
    can build, list fine, and ship broken:

    * **Content after a table starts a new slide.** The continuation gets no
      title, so a slide that read "title / table / one closing line" becomes a
      correct slide plus a titleless orphan. Keep tables last on their slide.
    * **Display math is dropped**, sometimes taking the rest of the body with
      it. Write formulas as code blocks or plain text in slides.

    Section dividers (a level-1 heading) are legitimately body-less, so those
    are allowed up to the number of dividers in the source.

    Raises:
        SystemExit: A slide has no title, or more slides are body-less than the
            source's dividers can account for.
    """
    fenced = False
    dividers = 0
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and re.match(r"^# \S", line):
            dividers += 1

    slides = _slide_shapes(pptx)
    problems: list[str] = []

    # Pandoc falls back to "Content with Caption" whenever a table shares a
    # slide with any other content. That layout puts the title and the prose in
    # a narrow left column at a fraction of the normal size -- it builds, it
    # renders, and it looks nothing like the rest of the deck.
    for index, layout in enumerate(_slide_layouts(pptx), start=1):
        if layout in {"Content with Caption", "Two Content", "Comparison"}:
            problems.append(f"    slide {index} uses the cramped {layout!r} layout")

    # Slide 1 is the metadata title slide and has no title placeholder of the
    # kind we look for; skip it.
    orphans = [(i, body) for i, (title, body) in enumerate(slides[1:], start=2) if title is None]
    for index, body in orphans:
        preview = (body[0][:60] + "...") if body else "(empty)"
        problems.append(f"    slide {index} has no title: {preview}")

    bodyless = [(i, title) for i, (title, body) in enumerate(slides[1:], start=2) if not body]
    if len(bodyless) > dividers:
        for index, title in bodyless:
            problems.append(f"    slide {index} has no body: {title}")

    if problems:
        raise SystemExit(
            f"{pptx.name}: pandoc rearranged or dropped slide content.\n"
            + "\n".join(problems)
            + "\n  A slide holding a table must hold nothing else -- move the "
            "prose into `::: notes`.\n"
            "  Body-less slides: rewrite display math as a code block."
        )


def _soffice_pdf(src: Path) -> Path:
    profile = BUILD / ".lo"
    profile.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "soffice",
            "--headless",
            "--norestore",
            "--convert-to",
            "pdf",
            "--outdir",
            str(BUILD),
            str(src),
        ],
        check=True,
        capture_output=True,
        env={**__import__("os").environ, "HOME": str(profile)},
    )
    return src.with_suffix(".pdf")


def build_chapter(part: str, brand: Brand) -> Path:
    src = REPO / "parts" / part / "chapter.md"
    if not src.exists():
        raise SystemExit(f"no {src.relative_to(REPO)}")
    BUILD.mkdir(parents=True, exist_ok=True)
    docx = BUILD / f"{part}-chapter.docx"
    subprocess.run(
        [
            "pandoc",
            str(src),
            "--reference-doc",
            str(TEMPLATES / "reference.docx"),
            # No --toc: pandoc emits a TOC *field*, and LibreOffice does not
            # evaluate fields during headless conversion, so the PDF would carry
            # a "Table of Contents" heading above nothing at all.
            "--highlight-style=tango",
            "-o",
            str(docx),
        ],
        check=True,
    )
    brand_docx_output(docx, brand)
    pdf = _soffice_pdf(docx)
    print(f"built {pdf.relative_to(REPO)}")
    return pdf


def build_slides(part: str, brand: Brand) -> Path:
    src = REPO / "parts" / part / "slides.md"
    if not src.exists():
        raise SystemExit(f"no {src.relative_to(REPO)}")
    BUILD.mkdir(parents=True, exist_ok=True)
    pptx = BUILD / f"{part}-slides.pptx"
    subprocess.run(
        [
            "pandoc",
            str(src),
            "--reference-doc",
            str(TEMPLATES / "reference.pptx"),
            "--slide-level=2",
            "--highlight-style=tango",
            "-o",
            str(pptx),
        ],
        check=True,
    )
    brand_pptx_output(pptx, brand)
    check_slides(pptx, src)
    pdf = _soffice_pdf(pptx)
    print(f"built {pptx.relative_to(REPO)} and {pdf.relative_to(REPO)}")
    return pptx


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="build_docs", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("templates", help="regenerate the branded reference documents")
    for name in ("chapter", "slides"):
        p = sub.add_parser(name, help=f"build a part's {name}")
        p.add_argument("part")

    args = parser.parse_args(argv)
    brand = load_brand()

    if args.command == "templates":
        TEMPLATES.mkdir(parents=True, exist_ok=True)
        print(f"built {build_docx_template(brand).relative_to(REPO)}")
        print(f"built {build_pptx_template(brand).relative_to(REPO)}")
        return 0
    if args.command == "chapter":
        build_chapter(args.part, brand)
        return 0
    build_slides(args.part, brand)
    return 0


if __name__ == "__main__":
    sys.exit(main())
