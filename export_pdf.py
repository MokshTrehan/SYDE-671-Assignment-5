"""Render the complete static report as a printable PDF.

The HTML in site/index.html is the single source for report prose, figures and
measurements. No network or browser is needed. Requires ReportLab, matplotlib,
and Pillow. Only navigation, download buttons and the image dialog are omitted.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
from urllib.parse import unquote, urlparse

import matplotlib
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, Preformatted,
    SimpleDocTemplate, Spacer, Table, TableStyle, XPreformatted,
)

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
PDF_NAME = "syde671-assignment5-report.pdf"
OUTPUT = ROOT / "output" / "pdf" / PDF_NAME
INK = colors.HexColor("#182b42")
MUTED = colors.HexColor("#536479")
BLUE = colors.HexColor("#174dab")
LINE = colors.HexColor("#d6dfeb")
PALE = colors.HexColor("#f1f5fa")
MARGIN = 40
# SimpleDocTemplate's frame also has 6 pt padding on each side.
WIDTH = letter[0] - 2 * MARGIN - 12
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}


@dataclass
class Node:
    tag: str
    attrs: dict[str, str] = field(default_factory=dict)
    children: list = field(default_factory=list)

    @property
    def classes(self):
        return set(self.attrs.get("class", "").split())

    def descendants(self, tag=None):
        for child in self.children:
            if isinstance(child, Node):
                if tag is None or child.tag == tag:
                    yield child
                yield from child.descendants(tag)

    def first(self, tag):
        return next(self.descendants(tag), None)

    def text(self):
        return "".join(child.text() if isinstance(child, Node) else child for child in self.children)


class ReportParser(HTMLParser):
    """A tiny DOM builder for the project's ordinary, well-formed HTML."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("document")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs))
        self.stack[-1].children.append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack)-1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, text):
        self.stack[-1].children.append(text)


def register_fonts():
    directory = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    files = {
        "Body": "DejaVuSans.ttf", "BodyBold": "DejaVuSans-Bold.ttf",
        "BodyItalic": "DejaVuSans-Oblique.ttf", "BodyBoldItalic": "DejaVuSans-BoldOblique.ttf",
        "Display": "DejaVuSerif.ttf", "DisplayItalic": "DejaVuSerif-Italic.ttf",
        "DisplayBold": "DejaVuSerif-Bold.ttf", "Mono": "DejaVuSansMono.ttf",
    }
    for name, filename in files.items():
        pdfmetrics.registerFont(TTFont(name, str(directory / filename)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold", italic="BodyItalic", boldItalic="BodyBoldItalic")
    pdfmetrics.registerFontFamily("Display", normal="Display", bold="DisplayBold", italic="DisplayItalic", boldItalic="DisplayItalic")
    pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="Mono", italic="Mono", boldItalic="Mono")


def style(name, font="Body", size=10.2, leading=14.2, color=INK, after=7, before=0, **kwargs):
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=leading,
                          textColor=color, spaceAfter=after, spaceBefore=before,
                          alignment=TA_LEFT, **kwargs)


STYLES = {
    "p": style("body"),
    "caption": style("caption", size=8.5, leading=11.6, color=MUTED, after=10),
    "eyebrow": style("eyebrow", "BodyBold", 8.5, 11, BLUE, after=8, keepWithNext=True),
    "byline": style("byline", size=10, leading=14, color=MUTED, after=14),
    "lede": style("lede", size=13.2, leading=18, color=MUTED, after=12),
    "h1": style("title", "Display", 40, 45, after=14),
    "h2": style("section", "Display", 25, 29, after=13, keepWithNext=True),
    "h3": style("subheading", "BodyBold", 11, 14.5, after=5, before=7, keepWithNext=True),
    "h4": style("minor heading", "BodyBold", 9.8, 13, after=5, before=5, keepWithNext=True),
    "pre": style("code", "Mono", 8.5, 11.7, after=0),
    "cell": style("cell", size=8.5, leading=11.8, after=0),
    "header": style("header", "BodyBold", 8.5, 11.8, colors.white, after=0),
    "stat": style("stat", "BodyBold", 15.5, 19, after=4),
    "stat_caption": style("stat caption", size=8, leading=10.5, color=MUTED, after=0),
    "reference": style("reference", size=8.8, leading=12.4, color=MUTED, after=5),
    "list": style("list", leftIndent=12, firstLineIndent=-9, after=5),
}


def rich(node):
    """Translate only supported inline HTML into ReportLab paragraph markup."""
    if isinstance(node, str):
        return escape(node)
    content = "".join(rich(child) for child in node.children)
    if node.tag in {"strong", "b"}:
        return f"<b>{content}</b>"
    if node.tag in {"em", "i"}:
        return f"<i>{content}</i>"
    if node.tag in {"sub", "sup", "u"}:
        return f"<{node.tag}>{content}</{node.tag}>"
    if node.tag == "br":
        return "<br/>"
    if node.tag == "code":
        return f'<font name="Mono">{content}</font>'
    if node.tag == "a":
        target = node.attrs.get("href", "")
        if target.startswith(("https://", "http://")):
            return f'<link href="{escape(target, quote=True)}" color="#174dab">{content}</link>'
    if node.tag == "span" and "fig-number" in node.classes:
        return f"<b>{content}</b>"
    return content


def paragraph(node, role="p"):
    return Paragraph(rich(node), STYLES[role])


def measured_wrap(text, width, font="Mono", size=8.5):
    """Wrap long code/formula lines by actual glyph width, preserving all text."""
    output = []
    for source_line in text.expandtabs(4).splitlines():
        remainder = source_line.rstrip()
        if not remainder:
            output.append("")
            continue
        while pdfmetrics.stringWidth(remainder, font, size) > width:
            cut = 1
            while cut < len(remainder) and pdfmetrics.stringWidth(remainder[:cut+1], font, size) <= width:
                cut += 1
            # Prefer whitespace when it would not create a very short line.
            space = remainder.rfind(" ", max(1, cut // 2), cut)
            if space > 0:
                cut = space
            output.append(remainder[:cut])
            remainder = "  " + remainder[cut:].lstrip()
        output.append(remainder)
    return "\n".join(output)


def panel(items, width=WIDTH):
    table = Table([[items]], colWidths=[width], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("LINEBEFORE", (0, 0), (-1, -1), 1.5, BLUE),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return table


def code_panel(node, width=WIDTH):
    content = measured_wrap(node.text().strip("\n"), width-22)
    # DejaVu Mono omits some phonetic/subscript glyphs present in DejaVu Sans.
    # Use the complete body face for those glyphs instead of emitting tofu.
    mono = pdfmetrics.getFont("Mono").face.charToGlyph
    encoded = "".join(escape(char) if ord(char) in mono or char in "\n\t" else
                      '<font name="Body">'+escape(char)+'</font>' for char in content)
    return [panel([XPreformatted(encoded, STYLES["pre"])], width), Spacer(1, 8)]


def image_flow(node, site, width=WIDTH, max_height=330, keep=True):
    image_node = node if node.tag == "img" else node.first("img")
    if image_node is None:
        raise ValueError("Figure has no image: " + node.text()[:100])
    source = image_node.attrs.get("src", "")
    if urlparse(source).scheme:
        raise ValueError(f"PDF requires a local image, got {source}")
    path = (site / unquote(source.split("?", 1)[0])).resolve()
    if not path.is_relative_to(site.resolve()):
        raise ValueError(f"Image is outside the site: {source}")
    with PILImage.open(path) as im:
        w, h = im.size
    scale = min(width / w, max_height / h)
    figure = Image(str(path), width=w*scale, height=h*scale)
    figure.hAlign = "CENTER"
    items = [figure]
    caption = node.first("figcaption")
    if caption is not None:
        items.extend([Spacer(1, 4), paragraph(caption, "caption")])
    else:
        items.append(Spacer(1, 9))
    return [KeepTogether(items)] if keep else items


def data_table(node, width=WIDTH):
    rows = []
    row_nodes = list(node.descendants("tr"))
    for row in row_nodes:
        cells = [cell for cell in row.children if isinstance(cell, Node) and cell.tag in {"td", "th"}]
        if any(int(cell.attrs.get("colspan", "1")) != 1 or int(cell.attrs.get("rowspan", "1")) != 1 for cell in cells):
            raise ValueError("PDF table renderer requires simple unmerged cells.")
        rows.append(cells)
    if not rows:
        return []
    count = len(rows[0])
    if any(len(row) != count for row in rows):
        raise ValueError("HTML table rows have inconsistent column counts")
    # Short numeric columns receive less space than narrative/header columns.
    weights = []
    for index in range(count):
        body_lengths = [len(re.sub(r"\s+", " ", row[index].text()).strip()) for row in rows[1:] or rows]
        header_words = rows[0][index].text().split()
        minimum = max([len(word) for word in header_words] or [5])
        weights.append(max(7, min(30, max(minimum, sorted(body_lengths)[len(body_lengths)//2]))))
    total = sum(weights)
    widths = [width * value / total for value in weights]
    data = [[paragraph(cell, "header" if cell.tag == "th" else "cell") for cell in row] for row in rows]
    header = any(cell.tag == "th" for cell in rows[0])
    table = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=int(header))
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LINEBELOW", (0, int(header)), (-1, -1), .35, LINE),
        ("ROWBACKGROUNDS", (0, int(header)), (-1, -1), [colors.white, PALE]),
    ]
    if header:
        commands.append(("BACKGROUND", (0, 0), (-1, 0), INK))
    table.setStyle(TableStyle(commands))
    caption = node.first("caption")
    return ([paragraph(caption, "caption")] if caption else []) + [table, Spacer(1, 9)]


def stats_flow(node, width=WIDTH):
    cells = []
    for child in node.children:
        if not isinstance(child, Node):
            continue
        items = []
        for value in child.children:
            if isinstance(value, Node):
                items.append(paragraph(value, "stat" if value.tag == "strong" else "stat_caption"))
            elif value.strip():
                items.append(paragraph(value, "stat_caption"))
        cells.append(items)
    if not cells:
        return []
    table = Table([cells], colWidths=[width/len(cells)]*len(cells), hAlign="LEFT")
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEABOVE", (0, 0), (-1, -1), .6, LINE),
        ("LINEBELOW", (0, 0), (-1, -1), .6, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    return [table, Spacer(1, 12)]


def section_flow(node, site, width=WIDTH):
    """Keep adjacent portrait quivers comparable without wasting a page each."""
    children = [child for child in node.children if not isinstance(child, str) or child.strip()]
    items = []
    index = 0
    while index < len(children):
        child = children[index]
        if isinstance(child, Node) and child.tag == "figure":
            nxt = children[index+1] if index+1 < len(children) else None
            if (node.attrs.get("id") == "horn-schunck"
                    and isinstance(nxt, Node) and nxt.first("table") is not None):
                # Keep baseline evidence together: the larger print text needs
                # two pages, but its numeric table must not become a spill page.
                group = image_flow(child, site, width, 180, keep=False)
                group.extend(render(nxt, site, width))
                index += 2
                if index < len(children):
                    caption = children[index]
                    if isinstance(caption, Node) and "caption" in caption.classes:
                        group.extend(render(caption, site, width))
                        index += 1
                items.append(KeepTogether(group))
                continue
            if isinstance(nxt, Node) and nxt.tag == "figure":
                pair = []
                for candidate in (child, nxt):
                    image = candidate.first("img")
                    with PILImage.open(site / image.attrs["src"]) as source:
                        pair.append(source.width / source.height < 1.3)
                if all(pair):
                    column = (width-12)/2
                    left = image_flow(child, site, column, 285, keep=False)
                    right = image_flow(nxt, site, column, 285, keep=False)
                    grid = Table([[left, "", right]], colWidths=[column, 12, column], hAlign="LEFT")
                    grid.setStyle(TableStyle([
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 0),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]))
                    items.extend([grid, Spacer(1, 5)])
                    index += 2
                    continue
            max_height = 210 if "cover" in node.classes else 330
            # Wide panels need only their natural aspect-ratio height; a modest
            # upper bound also leaves baseline formulas and captions together.
            if node.attrs.get("id") == "horn-schunck":
                max_height = 180
            items.extend(image_flow(child, site, width, max_height))
        elif isinstance(child, Node) and "cover-grid" in child.classes:
            # The web cover's grid becomes a vertical print cover.
            for descendant in child.children:
                if isinstance(descendant, Node) and descendant.tag == "figure":
                    items.extend(image_flow(descendant, site, width, 210))
                else:
                    items.extend(render(descendant, site, width))
        elif isinstance(child, Node) and child.tag == "h3" and index+2 < len(children):
            following = children[index+1:index+3]
            if (all(isinstance(value, Node) for value in following)
                    and following[0].tag == "p"
                    and (following[1].tag == "pre" or "formula" in following[1].classes)):
                group = render(child, site, width)
                for value in following:
                    group.extend(render(value, site, width))
                items.append(KeepTogether(group))
                index += 3
                continue
            items.extend(render(child, site, width))
        else:
            items.extend(render(child, site, width))
        index += 1
    return items


def render(node, site, width=WIDTH):
    if isinstance(node, str):
        return [paragraph(node)] if node.strip() else []
    classes = node.classes
    if node.tag == "section":
        return section_flow(node, site, width)
    if node.tag in {"script", "style", "nav", "dialog", "button"} or classes & {"downloads", "contents", "skip-link", "no-print"}:
        return []
    if node.tag in {"h1", "h2", "h3", "h4"}:
        return [paragraph(node, node.tag)]
    if node.tag == "p":
        role = next((role for role in ("eyebrow", "lede", "byline", "caption") if role in classes), "p")
        return [paragraph(node, role)]
    if "section-title" in classes:
        items = []
        for child in node.children:
            if isinstance(child, Node):
                items.append(paragraph(child, "h2" if child.tag == "h2" else "eyebrow"))
        return items
    if "stats" in classes:
        return stats_flow(node, width)
    if node.tag == "figure":
        return image_flow(node, site, width)
    if node.tag == "img":
        return image_flow(node, site, width)
    if node.tag == "table":
        return data_table(node, width)
    if node.tag == "pre" or "command" in classes:
        return code_panel(node, width)
    if "formula" in classes or "callout" in classes:
        if node.first("pre") is not None:
            inner = render_children(node, site, width-22)
        else:
            # Paragraph preserves inline subscripts/superscripts in equations.
            inner = [paragraph(node)]
        return [panel(inner, width), Spacer(1, 8)]
    if node.tag in {"ul", "ol"}:
        items = []
        for index, child in enumerate((c for c in node.children if isinstance(c, Node) and c.tag == "li"), 1):
            prefix = f"{index}. " if node.tag == "ol" or "references" in classes else "• "
            role = "reference" if "references" in classes else "list"
            items.append(Paragraph(escape(prefix)+rich(child), STYLES[role]))
        return items
    if node.tag == "hr":
        return [Spacer(1, 10)]
    if node.tag == "a" and node.first("img") is not None:
        return image_flow(node.first("img"), site, width)
    if node.tag in {"a", "strong", "em", "span", "small", "code", "figcaption", "blockquote", "summary"}:
        return [paragraph(node, "caption" if node.tag in {"small", "figcaption"} else "p")]
    return render_children(node, site, width)


def render_children(node, site, width=WIDTH):
    items = []
    for child in node.children:
        if isinstance(child, Node) and "report-section" in child.classes and items:
            while items and isinstance(items[-1], Spacer):
                items.pop()
            items.append(PageBreak())
        items.extend(render(child, site, width))
    return items


def footer(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(.5)
    canvas.line(MARGIN, 42, letter[0]-MARGIN, 42)
    canvas.setFillColor(MUTED)
    canvas.setFont("Body", 7.5)
    canvas.drawString(MARGIN, 29, "SYDE 671 · Assignment 5 · Moksh Trehan")
    canvas.drawRightString(letter[0]-MARGIN, 29, str(document.page))
    canvas.restoreState()


def build_pdf(site=SITE, output=OUTPUT):
    register_fonts()
    parser = ReportParser()
    parser.feed((site / "index.html").read_text(encoding="utf-8"))
    main = parser.root.first("main")
    if main is None:
        raise ValueError("The report HTML must contain a main element")
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=letter,
                            leftMargin=MARGIN, rightMargin=MARGIN, topMargin=40,
                            bottomMargin=55, title="SYDE 671 Assignment 5 - Optical flow",
                            author="Moksh Trehan", subject="Advanced Image Processing, Fall 2026")
    doc.build(render_children(main, site), onFirstPage=footer, onLaterPages=footer)
    download = site / "downloads" / PDF_NAME
    download.parent.mkdir(parents=True, exist_ok=True)
    if output.resolve() != download.resolve():
        shutil.copyfile(output, download)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=SITE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(build_pdf(args.site.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
