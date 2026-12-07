"""Render the manuscript to PDF in either language with one two-column engine.

Usage:
    python scripts/render_paper_pdf.py en
    python scripts/render_paper_pdf.py zh

Design notes
------------
* PyMuPDF only. System fonts are embedded: Times/Arial for English, SimSun/SimHei
  for Chinese, so Latin text inside a Chinese paragraph still renders correctly.
* Full-width bands (title, abstract, wide figures, tables) alternate with
  two-column text. A band may start below whichever column was last written as
  long as its own height fits, which keeps pages from ending half empty.
* Text heights come from a scratch document measured with identical settings;
  the write box always runs to the page foot so an underestimated height can
  never silently drop a paragraph.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

LANG = (sys.argv[1] if len(sys.argv) > 1 else "en").lower()
if LANG == "zh":
    import manuscript_nature_zh as MS
    OUTNAME = "QEM_Flow_Nature_Format_CN.pdf"
else:
    import manuscript_nature as MS
    OUTNAME = "QEM_Flow_Nature_Format.pdf"

DEFAULT_STYLE = {
    "lang": "en",
    "body_font": "times",
    "body_size": 9.5,
    "body_leading": 12.7,
    "head1_font": "timesbd",
    "head1_size": 11.2,
    "head1_leading": 14.0,
    "head2_font": "timesbd",
    "head2_size": 9.7,
    "head2_leading": 12.2,
    "title_font": "arialbd",
    "title_size": 18.5,
    "title_leading": 22.5,
    "author_font": "arial",
    "author_size": 10.6,
    "cap_size": 7.9,
    "cap_leading": 10.2,
    "tab_size": 7.6,
    "tab_leading": 9.6,
    "ref_size": 7.9,
    "ref_leading": 9.9,
    "indent_chars": 0,
}
STYLE = {**DEFAULT_STYLE, **getattr(MS, "STYLE", {})}

PW, PH = 595.0, 842.0
M_L, M_R = 51.0, 51.0
TOP, BOTTOM = 66.0, 58.0
GUTTER = 17.0
FULL_W = PW - M_L - M_R
COL_W = (FULL_W - GUTTER) / 2.0

FONT_DIR = Path(os.environ.get("ORGCHEM_FONTS_DIR", str(Path(os.environ.get("WINDIR", ".")) / "Fonts")))
FONT_PATHS = {
    "times": str(FONT_DIR / "times.ttf"),
    "timesbd": str(FONT_DIR / "timesbd.ttf"),
    "timesi": str(FONT_DIR / "timesi.ttf"),
    "arial": str(FONT_DIR / "arial.ttf"),
    "arialbd": str(FONT_DIR / "arialbd.ttf"),
    "song": str(FONT_DIR / "simsun.ttc"),
    "hei": str(FONT_DIR / "simhei.ttf"),
}
NEEDED = {
    STYLE["body_font"], STYLE["head1_font"], STYLE["head2_font"],
    STYLE["title_font"], STYLE["author_font"], "times", "timesi", "arial",
}

JUSTIFY = getattr(fitz, "TEXT_ALIGN_JUSTIFY", 3)
LEFT = 0
INK = (0, 0, 0)
RULE = (0.35, 0.35, 0.35)
GRAY = (0.42, 0.42, 0.42)

BODY = dict(font=STYLE["body_font"], size=STYLE["body_size"], leading=STYLE["body_leading"])
CAP = dict(font=STYLE["body_font"], size=STYLE["cap_size"], leading=STYLE["cap_leading"])
TABC = dict(font=STYLE["body_font"], size=STYLE["tab_size"], leading=STYLE["tab_leading"])
REF = dict(font=STYLE["body_font"], size=STYLE["ref_size"], leading=STYLE["ref_leading"])
INDENT = "\u3000" * int(STYLE.get("indent_chars", 0))


def register(page: fitz.Page) -> None:
    for name in NEEDED:
        try:
            page.insert_font(fontname=name, fontfile=FONT_PATHS[name])
        except Exception:
            pass


# Tokens: Latin/number runs stay glued (so "QEM-Flow" never splits), each CJK
# character is its own token, whitespace is its own token.
_TOKEN = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9\.\+\-/%]*)|(\s+)|([\u4e00-\u9fff\u3400-\u4dbf])|(.)"
)
# Characters that may not open a line (they hang past the right margin instead)
NO_START = set("，。、；：？！）】》」』’”%,.;:?!)]}·…")
# Characters that may not close a line
NO_END = set("（【《「『‘“([{")


class CJKEngine:
    """Width-based line breaking with Chinese kinsoku rules, plus per-token drawing.

    PyMuPDF's insert_textbox has no CJK wrapping: it treats a whole Chinese
    sentence as one word and breaks mid-character, which puts full stops at the
    left margin and splits numbers from their units. This engine tokenises the
    paragraph, wraps by measured width, hangs forbidden line-start punctuation,
    and draws each line with per-token positions so justification works for
    scripts without spaces.
    """

    def __init__(self) -> None:
        self._fonts: dict[str, fitz.Font] = {}
        self._w: dict[tuple, float] = {}

    def font(self, name: str) -> fitz.Font:
        f = self._fonts.get(name)
        if f is None:
            f = fitz.Font(fontfile=FONT_PATHS[name])
            self._fonts[name] = f
        return f

    def width(self, name: str, size: float, s: str) -> float:
        key = (name, size, s)
        v = self._w.get(key)
        if v is None:
            v = self.font(name).text_length(s, size)
            self._w[key] = v
        return v

    def tokens(self, text: str) -> list[str]:
        out = []
        for m in _TOKEN.finditer(text):
            tok = m.group(0)
            if tok:
                out.append(tok)
        return out

    def wrap(self, text: str, font: str, size: float, width: float,
             first_width: float | None = None) -> list[list[str]]:
        lines: list[list[str]] = []
        cur: list[str] = []
        cur_w = 0.0
        for tok in self.tokens(text):
            limit = first_width if (not lines and first_width is not None) else width
            tw = self.width(font, size, tok)
            if not cur or cur_w + tw <= limit + 0.5:
                cur.append(tok)
                cur_w += tw
                continue
            if tok in NO_START:
                cur.append(tok)          # hang the punctuation past the margin
                lines.append(cur)
                cur, cur_w = [], 0.0
                continue
            carry = ""
            while cur and cur[-1] in NO_END:  # never end a line on an opening bracket
                carry = cur.pop() + carry
            lines.append(cur)
            cur = ([carry] if carry else []) + [tok]
            cur_w = self.width(font, size, "".join(cur))
        if cur:
            lines.append(cur)
        return lines

    @staticmethod
    def _is_cjk(ch: str) -> bool:
        return "\u3400" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef"

    def draw(self, page: fitz.Page, x: float, y: float, lines: list[list[str]],
             font: str, size: float, leading: float, width: float,
             justify: bool = True, first_indent: float = 0.0, justify_last: bool = False) -> None:
        asc = size * 0.86
        for i, toks in enumerate(lines):
            text = "".join(toks)
            baseline = y + i * leading + asc
            x0 = x + (first_indent if i == 0 else 0.0)
            w0 = width - (first_indent if i == 0 else 0.0)
            lw = self.width(font, size, text)
            # Only stretch gaps between CJK characters, and only if the stretch is
            # modest: otherwise an English-heavy line gets its word spacing blown up.
            gaps = [j for j in range(len(toks) - 1)
                    if not toks[j].isspace() and not toks[j + 1].isspace()
                    and (self._is_cjk(toks[j][-1]) or self._is_cjk(toks[j + 1][0]))]
            last = i == len(lines) - 1
            if justify and (not last or justify_last) and gaps and (w0 - lw) / len(gaps) <= 0.45 * size:
                extra = (w0 - lw) / len(gaps)
                gset = set(gaps)
                cx = x0
                for j, t in enumerate(toks):
                    if not t.isspace():
                        page.insert_text((cx, baseline), t, fontname=font, fontsize=size, color=INK)
                    cx += self.width(font, size, t) + (extra if j in gset else 0.0)
            else:
                page.insert_text((x0, baseline), text, fontname=font, fontsize=size, color=INK)


ENG = CJKEngine()


class Measurer:
    def __init__(self) -> None:
        self.doc = fitz.open()
        self._reset()

    def _reset(self) -> None:
        self.page = self.doc.new_page(width=2400, height=2400)
        register(self.page)
        self.y = 0.0

    def height(self, text: str, font: str, size: float, leading: float, width: float,
               align: int = JUSTIFY) -> float:
        if not text:
            return 0.0
        box = 1600.0
        if self.y + box > 2350:
            self._reset()
        rect = fitz.Rect(0, self.y, width, self.y + box)
        spare = self.page.insert_textbox(
            rect, text, fontname=font, fontsize=size, align=align,
            lineheight=leading / size, color=INK,
        )
        used = box - spare
        self.y += used + 4
        return used


class Builder:
    def __init__(self, doc: fitz.Document, meas: Measurer) -> None:
        self.doc = doc
        self.meas = meas
        self.page: fitz.Page | None = None
        self.page_no = 0
        self.band_top = TOP
        self.y = [TOP, TOP]
        self.col = 0
        self.after_heading = False
        self._new_page()

    def _new_page(self) -> None:
        self.page = self.doc.new_page(width=PW, height=PH)
        self.page_no += 1
        register(self.page)
        if self.page_no > 1:
            self.page.insert_text(
                (M_L, TOP - 20), MS.META["running_head"], fontname=STYLE["body_font"],
                fontsize=7.6, color=GRAY,
            )
            lbl = str(self.page_no - 1)
            f = fitz.Font(fontfile=FONT_PATHS[STYLE["body_font"]])
            tw = f.text_length(lbl, 7.6)
            self.page.insert_text(
                (PW - M_R - tw, TOP - 20), lbl, fontname=STYLE["body_font"],
                fontsize=7.6, color=GRAY,
            )
            self.page.draw_line(
                fitz.Point(M_L, TOP - 12), fitz.Point(PW - M_R, TOP - 12),
                color=(0.8, 0.8, 0.8), width=0.4,
            )
        self.band_top = TOP
        self.y = [TOP, TOP]
        self.col = 0

    def _col_x(self, c: int) -> float:
        return M_L + c * (COL_W + GUTTER)

    def _ensure(self, h: float) -> None:
        while self.y[self.col] + h > PH - BOTTOM:
            if self.col == 0:
                self.col = 1
            else:
                self._new_page()

    def full_start(self, h: float) -> float:
        top = max(self.y[0], self.y[1], self.band_top)
        if top + h > PH - BOTTOM:
            self._new_page()
            top = self.band_top
        return top

    def para(self, s: str, *, space_after: float = 5.6) -> None:
        if LANG == "zh":
            indent = 0.0
            if INDENT and not self.after_heading:
                indent = BODY["size"] * len(INDENT)
            self.after_heading = False
            lines = ENG.wrap(s, BODY["font"], BODY["size"], COL_W,
                             first_width=COL_W - indent if indent else None)
            lead = BODY["leading"]
            i = 0
            guard = 0
            while i < len(lines) and guard < 40:
                guard += 1
                c = self.col
                avail = PH - BOTTOM - self.y[c] - 1.0
                room = int(avail // lead)
                left = len(lines) - i
                if room <= 0:
                    if c == 0:
                        self.col = 1
                    else:
                        self._new_page()
                    continue
                if room >= left:
                    ENG.draw(self.page, self._col_x(c), self.y[c], lines[i:],
                             BODY["font"], BODY["size"], lead, COL_W,
                             first_indent=indent if i == 0 else 0.0)
                    self.y[c] += left * lead + space_after
                    return
                # split the paragraph across the page break instead of stranding it,
                # but never leave a single line behind (widow)
                take = room
                if left - take == 1 and take > 1:
                    take -= 1
                ENG.draw(self.page, self._col_x(c), self.y[c], lines[i:i + take],
                         BODY["font"], BODY["size"], lead, COL_W,
                         first_indent=indent if i == 0 else 0.0, justify_last=True)
                i += take
                self.y[c] = PH - BOTTOM
                if c == 0:
                    self.col = 1
                else:
                    self._new_page()
            return
        if INDENT and not self.after_heading:
            s = INDENT + s
        self.after_heading = False
        h = self.meas.height(s, BODY["font"], BODY["size"], BODY["leading"], COL_W, JUSTIFY)
        for _ in range(3):
            self._ensure(h + 2 + space_after)
            c = self.col
            spare = self.page.insert_textbox(
                fitz.Rect(self._col_x(c), self.y[c], self._col_x(c) + COL_W, PH - BOTTOM),
                s, fontname=BODY["font"], fontsize=BODY["size"], align=JUSTIFY,
                lineheight=BODY["leading"] / BODY["size"], color=INK,
            )
            if spare >= 0:
                self.y[c] += h + space_after
                return
            if c == 0:
                self.col = 1
            else:
                self._new_page()

    def heading(self, s: str, level: int) -> None:
        if level == 1:
            font, size, leading = STYLE["head1_font"], STYLE["head1_size"], STYLE["head1_leading"]
            before, after = 10.0, 3.5
        else:
            font, size, leading = STYLE["head2_font"], STYLE["head2_size"], STYLE["head2_leading"]
            before, after = 7.0, 3.5
        self.after_heading = True
        # keep a level-1 heading with a following sub-heading, a level-2 with one line
        need = 78.0 if level == 1 else 45.0
        if LANG == "zh":
            lines = ENG.wrap(s, font, size, COL_W)
            h = len(lines) * leading
            for _ in range(3):
                self._ensure(max(need, before + h + after))
                c = self.col
                y = self.y[c] + before
                if y + h > PH - BOTTOM:
                    if c == 0:
                        self.col = 1
                    else:
                        self._new_page()
                    continue
                ENG.draw(self.page, self._col_x(c), y, lines, font, size, leading, COL_W, justify=False)
                self.y[c] = y + h + after
                return
            return
        for _ in range(3):
            self._ensure(need)
            c = self.col
            x = self._col_x(c)
            y = self.y[c] + before
            h = self.meas.height(s, font, size, leading, COL_W, LEFT)
            spare = self.page.insert_textbox(
                fitz.Rect(x, y, x + COL_W, PH - BOTTOM), s,
                fontname=font, fontsize=size, align=LEFT,
                lineheight=leading / size, color=INK,
            )
            if spare >= 0:
                self.y[c] = y + h + after
                return
            if c == 0:
                self.col = 1
            else:
                self._new_page()

    def figure(self, path: Path, caption: str, width_class: str) -> None:
        pix = fitz.Pixmap(str(path))
        aspect = pix.height / pix.width
        if width_class == "double":
            w = FULL_W
            h = w * aspect
            if h > 470.0:
                h = 470.0
                w = h / aspect
            cap_lines = ENG.wrap(caption, CAP["font"], CAP["size"], FULL_W) if LANG == "zh" else None
            cap_h = (len(cap_lines) * CAP["leading"]) if cap_lines else self.meas.height(
                caption, CAP["font"], CAP["size"], CAP["leading"], FULL_W, JUSTIFY)
            top = self.full_start(h + 4 + cap_h + 8)
            x = M_L + (FULL_W - w) / 2
            y = top + 2
            self.page.insert_image(fitz.Rect(x, y, x + w, y + h), filename=str(path))
            self.band_top = y + h + 4
            if cap_lines:
                ENG.draw(self.page, M_L, self.band_top, cap_lines,
                         CAP["font"], CAP["size"], CAP["leading"], FULL_W)
            else:
                self.page.insert_textbox(
                    fitz.Rect(M_L, self.band_top, M_L + FULL_W, self.band_top + cap_h + 6),
                    caption, fontname=CAP["font"], fontsize=CAP["size"], align=JUSTIFY,
                    lineheight=CAP["leading"] / CAP["size"], color=INK,
                )
            self.band_top += cap_h + 8
            self.y = [self.band_top, self.band_top]
        else:
            if self.col == 0 and self.y[1] <= self.band_top + 1.5 and self.y[0] > self.band_top + 1.5:
                self.col = 1
            w = COL_W
            h = w * aspect
            cap_lines = ENG.wrap(caption, CAP["font"], CAP["size"], COL_W) if LANG == "zh" else None
            cap_h = (len(cap_lines) * CAP["leading"]) if cap_lines else self.meas.height(
                caption, CAP["font"], CAP["size"], CAP["leading"], COL_W, JUSTIFY)
            total = h + 4 + cap_h + 8
            self._ensure(total)
            c = self.col
            x = self._col_x(c)
            y = self.y[c]
            self.page.insert_image(fitz.Rect(x, y, x + w, y + h), filename=str(path))
            if cap_lines:
                ENG.draw(self.page, x, y + h + 4, cap_lines,
                         CAP["font"], CAP["size"], CAP["leading"], COL_W)
            else:
                self.page.insert_textbox(
                    fitz.Rect(x, y + h + 4, x + w, y + h + 4 + cap_h + 4),
                    caption, fontname=CAP["font"], fontsize=CAP["size"], align=JUSTIFY,
                    lineheight=CAP["leading"] / CAP["size"], color=INK,
                )
            self.y[c] = y + total

    def table(self, spec: dict) -> None:
        widths = spec["widths"]
        cols = [FULL_W * w for w in widths]
        xs = [M_L]
        for c_w in cols:
            xs.append(xs[-1] + c_w)

        cap = spec["caption"]
        cap_lines = ENG.wrap(cap, CAP["font"], CAP["size"], FULL_W) if LANG == "zh" else None
        cap_h = (len(cap_lines) * CAP["leading"]) if cap_lines else self.meas.height(
            cap, CAP["font"], CAP["size"], CAP["leading"], FULL_W, JUSTIFY)
        head, rows = spec["header"], spec["rows"]
        head_h = STYLE["tab_leading"] + 4.0
        row_h = STYLE["tab_leading"] + 3.4
        total = cap_h + 6 + head_h + row_h * len(rows) + 10
        y = self.full_start(total)

        if cap_lines:
            ENG.draw(self.page, M_L, y, cap_lines, CAP["font"], CAP["size"], CAP["leading"], FULL_W)
        else:
            self.page.insert_textbox(
                fitz.Rect(M_L, y, M_L + FULL_W, y + cap_h + 6), cap,
                fontname=CAP["font"], fontsize=CAP["size"], align=JUSTIFY,
                lineheight=CAP["leading"] / CAP["size"], color=INK,
            )
        y += cap_h + 6

        self.page.draw_line(fitz.Point(M_L, y), fitz.Point(M_L + FULL_W, y), color=INK, width=0.7)
        for i, cell in enumerate(head):
            if not cell:
                continue
            self.page.insert_textbox(
                fitz.Rect(xs[i] + 2, y + 2.5, xs[i + 1] - 2, y + head_h), cell,
                fontname=STYLE["head2_font"], fontsize=TABC["size"], align=LEFT, color=INK,
            )
        y += head_h
        self.page.draw_line(fitz.Point(M_L, y), fitz.Point(M_L + FULL_W, y), color=RULE, width=0.4)

        for r in rows:
            for i, cell in enumerate(r):
                self.page.insert_textbox(
                    fitz.Rect(xs[i] + 2, y + 1.5, xs[i + 1] - 2, y + row_h), cell,
                    fontname="times" if cell.isascii() else TABC["font"],
                    fontsize=TABC["size"], align=LEFT, color=INK,
                )
            y += row_h
        self.page.draw_line(fitz.Point(M_L, y), fitz.Point(M_L + FULL_W, y), color=INK, width=0.7)

        self.band_top = y + 12
        self.y = [self.band_top, self.band_top]

    def refs(self, items: list[str]) -> None:
        self.after_heading = False
        for idx, item in enumerate(items, 1):
            label = f"{idx}."
            h = self.meas.height(item, REF["font"], REF["size"], REF["leading"], COL_W - 15, LEFT)
            self._ensure(h + 1.6)
            c = self.col
            x = self._col_x(c)
            self.page.insert_text(
                (x, self.y[c] + REF["size"] - 1), label,
                fontname=REF["font"], fontsize=REF["size"], color=INK,
            )
            self.page.insert_textbox(
                fitz.Rect(x + 15, self.y[c], x + COL_W, self.y[c] + h + 4), item,
                fontname=REF["font"], fontsize=REF["size"], align=LEFT,
                lineheight=REF["leading"] / REF["size"], color=INK,
            )
            self.y[c] += h + 1.6


def head_block(b: Builder) -> None:
    title = MS.META["title"]
    t_size, t_lead = STYLE["title_size"], STYLE["title_leading"]
    th = b.meas.height(title, STYLE["title_font"], t_size, t_lead, FULL_W, LEFT)
    b.page.insert_textbox(
        fitz.Rect(M_L, b.band_top, M_L + FULL_W, b.band_top + th + 6), title,
        fontname=STYLE["title_font"], fontsize=t_size, align=LEFT,
        lineheight=t_lead / t_size, color=INK,
    )
    y = b.band_top + th + 8

    b.page.insert_text((M_L, y + STYLE["author_size"]), MS.META["author"],
                       fontname=STYLE["author_font"], fontsize=STYLE["author_size"], color=INK)
    y += STYLE["author_size"] + 8
    b.page.insert_text((M_L, y + 8), MS.META["affiliation"],
                       fontname=STYLE["body_font"], fontsize=8.6, color=GRAY)
    y += 18
    b.page.draw_line(fitz.Point(M_L, y), fitz.Point(M_L + FULL_W, y), color=(0.72, 0.72, 0.72), width=0.5)
    y += 10

    b.page.insert_text((M_L, y + 9), "摘要", fontname=STYLE["head1_font"], fontsize=10.0, color=INK)
    y += 14
    ah = b.meas.height(MS.ABSTRACT, BODY["font"], BODY["size"], BODY["leading"], FULL_W, JUSTIFY)
    abs_lines = ENG.wrap(MS.ABSTRACT, BODY["font"], BODY["size"], FULL_W) if LANG == "zh" else None
    if abs_lines:
        ah = len(abs_lines) * BODY["leading"]
        ENG.draw(b.page, M_L, y, abs_lines, BODY["font"], BODY["size"], BODY["leading"], FULL_W)
    else:
        b.page.insert_textbox(
            fitz.Rect(M_L, y, M_L + FULL_W, y + ah + 6), MS.ABSTRACT,
            fontname=BODY["font"], fontsize=BODY["size"], align=JUSTIFY,
            lineheight=BODY["leading"] / BODY["size"], color=INK,
        )
    y += ah + 10
    b.page.draw_line(fitz.Point(M_L, y), fitz.Point(M_L + FULL_W, y), color=(0.72, 0.72, 0.72), width=0.5)
    y += 12
    b.band_top = y
    b.y = [y, y]
    b.col = 0


def main() -> None:
    figdir = ROOT / "out" / "paper_figures" / "nature"
    for name in ("fig1.png", "fig2.png", "fig3.png", "fig4.png"):
        if not (figdir / name).exists():
            raise SystemExit(f"Missing figure {figdir / name}; run scripts/generate_nature_figures.py first.")

    legends = {blk["x"]: blk["t2"] for blk in MS.BLOCKS if blk["t"] == "legend"}

    doc = fitz.open()
    b = Builder(doc, Measurer())
    head_block(b)

    for blk in MS.BLOCKS:
        kind = blk["t"]
        if kind == "h1":
            b.heading(blk["x"], 1)
        elif kind == "h2":
            b.heading(blk["x"], 2)
        elif kind == "p":
            b.para(blk["x"])
        elif kind == "fig":
            b.figure(figdir / f"{blk['x']}.png", legends.get(blk["x"], ""), blk.get("width", "double"))
        elif kind == "table":
            b.table(MS.TABLES[blk["x"]])
        elif kind == "refs":
            b.refs(blk["x"])
        elif kind == "legend":
            continue
        else:
            raise ValueError(kind)

    out = ROOT / "out" / "paper" / OUTNAME
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.set_metadata(
        {
            "title": MS.META["title"],
            "author": MS.META["author"],
            "subject": "有机反应与机理预测" if LANG == "zh" else "Organic reaction and mechanism prediction",
            "creator": "QEM-Flow manuscript build",
        }
    )
    doc.save(str(out), garbage=3, deflate=True)
    print(f"lang={LANG} pages={len(doc)} -> {out}")
    doc.close()


if __name__ == "__main__":
    main()