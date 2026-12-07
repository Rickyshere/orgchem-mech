"""Render the Nature-format manuscript to PDF with a hand-rolled two-column engine.

Design notes
------------
* Uses PyMuPDF only; no LaTeX, no pandoc, no reportlab.
* Real system fonts are embedded (Times New Roman for body, Arial for headings),
  so Unicode punctuation, +/- and x render correctly.
* Structure: full-width bands (title, abstract, wide figures, tables) alternate
  with two-column text. A full-width band may only start where both columns are
  still empty, so hitting a wide figure forces a page break - the same trade-off
  every floats-based journal template makes.
* Text height is measured on a scratch document with the same font and leading,
  then written into the real page with justified alignment.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from manuscript_nature import ABSTRACT, BLOCKS, META, TABLES  # noqa: E402

# ---------------------------------------------------------------- geometry (pt)
PW, PH = 595.0, 842.0  # A4
M_L, M_R = 51.0, 51.0  # 18 mm
TOP, BOTTOM = 66.0, 58.0
GUTTER = 17.0
FULL_W = PW - M_L - M_R
COL_W = (FULL_W - GUTTER) / 2.0

FONT_DIR = Path(os.environ.get("ORGCHEM_FONTS_DIR", str(Path(os.environ.get("WINDIR", ".")) / "Fonts")))
FONTS = {
    "times": str(FONT_DIR / "times.ttf"),
    "timesbd": str(FONT_DIR / "timesbd.ttf"),
    "timesi": str(FONT_DIR / "timesi.ttf"),
    "arial": str(FONT_DIR / "arial.ttf"),
    "arialbd": str(FONT_DIR / "arialbd.ttf"),
    "cjk": str(FONT_DIR / "simsun.ttc"),
}
JUSTIFY = getattr(fitz, "TEXT_ALIGN_JUSTIFY", 3)
LEFT = 0

# ---------------------------------------------------------------- style scale
BODY = dict(font="times", size=9.5, leading=12.7)
CAP = dict(font="times", size=7.9, leading=10.2)
TABC = dict(font="times", size=7.6, leading=9.6)
REF = dict(font="times", size=7.9, leading=9.9)

INK = (0, 0, 0)
RULE = (0.35, 0.35, 0.35)
GRAY = (0.42, 0.42, 0.42)


class Measurer:
    """Measure rendered height of a text block with the exact same settings."""

    def __init__(self) -> None:
        self.doc = fitz.open()
        self._reset()

    def _reset(self) -> None:
        self.page = self.doc.new_page(width=2400, height=2400)
        for name, path in FONTS.items():
            try:
                self.page.insert_font(fontname=name, fontfile=path)
            except Exception:
                pass
        self.y = 0.0

    def height(self, text: str, font: str, size: float, leading: float, width: float, align: int = JUSTIFY) -> float:
        if not text:
            return 0.0
        box = 1600.0
        if self.y + box > 2350:
            self._reset()
        rect = fitz.Rect(0, self.y, width, self.y + box)
        spare = self.page.insert_textbox(
            rect, text, fontname=font, fontsize=size, align=align, lineheight=leading / size, color=INK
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
        self._new_page()

    # ------------------------------------------------------------- page plumbing
    def _new_page(self) -> None:
        self.page = self.doc.new_page(width=PW, height=PH)
        self.page_no += 1
        for name, path in FONTS.items():
            try:
                self.page.insert_font(fontname=name, fontfile=path)
            except Exception:
                pass
        if self.page_no > 1:
            self.page.insert_text(
                (M_L, TOP - 20), META["running_head"], fontname="timesi", fontsize=7.6, color=GRAY
            )
            page_lbl = str(self.page_no - 1)
            tw = fitz.Font(fontfile=FONTS["times"]).text_length(page_lbl, 7.6)
            self.page.insert_text((PW - M_R - tw, TOP - 20), page_lbl, fontname="times", fontsize=7.6, color=GRAY)
            self.page.draw_line(
                fitz.Point(M_L, TOP - 12), fitz.Point(PW - M_R, TOP - 12), color=(0.8, 0.8, 0.8), width=0.4
            )
        self.band_top = TOP
        self.y = [TOP, TOP]
        self.col = 0

    def _col_x(self, c: int) -> float:
        return M_L + c * (COL_W + GUTTER)

    def _ensure(self, h: float) -> None:
        """Advance to a column that can host h points of text."""
        while self.y[self.col] + h > PH - BOTTOM:
            if self.col == 0:
                self.col = 1
            else:
                self._new_page()

    def full_ready(self) -> None:
        """A full-width band may only start when both columns are at the band top."""
        if self.y[0] > self.band_top + 1.5 or self.y[1] > self.band_top + 1.5:
            self._new_page()

    def full_start(self, h: float) -> float:
        """Return the y where a full-width band may begin.

        A band can start below whichever column has already been written, as long
        as its own height fits on the page. This keeps wide figures and tables from
        wasting the lower half of a page they could share with flowing text.
        """
        top = max(self.y[0], self.y[1], self.band_top)
        if top + h > PH - BOTTOM:
            self._new_page()
            top = self.band_top
        return top

    # ------------------------------------------------------------- primitives
    def text(self, s: str, *, font: str, size: float, leading: float, width: float, x: float, y: float,
             align: int = JUSTIFY, color=INK) -> float:
        h = self.meas.height(s, font, size, leading, width, align)
        rect = fitz.Rect(x, y, x + width, y + h + 2)
        self.page.insert_textbox(
            rect, s, fontname=font, fontsize=size, align=align, lineheight=leading / size, color=color
        )
        return h

    # ------------------------------------------------------------- blocks
    def _write_col(self, s: str, *, font: str, size: float, leading: float, align: int = JUSTIFY) -> float:
        """Kept for callers that want the raw rendered height; text flow uses measurer heights."""
        c = self.col
        x = self._col_x(c)
        y = self.y[c]
        bottom = PH - BOTTOM
        spare = self.page.insert_textbox(
            fitz.Rect(x, y, x + COL_W, bottom), s, fontname=font, fontsize=size,
            align=align, lineheight=leading / size, color=INK,
        )
        return -1.0 if spare < 0 else (bottom - spare)

    def para(self, s: str, *, indent_first: bool = False, space_after: float = 5.6) -> None:
        h = self.meas.height(s, BODY["font"], BODY["size"], BODY["leading"], COL_W, JUSTIFY)
        for attempt in range(3):
            self._ensure(h + 2 + space_after)
            c = self.col
            # box runs to the page foot so a slightly-underestimated height can never
            # silently drop the paragraph; the cursor still advances by the measured
            # height so error does not accumulate across 28 blocks.
            spare = self.page.insert_textbox(
                fitz.Rect(self._col_x(c), self.y[c], self._col_x(c) + COL_W, PH - BOTTOM),
                s, fontname=BODY["font"], fontsize=BODY["size"], align=JUSTIFY,
                lineheight=BODY["leading"] / BODY["size"], color=INK,
            )
            if spare >= 0:
                self.y[c] += h + space_after
                return
            # did not fit after all: advance and retry rather than dropping the text
            if c == 0:
                self.col = 1
            else:
                self._new_page()

    def heading(self, s: str, level: int) -> None:
        size = 11.2 if level == 1 else 9.7
        leading = 14.0 if level == 1 else 12.2
        before = 10.0 if level == 1 else 6.5
        after = 3.5

        # keep the heading with at least one line of body text below it
        # keep a level-1 heading with a following sub-heading, or a level-2 with at
        # least one line of body text; otherwise "Methods" strands at a column foot
        need = 78.0 if level == 1 else 45.0
        self._ensure(need)
        c = self.col
        x = self._col_x(c)
        y = self.y[c] + before
        h = self.meas.height(s, "timesbd", size, leading, COL_W, LEFT)
        spare = self.page.insert_textbox(
            fitz.Rect(x, y, x + COL_W, PH - BOTTOM), s,
            fontname="timesbd", fontsize=size, align=LEFT,
            lineheight=leading / size, color=INK,
        )
        if spare < 0:
            if c == 0:
                self.col = 1
                self.y[1] = max(self.y[1], self.band_top)
            else:
                self._new_page()
            return self.heading(s, level)
        self.y[c] = y + h + after

    def figure(self, path: Path, caption: str, width_class: str, fontinfo: dict) -> None:
        pix = fitz.Pixmap(str(path))
        aspect = pix.height / pix.width
        if width_class == "double":
            w = FULL_W
            h = w * aspect
            max_h = 470.0
            if h > max_h:
                h = max_h
                w = h / aspect
            cap_h = self.meas.height(caption, CAP["font"], CAP["size"], CAP["leading"], FULL_W, JUSTIFY)
            top = self.full_start(h + 4 + cap_h + 8)
            x = M_L + (FULL_W - w) / 2
            y = top + 2
            self.page.insert_image(fitz.Rect(x, y, x + w, y + h), filename=str(path))
            self.band_top = y + h + 4
            self.page.insert_textbox(
                fitz.Rect(M_L, self.band_top, M_L + FULL_W, # bottom
                          self.band_top + cap_h + 4),
                caption, fontname=CAP["font"], fontsize=CAP["size"], align=JUSTIFY,
                lineheight=CAP["leading"] / CAP["size"], color=INK,
            )
            self.band_top += cap_h + 8
            self.y = [self.band_top, self.band_top]
        else:  # single column, flows like text
            # If the left column is already written and the right column is still
            # empty, put a single-column figure on the right: this keeps a wide
            # table that follows from being pushed a whole page down.
            if self.col == 0 and self.y[1] <= self.band_top + 1.5 and self.y[0] > self.band_top + 1.5:
                self.col = 1
            w = COL_W
            h = w * aspect
            cap_h = self.meas.height(caption, CAP["font"], CAP["size"], CAP["leading"], COL_W, JUSTIFY)
            total = h + 4 + cap_h + 8
            self._ensure(total)
            c = self.col
            x = self._col_x(c)
            y = self.y[c]
            self.page.insert_image(fitz.Rect(x, y, x + w, y + h), filename=str(path))
            self.page.insert_textbox(
                fitz.Rect(x, y + h + 4, x + w, y + h + 4 + cap_h + 2),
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
        cap_h = self.meas.height(cap, CAP["font"], CAP["size"], CAP["leading"], FULL_W, JUSTIFY)
        head = spec["header"]
        rows = spec["rows"]
        head_h = 13.2
        row_h = 12.9
        total = cap_h + 6 + head_h + row_h * len(rows) + 10
        top = self.full_start(total)

        y = top
        self.page.insert_textbox(
            fitz.Rect(M_L, y, M_L + FULL_W, y + cap_h + 4), cap,
            fontname=CAP["font"], fontsize=CAP["size"], align=JUSTIFY,
            lineheight=CAP["leading"] / CAP["size"], color=INK,
        )
        y += cap_h + 6

        # header rule
        self.page.draw_line(fitz.Point(M_L, y), fitz.Point(M_L + FULL_W, y), color=INK, width=0.7)
        for i, cell in enumerate(head):
            if not cell:
                continue
            self.page.insert_textbox(
                fitz.Rect(xs[i] + 2, y + 2.5, xs[i + 1] - 2, y + head_h), cell,
                fontname="timesbd", fontsize=TABC["size"], align=LEFT, color=INK,
            )
        y += head_h
        self.page.draw_line(fitz.Point(M_L, y), fitz.Point(M_L + FULL_W, y), color=RULE, width=0.4)

        for r in rows:
            for i, cell in enumerate(r):
                self.page.insert_textbox(
                    fitz.Rect(xs[i] + 2, y + 1.5, xs[i + 1] - 2, y + row_h), cell,
                    fontname="times", fontsize=TABC["size"], align=LEFT, color=INK,
                )
            y += row_h
        self.page.draw_line(fitz.Point(M_L, y), fitz.Point(M_L + FULL_W, y), color=INK, width=0.7)

        self.band_top = y + 12
        self.y = [self.band_top, self.band_top]

    def refs(self, items: list[str]) -> None:
        for idx, item in enumerate(items, 1):
            label = f"{idx}."
            h = self.meas.height(item, REF["font"], REF["size"], REF["leading"], COL_W - 13, LEFT)
            self._ensure(h + 1.4)
            c = self.col
            x = self._col_x(c)
            self.page.insert_text((x, self.y[c] + REF["size"] - 1), label, fontname="times", fontsize=REF["size"], color=INK)
            self.page.insert_textbox(
                fitz.Rect(x + 13, self.y[c], x + COL_W, self.y[c] + h + 2), item,
                fontname=REF["font"], fontsize=REF["size"], align=LEFT,
                lineheight=REF["leading"] / REF["size"], color=INK,
            )
            self.y[c] += h + 1.4


def head_block(b: Builder) -> None:
    title = META["title"]
    t_size, t_lead = 18.5, 22.5
    th = b.meas.height(title, "arialbd", t_size, t_lead, FULL_W, LEFT)
    b.page.insert_textbox(
        fitz.Rect(M_L, b.band_top, M_L + FULL_W, b.band_top + th + 4), title,
        fontname="arialbd", fontsize=t_size, align=LEFT, lineheight=t_lead / t_size, color=INK,
    )
    y = b.band_top + th + 8

    b.page.insert_text((M_L, y + 8), META["author"], fontname="arial", fontsize=10.6, color=INK)
    y += 16
    b.page.insert_text(
        (M_L, y + 6), META["affiliation"], fontname="timesi", fontsize=8.4, color=GRAY
    )
    y += 16

    y += 4
    b.page.draw_line(fitz.Point(M_L, y), fitz.Point(M_L + FULL_W, y), color=(0.72, 0.72, 0.72), width=0.5)
    y += 10

    b.page.insert_text((M_L, y + 8), "Abstract", fontname="arialbd", fontsize=9.4, color=INK)
    y += 13
    ah = b.meas.height(ABSTRACT, "times", 9.3, 12.4, FULL_W, JUSTIFY)
    b.page.insert_textbox(
        fitz.Rect(M_L, y, M_L + FULL_W, y + ah + 2), ABSTRACT,
        fontname="times", fontsize=9.3, align=JUSTIFY, lineheight=12.4 / 9.3, color=INK,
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

    legends = {blk["x"]: blk["t2"] for blk in BLOCKS if blk["t"] == "legend"}

    doc = fitz.open()
    b = Builder(doc, Measurer())
    head_block(b)

    for blk in BLOCKS:
        kind = blk["t"]
        if kind == "h1":
            b.heading(blk["x"], 1)
        elif kind == "h2":
            b.heading(blk["x"], 2)
        elif kind == "p":
            b.para(blk["x"])
        elif kind == "fig":
            key = blk["x"]
            b.figure(figdir / f"{key}.png", legends.get(key, ""), blk.get("width", "double"), {})
        elif kind == "table":
            b.table(TABLES[blk["x"]])
        elif kind == "refs":
            b.refs(blk["x"])
        elif kind == "legend":
            continue  # consumed above, rendered with the figure
        else:
            raise ValueError(kind)

    out = ROOT / "out" / "paper" / "QEM_Flow_Nature_Format.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.set_metadata(
        {
            "title": META["title"],
            "author": META["author"],
            "subject": "Organic reaction and mechanism prediction",
            "creator": "QEM-Flow manuscript build",
        }
    )
    doc.save(str(out), garbage=3, deflate=True)
    print(f"pages: {len(doc)}")
    print(f"saved -> {out}")
    doc.close()


if __name__ == "__main__":
    main()