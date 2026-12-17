"""Export all 167 Lu Tao 9th Edition reactions with RDKit mechanism diagrams and multi-index to PDF."""

from __future__ import annotations

import argparse
from collections import defaultdict
import io
import os
from pathlib import Path
import re
import time
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import PIL.Image
import PIL.ImageChops
import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from orgchem_mech.api.knowledge_base import (
    CATALOG_REACTIONS,
    CHAPTER_METADATA,
    CatalogReaction,
    _compose_single_step_svg,
    get_mechanism_spec_for_entry,
)
from orgchem_mech.renderer.svg_composer import render_step_panels


FONT_REG = "MSYH"
FONT_BOLD = "MSYH-Bold"
FONT_SYM = "SegoeSym"

SUB_MAP = {
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
}
SUP_MAP = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-",
}


def register_fonts() -> None:
    """Register Microsoft YaHei (regular/bold) and Segoe UI Symbol for full chemistry glyph support."""
    if FONT_REG not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT_REG, r"C:\Windows\Fonts\msyh.ttc", subfontIndex=0))
    if FONT_BOLD not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT_BOLD, r"C:\Windows\Fonts\msyhbd.ttc", subfontIndex=0))
    if FONT_SYM not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT_SYM, r"C:\Windows\Fonts\seguisym.ttf"))


def fmt_chem_xml(text: str) -> str:
    """Convert Unicode chemistry subscripts/superscripts/symbols into clean ReportLab XML markup."""
    if not text:
        return ""
    text = text.replace("𨦡", "鎓")
    escaped = xml_escape(text)
    out: list[str] = []
    i = 0
    n = len(escaped)
    while i < n:
        ch = escaped[i]
        if ch in SUB_MAP:
            j = i
            buf = []
            while j < n and escaped[j] in SUB_MAP:
                buf.append(SUB_MAP[escaped[j]])
                j += 1
            out.append(f"<sub>{''.join(buf)}</sub>")
            i = j
        elif ch in SUP_MAP:
            j = i
            buf = []
            while j < n and escaped[j] in SUP_MAP:
                buf.append(SUP_MAP[escaped[j]])
                j += 1
            out.append(f"<sup>{''.join(buf)}</sup>")
            i = j
        elif ch in {"⇌", "⇄"}:
            out.append(f'<font name="{FONT_SYM}">{ch}</font>')
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


class AnchorFlowable(Flowable):
    """Zero-height flowable that records exact page number and emits PDF destination & outline."""

    def __init__(
        self,
        dest_key: str,
        page_map: dict[str, int],
        *,
        outline_title: str | None = None,
        outline_level: int = 0,
    ) -> None:
        super().__init__()
        self.dest_key = dest_key
        self.page_map = page_map
        self.outline_title = outline_title
        self.outline_level = outline_level
        self.width = 0
        self.height = 0

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:
        return (0, 0)

    def draw(self) -> None:
        page_num = self.canv.getPageNumber()
        self.page_map[self.dest_key] = page_num
        self.canv.bookmarkPage(self.dest_key)
        if self.outline_title is not None:
            self.canv.addOutlineEntry(
                self.outline_title,
                self.dest_key,
                level=self.outline_level,
                closed=(self.outline_level == 0),
            )


class ChapterTracker(Flowable):
    """Zero-height flowable to update current running chapter title on the canvas."""

    def __init__(self, chapter_title: str) -> None:
        super().__init__()
        self.chapter_title = chapter_title
        self.width = 0
        self.height = 0

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:
        return (0, 0)

    def draw(self) -> None:
        setattr(self.canv, "_current_chapter_title", self.chapter_title)


def render_step_png_bytes(step: Any, lone_pair_display: str, dpi: int = 210) -> tuple[bytes, int, int]:
    """Render a single step using RDKit + curved arrow overlay, auto-crop excess whitespace, and return PNG bytes."""
    panel, _ = render_step_panels(
        step,
        lone_pair_display=lone_pair_display,
        prev_coords_by_map=None,
        show_atom_maps=False,
    )
    cond_for_svg = step.conditions.strip()
    if len(cond_for_svg) > 20:
        cond_for_svg = cond_for_svg[:18] + "…"
    svg_str = _compose_single_step_svg(panel, conditions=cond_for_svg)
    svg_doc = pymupdf.open(stream=svg_str.encode("utf-8"), filetype="svg")
    pix = svg_doc[0].get_pixmap(dpi=dpi, alpha=False)
    pil_img = PIL.Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    bg = PIL.Image.new("RGB", pil_img.size, (255, 255, 255))
    diff = PIL.ImageChops.difference(pil_img, bg)
    bbox = diff.getbbox()
    if bbox is not None:
        pad_x, pad_y = 22, 16
        left = max(0, bbox[0] - pad_x)
        top = max(0, bbox[1] - pad_y)
        right = min(pil_img.width, bbox[2] + pad_x)
        bottom = min(pil_img.height, bbox[3] + pad_y)
        pil_img = pil_img.crop((left, top, right, bottom))
    out_buf = io.BytesIO()
    pil_img.save(out_buf, format="PNG", optimize=True)
    return out_buf.getvalue(), pil_img.width, pil_img.height


def build_styles() -> dict[str, ParagraphStyle]:
    """Create consistent CJK typography styles."""
    base = getSampleStyleSheet()
    return {
        "cover_tag": ParagraphStyle(
            "cover_tag", parent=base["Normal"], fontName=FONT_BOLD, fontSize=10,
            textColor=colors.HexColor("#1D4ED8"), leading=14,
        ),
        "cover_title": ParagraphStyle(
            "cover_title", parent=base["Normal"], fontName=FONT_BOLD, fontSize=24,
            textColor=colors.HexColor("#0F172A"), leading=32, spaceAfter=8,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub", parent=base["Normal"], fontName=FONT_REG, fontSize=12.5,
            textColor=colors.HexColor("#475569"), leading=19, spaceAfter=18,
        ),
        "sec_title": ParagraphStyle(
            "sec_title", parent=base["Normal"], fontName=FONT_BOLD, fontSize=15,
            textColor=colors.HexColor("#0F172A"), leading=21, spaceBefore=6, spaceAfter=6,
        ),
        "sec_sub": ParagraphStyle(
            "sec_sub", parent=base["Normal"], fontName=FONT_REG, fontSize=9.5,
            textColor=colors.HexColor("#64748B"), leading=14, spaceAfter=8,
        ),
        "toc_ch": ParagraphStyle(
            "toc_ch", parent=base["Normal"], fontName=FONT_BOLD, fontSize=10.5,
            textColor=colors.HexColor("#1E3A8A"), leading=15, spaceBefore=6, spaceAfter=2,
            keepWithNext=True,
        ),
        "toc_item": ParagraphStyle(
            "toc_item", parent=base["Normal"], fontName=FONT_REG, fontSize=9.0,
            textColor=colors.HexColor("#1E293B"), leading=13.5,
        ),
        "toc_page": ParagraphStyle(
            "toc_page", parent=base["Normal"], fontName=FONT_REG, fontSize=9.0,
            textColor=colors.HexColor("#475569"), leading=13.5, alignment=2,
        ),
        "ch_title": ParagraphStyle(
            "ch_title", parent=base["Normal"], fontName=FONT_BOLD, fontSize=15.5,
            textColor=colors.white, leading=21,
        ),
        "ch_sub": ParagraphStyle(
            "ch_sub", parent=base["Normal"], fontName=FONT_REG, fontSize=9.5,
            textColor=colors.HexColor("#CBD5E1"), leading=13,
        ),
        "rxn_title": ParagraphStyle(
            "rxn_title", parent=base["Normal"], fontName=FONT_BOLD, fontSize=11.5,
            textColor=colors.HexColor("#0F172A"), leading=16,
        ),
        "rxn_en": ParagraphStyle(
            "rxn_en", parent=base["Normal"], fontName=FONT_REG, fontSize=8.8,
            textColor=colors.HexColor("#64748B"), leading=12.5,
        ),
        "rxn_meta": ParagraphStyle(
            "rxn_meta", parent=base["Normal"], fontName=FONT_REG, fontSize=9.0,
            textColor=colors.HexColor("#334155"), leading=13.5,
        ),
        "rxn_point": ParagraphStyle(
            "rxn_point", parent=base["Normal"], fontName=FONT_REG, fontSize=8.6,
            textColor=colors.HexColor("#475569"), leading=12.5, leftIndent=8,
        ),
        "step_hdr": ParagraphStyle(
            "step_hdr", parent=base["Normal"], fontName=FONT_BOLD, fontSize=9.2,
            textColor=colors.HexColor("#1E40AF"), leading=13,
        ),
        "step_desc": ParagraphStyle(
            "step_desc", parent=base["Normal"], fontName=FONT_REG, fontSize=8.6,
            textColor=colors.HexColor("#475569"), leading=12.5,
        ),
    }


def _draw_cover_page(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(colors.HexColor("#0F172A"))
    canvas.rect(0, h - 22 * mm, w, 22 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor("#2563EB"))
    canvas.rect(0, h - 24 * mm, w, 2 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont(FONT_BOLD, 10)
    canvas.drawString(16 * mm, h - 14 * mm, "ORGCHEM_MECH  ·  CURRICULUM ATLAS & MECHANISM REFERENCE")
    canvas.restoreState()


def _draw_body_page(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    w, h = A4
    ch_title = getattr(canvas, "_current_chapter_title", "目录与索引")
    # Header
    canvas.setStrokeColor(colors.HexColor("#E2E8F0"))
    canvas.setLineWidth(0.6)
    canvas.line(14 * mm, h - 13 * mm, w - 14 * mm, h - 13 * mm)
    canvas.setFont(FONT_REG, 8.2)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(14 * mm, h - 11 * mm, ch_title)
    canvas.drawRightString(w - 14 * mm, h - 11 * mm, "陆涛《有机化学》（第 9 版）全反应机理图鉴")
    # Footer
    stats_label = getattr(doc, "_stats_label", "RDKit 2D 结构渲染 · 确定性机理验证库")
    canvas.line(14 * mm, 12 * mm, w - 14 * mm, 12 * mm)
    canvas.drawString(14 * mm, 7.5 * mm, stats_label)
    canvas.drawRightString(w - 14 * mm, 7.5 * mm, f"第 {canvas.getPageNumber()} 页")
    canvas.restoreState()


def pre_render_all_steps(reactions: list[CatalogReaction]) -> dict[str, list[dict[str, Any]]]:
    """Pre-render all 167 reaction specs and step PNGs once so multi-pass PDF build is fast."""
    rendered: dict[str, list[dict[str, Any]]] = {}
    t0 = time.time()
    for idx, entry in enumerate(reactions, start=1):
        spec = get_mechanism_spec_for_entry(entry)
        step_items: list[dict[str, Any]] = []
        for st in sorted(spec.steps, key=lambda s: s.step_index):
            png_bytes, pw, ph = render_step_png_bytes(st, spec.lone_pair_display, dpi=200)
            step_items.append({
                "step_index": st.step_index,
                "title": st.title,
                "conditions": st.conditions,
                "description": st.description or "",
                "png_bytes": png_bytes,
                "px_w": pw,
                "px_h": ph,
            })
        rendered[entry.id] = step_items
        if idx % 40 == 0 or idx == len(reactions):
            print(f"  Rendered {idx}/{len(reactions)} reactions ({time.time() - t0:.1f}s)", flush=True)
    return rendered


def build_story(
    reactions: list[CatalogReaction],
    rendered_steps: dict[str, list[dict[str, Any]]],
    page_map: dict[str, int],
    styles: dict[str, ParagraphStyle],
    *,
    content_width: float,
    mode: str = "full",
) -> list[Any]:
    """Assemble cover, 3 clickable indexes, and all 167 reaction cards."""
    is_compact = mode == "compact"
    story: list[Any] = []
    chapter_meta_map = {c["chapter_num"]: c for c in CHAPTER_METADATA}

    by_chapter: dict[int, list[CatalogReaction]] = defaultdict(list)
    by_family: dict[str, list[CatalogReaction]] = defaultdict(list)
    named_rxns: list[CatalogReaction] = []

    for r in reactions:
        by_chapter[r.chapter_num].append(r)
        by_family[r.family].append(r)
        if r.is_named:
            named_rxns.append(r)

    total_steps = sum(len(v) for v in rendered_steps.values())
    ch_nums = sorted(by_chapter.keys())
    ch_range_label = f"第 {ch_nums[0]}–{ch_nums[-1]} 章" if ch_nums else "全书章节"

    # --- 1. Cover Page ---
    story.append(Spacer(1, 22 * mm))
    story.append(Paragraph("人民卫生出版社《有机化学》（第 9 版 · 陆涛主编）", styles["cover_tag"]))
    story.append(Spacer(1, 3 * mm))
    cover_title = (
        f"{ch_range_label}反应速览图鉴（仅反应名与过程 · 带索引）"
        if is_compact
        else f"{ch_range_label}全反应机理图鉴（带多维索引）"
    )
    cover_desc = (
        f"基于项目确定性反应库与 RDKit 二维化学结构绘图引擎生成（精简速览版），仅保留反应名称与分步反应过程图，"
        f"覆盖{ch_range_label}共 {len(reactions)} 个反应（{total_steps} 个基元步骤），适合快速检索与复习。"
        if is_compact
        else f"基于项目确定性反应库与 RDKit 二维化学结构绘图引擎生成，收录{ch_range_label}"
             f"共 {len(reactions)} 个典型及命名反应（{total_steps} 个基元反应步骤），附带弯箭头电子推动图示、反应条件、核心考点与可点击跳转索引。"
    )
    story.append(Paragraph(cover_title, styles["cover_title"]))
    story.append(Paragraph(cover_desc, styles["cover_sub"]))

    stats_data = [
        [
            Paragraph(f"<b>{len(reactions)}</b><br/><font size=9 color='#475569'>收录反应总数</font>", styles["rxn_meta"]),
            Paragraph(f"<b>{len(by_chapter)} 章</b><br/><font size=9 color='#475569'>{ch_range_label}</font>", styles["rxn_meta"]),
            Paragraph(f"<b>{len(by_family)} 类</b><br/><font size=9 color='#475569'>附录 A 机理家族</font>", styles["rxn_meta"]),
            Paragraph(f"<b>{len(named_rxns)} 个</b><br/><font size=9 color='#475569'>附录 B 命名反应</font>", styles["rxn_meta"]),
            Paragraph(f"<b>{total_steps} 步</b><br/><font size=9 color='#475569'>RDKit 机理图示</font>", styles["rxn_meta"]),
        ]
    ]
    stats_tbl = Table(stats_data, colWidths=[content_width / 5.0] * 5)
    stats_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(stats_tbl)
    story.append(Spacer(1, 10 * mm))

    nav_rows = [
        [Paragraph('<b>快速导航（点击直达对应索引）</b>', styles["rxn_meta"]), Paragraph("", styles["toc_page"])],
        [Paragraph(f'<a href="#idx_chapters" color="#1D4ED8">索引一：按教材章节总目录（{ch_range_label}，共 {len(reactions)} 反应）</a>', styles["toc_item"]),
         Paragraph(f'p.{page_map.get("idx_chapters", "?")}', styles["toc_page"])],
        [Paragraph('<a href="#idx_families" color="#1D4ED8">索引二：按附录 A 13 大机理家族分类索引</a>', styles["toc_item"]),
         Paragraph(f'p.{page_map.get("idx_families", "?")}', styles["toc_page"])],
        [Paragraph('<a href="#idx_named" color="#1D4ED8">索引三：附录 B 命名反应字母检索表</a>', styles["toc_item"]),
         Paragraph(f'p.{page_map.get("idx_named", "?")}', styles["toc_page"])],
    ]
    nav_tbl = Table(nav_rows, colWidths=[content_width - 22 * mm, 22 * mm])
    nav_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#BFDBFE")),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(nav_tbl)

    story.append(NextPageTemplate("Body"))
    story.append(PageBreak())

    # --- 2. Index 1: By Textbook Chapter ---
    story.append(ChapterTracker("索引一 · 按教材章节总目录"))
    story.append(AnchorFlowable("idx_chapters", page_map, outline_title="索引一：按教材章节总目录", outline_level=0))
    story.append(Paragraph(f"索引一：按教材章节总目录（{ch_range_label}）", styles["sec_title"]))
    story.append(Paragraph("点击任意章节或反应条目即可直接跳转到对应的 RDKit 机理详情页。", styles["sec_sub"]))

    for ch_num in sorted(by_chapter.keys()):
        meta = chapter_meta_map.get(ch_num, {})
        ch_title = meta.get("title", by_chapter[ch_num][0].chapter_title)
        ch_key = f"ch_{ch_num}"
        ch_page = page_map.get(ch_key, "?")
        story.append(Paragraph(
            f'<a href="#{ch_key}" color="#1E3A8A"><b>{xml_escape(ch_title)}</b></a>'
            f' <font size="8.5" color="#64748B">（共 {len(by_chapter[ch_num])} 条 · p.{ch_page}）</font>',
            styles["toc_ch"],
        ))
        rows = []
        for r in by_chapter[ch_num]:
            r_key = f"rxn_{r.id}"
            pno = page_map.get(r_key, "?")
            named_mark = " ★" if r.is_named else ""
            label = f'<a href="#{r_key}" color="#0F172A"><b>[{xml_escape(r.code)}]</b> {fmt_chem_xml(r.name_zh)}{named_mark}</a> <font color="#64748B" size="8">({xml_escape(r.family)})</font>'
            rows.append([
                Paragraph(label, styles["toc_item"]),
                Paragraph(f'<a href="#{r_key}" color="#2563EB">p.{pno}</a>', styles["toc_page"]),
            ])
        tbl = Table(rows, colWidths=[content_width - 18 * mm, 18 * mm])
        tbl.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#F1F5F9")),
            ("TOPPADDING", (0, 0), (-1, -1), 2.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(tbl)

    story.append(PageBreak())

    # --- 3. Index 2: By Appendix A Mechanism Family ---
    story.append(ChapterTracker("索引二 · 附录 A 机理家族分类索引"))
    story.append(AnchorFlowable("idx_families", page_map, outline_title="索引二：按机理家族分类索引", outline_level=0))
    story.append(Paragraph("索引二：按附录 A 机理家族分类索引", styles["sec_title"]))
    story.append(Paragraph(f"按陆涛第 9 版附录 A 共划分为 {len(by_family)} 大核心机理家族，便于跨章节对比同类型电子推动规律。", styles["sec_sub"]))

    for fam in sorted(by_family.keys()):
        fam_items = by_family[fam]
        story.append(Paragraph(
            f'<b>{xml_escape(fam)}</b> <font size="8.5" color="#64748B">（{len(fam_items)} 条）</font>',
            styles["toc_ch"],
        ))
        rows = []
        for r in fam_items:
            r_key = f"rxn_{r.id}"
            pno = page_map.get(r_key, "?")
            rows.append([
                Paragraph(
                    f'<a href="#{r_key}" color="#0F172A"><b>[{xml_escape(r.code)}]</b> {fmt_chem_xml(r.name_zh)}</a>'
                    f' <font color="#64748B" size="8">· 第{r.chapter_num}章</font>',
                    styles["toc_item"],
                ),
                Paragraph(f'<a href="#{r_key}" color="#2563EB">p.{pno}</a>', styles["toc_page"]),
            ])
        tbl = Table(rows, colWidths=[content_width - 18 * mm, 18 * mm])
        tbl.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#F1F5F9")),
            ("TOPPADDING", (0, 0), (-1, -1), 2.0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(tbl)

    story.append(PageBreak())

    # --- 4. Index 3: Appendix B Named Reactions ---
    story.append(ChapterTracker("索引三 · 附录 B 命名反应检索表"))
    story.append(AnchorFlowable("idx_named", page_map, outline_title="索引三：命名反应检索表", outline_level=0))
    story.append(Paragraph("索引三：附录 B 命名反应快速检索表", styles["sec_title"]))
    story.append(Paragraph(f"共收录 {len(named_rxns)} 个核心命名反应（按英文名称首字母顺序排列）。", styles["sec_sub"]))

    named_rows = [[
        Paragraph("<b>编号</b>", styles["toc_item"]),
        Paragraph("<b>英文命名 / 中文名称</b>", styles["toc_item"]),
        Paragraph("<b>家族</b>", styles["toc_item"]),
        Paragraph("<b>页码</b>", styles["toc_page"]),
    ]]
    for r in sorted(named_rxns, key=lambda x: x.name_en.lower()):
        r_key = f"rxn_{r.id}"
        pno = page_map.get(r_key, "?")
        named_rows.append([
            Paragraph(f'<a href="#{r_key}" color="#1E40AF"><b>{xml_escape(r.code)}</b></a>', styles["toc_item"]),
            Paragraph(f'<a href="#{r_key}" color="#0F172A"><b>{xml_escape(r.name_en)}</b><br/><font color="#475569" size="8">{fmt_chem_xml(r.name_zh)}</font></a>', styles["toc_item"]),
            Paragraph(f'<font size="8" color="#475569">{xml_escape(r.family)}</font>', styles["toc_item"]),
            Paragraph(f'<a href="#{r_key}" color="#2563EB">p.{pno}</a>', styles["toc_page"]),
        ])
    ntbl = Table(named_rows, colWidths=[18 * mm, content_width - 67 * mm, 33 * mm, 16 * mm], repeatRows=1)
    ntbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#CBD5E1")),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#E2E8F0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(ntbl)

    # --- 5. Main Body: Chapter by Chapter ---
    for ch_num in sorted(by_chapter.keys()):
        story.append(PageBreak())
        meta = chapter_meta_map.get(ch_num, {})
        ch_title = meta.get("title", by_chapter[ch_num][0].chapter_title)
        ch_sub = meta.get("subtitle", "")
        ch_key = f"ch_{ch_num}"

        story.append(ChapterTracker(ch_title))
        story.append(AnchorFlowable(ch_key, page_map, outline_title=ch_title, outline_level=0))

        banner_cells = [[
            Paragraph(
                f'{xml_escape(ch_title)}',
                styles["ch_title"],
            )
        ]]
        if ch_sub:
            banner_cells.append([Paragraph(f"{xml_escape(ch_sub)}  ·  共 {len(by_chapter[ch_num])} 个反应", styles["ch_sub"])])
        banner = Table(banner_cells, colWidths=[content_width])
        banner.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
            ("TOPPADDING", (0, 0), (-1, 0), 9),
            ("BOTTOMPADDING", (0, -1), (-1, -1), 9),
            ("TOPPADDING", (0, 1), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ]))

        for r_idx, r in enumerate(by_chapter[ch_num]):
            r_key = f"rxn_{r.id}"
            steps = rendered_steps[r.id]

            # Build reaction metadata header block (compact mode keeps only reaction name)
            named_badge = '  <font color="#B45309"><b>[命名反应]</b></font>' if r.is_named else ""
            if is_compact:
                header_parts = [
                    Paragraph(
                        f'<font color="#1D4ED8"><b>[{xml_escape(r.code)}]</b></font> {fmt_chem_xml(r.name_zh)}{named_badge}'
                        f'  <font size="8.2" color="#64748B">{xml_escape(r.name_en)}</font>',
                        styles["rxn_title"],
                    ),
                ]
                hdr_pad_v = 4.5
            else:
                header_parts = [
                    Paragraph(
                        f'<font color="#1D4ED8"><b>[{xml_escape(r.code)}]</b></font> {fmt_chem_xml(r.name_zh)}{named_badge}'
                        f'  <font size="8.5" color="#475569">[{xml_escape(r.family)}]</font>',
                        styles["rxn_title"],
                    ),
                    Paragraph(xml_escape(r.name_en), styles["rxn_en"]),
                    Spacer(1, 1.5 * mm),
                    Paragraph(f'<b>试剂/条件：</b>{fmt_chem_xml(r.reagents)}', styles["rxn_meta"]),
                    Paragraph(f'<b>机理概要：</b>{fmt_chem_xml(r.summary_zh)}', styles["rxn_meta"]),
                ]
                for kp in r.key_points:
                    header_parts.append(Paragraph(f'• {fmt_chem_xml(kp)}', styles["rxn_point"]))
                hdr_pad_v = 6

            hdr_tbl = Table([[header_parts]], colWidths=[content_width])
            hdr_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#CBD5E1")),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor("#2563EB")),
                ("TOPPADDING", (0, 0), (-1, -1), hdr_pad_v),
                ("BOTTOMPADDING", (0, 0), (-1, -1), hdr_pad_v),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]))

            # Build flat step tables (compact mode omits step prose explanation)
            step_tables: list[Table] = []
            max_img_w = content_width - 10 * mm
            max_img_h = (44 if is_compact else 52) * mm
            for st in steps:
                aspect = st["px_h"] / max(st["px_w"], 1)
                draw_w = min(max_img_w, st["px_w"] * (0.31 if is_compact else 0.34))
                draw_h = draw_w * aspect
                if draw_h > max_img_h:
                    draw_h = max_img_h
                    draw_w = draw_h / max(aspect, 1e-6)

                img = Image(io.BytesIO(st["png_bytes"]), width=draw_w, height=draw_h)
                img.hAlign = "CENTER"

                st_cells = [
                    [Paragraph(
                        f'Step {st["step_index"]}：{fmt_chem_xml(st["title"])}'
                        + (f'  <font color="#475569" size="8.5">（{fmt_chem_xml(st["conditions"])}）</font>' if st["conditions"].strip() else ""),
                        styles["step_hdr"],
                    )],
                    [img],
                ]
                if not is_compact and st["description"].strip():
                    st_cells.append([Paragraph(fmt_chem_xml(st["description"]), styles["step_desc"])])

                st_tbl = Table(st_cells, colWidths=[content_width])
                st_tbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ]))
                step_tables.append(st_tbl)

            anchor = AnchorFlowable(r_key, page_map, outline_title=f"[{r.code}] {r.name_zh}", outline_level=1)
            head_flowables: list[Any] = []
            if r_idx == 0:
                head_flowables.extend([banner, Spacer(1, 3.5 * mm)])
            head_flowables.extend([anchor, hdr_tbl])
            if step_tables:
                head_flowables.extend([Spacer(1, 1.5 * mm), step_tables[0]])
                story.append(KeepTogether(head_flowables))
                for extra_tbl in step_tables[1:]:
                    story.append(KeepTogether([Spacer(1, 1.5 * mm), extra_tbl]))
            else:
                story.append(KeepTogether(head_flowables))
            story.append(Spacer(1, 4.0 * mm))

    return story


def generate_pdf(
    output_path: str,
    *,
    mode: str = "full",
    reactions: list[CatalogReaction] | None = None,
    rendered_steps: dict[str, list[dict[str, Any]]] | None = None,
) -> None:
    register_fonts()
    if reactions is None:
        reactions = list(CATALOG_REACTIONS)
    if rendered_steps is None:
        print(f"Loaded {len(reactions)} Lu Tao 9th Ed. reactions. Pre-rendering RDKit step SVGs...", flush=True)
        rendered_steps = pre_render_all_steps(reactions)
    styles = build_styles()

    page_w, page_h = A4
    margin_x = 14 * mm
    content_width = page_w - 2 * margin_x

    total_steps = sum(len(v) for v in rendered_steps.values())
    stats_label = f"RDKit 2D 结构渲染 · 确定性机理验证库（{len(reactions)} 反应 · {total_steps} 步）"

    def make_doc(target: Any) -> BaseDocTemplate:
        doc = BaseDocTemplate(
            target,
            pagesize=A4,
            leftMargin=margin_x,
            rightMargin=margin_x,
            topMargin=16 * mm,
            bottomMargin=15 * mm,
            title="陆涛《有机化学》（第 9 版）反应速览图鉴" if mode == "compact" else "陆涛《有机化学》（第 9 版）全反应机理图鉴",
            author="orgchem_mech",
        )
        setattr(doc, "_stats_label", stats_label)
        cover_frame = Frame(margin_x, 15 * mm, content_width, page_h - 42 * mm, id="cover_frame")
        body_frame = Frame(margin_x, 15 * mm, content_width, page_h - 31 * mm, id="body_frame")
        doc.addPageTemplates([
            PageTemplate(id="Cover", frames=[cover_frame], onPage=_draw_cover_page),
            PageTemplate(id="Body", frames=[body_frame], onPageEnd=_draw_body_page),
        ])
        return doc

    # Pass 1: measure exact page numbers
    page_map: dict[str, int] = {}
    t1 = time.time()
    buf1 = io.BytesIO()
    story1 = build_story(reactions, rendered_steps, page_map, styles, content_width=content_width, mode=mode)
    make_doc(buf1).build(story1)
    print(f"[{mode}] Pass 1 layout done in {time.time() - t1:.1f}s ({len(page_map)} anchors mapped).", flush=True)

    # Pass 2: build final PDF with exact page numbers, clickable links & sidebar bookmarks
    t2 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    page_map_final = dict(page_map)
    story2 = build_story(reactions, rendered_steps, page_map_final, styles, content_width=content_width, mode=mode)
    make_doc(output_path).build(story2)

    shifts = [k for k, v in page_map.items() if page_map_final.get(k) != v]
    if shifts:
        print(f"[{mode}] Pass 2 detected {len(shifts)} minor page shifts; running Pass 3...", flush=True)
        page_map_3 = dict(page_map_final)
        story3 = build_story(reactions, rendered_steps, page_map_3, styles, content_width=content_width, mode=mode)
        make_doc(output_path).build(story3)

    pdf_doc = pymupdf.open(output_path)
    sz_mb = os.path.getsize(output_path) / (1024 ** 2)
    print(f"[{mode}] PDF generated: {output_path} ({len(pdf_doc)} pages, {sz_mb:.2f} MB) in {time.time() - t2:.1f}s.", flush=True)


def main() -> None:
    output_dir = Path(__file__).resolve().parents[1] / "out"
    parser = argparse.ArgumentParser(description="Export Lu Tao 9th Ed. reactions with RDKit diagrams & index to PDF.")
    parser.add_argument(
        "-o",
        "--output",
        default=str(output_dir / "陆涛有机化学第九版_全反应机理图鉴(带索引).pdf"),
        help="Output PDF file path.",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "compact", "both"],
        default="full",
        help="full (detailed), compact (name + process only), or both.",
    )
    parser.add_argument(
        "--compact-output",
        default=str(output_dir / "陆涛有机化学第九版_反应速览版(仅反应名与过程_带索引).pdf"),
        help="Compact PDF output path when --mode=both.",
    )
    parser.add_argument(
        "--min-chapter",
        type=int,
        default=None,
        help="Only include reactions from chapter >= min-chapter.",
    )
    parser.add_argument(
        "--max-chapter",
        type=int,
        default=None,
        help="Only include reactions from chapter <= max-chapter.",
    )
    args = parser.parse_args()
    reactions = list(CATALOG_REACTIONS)
    if args.min_chapter is not None:
        reactions = [r for r in reactions if r.chapter_num >= args.min_chapter]
    if args.max_chapter is not None:
        reactions = [r for r in reactions if r.chapter_num <= args.max_chapter]
    if args.mode == "both":
        print(f"Filtered to {len(reactions)} reactions. Pre-rendering RDKit step SVGs...", flush=True)
        rendered_steps = pre_render_all_steps(reactions)
        generate_pdf(args.output, mode="full", reactions=reactions, rendered_steps=rendered_steps)
        generate_pdf(args.compact_output, mode="compact", reactions=reactions, rendered_steps=rendered_steps)
    else:
        generate_pdf(args.output, mode=args.mode, reactions=reactions)


if __name__ == "__main__":
    main()
