"""Small python-docx layer: consistent styles, tables, figures, captions, lists."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree

FONT = "Calibri"
BLACK = RGBColor(0x00, 0x00, 0x00)
REPORT_TITLE = "Case Study Part 2- Comprehensive Model Evaluation & Interpretability"


class Report:
    def __init__(self):
        self.doc = Document()
        props = self.doc.core_properties
        props.title = REPORT_TITLE
        props.subject = "Amazon Beauty recommendation system evaluation"
        props.author = "Albert Kabore"
        props.last_modified_by = "Albert Kabore"
        props.comments = ""
        props.keywords = "recommendation systems; evaluation; interpretability"
        from datetime import datetime, timezone
        props.created = props.modified = datetime(2026, 12, 1, tzinfo=timezone.utc)
        self.fig_n = 0
        self.tab_n = 0
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
        sec.orientation = WD_ORIENT.PORTRAIT
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, side, Inches(1))
        st = self.doc.styles
        normal = st["Normal"]
        normal.font.name, normal.font.size = FONT, Pt(11)
        normal.font.color.rgb = BLACK
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.line_spacing = 1.15
        for lvl, size in ((1, 16), (2, 13), (3, 11.5)):
            h = st[f"Heading {lvl}"]
            h.font.name, h.font.size, h.font.bold = FONT, Pt(size), True
            h.font.color.rgb = BLACK
            rf = h.element.rPr.find(qn("w:rFonts"))
            if rf is not None:
                for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                    rf.attrib.pop(qn(a), None)
                rf.set(qn("w:ascii"), FONT)
                rf.set(qn("w:hAnsi"), FONT)
            h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
        self._footer_page_numbers()

    # ------------------------------------------------------------------ basics
    def _footer_page_numbers(self):
        p = self.doc.sections[0].footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), tag)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            run._r.append(el)
        run.font.size = Pt(9)
        run.font.color.rgb = BLACK

    def h(self, text: str, level: int = 1):
        return self.doc.add_heading(text, level=level)

    def p(self, text: str = "", bold_lead: str | None = None, italic: bool = False, size: float | None = None,
          align=None, color=None):
        para = self.doc.add_paragraph()
        if bold_lead:
            r = para.add_run(bold_lead)
            r.bold = True
        self._rich(para, text, italic=italic, size=size, color=color)
        if align:
            para.alignment = align
        return para

    @staticmethod
    def _rich(para, text: str, italic=False, size=None, color=None):
        """Supports **bold** spans inside text."""
        parts = text.split("**")
        for k, part in enumerate(parts):
            if not part:
                continue
            r = para.add_run(part)
            r.bold = k % 2 == 1
            r.italic = italic
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = color

    def bullets(self, items, style: str = "List Bullet"):
        for it in items:
            para = self.doc.add_paragraph(style=style)
            if isinstance(it, tuple):
                r = para.add_run(it[0])
                r.bold = True
                self._rich(para, it[1])
            else:
                self._rich(para, it)
            para.paragraph_format.space_after = Pt(3)

    def numbered(self, items):
        """Numbered list that always restarts at 1 (Word's List Number style continues across lists)."""
        for k, it in enumerate(items, 1):
            para = self.doc.add_paragraph()
            para.paragraph_format.left_indent = Pt(22)
            para.paragraph_format.first_line_indent = Pt(-16)
            para.paragraph_format.space_after = Pt(3)
            para.add_run(f"{k}.	")
            self._rich(para, it)

    def page_break(self):
        self.doc.add_page_break()

    # ------------------------------------------------------------------ figures & tables
    def caption(self, kind: str, text: str):
        if kind == "Figure":
            self.fig_n += 1
            n = self.fig_n
        else:
            self.tab_n += 1
            n = self.tab_n
        para = self.doc.add_paragraph()
        r = para.add_run(f"{kind} {n}. ")
        r.bold = True
        r.font.size = Pt(9.5)
        r2 = para.add_run(text)
        r2.font.size = Pt(9.5)
        r2.font.color.rgb = BLACK
        para.paragraph_format.space_after = Pt(10)
        if kind == "Table":
            para.paragraph_format.keep_with_next = True
        return n

    def figure(self, path: Path, caption: str, width: float = 6.5):
        if not Path(path).exists():
            self.p(f"[figure missing: {Path(path).name}]", italic=True)
            return
        self.doc.add_picture(str(path), width=Inches(width))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        self.caption("Figure", caption)

    def table(self, df: pd.DataFrame, caption: str, col_widths: list[float] | None = None, font_size: float = 8.5,
              fmt: dict | None = None):
        fmt = fmt or {}
        self.caption("Table", caption)
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        if col_widths is None:
            if str(df.columns[0]) == "Role":
                col_widths = [0.75, 1.25] + [4.5 / (len(df.columns) - 2)] * (len(df.columns) - 2)
            else:
                first = 1.8 if len(df.columns) > 2 else 2.2
                col_widths = [first] + [(6.5 - first) / (len(df.columns) - 1)] * (len(df.columns) - 1)
        t.autofit = False
        for column, width in zip(t.columns, col_widths):
            column.width = Inches(width)
        for j, c in enumerate(df.columns):
            cell = t.rows[0].cells[j]
            cell.text = ""
            r = cell.paragraphs[0].add_run(str(c))
            r.bold = True
            r.font.size = Pt(font_size)
            r.font.color.rgb = BLACK
            _shade(cell, "E6E6E6")
        _repeat_header(t.rows[0])
        for cell in t.rows[0].cells:  # never strand the header row at the bottom of a page
            for para in cell.paragraphs:
                para.paragraph_format.keep_with_next = True
        for k, (_, row) in enumerate(df.iterrows()):
            cells = t.add_row().cells
            for j, c in enumerate(df.columns):
                v = row[c]
                if c in fmt and v is not None and not (isinstance(v, float) and pd.isna(v)):
                    s = fmt[c](v) if callable(fmt[c]) else format(v, fmt[c])
                elif isinstance(v, float):
                    s = "n/a" if pd.isna(v) else f"{v:.4f}"
                else:
                    s = str(v)
                cells[j].text = ""
                r = cells[j].paragraphs[0].add_run(s)
                r.font.size = Pt(font_size)
                if k % 2 == 1:
                    _shade(cells[j], "F2F2F2")
        if col_widths:
            for row in t.rows:
                for j, w in enumerate(col_widths):
                    row.cells[j].width = Inches(w)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def toc(self):
        para = self.doc.add_paragraph()
        run = para.add_run()
        for tag, text in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None)):
            if tag:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), tag)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            run._r.append(el)
        r2 = para.add_run("Right-click and choose 'Update Field' (or press F9) to build the table of contents.")
        r2.italic = True
        r2.font.color.rgb = BLACK
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        r2._r.addnext(end)
        # ask Word to refresh fields on open
        settings = self.doc.settings.element
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        settings.append(upd)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # Fix explicit and inherited font colors, including headers, footers,
        # hyperlinks, and table styles. A Word theme must not recolor the text.
        for part in self.doc.part.package.parts:
            root = getattr(part, "element", None)
            generic_xml = root is None and str(part.partname).startswith("/word/") and str(part.partname).endswith(".xml")
            if generic_xml:
                root = parse_xml(part.blob)
            if root is None:
                continue
            for run in root.iter(qn("w:r")):
                color = run.get_or_add_rPr().get_or_add_color()
                color.set(qn("w:val"), "000000")
            for color in root.iter(qn("w:color")):
                color.set(qn("w:val"), "000000")
                for name in ("w:themeColor", "w:themeTint", "w:themeShade"):
                    color.attrib.pop(qn(name), None)
            if generic_xml:
                part._blob = etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
        self.doc.save(str(path))


def _shade(cell, hex_fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)
