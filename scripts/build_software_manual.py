from __future__ import annotations

from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "docs"
BUILD_DIR = PROJECT_ROOT / "build" / "software_manual"
OUTPUT_PATH = OUTPUT_DIR / "霜衡液冷系统瞬态仿真与控制分析软件_使用说明书与验证案例_Rev2.0.docx"
OVERVIEW_SCREENSHOT = (
    PROJECT_ROOT
    / "artifacts"
    / "browser_audit_20260724_round2"
    / "04-final-overview.png"
)
SCENARIO_SCREENSHOT = (
    PROJECT_ROOT
    / "artifacts"
    / "browser_qa_20260724"
    / "04-scenario-wide-final.png"
)
LOW_FLOW_SCREENSHOT = (
    PROJECT_ROOT
    / "artifacts"
    / "browser_qa_20260724"
    / "05-low-flow-risk-gate.png"
)

FONT_LATIN = "Calibri"
FONT_CJK = "Microsoft YaHei"
FONT_MONO = "Consolas"

NAVY = "203748"
BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
INK = "243447"
MUTED = "667085"
LIGHT_BLUE = "E8EEF5"
LIGHTER_BLUE = "F4F6F9"
LIGHT_GRAY = "F2F4F7"
WHITE = "FFFFFF"
GOLD = "A87900"
GOLD_FILL = "FFF7DF"
RED = "9B1C1C"
RED_FILL = "FDECEC"
GREEN = "256D4A"
GREEN_FILL = "EAF7F0"
GRID = "B8C2CC"

PAGE_WIDTH_DXA = 9360
TABLE_INDENT_DXA = 120
CELL_MARGIN_TOP_BOTTOM = 80
CELL_MARGIN_SIDE = 120


def set_run_font(
    run,
    *,
    name: str = FONT_LATIN,
    east_asia: str = FONT_CJK,
    size: float | None = None,
    color: str | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
) -> None:
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), east_asia)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(
    cell,
    *,
    top: int = CELL_MARGIN_TOP_BOTTOM,
    bottom: int = CELL_MARGIN_TOP_BOTTOM,
    start: int = CELL_MARGIN_SIDE,
    end: int = CELL_MARGIN_SIDE,
) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for tag, value in (("top", top), ("bottom", bottom), ("start", start), ("end", end)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_border(cell, *, color: str = GRID, size: int = 6) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = borders.find(qn(f"w:{edge}"))
        if tag is None:
            tag = OxmlElement(f"w:{edge}")
            borders.append(tag)
        tag.set(qn("w:val"), "single")
        tag.set(qn("w:sz"), str(size))
        tag.set(qn("w:space"), "0")
        tag.set(qn("w:color"), color)


def set_table_geometry(table, widths_dxa: list[int], *, indent_dxa: int = TABLE_INDENT_DXA) -> None:
    if sum(widths_dxa) != PAGE_WIDTH_DXA:
        raise ValueError(f"table widths must total {PAGE_WIDTH_DXA} DXA")
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(PAGE_WIDTH_DXA))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.first_child_found_in("w:tblInd")
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent_dxa))
    tbl_ind.set(qn("w:type"), "dxa")
    layout = tbl_pr.first_child_found_in("w:tblLayout")
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        prevent_row_split(row)
        for index, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(widths_dxa[index]))
            tc_w.set(qn("w:type"), "dxa")
            cell.width = Inches(widths_dxa[index] / 1440)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            set_cell_border(cell)


def ensure_numbering(doc: Document) -> tuple[int, int]:
    numbering = doc.part.numbering_part.element
    abstract_ids = [int(node.get(qn("w:abstractNumId"))) for node in numbering.findall(qn("w:abstractNum"))]
    num_ids = [int(node.get(qn("w:numId"))) for node in numbering.findall(qn("w:num"))]
    next_abstract = max(abstract_ids, default=0) + 1
    next_num = max(num_ids, default=0) + 1

    def add_definition(abstract_id: int, num_id: int, fmt: str, text: str) -> None:
        abstract = OxmlElement("w:abstractNum")
        abstract.set(qn("w:abstractNumId"), str(abstract_id))
        multi = OxmlElement("w:multiLevelType")
        multi.set(qn("w:val"), "singleLevel")
        abstract.append(multi)
        lvl = OxmlElement("w:lvl")
        lvl.set(qn("w:ilvl"), "0")
        start = OxmlElement("w:start")
        start.set(qn("w:val"), "1")
        lvl.append(start)
        num_fmt = OxmlElement("w:numFmt")
        num_fmt.set(qn("w:val"), fmt)
        lvl.append(num_fmt)
        lvl_text = OxmlElement("w:lvlText")
        lvl_text.set(qn("w:val"), text)
        lvl.append(lvl_text)
        suffix = OxmlElement("w:suff")
        suffix.set(qn("w:val"), "tab")
        lvl.append(suffix)
        p_pr = OxmlElement("w:pPr")
        tabs = OxmlElement("w:tabs")
        tab = OxmlElement("w:tab")
        tab.set(qn("w:val"), "num")
        tab.set(qn("w:pos"), "540")
        tabs.append(tab)
        p_pr.append(tabs)
        ind = OxmlElement("w:ind")
        ind.set(qn("w:left"), "540")
        ind.set(qn("w:hanging"), "270")
        p_pr.append(ind)
        lvl.append(p_pr)
        r_pr = OxmlElement("w:rPr")
        fonts = OxmlElement("w:rFonts")
        fonts.set(qn("w:ascii"), FONT_LATIN)
        fonts.set(qn("w:hAnsi"), FONT_LATIN)
        fonts.set(qn("w:eastAsia"), FONT_CJK)
        r_pr.append(fonts)
        lvl.append(r_pr)
        abstract.append(lvl)
        numbering.append(abstract)

        num = OxmlElement("w:num")
        num.set(qn("w:numId"), str(num_id))
        abstract_ref = OxmlElement("w:abstractNumId")
        abstract_ref.set(qn("w:val"), str(abstract_id))
        num.append(abstract_ref)
        numbering.append(num)

    add_definition(next_abstract, next_num, "bullet", "•")
    add_definition(next_abstract + 1, next_num + 1, "decimal", "%1.")
    return next_num, next_num + 1


def assign_numbering(paragraph, num_id: int) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    num_pr = p_pr.find(qn("w:numPr"))
    if num_pr is None:
        num_pr = OxmlElement("w:numPr")
        p_pr.append(num_pr)
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    num_id_node = OxmlElement("w:numId")
    num_id_node.set(qn("w:val"), str(num_id))
    num_pr.append(ilvl)
    num_pr.append(num_id_node)


def restart_numbering_id(doc: Document, base_num_id: int) -> int:
    """Create a new numbering instance so each numbered procedure starts at 1."""
    numbering = doc.part.numbering_part.element
    base = None
    used_ids: list[int] = []
    for num in numbering.findall(qn("w:num")):
        value = num.get(qn("w:numId"))
        if value is not None:
            used_ids.append(int(value))
        if value == str(base_num_id):
            base = num
    if base is None:
        raise ValueError(f"base numbering id {base_num_id} not found")
    abstract_ref = base.find(qn("w:abstractNumId"))
    if abstract_ref is None:
        raise ValueError(f"base numbering id {base_num_id} has no abstract reference")
    new_id = max(used_ids, default=0) + 1
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(new_id))
    new_abstract_ref = OxmlElement("w:abstractNumId")
    new_abstract_ref.set(qn("w:val"), abstract_ref.get(qn("w:val")))
    num.append(new_abstract_ref)
    level_override = OxmlElement("w:lvlOverride")
    level_override.set(qn("w:ilvl"), "0")
    start_override = OxmlElement("w:startOverride")
    start_override.set(qn("w:val"), "1")
    level_override.append(start_override)
    num.append(level_override)
    numbering.append(num)
    return new_id


def add_body(doc: Document, text: str, *, bold_lead: str | None = None) -> None:
    p = doc.add_paragraph(style="Normal")
    if bold_lead and text.startswith(bold_lead):
        lead = p.add_run(bold_lead)
        set_run_font(lead, bold=True, color=INK)
        rest = p.add_run(text[len(bold_lead) :])
        set_run_font(rest, color=INK)
    else:
        run = p.add_run(text)
        set_run_font(run, color=INK)


def add_bullets(doc: Document, items: list[str], bullet_num_id: int) -> None:
    for item in items:
        p = doc.add_paragraph(style="ManualList")
        assign_numbering(p, bullet_num_id)
        run = p.add_run(item)
        set_run_font(run, color=INK)


def add_numbered(doc: Document, items: list[str], decimal_num_id: int) -> None:
    list_num_id = restart_numbering_id(doc, decimal_num_id)
    for item in items:
        p = doc.add_paragraph(style="ManualList")
        assign_numbering(p, list_num_id)
        run = p.add_run(item)
        set_run_font(run, color=INK)


def add_callout(doc: Document, title: str, text: str, *, level: str = "info") -> None:
    if level == "risk":
        fill, accent = RED_FILL, RED
    elif level == "caution":
        fill, accent = GOLD_FILL, GOLD
    elif level == "positive":
        fill, accent = GREEN_FILL, GREEN
    else:
        fill, accent = LIGHTER_BLUE, DARK_BLUE
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [PAGE_WIDTH_DXA])
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(f"{title}  ")
    set_run_font(run, bold=True, color=accent, size=10.5)
    run = p.add_run(text)
    set_run_font(run, color=INK, size=10.2)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_code_block(doc: Document, code: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [PAGE_WIDTH_DXA])
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F7F8FA")
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.05
    for index, line in enumerate(code.splitlines()):
        if index:
            p.add_run().add_break()
        run = p.add_run(line)
        set_run_font(run, name=FONT_MONO, east_asia=FONT_CJK, size=8.7, color="263238")
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    widths_dxa: list[int],
    *,
    font_size: float = 9.0,
) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        set_cell_shading(cell, LIGHT_BLUE)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(header)
        set_run_font(run, size=font_size, color=NAVY, bold=True)
    set_repeat_table_header(table.rows[0])
    prevent_row_split(table.rows[0])
    for row_values in rows:
        row = table.add_row()
        for index, value in enumerate(row_values):
            cell = row.cells[index]
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if index == 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(value)
            set_run_font(run, size=font_size, color=INK)
    set_table_geometry(table, widths_dxa)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="ManualCaption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, size=8.5, color=MUTED)


def add_picture_with_alt(doc: Document, path: Path, caption: str, alt: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    inline = run.add_picture(str(path), width=Inches(6.25))
    doc_pr = inline._inline.docPr
    doc_pr.set("descr", alt)
    doc_pr.set("title", caption)
    add_caption(doc, caption)


def add_page_field(paragraph) -> None:
    run = paragraph.add_run("第 ")
    set_run_font(run, size=8.5, color=MUTED)
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr_text)
    run._r.append(fld_char_end)
    run2 = paragraph.add_run(" 页")
    set_run_font(run2, size=8.5, color=MUTED)


def configure_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_LATIN
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CJK)
    normal.font.color.rgb = RGBColor.from_string(INK)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    for style_name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 18, 10),
        ("Heading 2", 13, BLUE, 14, 7),
        ("Heading 3", 12, DARK_BLUE, 10, 5),
    ):
        style = doc.styles[style_name]
        style.font.name = FONT_LATIN
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CJK)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    list_style = doc.styles.add_style("ManualList", 1)
    list_style.base_style = normal
    list_style.font.name = FONT_LATIN
    list_style.font.size = Pt(10.2)
    list_style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CJK)
    list_style.paragraph_format.left_indent = Inches(0.375)
    list_style.paragraph_format.first_line_indent = Inches(-0.188)
    list_style.paragraph_format.space_after = Pt(4)
    list_style.paragraph_format.line_spacing = 1.25

    caption = doc.styles.add_style("ManualCaption", 1)
    caption.base_style = normal
    caption.font.name = FONT_LATIN
    caption.font.size = Pt(8.5)
    caption.font.italic = True
    caption.font.color.rgb = RGBColor.from_string(MUTED)
    caption._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CJK)
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(8)
    caption.paragraph_format.line_spacing = 1.0


def configure_header_footer(doc: Document) -> None:
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run("霜衡液冷系统瞬态仿真与控制分析软件  |  使用说明书与验证案例")
    set_run_font(run, size=8.5, color=MUTED, bold=True)

    footer = section.footer
    table = footer.add_table(rows=1, cols=2, width=Inches(6.5))
    set_table_geometry(table, [7200, 2160], indent_dxa=0)
    for cell in table.rows[0].cells:
        tc_pr = cell._tc.get_or_add_tcPr()
        borders = tc_pr.first_child_found_in("w:tcBorders")
        if borders is not None:
            tc_pr.remove(borders)
    left = table.cell(0, 0).paragraphs[0]
    left.alignment = WD_ALIGN_PARAGRAPH.LEFT
    left.paragraph_format.space_after = Pt(0)
    run = left.add_run("未经实测标定，仅用于趋势与控制研究")
    set_run_font(run, size=8.2, color=MUTED)
    right = table.cell(0, 1).paragraphs[0]
    right.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    right.paragraph_format.space_after = Pt(0)
    add_page_field(right)


def load_font(size: int, bold: bool = False):
    path = Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc")
    return ImageFont.truetype(str(path), size=size)


def pil_color(value: str) -> str:
    """Convert the six-digit DOCX palette into a Pillow color string."""
    return value if value.startswith("#") else f"#{value}"


def draw_centered_text(draw, box, text, font, fill, spacing=6):
    x0, y0, x1, y1 = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=spacing)
    width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.multiline_text(
        ((x0 + x1 - width) / 2, (y0 + y1 - height) / 2),
        text,
        font=font,
        fill=pil_color(fill),
        align="center",
        spacing=spacing,
    )


def draw_box(draw, box, text, *, fill, outline, title=False):
    draw.rounded_rectangle(
        box,
        radius=20,
        fill=pil_color(fill),
        outline=pil_color(outline),
        width=4,
    )
    draw_centered_text(draw, box, text, load_font(31 if title else 26, bold=title), NAVY if title else INK)


def draw_arrow(draw, start, end, *, color=BLUE, width=7):
    color = pil_color(color)
    draw.line([start, end], fill=color, width=width)
    x1, y1 = end
    x0, y0 = start
    dx, dy = x1 - x0, y1 - y0
    length = max((dx * dx + dy * dy) ** 0.5, 1)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    head = 18
    wing = 10
    p1 = (x1 - ux * head + px * wing, y1 - uy * head + py * wing)
    p2 = (x1 - ux * head - px * wing, y1 - uy * head - py * wing)
    draw.polygon([end, p1, p2], fill=color)


def create_physical_architecture(path: Path) -> None:
    image = Image.new("RGB", (1600, 900), pil_color(WHITE))
    draw = ImageDraw.Draw(image)
    draw.text((70, 42), "物理系统与控制层关系", font=load_font(46, True), fill=pil_color(NAVY))
    draw.text((72, 105), "液体回路、制冷循环和离散保护共享同一时间轴", font=load_font(25), fill=pil_color(MUTED))

    draw.text((90, 190), "冷却液回路", font=load_font(30, True), fill=pil_color(BLUE))
    boxes_top = [
        ((80, 255, 330, 375), "混合水箱"),
        ((410, 255, 660, 375), "泵\nH-Q + 惯性"),
        ((740, 255, 990, 375), "热负载实体"),
        ((1070, 255, 1320, 375), "蒸发器\n液侧/壁面"),
    ]
    for box, text in boxes_top:
        draw_box(draw, box, text, fill=LIGHTER_BLUE, outline=BLUE, title=False)
    for (box_a, _), (box_b, _) in zip(boxes_top, boxes_top[1:]):
        draw_arrow(draw, (box_a[2] + 8, 315), (box_b[0] - 8, 315))
    draw_arrow(draw, (1195, 388), (1195, 425), color=BLUE)
    draw.line([(1195, 425), (205, 425), (205, 388)], fill=pil_color(BLUE), width=7)
    draw_arrow(draw, (205, 425), (205, 388), color=BLUE)

    draw.text((90, 490), "制冷剂回路", font=load_font(30, True), fill=pil_color(GOLD))
    boxes_bottom = [
        ((80, 555, 330, 675), "压缩机"),
        ((410, 555, 660, 675), "冷凝器\n三经验区"),
        ((740, 555, 990, 675), "EEV\n独立过热控制"),
        ((1070, 555, 1320, 675), "蒸发器\n两经验区"),
    ]
    for box, text in boxes_bottom:
        draw_box(draw, box, text, fill=GOLD_FILL, outline=GOLD, title=False)
    for (box_a, _), (box_b, _) in zip(boxes_bottom, boxes_bottom[1:]):
        draw_arrow(draw, (box_a[2] + 8, 615), (box_b[0] - 8, 615), color=GOLD)
    draw.line([(1195, 690), (1195, 750), (205, 750), (205, 690)], fill=pil_color(GOLD), width=7)
    draw_arrow(draw, (205, 750), (205, 690), color=GOLD)

    draw_box(draw, (1370, 255, 1550, 455), "水温 PID\n启停锁定", fill=GREEN_FILL, outline=GREEN)
    draw_box(draw, (1370, 520, 1550, 750), "低流量/防冻\n高低压保护\n最终否决", fill=RED_FILL, outline=RED)
    draw_arrow(draw, (1460, 465), (1460, 510), color=RED)
    draw_arrow(draw, (1360, 350), (1240, 545), color=GREEN)
    image.save(path, quality=95)


def create_solver_flow(path: Path) -> None:
    image = Image.new("RGB", (1600, 960), pil_color(WHITE))
    draw = ImageDraw.Draw(image)
    draw.text((70, 42), "一次仿真的混合求解流程", font=load_font(46, True), fill=pil_color(NAVY))
    draw.text((72, 105), "连续物理状态由刚性积分器推进；控制、锁定与保护在离散节点决策", font=load_font(25), fill=pil_color(MUTED))

    nodes = [
        ((100, 200, 430, 315), "配置/场景\nPydantic 原子校验", LIGHTER_BLUE, BLUE),
        ((585, 200, 915, 315), "初始化\n启动近均压 or 闭环稳态", LIGHTER_BLUE, BLUE),
        ((1070, 200, 1400, 315), "离散控制采样\nPID/启停/保护", GREEN_FILL, GREEN),
        ((1070, 430, 1400, 545), "BDF 分段积分\n失败仅重试一次 Radau", GOLD_FILL, GOLD),
        ((585, 430, 915, 545), "周期内安全根\n高压/低压/冻结立即返回", RED_FILL, RED),
        ((100, 430, 430, 545), "周期末约束与守恒投影\n记录投影前误差", LIGHTER_BLUE, BLUE),
        ((100, 670, 430, 785), "保存时序/事件\n输出网格不增加控制更新", LIGHTER_BLUE, BLUE),
        ((585, 670, 915, 785), "KPI 与五维判定\n完整性/目标/保护/数值/物理", GREEN_FILL, GREEN),
        ((1070, 670, 1400, 785), "网页图表/报告/ZIP\n保留原始 SI 数据", LIGHTER_BLUE, BLUE),
    ]
    for box, text, fill, outline in nodes:
        draw_box(draw, box, text, fill=fill, outline=outline)
    arrows = [
        ((440, 258), (575, 258), BLUE),
        ((925, 258), (1060, 258), BLUE),
        ((1235, 325), (1235, 420), GOLD),
        ((1060, 488), (925, 488), RED),
        ((575, 488), (440, 488), BLUE),
        ((265, 555), (265, 660), BLUE),
        ((440, 728), (575, 728), GREEN),
        ((925, 728), (1060, 728), BLUE),
    ]
    for start, end, color in arrows:
        draw_arrow(draw, start, end, color=color)
    draw.line([(265, 420), (265, 365), (1235, 365), (1235, 325)], fill=pil_color(MUTED), width=4)
    draw.text((520, 335), "下一控制周期循环", font=load_font(22), fill=pil_color(MUTED))
    image.save(path, quality=95)


def add_cover(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(20)
    p.paragraph_format.space_after = Pt(48)
    run = p.add_run("OPERATOR GUIDE · REV 2.0")
    set_run_font(run, size=10, bold=True, color=GOLD)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run("霜衡液冷系统瞬态仿真与控制分析软件")
    set_run_font(run, size=29, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(32)
    run = p.add_run("使用说明书 · 案例讲解 · 验证场景")
    set_run_font(run, size=22, bold=True, color=BLUE)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(54)
    run = p.add_run("从安装、配置和六场景操作，到案例读图、验证判据与工程边界")
    set_run_font(run, size=12.5, color=DARK_BLUE)

    for label, value in (
        ("软件版本", "0.1.0"),
        ("说明书版本", "Rev 2.0"),
        ("适用平台", "Windows · Python 3.12 · Streamlit"),
        ("发布日期", "2026-07-25"),
    ):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(4)
        r1 = p.add_run(f"{label}：")
        set_run_font(r1, size=10.5, bold=True, color=MUTED)
        r2 = p.add_run(value)
        set_run_font(r2, size=10.5, color=INK)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(62)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("未经实测标定，仅用于趋势与控制研究；不作为厂家选型、性能承诺或安全认证依据。")
    set_run_font(run, size=10, bold=True, color=RED)
    doc.add_page_break()


def build_document() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    physical_png = BUILD_DIR / "physical_architecture.png"
    solver_png = BUILD_DIR / "solver_flow.png"
    create_physical_architecture(physical_png)
    create_solver_flow(solver_png)

    doc = Document()
    configure_styles(doc)
    configure_header_footer(doc)
    bullet_num_id, decimal_num_id = ensure_numbering(doc)
    doc.core_properties.title = "霜衡液冷系统瞬态仿真与控制分析软件 使用说明书与验证案例"
    doc.core_properties.subject = "液冷系统动态仿真操作、案例讲解与使用验证"
    doc.core_properties.author = "液冷系统动态仿真项目"
    doc.core_properties.keywords = "液冷, 冷水机, 动态仿真, Streamlit, R744, PID, EEV"

    add_cover(doc)

    doc.add_heading("手册用途与结论先行", level=1)
    add_callout(
        doc,
        "一句话定位",
        "本手册用于指导安装、配置、运行、读图、导出和验证。软件本身是控制导向的全瞬态研究工具：它用同一时间轴耦合冷却液回路、压缩制冷循环、执行器惯性、PID、最小开停锁定和保护逻辑，用来研究系统随时间如何变化，而不是替代 Excel 静态选型或厂家性能软件。",
        level="info",
    )
    add_body(
        doc,
        "软件以 Python 3.12 和 Streamlit 构建，内部统一采用 SI 单位，网页按工程习惯显示 ℃、kW、L/min、MPa(a) 等。核心公共接口保持为 SimulationConfig.model_validate_json(...) 和 SimulationEngine.run(config, scenario)，结果对象包含时序、摘要、事件和求解诊断。",
    )
    add_body(doc, "这套软件最适合回答以下问题：")
    add_bullets(
        doc,
        [
            "从暖机状态启动，需要多长时间进入设定温度带？",
            "负载突然升高后，水温峰值、恢复时间、IAE 和压力峰值如何变化？",
            "水箱容积改变后，短时温度变化率和控制器动作有什么差别？",
            "最小运行/停机时间如何阻挡启停请求，安全保护能否越过锁定？",
            "PID 从保守到激进时，温度、执行器和压力响应如何变化？",
            "流量降至约 40% 时，低流量保护能否先于冻结风险恶化动作？",
        ],
        bullet_num_id,
    )
    add_callout(
        doc,
        "不能越界声称",
        "数值收敛、守恒闭合或物理门槛通过，都不能自动证明真实冷水机的制冷量、COP、充注量、阀口径、承压安全或厂家性能。没有实测标定时，输出只能用于趋势、控制逻辑和参数敏感性研究。",
        level="risk",
    )

    doc.add_heading("建议阅读路径", level=2)
    add_numbered(
        doc,
        [
            "首次使用：先看“十分钟快速上手”“网页导航与配置流程”和“六类场景”。",
            "第一次解读：按“批次身份→五维结果矩阵→事件→曲线→点位→诊断”的顺序阅读。",
            "复现实例：直接执行“案例一至案例四”，不要先改高级冷媒参数。",
            "软件验证：按“使用验证场景”逐项记录输入、结果和证据文件。",
            "模型审查或实机接入：再阅读物理架构、求解方法、标定路线和安全边界。",
        ],
        decimal_num_id,
    )

    doc.add_heading("物理与软件架构", level=1)
    add_picture_with_alt(
        doc,
        physical_png,
        "图 1  液体回路、制冷剂回路与控制保护层",
        "液体回路为水箱到泵到热负载到蒸发器再回水箱；制冷剂回路为压缩机到冷凝器到EEV到蒸发器再回压缩机；PID和保护向执行器发出命令。",
    )
    add_body(
        doc,
        "系统按四层理解最清楚：热负载层决定需要带走多少热；冷却液层负责把热从负载搬到蒸发器；制冷剂层负责把热从蒸发器搬到环境；电控层决定压缩机、EEV、旁通和加热器何时、以多大幅度动作。",
    )
    add_table(
        doc,
        ["层级", "主要对象", "软件中的核心问题"],
        [
            ["热负载", "负载功率、负载实体热容、负载-液体 UA", "热量是立即进入冷却液，还是暂存在负载实体中？"],
            ["冷却液", "混合水箱、泵、MEG40、流量、环境散热", "流量和热容如何缓冲温度，低流量何时形成冻结风险？"],
            ["制冷剂", "压缩机、冷凝器、EEV、蒸发器、高低压库存", "质量和能量如何迁移，压力、过热度、过冷度如何演化？"],
            ["控制保护", "水温 PID、EEV 过热度 PID、锁定、保护", "正常调节、执行器限制和安全否决谁拥有最终权限？"],
        ],
        [1600, 3000, 4760],
    )

    doc.add_heading("软件模块分工", level=2)
    add_table(
        doc,
        ["模块", "职责"],
        [
            ["config.py", "Pydantic 严格配置、SI 单位、schema_version=1、禁止未知字段和 NaN/Inf。"],
            ["properties.py", "CoolProp 冷媒/冷却液物性、有效域检查、缓存与 R454C 固定组分快速后端。"],
            ["components.py", "泵、压缩机、阀和区段归一化等部件级模型。"],
            ["moving_boundary.py", "高低压库存、固定维经验区段、数值库存雅可比和活动面导数求解。"],
            ["controls.py", "主温度 PID、独立 EEV 过热度 PID、抗饱和、启停状态机和保护。"],
            ["engine.py", "初始化、分段 BDF/Radau、事件根、守恒投影、时序和诊断。"],
            ["scenarios.py", "六场景组合、阶跃资格、KPI 和负载后新稳态判定。"],
            ["charts/reporting/export", "云图、点位曲线、五维报告、CSV/JSON/ZIP 导出。"],
            ["app.py", "Streamlit 页面、工程单位输入、参数校验、批次身份和交互。"],
        ],
        [1900, 7460],
    )

    doc.add_heading("连续状态和主要方程", level=1)
    add_body(
        doc,
        "当前发动机共有 19 个连续状态。它们不是每个物理位置的无限维分布，而是用于控制研究的集总状态。离散的 PID 积分、压缩机启停、保护锁存和事件记录与这些连续状态共同构成混合系统。",
    )
    add_table(
        doc,
        ["状态组", "数量", "状态内容"],
        [
            ["热状态", "2", "水箱温度、负载实体温度"],
            ["换热器壁温", "5", "蒸发器两相/过热壁温；冷凝器过热/两相/过冷壁温"],
            ["液路", "1", "循环体积流量"],
            ["冷媒库存", "7", "低压、高压、蒸发器两相比例/内部过热幅值、冷凝器过热比例/两相比例/内部过冷幅值"],
            ["执行器", "4", "EEV 开度、热气旁通开度、加热器输出、压缩机转速比例"],
        ],
        [1800, 900, 6660],
    )

    doc.add_heading("液体回路", level=2)
    add_code_block(
        doc,
        "水箱：m_t c_p(T_t) dT_t/dt = Q_load→fluid − Q_fluid→evap + Q_heater + UA_amb(T_amb − T_t)\n"
        "负载：C_L dT_L/dt = Q_L − ε_L m_dot c_p (T_L − T_t)\n"
        "换热效率：ε_L = 1 − exp[−UA_L/(m_dot c_p)]\n"
        "流量惯性：τ_f dV_dot/dt = V_dot_target − V_dot",
    )
    add_body(
        doc,
        "泵目标流量不是直接指定常数，而是泵 H-Q 曲线与系统 K·V_dot² 阻力曲线的交点。阻力还按冷却液当前密度和黏度修正，因此改变介质或温度会改变工作点。CoolProp 成功时，后备密度和比热不会参与轨迹。",
    )

    doc.add_heading("压缩机与阀", level=2)
    add_code_block(
        doc,
        "压缩机质量流量：m_dot_c = V_d · N · speed_fraction · η_v · ρ_suction\n"
        "排气焓：h_dis = h_suc + (h_dis,is − h_suc)/η_is\n"
        "压缩机功率：W_c = m_dot_c(h_dis − h_suc)/η_mech\n"
        "阀质量流量：m_dot_v = C_v[a_leak + (1−a_leak)a]·sqrt(ρ_up·max(Δp,0))",
    )
    add_body(
        doc,
        "压缩机停机时质量流量和功率归零，但 EEV 泄漏、管路等效导通、冷媒库存和换热仍会推动高低压均衡。页面中的等效 EEV 流量系数不是厂家目录 Cv/Kv，不能直接用于真实阀选型。",
    )

    doc.add_heading("冷媒库存与固定维经验区段", level=2)
    add_code_block(
        doc,
        "冷媒状态：x_r = [P_low, P_high, z_e,tp, SH_model, z_c,sh, z_c,tp, SC_model]^T\n"
        "库存：y(x_r) = [M_low, U_low, M_high, U_high]^T\n"
        "瞬时平衡：J_y(x_r) · x_dot_r = f(x_r, u)",
    )
    add_body(
        doc,
        "代码用中心差分计算库存雅可比，扣除三个经验区段比例的一阶目标导数后，求解 4×4 无量纲子矩阵得到压力、内部过热和内部过冷导数。矩阵必须通过秩、条件数、有限性和残差门禁。求得的显式导数再交给 solve_ivp；这不是 SciPy 质量矩阵 DAE 接口。",
    )
    add_callout(
        doc,
        "实现真相",
        "蒸发器两区、冷凝器三区始终存在，区段比例以约 45 s 时间常数追随经验目标。zone_mode_switch 只是跨阈值日志，不代表真实区段消失、方程维数切换或守恒状态重映射。当前实现应称为“固定维经验区段库存模型”，不能宣传成已经完成真实变维移动边界。",
        level="caution",
    )

    doc.add_heading("有符号过热度与过冷度", level=2)
    add_code_block(
        doc,
        "SH_calc = T_suction − T_dew(P_low)\n"
        "SC_calc = T_bubble(P_high) − T_condenser,out",
    )
    add_body(
        doc,
        "公开 time_series、图表、CSV 和报告保留计算值的正负号。负过热度表示吸气点低于露点，可能对应湿吸气、测点不一致或相态模型失配；负过冷度表示冷凝器出口没有形成过冷液体，可能存在阀前闪蒸或点位/模型不一致。R454C 按露点计算过热度、按泡点计算过冷度。",
    )
    add_body(
        doc,
        "内部库存仍保留正的 SH_model 和 SC_model 以维持当前固定相区拓扑，并分别导出为 model_evaporator_superheat_k 与 model_condenser_subcool_k。仅改变公开公式并不能让当前固定拓扑自然预测湿吸气或出口两相；真正实现需要增加出口焓/干度状态和相态模式切换。",
    )

    doc.add_heading("控制、执行器与保护", level=1)
    doc.add_heading("主水温控制", level=2)
    add_body(
        doc,
        "主 PID 使用水箱温度误差 e_T = T_tank − T_set，输出限制在 [-1,1]：正值为制冷需求，负值为恒温/加热需求。D 项采用测量微分，避免设定值阶跃造成微分冲击。制冷需求映射到变速压缩机，热气旁通和加热器用于低负载恒温。",
    )
    add_code_block(doc, "压缩机目标转速比例：s_target = s_min + (1−s_min)·max(demand,0)")

    doc.add_heading("独立 EEV 过热度控制", level=2)
    add_body(
        doc,
        "六个内置完整预设均启用独立 EEV 过热度内环。误差 e_SH = SH_calc − SH_set：过热度高时请求增大开度，过热度低时减小开度。压缩机启动后先保持预置开度；低于关阀阈值后锁存关阀，回升到恢复阈值才解除。",
    )
    add_bullets(
        doc,
        [
            "主温度 PID 不再直接决定 EEV 开度；它主要决定压缩机能力和启停请求。",
            "EEV 开度还受执行器一阶惯性、最大变化率、最小/最大运行开度影响。",
            "启动预置、停机、低过热否决和安全保护期间，EEV 积分保持并跟踪受限目标。",
            "EEV 接近 100% 只能说明控制器在请求更多供液；必须结合过热度、压差、质量流量、充注量和负载后新稳态判断阀容量。",
        ],
        bullet_num_id,
    )

    doc.add_heading("最小开停和最终保护", level=2)
    add_table(
        doc,
        ["决策层", "作用", "是否可被更高层否决"],
        [
            ["水温 PID", "产生制冷/加热需求", "可被执行器限幅、锁定和保护否决"],
            ["执行器与斜坡", "限制压缩机转速、EEV、旁通和加热变化率", "可被安全目标直接置零"],
            ["最小开停状态机", "正常启停必须满足 min_on/min_off", "安全跳机可越过最小运行时间"],
            ["低流量/防冻/高低压", "形成预警、延时跳机或零延时跳机", "最终否决层"],
            ["传感器故障", "NaN/Inf 输入触发失效安全停机", "即使分析性关闭普通保护仍保留"],
        ],
        [1900, 4700, 2760],
    )
    add_body(
        doc,
        "高压、低压和蒸发器壁温冻结边界使用控制周期内部终止根，命中后立即返回并提交安全跳机。低流量延时、预警、PID 与正常开停仍在控制采样点决策；延时只累计连续严格越限，退回预警带会保留预警但清零跳机计时。",
    )
    add_callout(
        doc,
        "保护禁用",
        "网页允许关闭最终保护只用于构造分析性反例，运行前要求二次确认，所有页面和导出都会保留红色提示。真实设备不得据此绕过硬件、PLC 或厂家保护。",
        level="risk",
    )

    doc.add_heading("初始化、求解器与守恒诊断", level=1)
    add_picture_with_alt(
        doc,
        solver_png,
        "图 2  单次仿真的分段积分、离散控制和结果生成流程",
        "配置校验后初始化，随后离散控制、BDF积分、安全根、周期末守恒投影循环，最后形成时序、KPI、报告和导出。",
    )
    doc.add_heading("两种初始化", level=2)
    add_bullets(
        doc,
        [
            "启动降温：暖水箱、压缩机停机、最小停机时间已满足、冷媒近均压且总充注量一致。它不是完整热平衡。",
            "其余五类场景：正式计时前，用有界 least_squares 同时求解 19 个连续状态和 PID 输出，检查导数、充注量、设定温度、压力顺序、区段、执行器、EEV 过热设定和冷凝出口端差。",
            "仅当闭环初态进一步达到机器精度稳态且没有初始保护条件时，才允许解析保持到一次性阶跃；存在低流量等保护条件时仍逐周期推进。",
        ],
        bullet_num_id,
    )

    doc.add_heading("BDF 主路径与 Radau 后备", level=2)
    add_body(
        doc,
        "每个控制采样周期调用 SciPy solve_ivp(method='BDF')。返回后不仅检查 success，还核对是否真正到达区间终点、状态形状是否正确、所有状态是否有限。失败或伪成功时只重试一次 Radau；再次失败立即停止，保留已完成部分、最后 RHS 时刻、事件和诊断，不补造完整曲线。",
    )
    add_table(
        doc,
        ["精度档", "rtol", "atol", "最大步长", "含义"],
        [
            ["快速", "3e-5", "3e-7", "5 s", "用于快速趋势预览"],
            ["标准", "1e-5", "1e-7", "2 s", "默认已复核演示档"],
            ["高精度", "3e-7", "3e-9", "1 s", "仅收紧数值容差，不提升模型保真度"],
        ],
        [1200, 1200, 1200, 1400, 4360],
    )

    doc.add_heading("守恒投影为什么存在", level=2)
    add_body(
        doc,
        "每个控制周期末，程序用总充注量和累计冷媒边界能量作为两个核心约束，修正有限积分误差和有界状态造成的小偏差。先取得严格可行分支，再用 SLSQP 选择离投影前七维缩放状态最近的局部解；优化失败时回退到已验证可行解。",
    )
    add_code_block(
        doc,
        "质量：M_low(x+) + M_high(x+) = M_charge\n"
        "能量：U_r(x_{k+1}+) = U_r(x_k+) + ∫(Q_evap + W_comp − Q_cond)dt",
    )
    add_callout(
        doc,
        "数值边界",
        "这是“7 个冷媒状态 / 2 个守恒量”的欠定数值闭合。局部最小扰动准则减少跳到远处分支，但不证明物理跃迁唯一，也不是区段消失/生成时的真实状态重映射。必须同时查看投影前误差和投影修正量。",
        level="caution",
    )

    doc.add_heading("诊断字段", level=2)
    add_table(
        doc,
        ["诊断", "用途"],
        [
            ["success / message / method", "是否完整、停止原因、实际使用 BDF 或 Radau"],
            ["function_evaluations / runtime_s", "数值求解工作量与墙钟时间"],
            ["mass_drift_fraction", "保存轨迹终态总冷媒质量漂移"],
            ["energy_residual_fraction", "累计系统能量闭合残差"],
            ["maximum_pre_projection_*", "投影前质量/能量误差，防止投影后漂亮数值掩盖原始积分质量"],
            ["maximum_projection_correction_norm", "周期末状态修正幅度"],
            ["warnings", "物性限幅、模型边界或其他降级信息"],
        ],
        [2700, 6660],
    )

    doc.add_heading("内置整机预设与冷媒边界", level=1)
    add_body(
        doc,
        "“加载完整预设”会原子替换充注量、压力锚点、保护阈值、EEV、压缩机、换热器 UA、控制和求解配置。只修改 CoolProp 冷媒名称不会自动重标定任何整机参数，页面会标记为自定义/已修改。",
    )
    add_table(
        doc,
        ["预设", "级别", "关键边界"],
        [
            ["R134a / MEG40", "受约束合成基准", "4 kW、20 L、10 L/min 名义输入；不是厂家容量点。"],
            ["R410A / MEG40 V1", "受约束合成标定", "独立充注、压力、EEV、压缩机和 UA；900 s 启动有完整中短时证据。"],
            ["R32 / MEG40 V1", "物性兼容候选", "A2L；未含厂家包络、泄漏和法规充注量。"],
            ["R290 / MEG40 V1", "物性兼容候选", "A3；仅仿真分析，不提供真实安全充注量。"],
            ["R454C / MEG40 V1", "固定组分物性候选", "R32/R1234yf=21.5/78.5；有温度滑移，不模拟组分分馏。"],
            ["R744 / MEG40 V1", "亚临界物性候选", "独立 10 ℃冷凝器热沉的亚临界教学工况；不代表跨临界机组。"],
        ],
        [2300, 2200, 4860],
    )
    add_callout(
        doc,
        "R744 特别说明",
        "R744/MEG40 完整预设是独立 10 ℃冷凝器热沉下的亚临界候选。另有 transcritical_co2 系统级等效模式，可比较液体侧、控制保护及系统 Q/P 趋势，但其中高侧压力、点位和保护事件属于 reference_* 参考包络；它不求解真实最优高压、气体冷却器、接收器库存、喷射器、承压/泄压或泄漏缺氧过程。",
        level="caution",
    )
    add_body(
        doc,
        "R77 不是有效的 CoolProp/ASHRAE 冷媒编号，软件会明确拒绝，不会静默映射。如果用户意指二氧化碳，必须选择 R744/CO2。",
    )

    doc.add_heading("七类制冷循环架构的使用等级", level=2)
    add_table(
        doc,
        ["循环模式", "当前可运行证据", "允许解释", "不得解释"],
        [
            ["单级压缩", "完整集总瞬态", "液体侧、控制保护、集总冷媒压力/点位和趋势", "厂家容量、真实几何分区和实机标定"],
            ["双级压缩", "有限中间库存的集总双级动态", "三压力层级、两级功率/流量和停机均压趋势", "真实中冷器几何、逐级地图和独立级保护"],
            ["双回路并联", "系统级能量守恒等效", "整机水温、流量、控制、保护及 Q/P 趋势", "A/B 两套真实压力、点位和库存"],
            ["经济器喷气增焓", "系统级能量守恒等效", "系统能力/功率敏感性", "真实喷气质量流、闪蒸罐和第二阀状态"],
            ["复叠式双回路", "系统级能量守恒等效", "液体侧与整机 Q/P 趋势", "LT/HT 两套真实点位、四压力和界面库存"],
            ["自复叠", "系统级能量守恒等效", "总组成、控制和整机趋势", "局部 x/y 组成、分馏和逐组分库存"],
            ["R744 跨临界", "系统级能量守恒等效", "高侧设定影响下的系统趋势", "真实最优高压、气冷器点位和喷射器性能"],
        ],
        [1650, 2200, 2800, 2710],
        font_size=7.9,
    )
    add_callout(
        doc,
        "高级循环的结果命名规则",
        "系统级等效模式中的参考压力、参考点位、参考过热/过冷和参考保护事件必须保留 reference_* 或“参考/等效/名义”字样。真实高低压未求解时，压力保护状态为“不可判定”；参考跳机不能写成真实机组跳机。",
        level="caution",
    )

    doc.add_heading("六类动态场景", level=1)
    add_table(
        doc,
        ["场景 ID", "页面名称", "激励", "主要输出"],
        [
            ["startup_cooldown", "启动降温", "暖态近均压停机状态启动", "首次进带、300 s 稳定保持、压力/冻结裕量"],
            ["load_step", "负载突变", "默认 50%→100%，180 s时于90 s阶跃", "峰值、恢复、IAE、闭环响应、新稳态资格"],
            ["tank_sweep", "水箱容积", "0.5×/1×/2×/4×", "温度变化率、峰值、缓冲效果"],
            ["compressor_lockout", "最小开停", "0.5×/1×/2×时间与同一方波请求", "请求、实际运行、阻挡、剩余锁定"],
            ["pid_compare", "PID 对比", "保守/基准/激进及自定义", "超调、IAE、恢复、执行器变化"],
            ["low_flow_freeze", "低流量冻结", "阻力阶跃至约40%，保护开/关", "保护先后、最低壁温、冻结裕量变化"],
        ],
        [1900, 1500, 2700, 3260],
        font_size=8.6,
    )

    doc.add_heading("启动降温", level=2)
    add_body(
        doc,
        "起点是暖水箱和停机近均压冷媒库存。报告把“求解到达请求终点”“首次进入温控带”“在带内连续保持 300 s”分开。180 s运行即使完整结束，只要没进带就必须判场景目标未达成。保存间隔会影响停留判定，程序包含停留时限处或其后的第一个保存样本。",
    )

    doc.add_heading("负载突变", level=2)
    add_body(
        doc,
        "正式阶跃前先求闭环运行稳态。评价首先检查阶跃前 30 s 基线、阶跃时压缩机是否在线、保护和投影前数值质量；资格不通过时标记“试验无效”，不会把恢复时间、IAE 或 EEV 开度写成性能不合格。",
    )
    add_body(
        doc,
        "有效试验还要求阶跃后 PID 制冷需求、蒸发器能力和压缩机冷媒质量流量按方向响应。末端 60 s 另检查水温/负载温度斜率、储热功率、制冷能力与负载比、执行器漂移、压力和库存、阀后两相覆盖、过热度和冷凝排热方向。水温仍在带内但主要热容持续吸热，只能称为“短时缓冲抑制”，不能称为建立新稳态。",
    )

    doc.add_heading("水箱、锁定、PID和低流量", level=2)
    add_bullets(
        doc,
        [
            "水箱扫描：比较的是相同扰动下的相对缓冲能力；更大水箱通常降低短时 dT/dt，但也可能延长启动时间。",
            "最小开停：使用明确方波请求隔离验证状态机，不代表真实负载自然形成的启停频率；安全跳机仍可立即发生。",
            "PID 对比：保守/基准/激进倍率同时影响动态，评价必须结合温度、执行器饱和、压力和保护，而不能只看水温曲线是否平滑。",
            "低流量冻结：保护禁用轨迹明确标记为“仅仿真分析”。R134a/R410A使用独立低温风险演示充注和设定值，不是同一20 ℃机组的宽温区外推；未知冷媒不自动套用。",
        ],
        bullet_num_id,
    )

    doc.add_heading("网页操作说明", level=1)
    if OVERVIEW_SCREENSHOT.exists():
        add_picture_with_alt(
            doc,
            OVERVIEW_SCREENSHOT,
            "图 3  网页概览、系统结构与顶部运行入口",
            "网页左侧为导航，中间显示系统结构和关键状态，顶部包含批次、导出和运行入口。",
        )

    doc.add_heading("十分钟快速上手", level=2)
    add_numbered(
        doc,
        [
            "启动网页并打开 http://localhost:8501/；确认左下角运行状态为“未运行”而不是连接错误。",
            "进入“系统配置→基础参数”，选择“R134a / MEG40 默认合成基准”，点击“加载完整预设”。",
            "保持单级压缩、水箱参与循环、4 kW、20 L、10 L/min、20 ℃设定和标准精度。",
            "点击“应用并校验参数”；确认出现“校验通过”，并查看应用前后差异。无变化也应得到明确判定。",
            "进入“场景选择”，先选择“启动降温”，把仿真时长设为 900 s，以便拥有进入控制带后连续 300 s 的观察窗口。",
            "运行后先看概览和五维结果矩阵；只有轨迹完整时，才继续查看场景目标、保护、数值质量和物理一致性。",
            "依次打开“时序曲线”“云图总览”“点位数据”“事件日志”和“诊断信息”，确认所有视图属于同一运行 ID。",
            "进入“报告与导出”，下载解读报告和 ZIP；保留配置、manifest、时序、KPI、事件和诊断作为复现证据。",
        ],
        decimal_num_id,
    )
    add_callout(
        doc,
        "最重要的使用习惯",
        "参数应用、显示单位切换和仿真运行是三件不同的事。参数改动后必须重新运行；显示单位只改变页面和报告的表达，不改变内部 SI 数据；旧批次绝不能用当前尚未运行的新配置解释。",
        level="info",
    )

    doc.add_heading("快速启动", level=2)
    add_body(doc, "在 PowerShell 中必须先进入项目目录，再运行脚本：")
    add_code_block(
        doc,
        "Set-Location '<项目目录>\\liquid_cooling_dynamic_sim'\n"
        "Set-ExecutionPolicy -Scope Process Bypass\n"
        ".\\setup.ps1\n"
        ".\\run_app.ps1",
    )
    add_body(
        doc,
        "首次 setup 会创建 .venv、安装依赖并执行项目测试，因此可能需要数分钟；以后通常只需运行 run_app.ps1。浏览器访问 http://localhost:8501/。如需更换端口，可执行 .\\run_app.ps1 -Port 8502。PowerShell 窗口关闭后 Streamlit 服务会停止。",
    )

    doc.add_heading("网页导航与职责", level=2)
    add_table(
        doc,
        ["入口", "主要任务", "使用完成标志"],
        [
            ["概览", "确认场景、时长、预设、循环结构、运行状态和保护摘要", "批次身份与结构符合预期"],
            ["基础参数", "整机预设、冷媒/冷却液、液路、循环架构和高级部件参数", "应用并校验成功，有变更差异"],
            ["控制参数", "PID、最小开停、低流量/防冻阈值和求解配置", "控制周期、保护和精度符合试验计划"],
            ["场景选择", "选择六类场景、显示单位并启动单/批量运行", "所有预期工况完成或明确部分失败"],
            ["时序曲线", "查看温度、压力、流量、执行器、质量流和能量响应", "关键变化与事件时间一致"],
            ["云图总览", "快速发现多变量突变、饱和和滞后", "再由曲线/悬停数值确认"],
            ["点位数据", "查看 P1–P4、部件进出口、比焓/密度、SH/SC、干度", "只解释当前模型可发布的点位"],
            ["分析工作台", "工况对齐、P-h、能量流和保护裕量", "字段缺失时保持不可判定"],
            ["事件/诊断", "解释启停、锁定、保护、限幅、数值停止和守恒质量", "不存在未解释的关键事件"],
            ["报告与导出", "生成技术解读并打包可复现证据", "manifest 显示 batch_complete=true"],
        ],
        [1800, 5000, 2560],
        font_size=7.6,
    )

    doc.add_heading("基础参数页", level=2)
    add_numbered(
        doc,
        [
            "选择匹配冷媒的整机预设，先阅读安全分类和模型边界，再点击“加载完整预设”。",
            "填写名义负载、水箱、流量、设定值、初温、环境温度、冷媒和冷却液。",
            "如果更改冷却液名称，必须同时核对冻结点、参考压力、后备密度和比热并显式确认。",
            "需要时展开“制冷回路高级自定义”，分别修改充注与压力、EEV、压缩机、蒸发器和冷凝器。",
            "点击“应用并校验参数”。页面显示校验失败、无变化或应用前/后的差异；失败时旧配置保持不变。",
        ],
        decimal_num_id,
    )
    add_callout(
        doc,
        "校验通过的含义",
        "只表示数值范围、压力顺序、迟滞阈值、泵工作点等软件不变量成立，不表示这些参数已被真实机组标定。修改参数不会自动重算旧批次，必须重新运行场景。",
        level="caution",
    )

    doc.add_heading("六场景动态仿真页", level=2)
    if SCENARIO_SCREENSHOT.exists():
        add_picture_with_alt(
            doc,
            SCENARIO_SCREENSHOT,
            "图 4  场景选择、工程显示单位与运行按钮",
            "六场景页面包含场景选择、显示单位、场景说明和运行按钮；左侧导航可切换结果视图。",
        )
    add_numbered(
        doc,
        [
            "选择场景；检查页面给出的场景激励、低温覆盖或保护禁用提示。",
            "点击“运行所选场景”。批量场景会显示进度，相同配置和场景可以复用缓存。",
            "运行后先确认批次身份：场景、预设、配置短哈希、运行ID和生成时间必须与本次分析一致。",
            "先看结果判定矩阵，再看 KPI、云图、详细时序和制冷循环点位；不要从单一曲线直接下结论。",
        ],
        decimal_num_id,
    )

    doc.add_heading("求解诊断与导出页", level=2)
    add_body(
        doc,
        "该页汇总每个工况的求解器、完整性、质量漂移、能量残差、投影前误差、投影修正、事件和警告。ZIP 包含批次配置 JSON、原始时序 CSV、KPI、事件、诊断、场景规格和批次身份；显示单位切换不会改写导出的 SI 原始数据。",
    )

    doc.add_heading("解读报告页", level=2)
    add_body(
        doc,
        "报告按最近保存批次和有效配置快照重新计算，包含技术摘要、五维结果矩阵、关键发现、温度/压力/点位证据、事件、指标定义、模型方法、限制、建议和待回答问题，可下载 Markdown。它不会用当前已修改但尚未重跑的参数解释旧结果。",
    )

    doc.add_heading("图表、云图与制冷循环点位", level=1)
    doc.add_heading("云图总览", level=2)
    add_table(
        doc,
        ["云图", "纵向内容", "正确用途"],
        [
            ["温度状态", "水箱、负载、蒸发器最低壁温、冷凝器平均壁温", "识别不同集总热状态的相对响应和滞后"],
            ["控制执行器", "请求、运行、锁定、转速、EEV、旁通", "观察离散状态与0–100%执行器是否饱和"],
            ["高低压", "高压侧、低压侧绝对压力", "定位压力峰值、建立压差和保护时序"],
            ["经验区段", "蒸发器/冷凝器经验区段比例", "观察固定维库存的经验相区分配趋势"],
        ],
        [1800, 3100, 4460],
    )
    add_callout(
        doc,
        "云图不是 CFD",
        "横轴是时间，纵轴是集总状态名称，颜色来自离散保存点。纵向不是几何坐标，不能表示温度场、流场、结冰位置或真实换热器长度；跨工况比较必须读取色标数值，不能只比颜色。",
        level="caution",
    )
    add_body(
        doc,
        "单级压缩使用上述四组标准云图；双级、并联、EVI、复叠、自复叠和R744跨临界等系统级等效模式还会显示架构专属的能量分配、级间/回路名义量或参考包络。凡字段带reference_*、nominal或equivalent，均只能解释为参考、名义或等效量，不能改称真实测点。",
    )

    doc.add_heading("详细时序曲线", level=2)
    add_bullets(
        doc,
        [
            "温度响应：水箱、负载、蒸发器最低壁温、设定值和冻结点。",
            "流量与执行器：液体流量、EEV、热气旁通、压缩机转速。",
            "制冷剂压力：高压与低压绝对压力。",
            "经验区段与库存：蒸发器/冷凝器比例和冷媒总库存。",
            "负载阶跃专用证据：负载—蒸发能力、PID—执行器、压缩机—EEV质量流量和热量去向。",
        ],
        bullet_num_id,
    )

    doc.add_heading("P1–P4制冷循环点位", level=2)
    add_table(
        doc,
        ["独立点", "设备接口别名", "说明"],
        [
            ["P1", "蒸发器出口 = 压缩机吸气", "低压侧出口；有冷媒流动时用于计算吸气温度和过热度"],
            ["P2", "压缩机排气 = 冷凝器进口", "压缩机有流量时显示；停机虚拟代数状态在网页断线"],
            ["P3", "冷凝器出口 = EEV阀前", "高压侧液体代理；用于过冷度和阀前状态"],
            ["P4", "EEV阀后 = 蒸发器进口", "按P-H等焓节流重建；仅两相区显示0<q<1干度"],
        ],
        [1100, 3300, 4960],
    )
    add_body(
        doc,
        "界面先选“整机/单一部件”，再选温度、绝对压力、比焓或密度；单一部件可选压缩机、冷凝器、蒸发器和 EEV。质量流量与阀后干度图始终保留。由于未建连接管路压降和热漏，相邻设备接口完全重合是模型定义，不是漏画。",
    )

    doc.add_heading("显示单位", level=2)
    add_table(
        doc,
        ["物理量", "可选显示单位", "注意"],
        [
            ["温度", "℃ / K / ℉", "过热度/过冷度是温差，℃与K数值相同；℉显示Δ℉"],
            ["压力", "bar(a) / MPa(a) / kPa(a) / psi(a)", "全部为绝对压力"],
            ["冷却液流量", "L/min / m³/h", "不改变内部m³/s"],
            ["时间", "s / min", "只影响页面和报告"],
            ["比焓", "kJ/kg / J/kg / Btu/lb", "原始CSV保持J/kg"],
            ["密度", "kg/m³ / lb/ft³", "原始CSV保持kg/m³"],
            ["冷媒质量流量", "kg/s / kg/h / lb/h", "原始CSV保持kg/s"],
        ],
        [1900, 3400, 4060],
    )

    doc.add_heading("结果如何判定", level=1)
    add_body(
        doc,
        "软件故意把“计算完整”“达到场景目标”“没有保护越界”“数值闭合”“制冷循环自洽”拆成五个相互独立的状态。正确解读顺序如下。",
    )
    add_table(
        doc,
        ["维度", "回答的问题", "典型失败含义"],
        [
            ["轨迹完整性", "是否真正到达请求终点？", "物性越界、BDF/Radau失败或非有限状态；只能看部分轨迹"],
            ["场景目标", "启动进带、恢复、新稳态或锁定是否达成？", "窗口不够、没有激励、未恢复或资格不成立"],
            ["保护观察", "保存轨迹和事件是否触及配置阈值？", "警告、延时跳机、即时跳机或传感器故障"],
            ["数值质量", "守恒和投影前误差是否在限值内？", "积分质量不足；不能用投影后闭合掩盖"],
            ["物理一致性", "持续运行窗口中的状态方向是否自洽？", "冷凝排热反向、端差异常、低过热、阀后相态缺失等"],
        ],
        [1900, 3300, 4160],
    )
    add_callout(
        doc,
        "三种“成功”不要混为一谈",
        "求解器成功只表示数值轨迹到达终点；场景成功表示预先定义的温控/锁定/保护目标达成；物理一致性通过只表示当前集总状态没有发现指定矛盾。三者都不是实机性能验收。",
        level="caution",
    )

    doc.add_heading("常用KPI定义", level=2)
    add_table(
        doc,
        ["指标", "软件语义"],
        [
            ["首次进带时间", "水箱温度第一次进入设定值±配置温带；不代表已经稳定"],
            ["稳定时间", "以保存样本判断，某次进带后连续保持300 s的起点"],
            ["峰值温差", "相对设定值的最大绝对温差；负载阶跃按方向识别峰/谷"],
            ["恢复时间", "实际发生越带后，从事件到峰值之后首次回带并满足连续证据；全程未越带时不强造0 s"],
            ["IAE", "误差绝对值对时间积分；比较时必须保持相同窗口和事件定义"],
            ["冻结裕量", "蒸发器最低壁温 − 显式冷却液冻结点；正值仍不等于真实无冰"],
            ["最低流量比", "当前液体流量/名义流量，用于低流量警告和跳机"],
            ["质量漂移/能量残差", "数值闭合指标；还必须联看投影前误差和修正范数"],
            ["新稳态状态", "末端60 s同时满足温度、热量去向、储热、执行器、压力、库存和循环物理门禁"],
        ],
        [2300, 7060],
    )

    doc.add_heading("事件和警告", level=2)
    add_body(
        doc,
        "事件时间线用于解释曲线中的离散变化。常见类别包括压缩机请求/启动/停止/锁定、负载或阻力阶跃、低流量警告/跳机、防冻、高低压、传感器故障、EEV低过热否决/恢复、经验区段标签变化和冷媒模型限幅。阈值进入不等于已经跳机：必须结合延时、事件代码和实际运行状态。",
    )

    doc.add_heading("案例讲解：从运行到工程表述", level=1)
    add_callout(
        doc,
        "案例使用方法",
        "下列案例给出推荐输入、读图顺序、判定分支和报告措辞。数值结果以你实际运行产生的配置哈希、运行 ID、时序 CSV 和事件为准；手册中的默认值是当前 R134a 合成基准，不是产品额定数据。",
        level="info",
    )

    doc.add_heading("案例一：R134a 启动降温", level=2)
    add_table(
        doc,
        ["项目", "推荐设置", "原因"],
        [
            ["预设/循环", "R134a / MEG40；单级压缩；水箱参与", "从证据等级最高、配置最完整的基准开始"],
            ["液路", "20 L；10 L/min；初温30 ℃；设定20 ℃", "观察水箱、负载实体和蒸发器壁面的热惯性"],
            ["负载", "启动场景默认50%，约2 kW", "与场景生成器保持一致"],
            ["控制", "主PID 1.0/0.015/0.5；EEV独立5 K过热度内环", "使用完整预设的配套控制"],
            ["运行时长", "先180 s烟测，再900 s目标验证", "300 s稳定保持必须在首次进带之后仍有足够窗口"],
            ["保存间隔", "2 s或更短", "兼顾事件可读性与停留判定"],
        ],
        [1600, 3400, 4360],
        font_size=8.3,
    )
    add_numbered(
        doc,
        [
            "先看五维结果矩阵：轨迹完整不等于启动目标达成。",
            "在事件日志确认流量建立、压缩机正常启动、EEV启动预置及是否出现锁定、保护、限幅或数值质量停止。",
            "按负载实体温度→水箱温度→蒸发器最低壁温→设定值读取温度时序；首次进带只是阶段性事件。",
            "联合查看压缩机转速、EEV开度、实际过热度、冷媒质量流量和阀后两相干度。EEV满开本身不能证明阀偏小。",
            "最后检查压力、冷凝器排热方向、冻结裕量和投影前数值质量。",
        ],
        decimal_num_id,
    )
    add_table(
        doc,
        ["结果模式", "正确解释", "下一步"],
        [
            ["进入±0.2 ℃并保持300 s", "当前模型内启动目标达成", "固定配置和运行ID后导出证据"],
            ["完整到终点但未进带", "目标未完成，不是求解失败", "延长窗口或检查净制冷、UA和执行器"],
            ["进带但观察不足300 s", "只有首次进带证据", "至少延长至进带时刻+300 s"],
            ["设定值上方形成平台", "蒸发能力接近负载+环境漏热", "联查压缩机能力、EEV供液、UA和流量"],
            ["仅部分轨迹", "只可解释停止前方向和事件", "先处理物性/数值质量，完整KPI屏蔽"],
        ],
        [2100, 3860, 3400],
        font_size=8.2,
    )
    add_callout(
        doc,
        "启动案例报告模板",
        "“本次轨迹[完整/部分]至 [t_end] s，水箱温度于 [t_enter] s 首次进入 [设定值±温带]；[已/未]获得连续300 s保持证据。启动过程中记录 [关键事件]，最低冻结裕量为 [数值] K。该结论仅说明当前合成集总模型下的启动趋势与控制逻辑，不代表真实机组降温时间或容量保证。”",
        level="positive",
    )

    doc.add_heading("案例二：50%→100%负载突变", level=2)
    add_body(
        doc,
        "默认时长达到180 s时，负载于90 s从约2 kW升至4 kW。软件在正式计时前先求闭环运行稳态；评价恢复、IAE或EEV之前，必须先证明这次阶跃试验有效。",
    )
    add_table(
        doc,
        ["资格/响应门槛", "判据", "不满足时的口径"],
        [
            ["阶跃前基线", "连续30 s；至少95%在±0.2 K；斜率≤0.001 K/s；跨度≤0.10 K", "试验无效，不评价性能"],
            ["压缩机状态", "阶跃时在线、已请求、未锁定；冷媒流量>1e-4 kg/s", "激励被停机/锁定污染"],
            ["PID响应", "阶跃后增量至少0.05", "主控制需求不可辨识"],
            ["制冷能力响应", "增加≥100 W且≥基线5%", "能力未形成可辨识增量"],
            ["压缩机冷媒流量", "增加≥5e-4 kg/s且≥基线5%", "冷媒侧响应幅度不足"],
            ["末端新稳态", "温度、储热、能力/负载比、执行器、压力、库存与循环物理联合通过", "只能称瞬态/缓冲，不称持续容量"],
        ],
        [2400, 3900, 3060],
        font_size=8.0,
    )
    add_numbered(
        doc,
        [
            "以90 s负载阶跃事件对齐全部曲线，排除初始化松弛。",
            "确认PID需求、蒸发器能力和压缩机冷媒流量均按升负载方向增加。",
            "按升负载方向寻找水温峰值；只有确实越带、过峰并连续回带时才定义传统恢复时间。全程未越带时恢复时间应为“不适用”，不是0 s。",
            "查看末端60 s的储热功率。如果水温仍在带内但负载实体、水箱或冷媒持续吸热，只能称“短时缓冲抑制”。",
            "只有试验有效、动态响应和负载后新稳态都通过，才允许评价EEV行程是否形成容量限制证据。",
        ],
        decimal_num_id,
    )
    add_callout(
        doc,
        "负载阶跃报告模板",
        "“负载于 [t_step] s 从 [Q1] kW阶跃至 [Q2] kW。阶跃前基线[有效/无效]；阶跃后PID、蒸发能力和压缩机冷媒流量[均/未全部]按预期增加。水温峰值为 [数值]，恢复时间为 [数值/不适用/不可判定]。末端窗口[已建立新稳态/仍有储热或执行器漂移]，因此本结果[可/不可]用于模型内持续负载比较，但不等同于真实4 kW容量验收。”",
        level="positive",
    )

    doc.add_heading("案例三：水箱容积与PID联合取舍", level=2)
    add_body(
        doc,
        "先运行0.5×、1×、2×、4×有效液体容积扫描，再在相同1×容积下运行保守、基准、激进PID。这样可以把“热容缓冲”与“控制器速度”分开，不会把大水箱造成的小温升误认为PID更好。",
    )
    add_table(
        doc,
        ["比较", "优先观察", "正确结论"],
        [
            ["容积0.5×→4×", "阶跃初期dT/dt、峰值、峰值时间、恢复和储热", "大容积通常降低短时温变率，但可能延迟启动/恢复"],
            ["保守→激进PID", "峰值、IAE、振荡、转速/EEV行程、饱和和保护", "快恢复与执行器活动/稳健性是权衡"],
            ["水箱旁通", "直通回路等效容积而非水箱几何", "不得把等效容积结果写成真实水箱混合性能"],
        ],
        [2200, 3900, 3260],
        font_size=8.2,
    )
    add_callout(
        doc,
        "第一性原理解释",
        "液体显热满足 Q≈ρ·V·cp·dT/dt。容积增大时，短时温度变化率通常下降；但负载实体、换热器壁面储热和控制响应同时存在，所以不要求严格按1/V缩放。PID优劣也不能由单一峰值决定。",
        level="info",
    )

    doc.add_heading("案例四：低流量冻结风险与保护对比", level=2)
    if LOW_FLOW_SCREENSHOT.exists():
        add_picture_with_alt(
            doc,
            LOW_FLOW_SCREENSHOT,
            "图 5  低流量冻结场景的风险提示与二次确认",
            "低流量冻结场景包含保护启用和保护禁用分析；禁用保护必须显式确认且仅用于模型风险研究。",
        )
    add_table(
        doc,
        ["项目", "当前默认语义", "解读重点"],
        [
            ["阻力阶跃", "总时长1/3处，使流量约降至40%", "确认实际流量确实进入预警/跳机区"],
            ["低流量预警/跳机", "70%；55%连续5 s", "事件顺序应先预警，再延时跳机"],
            ["冻结预警/跳机", "裕量3 K；裕量1 K连续10 s", "与低流量保护比较先后"],
            ["零冻结裕量", "连续根事件，最终否决", "仅表示集总壁温越过配置冻结边界"],
            ["R134a/R410A低温覆盖", "独立0.8 kg、−22 ℃分析预设", "不是20 ℃机组同充注量外推"],
            ["保护禁用", "仅仿真分析，逐次确认", "绝不授权真实设备旁路保护"],
        ],
        [2200, 3500, 3660],
        font_size=8.1,
    )
    add_numbered(
        doc,
        [
            "先核对工况标签、有效充注量、低温预设和 analysis_scope。",
            "以 flow_resistance_step 对齐两条轨迹，确认保护启用工况出现 low_flow_warning→low_flow_trip→safety_trip/protection_latched。",
            "确认安全停机前冻结裕量仍大于0 K；这验证的是软件状态机顺序，不是实机动作时间。",
            "保护禁用工况若裕量仍为正，只能写“风险上升”；裕量≤0 K也只能写“模型内越过零裕量边界”，不能推断结冰位置、冰量或损伤。",
            "若保护后出现 numerical_quality_gate_stop，只保留停止前事件和端点；停机均压、最低全程裕量和完整KPI不可判定。",
        ],
        decimal_num_id,
    )
    add_callout(
        doc,
        "低流量案例报告模板",
        "“阻力阶跃后流量由 [基线比] 降至 [最低比]；低流量保护于 [时刻] s动作，动作前最低冻结裕量为 [数值] K。[保护禁用]工况的最低裕量为 [数值] K，因此只支持[风险上升/模型内越过零裕量]的结论。若轨迹因数值质量门禁停止，完整冻结KPI不发布。禁止据此绕过真实机组保护。”",
        level="risk",
    )

    doc.add_heading("三个通用解读底线", level=2)
    add_bullets(
        doc,
        [
            "先证明试验有效，再讨论曲线说明什么；部分轨迹和无效试验不得参与性能排名。",
            "先排除储热、保护、锁定和执行器限幅，再讨论持续制冷能力或部件容量。",
            "仿真边界越限不等于实物已经结冰、损坏或不合格；真实结论必须由同步实测和标定支持。",
        ],
        bullet_num_id,
    )

    doc.add_heading("使用验证场景", level=1)
    add_body(
        doc,
        "本章用于验收软件操作、控制逻辑、数值门禁和缩减模型内的趋势关系。它不是冷水机产品验收。每次验证都必须记录场景ID、预设、配置哈希、循环模式、支持等级、运行ID、请求/实际终点和导出文件。",
    )
    add_table(
        doc,
        ["证据等级", "可以证明", "不能证明"],
        [
            ["功能验证", "参数应用、场景运行、页面切换、事件和导出按设计工作", "真实机组性能"],
            ["数值验证", "轨迹与内部守恒/投影质量满足当前门槛", "模型结构必然正确"],
            ["趋势验证", "相同缩减模型下参数变化引起的响应方向", "厂家容量、COP、寿命和法规符合性"],
            ["实机验证", "只有同步实测、参数辨识和独立验证后才可开展", "合成预设不能直接提供"],
        ],
        [1800, 4100, 3460],
        font_size=8.3,
    )
    add_table(
        doc,
        ["数值质量项目", "建议门槛", "越限处理"],
        [
            ["终态冷媒质量漂移", "≤1e-4", "不发布完整数值结论"],
            ["累计能量残差", "≤2e-3", "检查窗口、积分和投影前误差"],
            ["配置充注量误差", "≤2e-4", "检查库存初始化与投影"],
            ["最大投影前质量误差", "≤2e-4", "持续越限触发numerical_quality_gate_stop"],
            ["最大投影前能量误差", "≤2e-3", "持续越限触发numerical_quality_gate_stop"],
            ["投影修正范数", "≤1e-2", "持续越限只保留部分诊断轨迹"],
        ],
        [3000, 2200, 4160],
        font_size=8.4,
    )
    add_callout(
        doc,
        "统一验证顺序",
        "配置与批次身份→轨迹完整性→激励/基线资格→场景目标→保护事件→数值质量→持续物理一致性→工程外推边界。顺序不能颠倒；任何前置门槛不可判定时，后续性能结论都应降级。",
        level="info",
    )

    doc.add_heading("V-01 启动降温", level=2)
    add_table(
        doc,
        ["字段", "验证要求"],
        [
            ["目的", "验证暖态停机、近均压初值启动后的进带和连续300 s保持。"],
            ["前置", "startup_cooldown；完整预设；保护启用；时长覆盖预计进带时间+300 s；输出≤2 s。"],
            ["执行", "运行后依次检查五维矩阵、事件、温度、执行器、压力/点位和诊断。"],
            ["观察", "首次进带、稳定起点、PID、压缩机/EEV、SH/SC、冷媒流量、冻结裕量。"],
            ["通过", "完整到终点；进入±0.2 K；随后按保存样本连续保持300 s；无非预期保护/限幅/数值停止；单级持续物理门槛通过。"],
            ["失败口径", "未进带=目标未达；观察不足=部分验证；部分轨迹=数值/物性诊断，不写机组性能不合格。"],
        ],
        [1650, 7710],
        font_size=8.5,
    )

    doc.add_heading("V-02 负载突变", level=2)
    add_table(
        doc,
        ["字段", "验证要求"],
        [
            ["目的", "验证50%→100%负载后的闭环方向、峰值/回带和负载后新稳态。"],
            ["前置", "load_step；180 s以上；30 s稳定基线；阶跃时压缩机在线、已请求且未锁定；保护启用。"],
            ["执行", "以90 s事件对齐；核对PID、蒸发能力和压缩机冷媒流量增量，再评价温度与末端60 s。"],
            ["通过", "基线资格通过；PID增量≥0.05；能力增加≥100 W且≥5%；压缩机流量增加≥5e-4 kg/s且≥5%；越带后回带并形成联合新稳态。"],
            ["失败口径", "基线/压缩机/保护/数值前提失败称“试验无效”；水温在带但仍储热称“短时缓冲”；无越带时恢复时间为不适用。"],
        ],
        [1650, 7710],
        font_size=8.4,
    )

    doc.add_heading("V-03 有效液体容积扫描", level=2)
    add_table(
        doc,
        ["字段", "验证要求"],
        [
            ["目的", "验证相同负载阶跃下热容增大对短时dT/dt、峰值和响应时间的影响。"],
            ["前置", "tank_sweep四个工况配置相同；水箱参与时扫描水箱容积，旁通时只称直通回路等效容积。"],
            ["执行", "按事件对齐0.5×/1×/2×/4×曲线，联看峰值、IAE、储热和执行器。"],
            ["通过", "四条轨迹完整；随容积增大，阶跃初期温变率总体非增；同时披露恢复或启动变慢的代价。"],
            ["失败口径", "趋势反向先查拓扑/哈希/事件；单个工况不完整时不得做四工况排名；不要求严格1/V缩放。"],
        ],
        [1650, 7710],
        font_size=8.5,
    )

    doc.add_heading("V-04 压缩机最小开停时间", level=2)
    add_table(
        doc,
        ["字段", "验证要求"],
        [
            ["目的", "验证正常启停请求受最小运行/停机时间约束，安全保护仍可立即否决。"],
            ["前置", "compressor_lockout；0.5×/1×/2×；时长覆盖最大倍率的完整开和停区间；无竞争保护。"],
            ["执行", "对照方波请求、实际运行、request_blocked、剩余锁定和启停事件。"],
            ["通过", "观察到请求与实际状态不一致及正锁定时间；相邻正常停机/启动间隔分别不小于有效最小运行/停机时间。"],
            ["失败口径", "只有一次阻挡而无完整相邻事件称“部分验证”；安全跳机越过最小运行时间是正确最终否决，不是锁定失败。"],
        ],
        [1650, 7710],
        font_size=8.5,
    )

    doc.add_heading("V-05 PID 参数对比", level=2)
    add_table(
        doc,
        ["字段", "验证要求"],
        [
            ["目的", "比较保守0.6/0.5/0.5、基准1/1/1和激进1.5/2.0/0.7的速度、波动和执行器代价。"],
            ["前置", "pid_compare；同一稳态、负载阶跃、保护和部件配置；三条轨迹均完整。"],
            ["执行", "比较峰值、IAE、恢复、振荡、转速/EEV行程、饱和、保护和末端储热。"],
            ["通过", "三组初态和激励一致、无保护/限幅污染；推荐结论同时说明温控与执行器/稳健性取舍。"],
            ["失败口径", "激进振荡常提示增益/积分过强；保守IAE大常提示带宽低；三组接近可能是锁定、能力上限或热容主导。"],
        ],
        [1650, 7710],
        font_size=8.5,
    )

    doc.add_heading("V-06 低流量冻结风险", level=2)
    add_table(
        doc,
        ["字段", "验证要求"],
        [
            ["目的", "验证约40%流量时低流量保护先于零冻结裕量边界，并比较禁保护风险。"],
            ["前置", "low_flow_freeze；R134a/R410A独立低温分析预设；禁保护仅仿真分析并二次确认。"],
            ["执行", "先保护启用，再禁用；按阻力阶跃对齐流量、壁温、冻结裕量和事件。"],
            ["通过", "有效进入跳机区；首个相关跳机为低流量；安全停机前裕量>0 K；禁保护工况按裕量下降/越零如实表述。"],
            ["失败口径", "无有效降流=激励无效；其他保护先动作=不能归因低流量；数值门禁停止=只保留部分事件，不补画完整冻结曲线。"],
            ["安全", "绝不在实机上旁路流量、防冻或压力保护；集总壁温不能定位冰层、堵塞和损伤。"],
        ],
        [1650, 7710],
        font_size=8.4,
    )

    doc.add_heading("V-07 R744与高级循环等效模式", level=2)
    add_table(
        doc,
        ["字段", "验证要求"],
        [
            ["目的", "验证高级架构能运行系统级能量守恒等效瞬态，并严格隔离真实专属冷媒状态。"],
            ["前置", "记录cycle_architecture、support_level和model_boundary；R744亚临界预设与transcritical_co2模式不得混称。"],
            ["执行", "与单级液体侧基线对比系统Q/P趋势；检查可用/不可用矩阵、CSV字段和manifest。"],
            ["通过", "高级模式明确显示等效；真实压力未求解时保护不可判定；reference_*事件不改写为真实跳机；复叠不可辨识量为NaN/false。"],
            ["失败口径", "参考包络越阈只说明参考求解超限；真实点位为空是预期边界；把代理点位写成真实状态应判软件证据标注失败。"],
            ["R744安全", "不支持R77静默映射、真实最优高压、气冷器点位、喷射器、承压/泄压和泄漏缺氧分析。"],
        ],
        [1650, 7710],
        font_size=8.3,
    )

    doc.add_heading("V-08 单位、配置与导出一致性", level=2)
    add_table(
        doc,
        ["字段", "验证要求"],
        [
            ["目的", "验证工程显示单位不会改变内部SI数据，配置应用和批次导出可复现。"],
            ["执行", "同一批次依次切换℃/K/℉、bar/MPa/psi、L/min/m³/h、s/min；再导出ZIP并重载config.json。"],
            ["通过", "单位换算数值相符、曲线形状和运行ID不变；原始CSV仍为SI；重载配置哈希一致；manifest的expected_runs=completed_runs且batch_complete=true。"],
            ["失败口径", "换单位导致缓存键/原始CSV变化、部分批次仍可导出完整包、重载后哈希不一致，均为软件功能失败。"],
        ],
        [1650, 7710],
        font_size=8.5,
    )

    doc.add_heading("V-09 失败与部分轨迹诚实性", level=2)
    add_table(
        doc,
        ["字段", "验证要求"],
        [
            ["目的", "验证物性越界、初始化失败、BDF/Radau失败或数值质量越限时，软件不会生成伪完整结果。"],
            ["执行", "使用测试环境或受控边界配置触发失败；检查最后保存端点、事件、诊断、KPI遮罩和导出按钮。"],
            ["通过", "保留失败原因和部分轨迹；完整KPI、排名、报告结论和完整ZIP被屏蔽；numerical_quality_gate_stop不误写成solver_failure。"],
            ["失败口径", "曲线被外推到请求终点、完整KPI仍显示、部分批次manifest标为完整，均为严重证据完整性失败。"],
        ],
        [1650, 7710],
        font_size=8.5,
    )

    doc.add_heading("验证记录模板", level=2)
    add_table(
        doc,
        ["记录项", "填写内容"],
        [
            ["场景与工况", "场景ID、工况标签、事件时刻"],
            ["配置身份", "预设、配置哈希、循环模式、支持等级"],
            ["数值完整性", "请求时长、实际终点、求解器、是否后备、是否完整"],
            ["数值质量", "质量漂移、能量残差、投影前误差、投影修正范数"],
            ["场景证据", "基线、激励、KPI、目标状态"],
            ["保护证据", "预警、跳机、锁存、事件先后"],
            ["结论", "通过、目标未达、试验无效、部分验证或不可判定"],
            ["后续动作", "延长时间、修正配置、改变激励或补充实测"],
        ],
        [2500, 6860],
    )
    add_callout(
        doc,
        "结论用语规范",
        "“目标达成”要求全部前置证据成立；“目标未达”表示试验有效但目标未出现；“试验无效”表示基线/激励/保护/数值前提不成立；“部分验证”表示观察窗不足；“不可判定”表示字段缺失或模型未求解；“仅定性趋势”用于模型限幅或系统级等效架构。",
        level="positive",
    )

    doc.add_heading("配置、公共接口与导出", level=1)
    doc.add_heading("配置JSON", level=2)
    add_bullets(
        doc,
        [
            "schema_version 固定为1；未知字段禁止。",
            "赋值立即校验；JSON中的NaN、Infinity和数值溢出被拒绝。",
            "内部单位为K、Pa、W、m³/s、kg和J；网页只负责工程单位换算。",
            "导入和加载预设均为原子操作，任何关联校验失败都不会留下半套新配置。",
        ],
        bullet_num_id,
    )

    doc.add_heading("Python公共接口", level=2)
    add_code_block(
        doc,
        "from liquid_cooling_sim import (\n"
        "    PresetId, ScenarioId, ScenarioSpec, SimulationEngine, load_preset\n"
        ")\n\n"
        "config = load_preset(PresetId.R410A_MEG40_SYNTHETIC_V1)\n"
        "scenario = ScenarioSpec(id=ScenarioId.LOAD_STEP, duration_s=180.0)\n"
        "result = SimulationEngine().run(config=config, scenario=scenario)\n\n"
        "frame = result.time_series       # pandas.DataFrame\n"
        "summary = result.summary         # KPI/状态字典\n"
        "events = result.events           # list[EventRecord]\n"
        "diagnostics = result.diagnostics # SolverDiagnostics",
    )

    doc.add_heading("导出包", level=2)
    add_table(
        doc,
        ["文件类别", "包含内容", "用途"],
        [
            ["config JSON", "运行时有效配置快照", "复现本批次，不能用当前页面参数替代"],
            ["scenario JSON", "场景ID、时长、事件、倍率、保护/低温覆盖", "复现激励和分析边界"],
            ["time_series CSV", "完整SI时序和制冷循环点位", "二次分析、画图、与实测对齐"],
            ["KPI CSV/JSON", "各工况摘要和判定字段", "批量比较"],
            ["events", "事件时间、代码、级别、消息", "解释跳变和保护"],
            ["diagnostics", "求解器、守恒、投影前误差、警告", "数值质量审查"],
            ["batch identity", "预设、配置哈希、运行ID、时间", "防止旧批次与新配置混淆"],
        ],
        [1900, 4300, 3160],
    )

    doc.add_heading("测试证据、性能和当前验收边界", level=1)
    add_callout(
        doc,
        "当前代码快照的软件回归",
        "2026-07-24 对当前代码快照执行完整回归：607 passed，另有236个子测试通过，0 failures / 0 errors，总耗时438.42 s；compileall、差异检查和网页健康检查同时通过。项目根目录 full_regression_junit.xml 是2026-07-20留下的历史证据，不应替代当前回归记录。上述结果只支持软件行为回归，不等同于机组实测、物理标定或安全认证。",
        level="positive",
    )
    add_table(
        doc,
        ["项目", "当前状态", "边界"],
        [
            ["六场景/UI/导出", "已实现并有自动测试", "结果含义仍受模型和标定边界限制"],
            ["批量完整性", "manifest记录expected_runs、completed_runs和batch_complete", "部分批次不能导出为完整KPI、报告或ZIP"],
            ["短时守恒", "多场景有实算和投影前诊断", "不能外推为1 h"],
            ["R410A 900 s启动", "首次进带及300 s保持起点均为544 s，完整通过中短时门禁", "只对应当时预设快照"],
            ["3600 s标准/高精度", "未在既定外部时限内完成", "1 h守恒和高精度120 s性能未通过/不可判定"],
            ["20 ℃/4 kW", "名义输入", "不是厂家容量标定点"],
            ["−10 ℃/2.2 kW", "未实现", "双锚点标定尚未建立"],
            ["真实拓扑移动边界", "未实现", "当前是固定维经验区段与活动面坐标"],
            ["高级循环结构", "并联、EVI、复叠、自复叠和R744跨临界均可运行系统级等效模型", "不是各回路独立库存、真实点位网络或真实高侧优化模型"],
        ],
        [2300, 3200, 3860],
    )
    add_body(
        doc,
        "高精度只收紧积分器容差，通常显著增加CoolProp调用和RHS评估，不改变经验区段、换热器几何或部件模型。性能超时不等于守恒失败；没有到达终点时也不能生成完整KPI。",
    )

    doc.add_heading("软件可以证明什么", level=2)
    add_table(
        doc,
        ["可以支持", "不能直接支持"],
        [
            ["相同模型下不同水箱/PID/锁定参数的相对趋势", "真实机组的绝对制冷量、COP和能效等级"],
            ["控制请求、执行器、保护和温度之间的因果时序", "真实PLC扫描、传感器延迟和硬件安全完整性"],
            ["当前配置下数值完整性和守恒诊断", "真实充注量、EEV口径、承压和泄压设计"],
            ["发现参数矛盾、无效试验和需要采集的实测数据", "厂家选型、质保承诺、法规符合性或安全认证"],
        ],
        [4680, 4680],
    )

    doc.add_heading("如何接入真实冷水机", level=1)
    add_body(
        doc,
        "建议把本软件作为“标定前的数字试验台”，而不是直接拿合成预设和现场机器比绝对数值。一个可审计的标定流程至少包括以下步骤。",
    )
    add_numbered(
        doc,
        [
            "建立测点表：水箱进/出口温度、流量、负载功率、环境温度、吸排气压力/温度、液管温度、EEV步数、压缩机频率/电流、保护与启停状态。",
            "先做静态物性和单位核对：冷媒、冷却液浓度、冻结点、压力表绝压/表压、传感器位置和时间同步。",
            "标定液路：用泵速—流量—压降数据确定泵曲线、系统阻力和流量时间常数。",
            "标定储热：用无制冷或已知热输入试验估计水箱、负载和换热器壁面热容与环境UA。",
            "标定制冷循环：用多个稳定工况拟合压缩机质量流量/效率、EEV等效系数、换热器UA和充注分配；不要只拟合一条启动曲线。",
            "标定控制：对齐控制周期、PID、死区、斜坡、EEV启动预置、最小开停和保护延时。",
            "留出独立验证工况：负载阶跃、环境变化、低流量和启停循环不参与拟合，用来检验泛化。",
            "定义可接受误差：分别规定水温、压力、流量、过热/过冷、事件时刻和能量平衡误差，不能用单一温度曲线代表全部通过。",
        ],
        decimal_num_id,
    )
    add_callout(
        doc,
        "最小实测数据建议",
        "至少应有1 s或更快的统一时间戳；覆盖稳态、启动、负载阶跃和停机均压；记录传感器精度与安装位置。没有吸排气压力、温度、流量和压缩机状态，通常无法区分“制冷能力不足”“液路问题”和“控制/阀状态问题”。",
        level="info",
    )

    doc.add_heading("应用场景", level=2)
    add_bullets(
        doc,
        [
            "控制策略预研：PID、EEV内环、启停死区、最小开停和保护时序。",
            "产品参数敏感性：水箱、泵流量、UA、充注量、阀系数和压缩机能力的相对影响。",
            "测试方案设计：识别需要多长记录窗口、哪些测点必须同步、哪些激励能区分参数。",
            "故障机理教学：把“无制冷、弱制冷、流量不足、供液不足、保护跳机”等现象映射到可测证据。",
            "HIL/PLC前置需求：生成可重复场景和事件期望，但需另做实时化和接口适配。",
            "技术沟通：用五维判定矩阵区分数值完成、控制目标、保护、物理一致性和真实产品验收。",
        ],
        bullet_num_id,
    )

    doc.add_heading("常见误区与故障排查", level=1)
    add_table(
        doc,
        ["现象/说法", "正确解释与检查"],
        [
            ["EEV很快100%，所以阀一定小", "先排除启动预置、压缩机停机/锁定、保护、低压差和点位异常；再联看过热度、两侧质量流量、充注量、UA和新稳态。"],
            ["水温下降，所以4 kW能力已证明", "下降只说明净制冷为正；负载/水箱/壁面仍可能释放储热，必须通过负载后热量去向和新稳态门禁。"],
            ["过冷度为负，公式是不是反了", "公式SC=T_bubble−T_cond,out正确。负值表示出口温度高于泡点，即没有形成过冷液体，而不是把公式改成正数。"],
            ["云图看起来平滑，就是空间温度场", "云图只连接离散时间样本和集总状态；纵向不是空间坐标。"],
            ["BDF显示completed，所以结果可信", "还要看目标、保护、投影前数值质量和物理一致性；最后才讨论实测标定。"],
            ["把R134a名称改成R744就完成换冷媒", "只切换物性后端，不会自动改充注、压力、阀、压缩机、UA和保护；应加载完整R744候选并接受亚临界边界。"],
            ["localhost拒绝连接", "确认已在项目目录运行run_app.ps1、PowerShell进程仍在、端口未占用；刷新浏览器或改用-Port参数。"],
            ["PowerShell找不到run_app.ps1", "当前目录不正确。先Set-Location到<项目目录>\\liquid_cooling_dynamic_sim。"],
            ["计算中途物性报错", "查看失败时间、冷媒和P/T状态；确认是否越过CoolProp有效域或R744临界/跨临界边界。失败后只可分析部分轨迹。"],
        ],
        [2700, 6660],
        font_size=8.5,
    )

    doc.add_heading("实机安全提醒", level=2)
    add_bullets(
        doc,
        [
            "高压制冷剂回路不得在带压状态松动接头、拆阀或擅自放空。",
            "排气管和压缩机可能高温；电气测量必须由有资质人员使用合适隔离和仪表。",
            "R32/R454C为A2L，R290为A3；R744虽为A1但具有高压和泄漏缺氧风险。",
            "不得用仿真结论绕过真实设备的低流量、防冻、高低压、热保护、接地和绝缘要求。",
        ],
        bullet_num_id,
    )

    doc.add_heading("术语速查", level=1)
    add_table(
        doc,
        ["术语", "本软件中的含义"],
        [
            ["IAE", "Integral Absolute Error，误差绝对值随时间积分"],
            ["UA", "总传热系数×面积的集总参数，单位W/K"],
            ["过热度SH", "吸气实际温度减低压露点温度，可为负"],
            ["过冷度SC", "高压泡点温度减冷凝器出口实际温度，可为负"],
            ["干度q", "两相状态中蒸汽质量分数；仅0<q<1时作为两相干度显示"],
            ["冻结裕量", "蒸发器最低壁温减冷却液显式冻结点"],
            ["锁定", "最小运行/停机时间尚未满足，正常启停请求被阻挡"],
            ["守恒投影", "控制周期末把冷媒状态修正回配置充注量和累计能量目标"],
            ["物理门槛", "对持续运行窗口中端差、过热、两相覆盖和排热方向的自洽检查"],
            ["物性兼容候选", "CoolProp和当前缩减模型可运行的候选参数，不是厂家标定"],
        ],
        [2200, 7160],
    )

    doc.add_heading("项目文件速查", level=2)
    add_table(
        doc,
        ["路径", "用途"],
        [
            ["app.py", "Streamlit网页入口"],
            ["src/liquid_cooling_sim", "模型、控制、场景、图表、报告和导出代码"],
            ["presets/*.json", "可导入的完整参数快照"],
            ["docs/*.md", "模型方程、参数、边界、预设、循环架构和对抗审查说明"],
            ["tests/", "自动回归测试"],
            ["run_app.ps1", "一键启动网页"],
            ["run_long_run_acceptance.ps1", "R410A长时验收脚本"],
            ["full_regression_junit.xml", "2026-07-20历史JUnit证据；当前回归以实施状态记录为准"],
        ],
        [3600, 5760],
    )

    add_callout(
        doc,
        "最终使用原则",
        "先确认批次身份，再看五维结果矩阵；先判断轨迹是否完整和试验是否有效，再评价温控、压力、过热/过冷和执行器；最后用实测数据决定这些趋势能否代表某台真实冷水机。",
        level="positive",
    )

    doc.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    build_document()
