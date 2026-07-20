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
OUTPUT_PATH = OUTPUT_DIR / "液冷系统动态仿真网页工具_软件详细说明书_Rev1.0.docx"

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
    for item in items:
        p = doc.add_paragraph(style="ManualList")
        assign_numbering(p, decimal_num_id)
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
    normal.font.size = Pt(10.5)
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
    run = p.add_run("液冷系统动态仿真网页工具  |  软件详细说明书")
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
    run = p.add_run("TECHNICAL REFERENCE · REV 1.0")
    set_run_font(run, size=10, bold=True, color=GOLD)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run("液冷系统动态仿真网页工具")
    set_run_font(run, size=29, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(32)
    run = p.add_run("软件详细说明书")
    set_run_font(run, size=22, bold=True, color=BLUE)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(54)
    run = p.add_run("从模型原理、混合求解与控制保护，到六场景操作、结果判读和工程边界")
    set_run_font(run, size=12.5, color=DARK_BLUE)

    for label, value in (
        ("软件版本", "0.1.0"),
        ("说明书版本", "Rev 1.0"),
        ("适用平台", "Windows · Python 3.12 · Streamlit"),
        ("发布日期", "2026-07-20"),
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
    doc.core_properties.title = "液冷系统动态仿真网页工具 软件详细说明书"
    doc.core_properties.subject = "液冷系统动态仿真、控制与结果判读"
    doc.core_properties.author = "液冷系统动态仿真项目"
    doc.core_properties.keywords = "液冷, 冷水机, 动态仿真, Streamlit, R744, PID, EEV"

    add_cover(doc)

    doc.add_heading("软件定位与结论先行", level=1)
    add_callout(
        doc,
        "一句话定位",
        "这是一个控制导向的全瞬态研究工具：它用同一时间轴耦合冷却液回路、压缩制冷循环、执行器惯性、PID、最小开停锁定和保护逻辑，用来研究系统随时间如何变化，而不是替代 Excel 静态选型或厂家性能软件。",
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
            "首次使用：先看“快速启动”“网页操作流程”和“六类场景”。",
            "模型审查：阅读“物理与软件架构”“连续状态和主要方程”“控制与保护”。",
            "结果解读：阅读“五维结果判定”“图表与云图”“指标定义”。",
            "接入真实机组：阅读“实测标定路线”和“安全边界与未实现项”。",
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
            ["R744 / MEG40 V1", "亚临界物性候选", "仅 20 ℃热沉亚临界教学工况；不支持跨临界气体冷却器。"],
        ],
        [2300, 2200, 4860],
    )
    add_callout(
        doc,
        "R744 特别说明",
        "CoolProp 能计算超临界 CO₂ 物性，不等于本软件整机模型支持跨临界循环。当前高压侧依赖泡点、两相区和过冷度，因此会在临界点前结构化阻断；不包含最优高压控制、气体冷却器、承压/泄压和泄漏缺氧分析。",
        level="caution",
    )
    add_body(
        doc,
        "R77 不是有效的 CoolProp/ASHRAE 冷媒编号，软件会明确拒绝，不会静默映射。如果用户意指二氧化碳，必须选择 R744/CO2。",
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
        "首次 setup 会创建 .venv 并安装依赖；以后通常只需运行 run_app.ps1。浏览器访问 http://localhost:8501/。如需更换端口，可执行 .\\run_app.ps1 -Port 8502。PowerShell 窗口关闭后 Streamlit 服务会停止。",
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
    doc.add_heading("四类数据云图", level=2)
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

    doc.add_heading("示例：当前 R744 启动批次如何解读", level=1)
    add_callout(
        doc,
        "示例身份",
        "场景 startup_cooldown；预设 R744/MEG40 亚临界候选 V1；配置短哈希 351ae2ba72；运行ID b55c35ff1ee7；180 s。该示例只展示读法，不是R744产品基准。",
        level="info",
    )
    add_table(
        doc,
        ["证据", "结果", "正确结论"],
        [
            ["轨迹", "BDF完成0–180 s，91个保存样本", "数值轨迹完整"],
            ["温控", "水箱30.00→24.06 ℃，设定20.00 ℃，IAE 1239.58 K·s", "在180 s内未进带，场景目标未完成"],
            ["执行器", "EEV约40 s后100%；压缩机约90 s后100%；旁通0", "控制需求已给足，进入能力/参数饱和区"],
            ["冷媒流量", "压缩机和EEV最终均约0.029 kg/s", "两侧质量流量接近，不等于蒸发器供液状态已标定"],
            ["过热/过冷", "全过程最低SH 8.16 K；120–180 s最低SH 36.63 K；最低SC 0.10 K", "EEV全开仍高过热，且液体过冷余量很小；需联合检查阀系数、充注、UA和压力锚点"],
            ["压力", "低压最低4.559 MPa(a)，高压最高6.900 MPa(a)，配置高压跳机7.200 MPa(a)", "未跳机，但高压保护余量仅0.300 MPa"],
            ["冻结/流量", "最低冻结裕量45.32 K，最低流量比100%", "本次不是低流量或冻结问题"],
            ["数值", "质量漂移约0%，能量残差0.011%，投影前误差约0", "短时数值质量通过"],
        ],
        [1800, 3400, 4160],
        font_size=8.5,
    )
    add_body(
        doc,
        "该批次证明的是：R744亚临界候选配置能完整求解，水温方向正确，控制器确实把压缩机和EEV推到上限。它没有证明真实机组能在20 ℃/4 kW下达标，也没有单独证明EEV物理口径偏小。下一步应延长到600–900 s，并分别扫描EEV系数、充注量、蒸发器UA和压缩机能力，观察是否进入20±0.2 ℃并保持300 s。",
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
        "最新软件回归",
        "项目根目录 full_regression_junit.xml 于2026-07-20生成，共记录586个测试条目，0 failures / 0 errors / 0 skipped，总耗时186.595 s。该证据支持软件行为回归，不等同于机组实测、物理标定或安全认证。",
        level="positive",
    )
    add_table(
        doc,
        ["项目", "当前状态", "边界"],
        [
            ["六场景/UI/导出", "已实现并有自动测试", "结果含义仍受模型和标定边界限制"],
            ["短时守恒", "多场景有实算和投影前诊断", "不能外推为1 h"],
            ["R410A 900 s启动", "首次进带及300 s保持起点均为544 s，完整通过中短时门禁", "只对应当时预设快照"],
            ["3600 s标准/高精度", "未在既定外部时限内完成", "1 h守恒和高精度120 s性能未通过/不可判定"],
            ["20 ℃/4 kW", "名义输入", "不是厂家容量标定点"],
            ["−10 ℃/2.2 kW", "未实现", "双锚点标定尚未建立"],
            ["真实拓扑移动边界", "未实现", "当前是固定维经验区段与活动面坐标"],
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
            ["docs/*.md", "模型方程、参数、边界、预设和对抗审查说明"],
            ["tests/", "自动回归测试"],
            ["run_app.ps1", "一键启动网页"],
            ["run_long_run_acceptance.ps1", "R410A长时验收脚本"],
            ["full_regression_junit.xml", "最新全项目JUnit回归证据"],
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
