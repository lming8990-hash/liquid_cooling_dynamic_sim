from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


SOFTWARE_NAME = "霜衡液冷系统瞬态仿真与控制分析软件"
VERSION = "V1.0"


def _set_run_font(run, name: str, size: float, bold: bool = False) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)


def _set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def _set_cell_text(cell, text: str, *, bold: bool = False, size: float = 9.5) -> None:
    cell.text = ""
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.1
    run = paragraph.add_run(text)
    _set_run_font(run, "宋体", size, bold)


def _set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = qn(f"w:{edge}")
        node = borders.find(tag)
        if node is None:
            node = OxmlElement(f"w:{edge}")
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), "4")
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), "B7B7B7")


def _keep_row_together(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:cantSplit")) is None:
        tr_pr.append(OxmlElement("w:cantSplit"))


def _add_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    _set_run_font(run, "黑体", 12, True)


def _add_field_table(doc: Document, rows: list[tuple[str, str, str]]) -> None:
    table = doc.add_table(rows=1, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Cm(4.0)
    table.columns[1].width = Cm(10.0)
    table.columns[2].width = Cm(3.2)
    headers = ("字段", "填写内容", "填报提示")
    for idx, text in enumerate(headers):
        _set_cell_text(table.rows[0].cells[idx], text, bold=True, size=9.5)
        _set_cell_shading(table.rows[0].cells[idx], "E7E6E6")
    _keep_row_together(table.rows[0])
    for label, value, note in rows:
        row = table.add_row()
        _keep_row_together(row)
        cells = row.cells
        _set_cell_text(cells[0], label, bold=True)
        _set_cell_text(cells[1], value)
        _set_cell_text(cells[2], note, size=8.5)
        cells[0].width = Cm(4.0)
        cells[1].width = Cm(10.0)
        cells[2].width = Cm(3.2)
    _set_table_borders(table)


def parse_application_text(path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("➤") or "：" not in line:
            continue
        label, value = line[1:].split("：", 1)
        fields[label.strip()] = value.strip()
    return fields


def build_registration_sheet(application_txt: Path, output: Path) -> None:
    fields = parse_application_text(application_txt)
    required = {
        "软件全称",
        "软件简称",
        "版本号",
        "开发完成日期",
        "发表状态",
        "著作权人",
        "源程序量",
        "软件的主要功能",
        "软件的技术特点",
    }
    missing = sorted(required - fields.keys())
    if missing:
        raise ValueError(f"申请表信息缺少字段：{', '.join(missing)}")

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.6)
    section.bottom_margin = Cm(1.6)
    section.left_margin = Cm(1.8)
    section.right_margin = Cm(1.8)

    normal = doc.styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10)
    if "表格正文" not in [style.name for style in doc.styles]:
        style = doc.styles.add_style("表格正文", WD_STYLE_TYPE.PARAGRAPH)
        style.font.name = "宋体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.size = Pt(9.5)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(8)
    run = title.add_run("计算机软件著作权登记信息整理表")
    _set_run_font(run, "黑体", 18, True)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(10)
    run = subtitle.add_run(f"{fields['软件全称']} {fields['版本号']}")
    _set_run_font(run, "宋体", 11, False)

    notice = doc.add_paragraph()
    notice.paragraph_format.space_after = Pt(8)
    notice.paragraph_format.left_indent = Cm(0.4)
    notice.paragraph_format.right_indent = Cm(0.4)
    run = notice.add_run(
        "说明：本表用于登记平台字段录入与提交前复核，不替代登记平台生成的正式申请表。"
        "正式提交时应以平台生成并由著作权人核验、签署的申请表为准。"
    )
    _set_run_font(run, "宋体", 9, False)

    _add_heading(doc, "一、软件基本信息")
    _add_field_table(
        doc,
        [
            ("软件全称", fields.get("软件全称", ""), "与代码、手册页眉一致"),
            ("软件简称", fields.get("软件简称", ""), "可选字段"),
            ("版本号", fields.get("版本号", ""), "本次申请版本"),
            ("软件分类", fields.get("软件分类", ""), "登记平台选项"),
            ("软件说明", fields.get("软件说明", ""), "原创或修改"),
            ("开发方式", fields.get("开发方式", ""), "登记平台选项"),
            ("开发完成日期", fields.get("开发完成日期", ""), "YYYY-MM-DD"),
            ("发表状态", fields.get("发表状态", ""), "未发表不填首次发表日期"),
            ("首次发表日期", fields.get("首次发表日期", ""), "未发表留空"),
            ("权利取得方式", fields.get("权利取得方式", ""), "登记平台选项"),
            ("权利范围", fields.get("权利范围", ""), "登记平台选项"),
        ],
    )

    _add_heading(doc, "二、著作权人信息")
    _add_field_table(
        doc,
        [
            ("著作权人", fields.get("著作权人", ""), "提交前逐项核验证件信息"),
        ],
    )

    _add_heading(doc, "三、开发与运行环境")
    _add_field_table(
        doc,
        [
            ("开发的硬件环境", fields.get("开发的硬件环境", ""), "不超过平台字符限制"),
            ("运行的硬件环境", fields.get("运行的硬件环境", ""), "不超过平台字符限制"),
            ("开发该软件的操作系统", fields.get("开发该软件的操作系统", ""), ""),
            ("软件开发环境 / 开发工具", fields.get("软件开发环境 / 开发工具", ""), ""),
            ("运行平台 / 操作系统", fields.get("该软件的运行平台 / 操作系统", ""), ""),
            ("运行支撑环境 / 支持软件", fields.get("软件运行支撑环境 / 支持软件", ""), ""),
            ("编程语言", fields.get("编程语言", ""), ""),
            ("源程序量", fields.get("源程序量", ""), "纯数字，单位为行"),
            ("鉴别材料页数", fields.get("页数", ""), "一般交存：前30页+后30页"),
        ],
    )

    doc.add_page_break()
    _add_heading(doc, "四、功能与技术信息")
    _add_field_table(
        doc,
        [
            ("开发目的", fields.get("开发目的", ""), "登记平台字段"),
            ("面向领域 / 行业", fields.get("面向领域 / 行业", ""), "登记平台字段"),
            ("软件的主要功能", fields.get("软件的主要功能", ""), "提交时保持与软件实际功能一致"),
            ("软件的技术特点", fields.get("软件的技术特点", ""), "提交时保持与源代码、手册一致"),
            ("程序鉴别材料", "一般交存，共60页", "前30页与后30页合并上传"),
            ("文档鉴别材料", "一般交存，操作手册", "上传操作手册PDF"),
        ],
    )

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("登记信息整理表｜提交前请核验全部字段")
    _set_run_font(run, "宋体", 8, False)

    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


def merge_code_documents(front: Path, back: Path, output: Path) -> None:
    first = Document(front)
    second = Document(back)

    page_break = first.add_paragraph()
    page_break.paragraph_format.space_after = Pt(0)
    page_break.add_run().add_break(WD_BREAK.PAGE)

    first_body = first.element.body
    for child in list(second.element.body):
        if child.tag == qn("w:sectPr"):
            continue
        first_body.insert(len(first_body) - 1, deepcopy(child))

    output.parent.mkdir(parents=True, exist_ok=True)
    first.save(output)


def build_demo_zip(project: Path, output: Path) -> dict[str, int]:
    include_files = [
        ".gitignore",
        "app.py",
        "pyproject.toml",
        "README.md",
        "requirements.txt",
        "run_app.ps1",
        "setup.ps1",
    ]
    include_dirs = [".streamlit", "presets", "src"]
    excluded_names = {
        "__pycache__",
        ".pytest_cache",
        ".git",
        ".venv",
        ".runtime",
    }
    entries: list[tuple[Path, str]] = []
    for name in include_files:
        path = project / name
        if path.is_file():
            entries.append((path, name))
    for name in include_dirs:
        base = project / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if any(part in excluded_names for part in path.parts):
                continue
            if path.suffix.lower() in {".pyc", ".pyo"}:
                continue
            entries.append((path, path.relative_to(project).as_posix()))

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for source, arcname in entries:
            zf.write(source, arcname)
        zf.writestr(
            "软著源码包说明.txt",
            (
                f"软件名称：{SOFTWARE_NAME}\n"
                f"版本号：{VERSION}\n"
                "用途：软件著作权申请辅助源码包。\n"
                "运行：在 Windows PowerShell 中执行 setup.ps1 完成环境配置，"
                "再执行 run_app.ps1 启动本地网页。\n"
                "说明：本压缩包不含虚拟环境、版本库历史、测试缓存、运行结果和个人证件材料。\n"
            ),
        )

    with zipfile.ZipFile(output, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC 校验失败：{bad}")
        return {
            "file_count": len(zf.infolist()),
            "uncompressed_bytes": sum(item.file_size for item in zf.infolist()),
            "compressed_bytes": output.stat().st_size,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--formal", type=Path, required=True)
    args = parser.parse_args()

    project = args.project.resolve()
    formal = args.formal.resolve()
    front = formal / f"{SOFTWARE_NAME}-代码(前30页).docx"
    back = formal / f"{SOFTWARE_NAME}-代码(后30页).docx"
    manual = formal / f"{SOFTWARE_NAME}_操作手册.docx"
    application_txt = formal / "申请表信息.txt"
    for required in (front, back, manual, application_txt):
        if not required.is_file():
            raise FileNotFoundError(required)

    registration = formal / "著作权登记表.docx"
    program = formal / "程序鉴别材料.docx"
    documentation = formal / "文档鉴别材料.docx"
    demo_zip = formal / "demo.zip"

    build_registration_sheet(application_txt, registration)
    merge_code_documents(front, back, program)
    shutil.copy2(manual, documentation)
    zip_stats = build_demo_zip(project, demo_zip)

    print(
        json.dumps(
            {
                "registration": str(registration),
                "program": str(program),
                "documentation": str(documentation),
                "demo_zip": str(demo_zip),
                "zip": zip_stats,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
