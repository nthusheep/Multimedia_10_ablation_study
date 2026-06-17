from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports"
OUT_PATH = OUT_DIR / "ablation_study_by_axis.docx"


BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
INK = RGBColor(31, 41, 55)
MUTED = RGBColor(94, 104, 117)
HEADER_FILL = "F2F4F7"
BORDER = "AEB7C2"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        elem = borders.find(qn(f"w:{edge}"))
        if elem is None:
            elem = OxmlElement(f"w:{edge}")
            borders.append(elem)
        elem.set(qn("w:val"), "single")
        elem.set(qn("w:sz"), "4")
        elem.set(qn("w:space"), "0")
        elem.set(qn("w:color"), BORDER)


def set_table_geometry(table, widths_in: list[float]) -> None:
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.allow_autofit = False

    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), "9360")

    tbl_ind = tbl_pr.first_child_found_in("w:tblInd")
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_ind.set(qn("w:w"), "120")

    grid = table._tbl.tblGrid
    if grid is None:
        grid = OxmlElement("w:tblGrid")
        table._tbl.insert(0, grid)
    for child in list(grid):
        grid.remove(child)
    for width in widths_in:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(int(width * 1440)))
        grid.append(col)

    for row in table.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Inches(widths_in[i])
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:type"), "dxa")
            tc_w.set(qn("w:w"), str(int(widths_in[i] * 1440)))


def repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_east_asia_font(run, font_name="Microsoft JhengHei") -> None:
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), font_name)


def add_paragraph(doc, text: str = "", style: str | None = None, bold=False, italic=False):
    p = doc.add_paragraph(style=style)
    if text:
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        set_east_asia_font(run)
    return p


def set_paragraph_font(paragraph, size=None, color=None, bold=None, italic=None):
    for run in paragraph.runs:
        if size is not None:
            run.font.size = Pt(size)
        if color is not None:
            run.font.color.rgb = color
        if bold is not None:
            run.bold = bold
        if italic is not None:
            run.italic = italic
        set_east_asia_font(run)


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft JhengHei")
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft JhengHei")
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = footer.add_run("Ablation Study by Axis")
    r.font.size = Pt(9)
    r.font.color.rgb = MUTED
    set_east_asia_font(r)
    return doc


def add_title(doc: Document) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run("Ablation Study by Axis")
    run.font.name = "Calibri"
    run.font.size = Pt(24)
    run.font.bold = True
    run.font.color.rgb = RGBColor(11, 37, 69)
    set_east_asia_font(run)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run(
        "Hand Gesture Classification on Edge Devices | Landmark-only model diagnostics"
    )
    r.font.size = Pt(11)
    r.font.color.rgb = MUTED
    set_east_asia_font(r)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(
        "本文件整理最終報告可使用的 ablation study 數據。除 Data Quality 為清理前後診斷比較外，"
        "其餘 mpc3000 實驗皆使用相同的新 landmark dataset、相同 sample cap 與相同 evaluation script。"
    )
    r.font.size = Pt(10.5)
    set_east_asia_font(r)

    add_key_findings(doc)


def add_key_findings(doc: Document) -> None:
    doc.add_heading("Executive Summary", level=1)
    bullets = [
        "Data cleaning is the dominant factor: score rises from 0.7220 to 0.9731 in the diagnostic comparison.",
        "Fine-grained 34-class AllCat training improves N/A rejection compared with collapsing all non-target gestures into one class.",
        "Threshold tuning is necessary under the challenge metric because false triggers are penalized by -2 points.",
        "A larger MLP does not provide enough benefit to offset the model-size penalty; the small AllCat model has the best size-performance proxy total.",
    ]
    for text in bullets:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(text)
        set_east_asia_font(r)


def add_table(
    doc: Document,
    number: int,
    title: str,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    note: str,
    numeric_cols: set[int] | None = None,
) -> None:
    numeric_cols = numeric_cols or set()
    caption = doc.add_paragraph()
    caption.paragraph_format.keep_with_next = True
    caption.paragraph_format.space_before = Pt(4)
    caption.paragraph_format.space_after = Pt(4)
    r = caption.add_run(f"Table {number}. {title}")
    r.bold = True
    r.font.size = Pt(10)
    r.font.color.rgb = DARK_BLUE
    set_east_asia_font(r)

    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    set_table_borders(table)
    set_table_geometry(table, widths)
    repeat_header(table.rows[0])

    hdr = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i in numeric_cols else WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(17, 24, 39)
        set_east_asia_font(run)
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(hdr[i], HEADER_FILL)
        set_cell_margins(hdr[i])

    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i in numeric_cols else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(text)
            run.font.size = Pt(8.5)
            run.font.color.rgb = INK
            set_east_asia_font(run)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cells[i])

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run("Note. ")
    r.bold = True
    r.font.size = Pt(9)
    r.font.color.rgb = MUTED
    set_east_asia_font(r)
    r = p.add_run(note)
    r.font.size = Pt(9)
    r.font.color.rgb = MUTED
    set_east_asia_font(r)


def add_axis_sections(doc: Document) -> None:
    doc.add_heading("Experimental Setup", level=1)
    p = add_paragraph(
        doc,
        "The ablation study isolates six design factors: data quality, N/A label design, loss design, reject threshold, model capacity, and model-size trade-off. "
        "For the mpc3000 experiments, each HaGRIDv2 category is capped at 3000 samples, and non-target categories are mapped to N/A only during final challenge-style evaluation.",
    )
    set_paragraph_font(p, size=10.5)

    p = add_paragraph(
        doc,
        "Metrics: Score is the challenge-style normalized score; Acc is overall prediction accuracy; Target Acc is recall over the five command gestures; "
        "FA Rate is the false-trigger rate on N/A samples; Proxy Total combines size points with the local performance proxy.",
    )
    set_paragraph_font(p, size=10.5)

    doc.add_heading("1. Data Quality", level=1)
    add_table(
        doc,
        1,
        "Effect of landmark data quality",
        ["Setting", "Source / Run", "Score", "Acc", "Target Acc", "FA Rate", "FP16 Size", "Local Proxy"],
        [
            ["Noisy / before cleaning", "N4_landmark_advanced_correct_seed2026", "0.7220", "93.90%", "91.72%", "2.47%", "0.163 MB", "72.83"],
            ["Clean landmark data", "P2_project_mapping_landmark_clean_npz_seed1234", "0.9731", "99.23%", "99.66%", "1.60%", "0.163 MB", "87.90"],
        ],
        [1.10, 1.55, 0.60, 0.60, 0.70, 0.60, 0.70, 0.65],
        "This comparison uses earlier noisy/clean diagnostic runs and should be described as a data-cleaning diagnostic rather than a same-split ablation.",
        numeric_cols={2, 3, 4, 5, 6, 7},
    )
    add_interpretation(doc, "資料清理帶來最大幅度的分數提升；模型大小幾乎不變，但 target accuracy 與 overall score 明顯上升。")

    doc.add_heading("2. N/A Label Design", level=1)
    add_table(
        doc,
        2,
        "Collapsed N/A versus fine-grained 34-class AllCat training",
        ["Setting", "Run", "Tuned Score", "Tuned Acc", "Target Acc", "FA Rate", "Size"],
        [
            ["Collapsed N/A, 6-way", "ablation_collapsed_focal_weight_mpc3000_e30_eval", "0.7953", "98.84%", "95.13%", "0.51%", "0.419 MB"],
            ["34-class AllCat, map to N/A", "ablation_allcat_focal_weight_mpc3000_e30_eval", "0.8200", "99.01%", "95.33%", "0.35%", "0.426 MB"],
        ],
        [1.20, 2.00, 0.75, 0.75, 0.75, 0.55, 0.50],
        "AllCat training learns the structure of hard negative gestures before collapsing non-target classes into N/A at inference/evaluation time.",
        numeric_cols={2, 3, 4, 5, 6},
    )
    add_interpretation(doc, "34 類訓練再 map 回 N/A，比直接把所有非目標手勢合成一類更穩，false trigger 也較低。")

    doc.add_heading("3. Loss Design", level=1)
    add_table(
        doc,
        3,
        "Loss and weighting strategy",
        ["Setting", "Run", "Tuned Score", "Tuned Acc", "Target Acc", "FA Rate", "Size"],
        [
            ["AllCat + Focal + class weight", "ablation_allcat_focal_weight_mpc3000_e30_eval", "0.8200", "99.01%", "95.33%", "0.35%", "0.426 MB"],
            ["AllCat + CE + no class weight", "ablation_allcat_ce_noweight_mpc3000_e30_eval", "0.8220", "99.01%", "95.53%", "0.38%", "0.426 MB"],
        ],
        [1.35, 1.95, 0.75, 0.75, 0.75, 0.55, 0.40],
        "Loss and class weighting are compared as an engineering bundle. A fully isolated loss-vs-weight analysis would require CE+weight and Focal+no-weight runs.",
        numeric_cols={2, 3, 4, 5, 6},
    )
    add_interpretation(doc, "在 max-per-class 已經平衡資料量後，plain CE 沒有輸給 focal loss，且 tuned score 略高。")

    doc.add_heading("4. Reject Threshold", level=1)
    add_table(
        doc,
        4,
        "Argmax decision versus tuned rejection threshold",
        ["Model", "Argmax Score", "Tuned Score", "Argmax FA", "Tuned FA", "Effect"],
        [
            ["Collapsed N/A + Focal", "0.3680", "0.7953", "4.74%", "0.51%", "Huge improvement"],
            ["AllCat + Focal Medium", "0.8000", "0.8200", "0.31%", "0.35%", "Better target recall"],
            ["AllCat + CE Medium", "0.8053", "0.8220", "0.37%", "0.38%", "Best tuned score"],
            ["AllCat + Focal Small", "0.7913", "0.8113", "0.34%", "0.44%", "Better total score"],
            ["AllCat + Focal Large", "0.7960", "0.8160", "0.35%", "0.38%", "Mild improvement"],
        ],
        [1.55, 0.85, 0.85, 0.75, 0.75, 1.75],
        "Threshold tuning is important because the challenge metric penalizes false triggers more heavily than misses.",
        numeric_cols={1, 2, 3, 4},
    )
    add_interpretation(doc, "直接 argmax 會讓 N/A 干擾樣本更容易誤觸發；tuned reject threshold 是部署策略中的必要步驟。")

    doc.add_heading("5. Model Capacity", level=1)
    add_table(
        doc,
        5,
        "MLP capacity comparison",
        ["Capacity", "Hidden Dims", "Run", "Tuned Score", "Tuned Acc", "Target Acc", "FA Rate", "Size"],
        [
            ["Small", "128,64", "ablation_allcat_small_mpc3000_e30_eval", "0.8113", "98.94%", "95.40%", "0.44%", "0.172 MB"],
            ["Medium", "256,128,64", "ablation_allcat_focal_weight_mpc3000_e30_eval", "0.8200", "99.01%", "95.33%", "0.35%", "0.426 MB"],
            ["Large", "512,256,128", "ablation_allcat_large_mpc3000_e30_eval", "0.8160", "98.98%", "95.33%", "0.38%", "1.156 MB"],
        ],
        [0.55, 0.80, 1.75, 0.70, 0.70, 0.70, 0.60, 0.70],
        "The large model improves validation capacity only slightly and does not produce the best challenge-style score.",
        numeric_cols={3, 4, 5, 6, 7},
    )
    add_interpretation(doc, "加大 MLP 並沒有帶來等比例收益；中型模型純性能較好，小型模型則更有 size 優勢。")

    doc.add_heading("6. Model Size Trade-off", level=1)
    add_table(
        doc,
        6,
        "Score versus model-size penalty",
        ["Model", "Size", "Size Points", "Tuned Score", "Proxy Total / 90"],
        [
            ["AllCat + Focal Small", "0.172 MB", "29.48", "0.8113", "78.16"],
            ["AllCat + CE Medium", "0.426 MB", "28.72", "0.8220", "78.04"],
            ["AllCat + Focal Medium", "0.426 MB", "28.72", "0.8200", "77.92"],
            ["AllCat + Focal Large", "1.156 MB", "26.53", "0.8160", "75.49"],
            ["Collapsed N/A + Focal Medium", "0.419 MB", "28.74", "0.7953", "76.46"],
        ],
        [2.30, 0.90, 1.00, 1.00, 1.30],
        "Size Points are computed from the project rule (10 - model size in MB) x 3. Proxy Total uses size points plus local tuned-score performance.",
        numeric_cols={1, 2, 3, 4},
    )
    add_interpretation(doc, "最佳純 tuned score 是 AllCat + CE Medium，但若把 size 分數一起考慮，小型 AllCat focal 模型最划算。")

    doc.add_heading("Recommended Claim for the Final Report", level=1)
    p = add_paragraph(
        doc,
        "The ablation study shows that the main performance gains come from clean landmark data, fine-grained 34-class hard-negative modeling, and calibrated rejection. "
        "Increasing MLP capacity gives limited benefit under the size-aware scoring rule. Therefore, the final model selection should prioritize reliable N/A rejection and size-performance efficiency rather than simply increasing model parameters.",
    )
    set_paragraph_font(p, size=10.5)


def add_interpretation(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.12)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("Interpretation. ")
    r.bold = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = DARK_BLUE
    set_east_asia_font(r)
    r = p.add_run(text)
    r.font.size = Pt(9.5)
    r.font.color.rgb = INK
    set_east_asia_font(r)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    doc = setup_document()
    add_title(doc)
    add_axis_sections(doc)
    doc.core_properties.title = "Ablation Study by Axis"
    doc.core_properties.subject = "Hand gesture classification ablation study"
    doc.core_properties.author = "Codex"
    doc.save(OUT_PATH)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
