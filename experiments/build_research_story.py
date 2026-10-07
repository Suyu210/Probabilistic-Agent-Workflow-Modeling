"""Build the Chinese research report from its editable Markdown source."""
from __future__ import annotations

import argparse
import hashlib
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "research/state_regularization/synthesis/STORY.zh-CN.md"
CACHE = ROOT / "outputs/research-review/formulas"


def blocks(text):
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("```"):
            language, values = line[3:], []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                values.append(lines[i])
                i += 1
            out.append(("math" if language == "math" else "code", "\n".join(values)))
            i += 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append((f"h{level}", line[level:].strip()))
            i += 1
        elif line.startswith("!["):
            match = re.match(r"!\[([^]]*)\]\(([^)]+)\)", line)
            if match is None:
                raise ValueError(f"Invalid image syntax: {line}")
            out.append(("image", match.groups()))
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                    rows.append(cells)
                i += 1
            out.append(("table", rows))
        elif re.match(r"^\d+\.\s", line):
            out.append(("p", line))
            i += 1
        else:
            values = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "```", "|", "![")) and not re.match(r"^\d+\.\s", lines[i]):
                values.append(lines[i].strip())
                i += 1
            out.append(("p", " ".join(values)))
    return out


def formula_path(expression):
    key = hashlib.sha256(expression.encode()).hexdigest()[:20]
    return CACHE / f"{key}.png"


def render_formulas(content):
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties
    CACHE.mkdir(parents=True, exist_ok=True)
    count = 0
    for kind, value in content:
        if kind != "math":
            continue
        mathtext.math_to_image("$" + value.replace("\n", " ") + "$", formula_path(value),
                              prop=FontProperties(size=13), dpi=240, color="#163d51")
        count += 1
    print(f"Rendered {count} mathematical expressions")


def make_pdf(source, content, output, font_path=None):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle, KeepTogether
    from PIL import Image as PILImage

    if font_path is None:
        font_path = next((p for p in (Path("C:/Windows/Fonts/msyh.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")) if p.exists()), None)
    if font_path is None or not Path(font_path).exists():
        raise FileNotFoundError("Supply an installed CJK TrueType font with --font")
    pdfmetrics.registerFont(TTFont("Body", str(font_path), subfontIndex=0))
    bold = Path(font_path).with_name("msyhbd.ttc")
    pdfmetrics.registerFont(TTFont("BodyBold", str(bold if bold.exists() else font_path), subfontIndex=0))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold", italic="Body", boldItalic="BodyBold")
    navy, teal, gray = colors.HexColor("#143c51"), colors.HexColor("#236e82"), colors.HexColor("#5a6770")
    width, height = A4
    margin = 47
    available = width - 2 * margin
    styles = {
        "p": ParagraphStyle("body", fontName="Body", fontSize=10, leading=17.5, spaceAfter=9, wordWrap="CJK",
                            allowWidows=False, allowOrphans=False),
        "h2": ParagraphStyle("section", fontName="BodyBold", fontSize=15, leading=23, textColor=navy,
                             spaceBefore=16, spaceAfter=10, keepWithNext=True, wordWrap="CJK"),
        "caption": ParagraphStyle("caption", fontName="Body", fontSize=8.5, leading=13.5, textColor=gray,
                                  spaceAfter=12, wordWrap="CJK"),
        "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.7, leading=14, wordWrap="CJK"),
        "head": ParagraphStyle("head", fontName="BodyBold", fontSize=8.7, leading=14, textColor=colors.white, wordWrap="CJK"),
    }

    def markup(text):
        text = html.escape(text)
        text = re.sub(r"\[([^]]+)\]\(([^)]+)\)",
                      lambda m: f'<link href="{m.group(2)}" color="#236e82">{m.group(1)}</link>'
                      if m.group(2).startswith("https://") else m.group(1), text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"`([^`]+)`", r"\1", text)
        superscripts = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ᵈ", "0123456789−+d")
        text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ᵈ]+", lambda m: "<super>" + m.group().translate(superscripts) + "</super>", text)
        return re.sub(r"\b(E_[PF]|[pwa]_[jf])\b", lambda m: m.group()[0] + "<sub>" + m.group()[2:] + "</sub>", text)

    def para(text, style="p"):
        return Paragraph(markup(text), styles[style])

    class Report(SimpleDocTemplate):
        def afterFlowable(self, flowable):
            if hasattr(flowable, "section_key"):
                self.canv.bookmarkPage(flowable.section_key)
                self.canv.addOutlineEntry(flowable.section_title, flowable.section_key, 0, False)

    def page(canvas, doc):
        canvas.saveState()
        canvas.setTitle("PAWM: 有限证据下的正则化")
        canvas.setAuthor("")
        canvas.setSubject("状态选择、验证误差与噪声通道置信度正则化")
        canvas.setCreator("PAWM Research")
        if doc.page > 1:
            canvas.setStrokeColor(colors.HexColor("#d9e2e7"))
            canvas.line(margin, height - 35, width - margin, height - 35)
            canvas.setFont("Body", 8)
            canvas.setFillColor(gray)
            canvas.drawString(margin, height - 27, "PAWM  /  有限证据下的正则化")
        canvas.setFont("Body", 8)
        canvas.setFillColor(gray)
        canvas.drawString(margin, 27, "2026-10-06  ·  研究综合报告")
        canvas.drawRightString(width - margin, 27, str(doc.page))
        canvas.restoreState()

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = Report(str(output), pagesize=A4, rightMargin=margin, leftMargin=margin,
                 topMargin=54, bottomMargin=47, title="PAWM: 有限证据下的正则化", author="")
    story = [Spacer(1, 35)]
    cover_title = ParagraphStyle("cover", fontName="BodyBold", fontSize=25, leading=39, textColor=navy, wordWrap="CJK")
    cover_sub = ParagraphStyle("sub", fontName="Body", fontSize=13, leading=24, textColor=teal, spaceAfter=18)
    story += [Paragraph("PAWM", ParagraphStyle("brand", fontName="Helvetica-Bold", fontSize=44, leading=57, textColor=navy)),
              Spacer(1, 18), Paragraph("有限证据下的正则化", cover_title), Spacer(1, 9),
              Paragraph("从状态自由度、选择误差<br/>到置信度控制", cover_sub), Spacer(1, 22)]
    story.append(para("正则化使模型的分辨能力、选择空间和确信程度，与有限证据相称。"))
    story.append(Spacer(1, 20))
    cover_rows = [[para("状态自由度", "head"), para("选择过程", "head"), para("置信强度", "head")],
                  [Paragraph("信息损失<br/>与估计风险", styles["cell"]), Paragraph("候选限制<br/>与验证误差", styles["cell"]),
                   Paragraph("噪声通道<br/>与信号衰减", styles["cell"])]]
    cover_table = Table(cover_rows, colWidths=[available/3]*3)
    cover_table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), navy), ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#eef4f6")),
        ("TOPPADDING", (0,0), (-1,-1), 12), ("BOTTOMPADDING", (0,0), (-1,-1), 12),
        ("LEFTPADDING", (0,0), (-1,-1), 13), ("VALIGN", (0,0), (-1,-1), "TOP")]))
    story += [cover_table, Spacer(1, 32), para("阅读主线", "h2"),
              para("从 1.0 中的概率预测反差出发，沿固定表示误差界、候选选择分解、输入噪声反例和通道衰减关系，形成可复核的两层算法。"),
              para("原始基线保全 · 七轮受控实验 · 数学推导与完整证据索引", "caption"), PageBreak()]
    in_body = False
    i = 0
    while i < len(content):
        kind, value = content[i]
        if kind == "h2":
            in_body = True
        if not in_body:
            i += 1
            continue
        if kind == "h2":
            if value == "阅读与复核":
                story.append(PageBreak())
            p = para(value, "h2")
            p.section_key = f"section-{i}"
            p.section_title = value
            story.append(p)
        elif kind == "p":
            story.append(para(value, "caption" if value.startswith(("图 1.", "图 2.")) else "p"))
        elif kind == "math":
            path = formula_path(value)
            if not path.exists():
                raise FileNotFoundError("Render formulas before building the PDF")
            with PILImage.open(path) as picture:
                w, h = picture.size
            scale = min(72/240, (available - 24)/w)
            im = Image(str(path), width=w*scale, height=h*scale)
            im.hAlign = "CENTER"
            story += [Spacer(1, 6), im, Spacer(1, 12)]
        elif kind == "image":
            path = source.parent / value[1]
            with PILImage.open(path) as picture:
                w, h = picture.size
            scale = min(available/w, 338/h)
            im = Image(str(path), width=w*scale, height=h*scale)
            im.hAlign = "CENTER"
            group = [Spacer(1, 8), im, Spacer(1, 6)]
            if i+1 < len(content) and content[i+1][0] == "p" and content[i+1][1].startswith("图 "):
                group.append(para(content[i+1][1], "caption"))
                i += 1
            story.append(KeepTogether(group))
        elif kind == "table":
            cols = len(value[0])
            if any(len(row) != cols for row in value):
                raise ValueError("Table has inconsistent column counts")
            first = {2: .31, 3: .40, 4: .30}.get(cols, 1/cols)
            widths = [available*first] + [available*(1-first)/(cols-1)]*(cols-1)
            table = Table([[para(cell, "head" if r==0 else "cell") for cell in row]
                           for r,row in enumerate(value)], colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), navy),
                ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f0f5f7"), colors.white]),
                ("LINEBELOW", (0,-1), (-1,-1), .5, colors.HexColor("#cedce2")),
                ("VALIGN", (0,0), (-1,-1), "TOP"), ("TOPPADDING", (0,0), (-1,-1), 8),
                ("BOTTOMPADDING", (0,0), (-1,-1), 8), ("LEFTPADDING", (0,0), (-1,-1), 9),
                ("RIGHTPADDING", (0,0), (-1,-1), 9)]))
            story += [Spacer(1, 4), table, Spacer(1, 12)]
        elif kind == "code":
            story.append(para(value.replace("\n", " "), "caption"))
        i += 1
    doc.build(story, onFirstPage=page, onLaterPages=page)
    print(f"Built {output.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_SOURCE.with_name("PAWM-research-story.pdf"))
    parser.add_argument("--font", type=Path)
    parser.add_argument("--stage", required=True, choices=("formulas", "pdf"))
    args = parser.parse_args()
    parsed = blocks(args.source.read_text(encoding="utf-8"))
    if args.stage == "formulas":
        render_formulas(parsed)
    else:
        make_pdf(args.source, parsed, args.output, args.font)
