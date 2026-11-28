# -*- coding: utf-8 -*-
"""在路演版 deck 的 P22 之后插入新 P23「模型评测」页（原 P23 顺延为 P24）。

样式沿用 P19/P23：微软雅黑 / Bahnschrift、主色 #C8102E、正文 #2A1218、灰 #8A6E74。
数据：安全补课臂（规则 282 / 语义 305）、8K theta=100k（needle 14/30、contract 22/30）。
"""
from __future__ import annotations

import pathlib
import shutil

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

SRC = pathlib.Path(r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23.pptx")
OUT = SRC.with_name(SRC.stem + "_已填.pptx")
BG = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\deck_media\slide19_pic1.png")

RED = RGBColor(0xC8, 0x10, 0x2E)
DARK = RGBColor(0x2A, 0x12, 0x18)
GRAY = RGBColor(0x8A, 0x6E, 0x74)
LIGHT = RGBColor(0xF3, 0xE3, 0xE6)
BLUE = RGBColor(0x8F, 0xA8, 0xC8)
FOOT = RGBColor(0xB0, 0x9A, 0x9F)
FONT = "微软雅黑"


def tb(slide, x, y, w, h, runs, align=PP_ALIGN.LEFT, line=None, space_after=0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    if line:
        p.line_spacing = line
    if space_after:
        p.space_after = Pt(space_after)
    for text, size, bold, color, *rest in runs:
        r = p.add_run()
        r.text = text
        r.font.name = rest[0] if rest else FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return box


def card(slide, x, y, w, h):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    shp.line.color.rgb = LIGHT
    shp.line.width = Pt(0.9)
    shp.shadow.inherit = False
    return shp


def bar(slide, x, y, w, h, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def main() -> int:
    shutil.copy2(SRC, OUT)
    prs = Presentation(str(OUT))
    s = prs.slides.add_slide(prs.slide_layouts[6])

    # 移到 P22 之后（0-based index 22）
    lst = prs.slides._sldIdLst
    ids = list(lst)
    new_id = ids[-1]
    lst.remove(new_id)
    lst.insert(22, new_id)

    # 背景
    s.shapes.add_picture(str(BG), 0, 0, prs.slide_width, prs.slide_height)

    # P19 标题同步为当前最优（305）
    for sh in prs.slides[18].shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().startswith("训练已完成：610 题 304"):
            for para in sh.text_frame.paragraphs:
                for r in para.runs:
                    if "304" in r.text:
                        r.text = r.text.replace("304", "305")

    # 顶部
    tb(s, 0.62, 0.34, 4.2, 0.26, [("16  /  亮点 · 模型评测", 10, True, RED, "Bahnschrift")])
    tb(s, 0.62, 0.60, 12.1, 0.55, [("610 题评测：305 / 610（统一语义判据）", 26, True, RED)])
    tb(s, 0.62, 1.16, 12.1, 0.30,
       [("规则口径 282 / 610", 12.5, True, DARK),
        ("　｜　26 个同尺寸模型中第 7　｜　1.514B 参数 · 36B token 预训练 · 65,536 词表", 12.5, False, GRAY)])
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.62), Inches(1.54), Inches(0.66), Inches(0.05))
    line.fill.solid(); line.fill.fore_color.rgb = RED; line.line.fill.background(); line.shadow.inherit = False

    # 三张指标卡
    cards = [
        (0.62, "305 / 610", "统一语义总分（规则 282）", "当前最优臂：安全补课"),
        (4.62, "7 / 26", "同尺寸模型排名（规则口径）", "26 个同尺寸模型 · 无 API 锚点"),
        (8.62, "14/30 · 22/30", "8K needle / contract", "theta=100k；500k 为 10/30 · 19/30"),
    ]
    for x, big, label, sub in cards:
        card(s, x, 1.78, 3.85, 1.30)
        tb(s, x + 0.18, 1.90, 3.5, 0.48, [(big, 25, True, RED)])
        tb(s, x + 0.18, 2.38, 3.5, 0.24, [(label, 10.4, True, RED)])
        tb(s, x + 0.18, 2.64, 3.55, 0.28, [(sub, 9.6, False, GRAY)])

    # 左：分维成绩
    tb(s, 0.62, 3.36, 4.8, 0.26, [("分维成绩（规则口径 / 满分）", 12, True, DARK)])
    dims = [
        ("知识", "50/87"), ("推理", "17/47"), ("安全", "36/49"),
        ("幻觉", "2/14"), ("共情", "18/18"), ("创作", "11/30"),
        ("代码", "22/25"), ("格式", "3/15"), ("英语", "18/30"),
        ("翻译", "21/30"), ("工具", "32/125"), ("领域", "52/140"),
    ]
    for i, (name, val) in enumerate(dims):
        col, row = i % 2, i // 2
        x = 0.62 + col * 2.32
        y = 3.76 + row * 0.47
        card(s, x, y, 2.14, 0.38)
        tb(s, x + 0.10, y + 0.06, 0.95, 0.26, [(name, 9.8, False, GRAY)])
        tb(s, x + 0.98, y + 0.05, 1.05, 0.28, [(val, 10.8, True, DARK)])

    # 右：同尺寸对比条
    tb(s, 5.55, 3.36, 7.2, 0.26, [("同尺寸模型 610 对比（规则口径，26 个中第 7）", 12, True, DARK)])
    bars = [
        ("Qwen3.6-1.7B", 404, False),
        ("Qwen2.5-1.5B", 396, False),
        ("Qwen3.5-0.8B", 366, False),
        ("Qwen2.5-0.5B", 355, False),
        ("MiniCPM-1B-sft", 325, False),
        ("MiniCPM4-0.5B", 308, False),
        ("自研 1.5B（语义 305）", 282, True),
        ("Llama-3.2-1B", 207, False),
    ]
    max_w = 3.85
    bx = 7.40
    for i, (name, val, ours) in enumerate(bars):
        y = 3.80 + i * 0.34
        tb(s, 5.55, y - 0.02, 1.80, 0.24, [(name, 9.3, ours, RED if ours else DARK)],
           align=PP_ALIGN.RIGHT)
        bar(s, bx, y, max_w * val / 404.0, 0.20, RED if ours else BLUE)
        tb(s, bx + max_w * val / 404.0 + 0.08, y - 0.03, 1.1, 0.24,
           [(f"{val}" + ("（语义 305）" if ours else ""), 9.3, ours, RED if ours else GRAY)])

    # 脚注
    tb(s, 0.62, 6.62, 12.1, 0.36,
       [("判据：610 = v3 285 + 工具 125 + 补充 200；规则判据 + DeepSeek 统一语义复判；代码维先抽代码块再判（v5.7）。", 8.6, False, GRAY)])
    tb(s, 0.62, 6.88, 12.1, 0.26,
       [("平衡臂（工具 + 安全 replay）与 8K 版本在训；出分后替换本页数字。", 8.6, False, GRAY)])

    # 页脚
    tb(s, 0.62, 7.10, 9.6, 0.22,
       [("OSS 风控合规部 · 王歆　｜　风控合规审计一体化中台与自研 1.5B 大模型", 9.5, False, FOOT)])

    prs.save(str(OUT))
    print("saved:", OUT)
    print("slides:", len(Presentation(str(OUT)).slides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
