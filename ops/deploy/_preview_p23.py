# -*- coding: utf-8 -*-
"""近似预览新 P23：按 pptx 几何用 Pillow 画一遍（用于检查重叠/溢出，非最终渲染）。"""
from __future__ import annotations

import pathlib

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Emu

PPTX = pathlib.Path(r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23_已填.pptx")
BG = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\deck_media\slide19_pic1.png")
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\deck_render\p23_preview.png")
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

W_PX, H_PX = 2000, 1125
IN = W_PX / 13.333  # px per inch


def px(emu) -> float:
    return Emu(emu).inches * IN


def font(size_pt: float, bold: bool) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_PATH
    try:
        return ImageFont.truetype(path, max(8, int(size_pt * IN / 72)))
    except Exception:
        return ImageFont.load_default()


def wrap(draw, text, fnt, max_w):
    lines, cur = [], ""
    for ch in text:
        trial = cur + ch
        if draw.textlength(trial, font=fnt) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def main() -> int:
    prs = Presentation(str(PPTX))
    s = prs.slides[22]
    img = Image.open(BG).convert("RGB").resize((W_PX, H_PX))
    d = ImageDraw.Draw(img)
    for sh in s.shapes:
        st = sh.shape_type
        if st == 13:  # picture (背景已在最前，跳过重复)
            continue
        try:
            l, t, w, h = px(sh.left), px(sh.top), px(sh.width), px(sh.height)
        except Exception:
            continue
        # 形状填充/边框
        if sh.shape_type == 1:
            try:
                fill = sh.fill.fore_color.rgb if sh.fill.type == 1 else None
            except Exception:
                fill = None
            try:
                line = sh.line.color.rgb if sh.line.width else None
            except Exception:
                line = None
            if fill is not None:
                d.rounded_rectangle([l, t, l + w, t + h], radius=6, fill=tuple(fill))
            if line is not None:
                d.rounded_rectangle([l, t, l + w, t + h], radius=6, outline=tuple(line), width=1)
        # 文本
        if sh.has_text_frame:
            tf = sh.text_frame
            y = t
            for p in tf.paragraphs:
                runs = [r for r in p.runs if r.text]
                if not runs:
                    continue
                # 简化：合并 run，取第一个 run 样式
                text = "".join(r.text for r in runs)
                r0 = runs[0]
                size = r0.font.size.pt if r0.font.size else 12
                bold = bool(r0.font.bold)
                col = (0x2A, 0x12, 0x18)
                try:
                    col = tuple(r0.font.color.rgb)
                except Exception:
                    pass
                fnt = font(size, bold)
                lines = wrap(d, text, fnt, w)
                lh = fnt.size * 1.32
                for line in lines:
                    d.text((l, y), line, font=fnt, fill=col)
                    y += lh
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    print("saved", OUT, img.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
