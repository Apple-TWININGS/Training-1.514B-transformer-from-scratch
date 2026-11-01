# -*- coding: utf-8 -*-
"""人设新稿的**入库闸**：名字、关系、语气、字数、token 量，一项不合格就不许进 SFT。

为什么必须有机审：陈深线最贵的资产是"人物一致性"，而它恰好最容易被写崩。
我们已经在 `L6` 上验证过：人设错一句，模型就敢把"李晓是实习生"当真话答出来。

检查项（每条都对应一次我们踩过的坑）：
    ① 关系断言：李晓=妻子（不是实习生）、陈晨=师妹（不是妻子）、老姚=监护人/姚班、陈深↔陈臣=父子
    ② 禁用模板：「作为一个人工智能」「综合来看」这类自我宣言，写多了模型只会背
    ③ 篇幅：400–1200 汉字（对应 1024 窗口下 180+320 的切法）
    ④ 人物数：单篇 ≤4 个（多了串不起来）
    ⑤ 对话：≥2 轮（人味主要在对话里）
    ⑥ token 估算：汉字数 / 1.5

用法：
    python ops/check_story_canon.py                    # 检查 docs/人设线-新稿/
    python ops/check_story_canon.py --dir <目录>
"""
from __future__ import annotations

import argparse
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
NAMES = ("陈深", "老姚", "李晓", "陈晨", "梁总", "夜神月", "陈臣")
#: 关系断言：(条件正则, 说明) —— 命中即视为写崩
BAD_RELATIONS = [
    (r"李晓[^。！？\n]{0,12}(实习生|师妹|前女友|表妹)", "李晓是妻子，不是实习生/师妹"),
    (r"陈晨[^。！？\n]{0,12}(妻子|妻子|老婆|爱人)", "陈晨是师妹，不是妻子"),
    (r"老姚[^。！？\n]{0,12}(爸爸|父亲)", "老姚是监护人，不是父亲"),
    (r"陈深[^。！？\n]{0,10}(父亲|爸爸)[^。！？\n]{0,6}老姚", "陈深的父辈是梁总，老姚是监护人"),
]
BAD_PHRASES = ("作为一个人工智能", "作为一个 AI", "我是一个模型", "综合来看", "希望对你有所帮助")


def cjk(s: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", s))


def check_file(p: pathlib.Path) -> tuple[list[str], dict]:
    text = p.read_text(encoding="utf-8")
    body = re.sub(r"^#.*\n", "", text)
    issues = []

    n = cjk(body)
    if n < 400:
        issues.append(f"太短（{n} 汉字 < 400）")
    if n > 1200:
        issues.append(f"太长（{n} 汉字 > 1200）")

    present = [x for x in NAMES if x in body]
    if len(present) > 4:
        issues.append(f"人物过多（{len(present)} 个：{'/'.join(present)}）")
    if "陈深" not in present:
        issues.append("没有陈深（人设主线不能缺席）")

    for pat, why in BAD_RELATIONS:
        m = re.search(pat, body)
        if m:
            issues.append(f"关系写崩：{why}（命中「{m.group(0)[:18]}」）")

    for ph in BAD_PHRASES:
        if ph in body:
            issues.append(f"禁用模板：「{ph}」")

    #: 每篇都该有一次"明确的感谢"——这是角色的核心，不是可选项
    if not re.search(r"谢谢|多谢|多亏|幸亏|感谢", body):
        issues.append("没有一句明确的感谢（角色核心：知感恩）")

    turns = len(re.findall(r"[“「\"]", body))
    if turns < 4:                      #: 每轮对话至少一对引号
        issues.append(f"对话太少（引号 {turns} 个，约 {turns//2} 轮）")

    return issues, {"名字": present, "汉字": n, "token估算": round(n / 1.5),
                    "段数": len([x for x in body.splitlines() if x.strip()])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "docs" / "人设线-新稿"))
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    files = sorted(d.glob("*.md"))
    if not files:
        print(f"没有稿子：{d}")
        return 0

    total_chars = total_tokens = 0
    bad = 0
    print(f"{'文件':28s} {'汉字':>6s} {'≈token':>7s} {'人物':>14s} 结论")
    for f in files:
        issues, st = check_file(f)
        total_chars += st["汉字"]
        total_tokens += st["token估算"]
        bad += bool(issues)
        print(f"{f.name:28s} {st['汉字']:>6d} {st['token估算']:>7d} {'/'.join(st['名字']):>14s} "
              f"{'✓ 可入库' if not issues else '✗ ' + '；'.join(issues)}")
    print(f"\n合计 {len(files)} 篇 · {total_chars:,} 汉字 ≈ {total_tokens:,} token · "
          f"不合格 {bad} 篇")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
