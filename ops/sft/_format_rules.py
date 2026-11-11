# -*- coding: utf-8 -*-
"""SFT 表层格式规则（2026-11-11）

背景：主训练前 28% 的语料里有约 24 亿 token 的 PDF/OCR 派生文本（`ultrafine_zh`，
半角标点占字符 5.7%、14% 的窗口带 OCR 噪声）。这类“毒奶”留下的是**表层习惯**：
中文里混半角逗号、出现 `471，501。10` 这种千分位串、`〇□■` 残字。知识不受影响，
但这些表层毛病用 SFT 纠最便宜，不必回退预训练。

本模块提供三件事：
  ① `normalize_punct(text)`  —— 仅把**紧跟汉字**的半角标点换成全角（不碰代码/英文）
  ② `format_violations(text)` —— 返回违规项（半角标点比例、千分位串、OCR 残字）
  ③ CLI：
       --audit  <jsonl>          统计违规率（不写文件）
       --fix    <in> <out>       归一后另存一份
       --emit-rules <n> <out>    生成 n 条「显式规则」样本（提示词里写明要用全角标点）

用法示例：
    python ops/sft/_format_rules.py --audit sft/pair_industrial_v2.json
    python ops/sft/_format_rules.py --fix sft/pair_industrial_v2.json /tmp/fixed.json
    python ops/sft/_format_rules.py --emit-rules 300 sft/rules_style_300.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys

CJK = re.compile(r"[\u4e00-\u9fff]")
#: 只看「汉字 + 半角标点」这种组合；代码/英文里的半角是合法的
HW_AFTER_CJK = re.compile(r"(?<=[\u4e00-\u9fff])([,.;:!?])")
DIGIT_RUN = re.compile(r"\d{3}，\d{3}")
JUNK = re.compile(r"[〇□■]|\?{4,}")
TRAD_SUSPECT = re.compile(r"[們這個說國學對時間發現點會來後裡麼與為還能從]")

#: 只归一「逗号/句号/分号/冒号/叹号/问号」。括号不碰：`这是(official)写法` 里
#: 半角括号是合法的（英文词被括号包住），硬转会出现 `（official)` 这种半对半错。
TO_FULL = {",": "，", ".": "。", ";": "；", ":": "：", "!": "！", "?": "？"}

#: 显式规则样本的提示词模板（都在强调同一件事：中文正文用全角标点、别吐表格残片）
RULE_PROMPTS = [
    "回答时请使用规范的中文全角标点，不要用半角逗号和句号。",
    "请用正式的中文书面语回答，标点全部使用全角。",
    "写一段中文说明，注意标点符号要用中文全角标点。",
    "用中文回答，不要出现数字千分位串或表格残片。",
    "请回答下面的问题，输出为规范排版的纯文本（全角标点、分段清楚）。",
]


def normalize_punct(text: str) -> tuple[str, int]:
    """把「汉字后面紧跟的半角标点」换成全角，返回 (新文本, 替换次数)。"""
    def _sub(m):
        return TO_FULL[m.group(1)]
    new, n = HW_AFTER_CJK.subn(_sub, text)
    return new, n


def format_violations(text: str) -> dict:
    """返回违规统计：半角标点比例（每百汉字）、千分位串、OCR 残字。"""
    nc = len(CJK.findall(text)) or 1
    half = len(HW_AFTER_CJK.findall(text))
    return {
        "half_width_pct": 100.0 * half / nc,
        "digit_run": bool(DIGIT_RUN.search(text)),
        "junk": bool(JUNK.search(text)),
        "trad_ratio": len(TRAD_SUSPECT.findall(text)) / nc,
    }


def _iter_records(path):
    """兼容两种格式：① 打包好的 `{"sft":[{...}]}` ② 一行一条的 JSONL。

    注意：两种都以 `{` 开头，所以不能靠首字符判断 —— 先尝试整文件当单个 JSON 解析，
    失败（`Extra data`）再退回逐行解析。
    """
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            blob = json.load(fh)
        if isinstance(blob, dict) and isinstance(blob.get("sft"), list):
            for r in blob["sft"]:
                yield r
            return
        if isinstance(blob, list):
            for r in blob:
                yield r
            return
        yield blob
        return
    except (json.JSONDecodeError, UnicodeDecodeError):
        pass

    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def _answer_of(rec):
    for k in ("answer", "response", "output", "assistant", "completion", "b"):
        if isinstance(rec.get(k), str):
            return rec[k]
    return None


def cmd_audit(path):
    n = bad_hw = bad_dr = bad_jk = 0
    hw_sum = 0.0
    for rec in _iter_records(path):
        a = _answer_of(rec)
        if not a:
            continue
        n += 1
        v = format_violations(a)
        hw_sum += v["half_width_pct"]
        bad_hw += 1 if v["half_width_pct"] > 0.5 else 0
        bad_dr += 1 if v["digit_run"] else 0
        bad_jk += 1 if v["junk"] else 0
    if not n:
        print("没有可读的答案字段", file=sys.stderr)
        return 1
    print(f"样本 {n:,}")
    print(f"  半角标点均值 {hw_sum/n:.3f} / 百汉字 · 违规(>0.5) {100*bad_hw/n:.2f}%")
    print(f"  含千分位串    {100*bad_dr/n:.2f}%")
    print(f"  含 OCR 残字   {100*bad_jk/n:.2f}%")
    return 0


def cmd_fix(inp, outp):
    n = fixed = changed = 0
    with open(outp, "w", encoding="utf-8") as fo:
        for rec in _iter_records(inp):
            a = _answer_of(rec)
            if a:
                n += 1
                new, k = normalize_punct(a)
                if k:
                    changed += 1
                    for key in ("answer", "response", "output", "assistant", "completion", "b"):
                        if isinstance(rec.get(key), str):
                            rec[key] = new
                            break
                    fixed += k
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"样本 {n:,} · 发生替换 {changed:,} 条 / 共 {fixed:,} 处 → {outp}")
    return 0


def cmd_emit_rules(count, outp, src=None):
    """生成「显式规则」样本：提示词强调格式，答案取自现成语料并做归一。"""
    random.seed(20261111)
    answers = []
    if src:
        for rec in _iter_records(src):
            a = _answer_of(rec)
            if not a or len(a) < 80:
                continue
            new, _ = normalize_punct(a)
            if len(CJK.findall(new)) < 60:
                continue
            if DIGIT_RUN.search(new) or JUNK.search(new):
                continue
            answers.append(new)
            if len(answers) >= count * 4:
                break
    if not answers:
        # 没有源文件就退化为「纯规则自述」，也有一定作用
        answers = ["这条回答演示了规范的中文排版：句子使用全角逗号与句号，"
                   "段落之间的换行清楚，不出现半角标点、数字千分位串或表格残片。"] * 4
    out = []
    for i in range(count):
        out.append({
            "prompt": RULE_PROMPTS[i % len(RULE_PROMPTS)],
            "answer": answers[i % len(answers)],
            "tag": "format_rule",
        })
    with open(outp, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写出 {len(out)} 条规则样本 → {outp}（源答案 {len(answers)} 条）")
    return 0


def main():
    ap = argparse.ArgumentParser(description="SFT 表层格式规则")
    ap.add_argument("--audit", metavar="JSONL")
    ap.add_argument("--fix", nargs=2, metavar=("IN", "OUT"))
    ap.add_argument("--emit-rules", nargs=2, metavar=("N", "OUT"))
    ap.add_argument("--src", help="--emit-rules 的答案来源 jsonl")
    a = ap.parse_args()

    if a.audit:
        return cmd_audit(a.audit)
    if a.fix:
        return cmd_fix(a.fix[0], a.fix[1])
    if a.emit_rules:
        return cmd_emit_rules(int(a.emit_rules[0]), a.emit_rules[1], a.src)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
