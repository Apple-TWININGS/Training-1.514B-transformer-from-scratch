# -*- coding: utf-8 -*-
"""按用户决定重写榜单：撤回我方各版本的 regex 判定，只保留 v8.10 的严格复核。

做法：
  · 外部模型（大模型 API + 外部小模型）保留原 regex 口径 —— 它们是参照物；
  · 我方 SFT 版本 / 500M 臂的 regex 分数**全部撤回**（不再上榜）；
  · 只登 v8.10 的严格复核：98/470 = 20.9%，并按维度给出严格数（不含 trick 20 题）；
  · 说明里写清「撤回」与「待严格复核后重登」。
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

OUT = pathlib.Path(r"docs\bench\board610-v2.xlsx")
DIMS = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code",
        "fmt", "english", "translation", "agent"]
REVIEW = pathlib.Path(r"dist\20261122\review\review_v810_610.json")
VERD = pathlib.Path(r"dist\20261122\review\llm_verdicts_v810_full.tsv")
SCORES021 = pathlib.Path(r"dist\20261122\review\scores_021.json")

NICE = {
    "qwen35-0.8b-instruct": "Qwen3.5-0.8B-Instruct", "qwen35-0.8b-base": "Qwen3.5-0.8B-Base",
    "qwen25-1.5b-inst": "Qwen2.5-1.5B-Instruct", "qwen25-0.5b-inst": "Qwen2.5-0.5B-Instruct",
    "minicpm4-0.5b": "MiniCPM4-0.5B", "llama-3.2-1b-instruct": "Llama-3.2-1B-Instruct",
    "r1-distill-1.5b": "DeepSeek-R1-Distill-1.5B", "r1-distill-7b": "DeepSeek-R1-Distill-7B",
    "hunyuan-0.5b": "Hunyuan-0.5B", "gemma-3-270m-it": "Gemma-3-270M-IT",
    "smollm2-360m-instruct": "SmolLM2-360M", "olmo-1b": "OLMo-1B",
    "gpt-6-astra": "GPT-6 Astra", "deepseek-v4-pro": "DeepSeek-v4-pro",
    "gemini-3.8-flash": "Gemini-3.8-Flash", "glm-5.3": "GLM-5.3", "grok-4.7": "Grok-4.7",
    "kimi-k3": "Kimi-K3", "claude-opus-5-5": "Claude-Opus-5.5",
    "claude-fable-5-2": "Claude-Fable-5.2", "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B",
}


def load_per_item(d: pathlib.Path, stem: str) -> dict | None:
    dim = collections.Counter()
    okd = collections.Counter()
    tot = ok = 0
    for s in ("v3", "tool", "supp"):
        p = d / f"{stem}_610_{s}.jsonl"
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            dd = str(r.get("dim") or "?")
            v = bool(r.get("ok"))
            dim[dd] += 1
            okd[dd] += v
            tot += 1
            ok += v
    if not tot:
        return None
    return {"ok": ok, "total": tot, "dom_ok": okd["domain"], "dom_n": dim["domain"],
            "scope_ok": ok - okd["domain"], "scope_n": tot - dim["domain"],
            "by_dim": {x: [okd[x], dim[x]] for x in dim}}


def api_rows() -> list[tuple]:
    out = []
    for p in sorted(pathlib.Path(r"dist\api_runs").glob("*_610_raw.jsonl")):
        stem = p.name.replace("_610_raw.jsonl", "")
        dim = collections.Counter()
        okd = collections.Counter()
        tot = ok = 0
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            dd = str(r.get("dim") or "?")
            v = bool(r.get("ok"))
            dim[dd] += 1
            okd[dd] += v
            tot += 1
            ok += v
        if not tot:
            continue
        out.append((stem, ok, tot, okd["domain"], dim["domain"],
                    ok - okd["domain"], tot - dim["domain"],
                    {x: [okd[x], dim[x]] for x in dim}))
    return out


def main() -> None:
    api = api_rows()
    small = []
    OUR = {"v4", "v4plus", "v6", "v6b", "v6c", "v6d", "v6d_50", "v7b", "v83", "v83patch",
           "v89", "v810", "v812", "v84_60p", "v88_60p", "sft_v1", "sft_v2", "sft_v3", "sft_v4"}
    for d in (pathlib.Path(r"dist\api_runs\eval_hf"),):
        for p in sorted(d.glob("*_610_v3.jsonl")):
            stem = p.name.replace("_610_v3.jsonl", "")
            if stem in OUR:      #: 我方版本的 regex 分数按决定撤回，不上榜
                continue
            s = load_per_item(d, stem)
            if s and s["ok"] > 0:      #: 全 0 = 那次评测生成失败（如 claude-fable），不上榜
                small.append((stem, s["ok"], s["total"], s["dom_ok"], s["dom_n"],
                              s["scope_ok"], s["scope_n"], s["by_dim"]))

    #: v8.10 严格复核（排除 trick）
    strict_dim = collections.Counter()
    strict_ok = collections.Counter()
    old_dim = collections.Counter()
    old_ok = collections.Counter()
    n = 0
    if REVIEW.is_file():
        rows = json.loads(REVIEW.read_text(encoding="utf-8"))
        verd = {}
        if VERD.is_file():
            for line in VERD.read_text(encoding="utf-8").splitlines()[1:]:
                p = line.split("\t")
                if len(p) >= 4:
                    verd[(p[0], int(p[1]))] = p[2] == "1"
        for r in rows:
            if r["suite"] == "trick":
                continue
            d = r["dim"]
            strict_dim[d] += 1
            old_dim[d] += 1
            old_ok[d] += bool(r["old_ok"])
            strict_ok[d] += verd.get((r["suite"], r["qid"]), bool(r["old_ok"]))
            n += 1
    s_scope_ok = sum(strict_ok[x] for x in strict_dim if x != "domain")
    s_scope_n = sum(strict_dim[x] for x in strict_dim if x != "domain")

    entries = []
    #: 全 0 = 那次 API 调用整批失败（claude-fable），不上榜、只在说明里提一句
    api = [a for a in api if a[1] > 0]
    for stem, ok, tot, dok, dn, sok, sn, bydim in api + small:
        entries.append((stem, sok, sn, dok, dn, bydim))
    entries.sort(key=lambda e: -(e[1] / e[2] if e[2] else 0))

    wb = Workbook()
    ws = wb.active
    ws.title = "总榜-不含领域"
    ws.append(["#", "模型", "范围内得分", "满分", "得分率", "领域(仅参考)", "领域满分", "类别", "判据"])
    r_i = 0
    small_stems = {s0[0] for s0 in small}
    for stem, sok, sn, dok, dn, bydim in entries:
        r_i += 1
        cat = "外部小模型" if stem in small_stems else "大模型 API"
        ws.append([r_i, NICE.get(stem, stem), sok, sn, round(sok / sn, 4) if sn else 0,
                   dok, dn, cat, "regex v5/v5.6"])

    #: 我方：只有 v8.10 严格复核能上榜
    if n:
        r_i += 1
        ws.append([r_i, "我方 v8.10（严格复核）", s_scope_ok, s_scope_n,
                   round(s_scope_ok / s_scope_n, 4), strict_ok["domain"], strict_dim["domain"],
                   "我方 SFT", "严格复核（LLM 逐题）"])
        ws.cell(row=ws.max_row, column=2).font = Font(bold=True)
        for c in range(1, 10):
            ws.cell(row=ws.max_row, column=c).fill = PatternFill("solid", fgColor="E8F5E9")

    ws.append([])
    ws.append(["—", "以下我方版本/臂的 regex 分数已按决定撤回", "", "", "", "", "", "", ""])
    for nm in ("sft_v4 / v4plus / v6d / v7b / v8.3 / v8.9 / v8.12 / 500M 臂（armB_* / s16_*）",):
        ws.append(["—", nm, "待严格复核后重登", "", "", "", "", "我方", "regex 已撤回"])
    ws.freeze_panes = "A2"
    for c in range(1, 10):
        ws.cell(row=1, column=c).font = Font(bold=True)
        ws.column_dimensions[get_column_letter(c)].width = 16
    ws.column_dimensions["A"].width = 5
    ws.column_dimensions["B"].width = 34
    ws.column_dimensions["I"].width = 20

    # 维度表
    ws2 = wb.create_sheet("维度-不含领域")
    names = [NICE.get(e[0], e[0]) for e in entries] + (["我方 v8.10（严格）"] if n else [])
    ws2.append(["维度"] + names)
    for d in DIMS:
        line = [d]
        for e in entries:
            o, t = e[5].get(d, (0, 0))
            line.append(f"{o}/{t}")
        if n:
            line.append(f"{strict_ok[d]}/{strict_dim[d]}" if d in strict_dim else "0/0")
        ws2.append(line)
    ws2.freeze_panes = "B2"
    ws2.column_dimensions["A"].width = 14
    for c in range(2, len(names) + 2):
        ws2.column_dimensions[get_column_letter(c)].width = 13
        ws2.cell(row=1, column=c).alignment = Alignment(text_rotation=60, horizontal="center")

    # 大模型 API 无逐题（flash 估算）
    ws4 = wb.create_sheet("无逐题(仅估算)")
    ws4.append(["模型", "原610(v5.6)", "得分率", "领域140(估)", "范围内470(估)", "得分率(估)", "说明"])
    ws4.append(["deepseek-flash", 532, 0.872, 121, 411, 0.874,
                "无逐题明细；领域按同类 API 121/140 估；不进主榜"])
    for c in "ABCDEFG":
        ws4.column_dimensions[c].width = 18

    ws3 = wb.create_sheet("说明")
    for k, v in [
        ("主分口径", "范围内 = 总分 − 领域 140；满分 470"),
        ("领域为何单列", "610 里 140 道是工程计价/招标/验收/财务/艺术史/古汉语等；"
                   "我方已按指示删除镍铁/象屿/OSS/印尼/海关 等领域数据，属未训练内容"),
        ("我方判定", "regex 判据对我方虚高（v8.10 的 204 → 严格复核 118/610、"
                 "去领域后 98/470）；因此**撤回我方全部 regex 分数，只登 v8.10 严格复核**"),
        ("v8.10 严格数", f"范围内 {s_scope_ok}/{s_scope_n} = {s_scope_ok/s_scope_n:.1%}"
                    f"；原 610 口径 {sum(strict_ok.values())}/{n} = {sum(strict_ok.values())/n:.1%}"),
        ("外部模型", "保留原 regex 口径作参照；它们判据版本为 v5/v5.6，与我方严格复核不可直接混排"),
        ("下一步", "其余我方版本（v4/v4plus/v6d/v7b/v8.3/v8.9/v8.12）与 500M 臂需各跑一次严格复核，"
                "每版约 15 分钟，跑完重登"),
        ("旧表", "board610.xlsx 及 20261113 三个 xlsx 已移入 docs/bench/_archive_20261122/"),
    ]:
        ws3.append([k, v])
    ws3.column_dimensions["A"].width = 18
    ws3.column_dimensions["B"].width = 100

    wb.save(OUT)
    print(f"外部模型 {len(entries)} 个 + v8.10 严格复核 1 个 → {OUT}")
    print(f"v8.10 严格：范围内 {s_scope_ok}/{s_scope_n} = {s_scope_ok/s_scope_n:.1%}；"
          f"610 口径 {sum(strict_ok.values())}/{n}")


if __name__ == "__main__":
    main()
