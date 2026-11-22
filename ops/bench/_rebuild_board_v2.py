# -*- coding: utf-8 -*-
"""合并三处逐题数据，重做「不含领域」榜单 Excel（v2）。

数据来源：
  · dist/api_runs/eval_hf/*_610_v3.jsonl   外部小模型（HF 原生 chat 模板）
  · dist/20261122/*.jsonl                  我们 SFT 的历史版本
  · scores_021.json                        021 上所有 *_610_v3.jsonl 的汇总（含臂 500M）
  · review_v810_610.json + llm verdicts    v8.10（严格复核口径）

口径：范围内 = 总分 − 领域140（满分 470）；领域 140 单列、标"仅参考"。
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

OUT = pathlib.Path(r"docs\bench\board610-v2.xlsx")
DIMS = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code",
        "fmt", "english", "translation", "agent"]

#: 展示名（把 ugly 的文件名映射成看得懂的名字）
NICE = {
    "qwen35-0.8b-instruct": "Qwen3.5-0.8B-Instruct", "qwen35-0.8b-base": "Qwen3.5-0.8B-Base",
    "qwen25-1.5b-inst": "Qwen2.5-1.5B-Instruct", "qwen25-0.5b-inst": "Qwen2.5-0.5B-Instruct",
    "minicpm4-0.5b": "MiniCPM4-0.5B", "llama-3.2-1b-instruct": "Llama-3.2-1B-Instruct",
    "r1-distill-1.5b": "DeepSeek-R1-Distill-1.5B", "r1-distill-7b": "DeepSeek-R1-Distill-7B",
    "hunyuan-0.5b": "Hunyuan-0.5B", "gemma-3-270m-it": "Gemma-3-270M-IT",
    "smollm2-360m-instruct": "SmolLM2-360M", "olmo-1b": "OLMo-1B",
    "v4": "我方 v4（56.7% 基座）", "v4plus": "我方 v4plus", "v6d": "我方 v6d",
    "v7b": "我方 v7b", "v83": "我方 v8.3", "v89": "我方 v8.9", "v810": "我方 v8.10",
    "v812": "我方 v8.12",
}


def norm(n: str) -> str:
    n = re.sub(r"^(021_eval_|eval_)", "", n)
    return n


def load_local() -> dict[str, dict]:
    res: dict[str, dict] = {}
    for d in (pathlib.Path(r"dist\api_runs\eval_hf"), pathlib.Path(r"dist\20261122")):
        for p in sorted(d.glob("*_610_v3.jsonl")):
            name = norm(p.name.replace("_610_v3.jsonl", ""))
            if name in res:
                continue
            dim = collections.Counter()
            okd = collections.Counter()
            tot = ok = 0
            for s in ("v3", "tool", "supp"):
                f = d / f"{p.name.replace('_610_v3.jsonl', '')}_610_{s}.jsonl"
                if not f.is_file():
                    continue
                for line in f.read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    dd = str(r.get("dim") or "?")
                    v = bool(r.get("ok"))
                    dim[dd] += 1
                    okd[dd] += v
                    tot += 1
                    ok += v
            if tot:
                res[name] = {"ok": ok, "total": tot, "dom_ok": okd["domain"], "dom_n": dim["domain"],
                             "scope_ok": ok - okd["domain"], "scope_n": tot - dim["domain"],
                             "by_dim": {x: [okd[x], dim[x]] for x in dim}}
    return res


def load_api_raws() -> dict[str, dict]:
    """大模型 API 的逐题明细：dist/api_runs/*_610_raw.jsonl（单文件 610 行）。"""
    res: dict[str, dict] = {}
    for p in sorted(pathlib.Path(r"dist\api_runs").glob("*_610_raw.jsonl")):
        name = p.name.replace("_610_raw.jsonl", "")
        dim = collections.Counter()
        okd = collections.Counter()
        tot = ok = 0
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            d = str(r.get("dim") or "?")
            v = bool(r.get("ok"))
            dim[d] += 1
            okd[d] += v
            tot += 1
            ok += v
        if tot:
            res[name] = {"ok": ok, "total": tot, "dom_ok": okd["domain"], "dom_n": dim["domain"],
                         "scope_ok": ok - okd["domain"], "scope_n": tot - dim["domain"],
                         "by_dim": {x: [okd[x], dim[x]] for x in dim}}
    return res


def main() -> None:
    res = load_local()
    res.update(load_api_raws())

    p021 = pathlib.Path(r"dist\20261122\review\scores_021.json")
    if p021.is_file():
        for r in json.loads(p021.read_text(encoding="utf-8")):
            name = norm(r["name"])
            if name in res:
                continue
            res[name] = {"ok": r["ok"], "total": r["total"], "dom_ok": r["dom_ok"],
                         "dom_n": r["dom_n"], "scope_ok": r["scope_ok"],
                         "scope_n": r["scope_n"], "by_dim": {k: v for k, v in r["by_dim"].items()}}

    #: v8.10：原 regex 逐题 + 严格复核
    rev = pathlib.Path(r"dist\20261122\review\review_v810_610.json")
    verd = pathlib.Path(r"dist\20261122\review\llm_verdicts_v810.tsv")
    if rev.is_file():
        rows = json.loads(rev.read_text(encoding="utf-8"))
        strict = {}
        if verd.is_file():
            for line in verd.read_text(encoding="utf-8").splitlines()[1:]:
                p = line.split("\t")
                if len(p) >= 4:
                    strict[(p[0], int(p[1]))] = p[2] == "1"
        dim = collections.Counter()
        okd = collections.Counter()
        sokd = collections.Counter()
        tot = ok = 0
        for r in rows:
            if r["suite"] == "trick":      #: trick 20 题不在 610 里，别混进来
                continue
            d = r["dim"]
            dim[d] += 1
            ok += bool(r["old_ok"])
            okd[d] += bool(r["old_ok"])
            k = (r["suite"], r["qid"])
            sv = strict.get(k, bool(r["old_ok"]))
            sokd[d] += sv
            tot += 1
        res["v810"] = {"ok": ok, "total": tot, "dom_ok": okd["domain"], "dom_n": dim["domain"],
                       "scope_ok": ok - okd["domain"], "scope_n": tot - dim["domain"],
                       "by_dim": {x: [okd[x], dim[x]] for x in dim},
                       "strict_scope_ok": sum(sokd[x] for x in sokd if x != "domain"),
                       "strict_ok": sum(sokd.values())}

    rows = []
    for name, s in res.items():
        rate = s["scope_ok"] / s["scope_n"] if s["scope_n"] else 0
        rows.append((name, s["scope_ok"], s["scope_n"], rate, s["dom_ok"], s["dom_n"],
                     s["ok"], s["total"], s.get("strict_scope_ok"), s.get("strict_ok")))
    rows.sort(key=lambda r: -r[3])

    print(f"{'模型':30s} {'范围内':>12s} {'得分率':>7s} {'领域':>10s} {'原610':>9s}")
    for name, so, sn, rate, do, dn, o, t, sso, st in rows:
        print(f"{NICE.get(name, name)[:30]:30s} {so:>5d}/{sn:<6d} {rate:>6.1%} {do:>4d}/{dn:<5d} {o:>4d}/{t:<4d}")

    wb = Workbook()
    ws = wb.active
    ws.title = "总榜-不含领域"
    ws.append(["#", "模型", "范围内得分", "满分", "得分率", "领域(仅参考)", "领域满分",
               "原610", "原610满分", "类别"])
    for i, (name, so, sn, rate, do, dn, o, t, sso, st) in enumerate(rows, 1):
        if name.startswith(("claude", "deepseek-", "gemini", "glm", "gpt", "grok", "kimi", "qwen3.6")):
            cat = "大模型 API"
        elif name.startswith(("qwen", "minicpm", "llama", "r1", "hunyuan", "gemma", "smollm", "olmo")):
            cat = "外部小模型"
        elif name.startswith(("arm", "ms", "s16")):
            cat = "500M 臂"
        else:
            cat = "我方 SFT"
        ws.append([i, NICE.get(name, name), so, sn, round(rate, 4), do, dn, o, t, cat])
    ws.freeze_panes = "A2"
    for c in range(1, 11):
        ws.cell(row=1, column=c).font = Font(bold=True)
        ws.column_dimensions[get_column_letter(c)].width = 16
    ws.column_dimensions["B"].width = 32
    ws.column_dimensions["A"].width = 5

    ws2 = wb.create_sheet("维度-不含领域")
    ws2.append(["维度"] + [NICE.get(r[0], r[0]) for r in rows])
    for d in DIMS:
        line = [d]
        for name, *_ in rows:
            o, n = res[name]["by_dim"].get(d, (0, 0))
            line.append(f"{o}/{n}")
        ws2.append(line)
    ws2.freeze_panes = "B2"
    ws2.column_dimensions["A"].width = 14
    for c in range(2, len(rows) + 2):
        ws2.column_dimensions[get_column_letter(c)].width = 13
        ws2.cell(row=1, column=c).alignment = Alignment(text_rotation=60, horizontal="center")

    ws3 = wb.create_sheet("说明")
    for k, v in [
        ("主分口径", "范围内得分 = 总分 − 领域 140；满分 470"),
        ("领域单列", "工程计价/招标/验收/财务公式/艺术史/古汉语等 140 题；我方已按指示删除"
                 "镍铁/象屿/OSS/印尼/海关 领域数据，属未训练内容"),
        ("为什么都扣", "外部模型与 500M 臂也扣掉，才能在同一条起跑线上比"),
        ("v8.10 的两行数", "原 610=204（regex 判据）；严格复核（LLM 逐题读答案）118/610，"
                      "其中去掉领域后 98/470"),
        ("判据差异", "外部模型多为 judge v5/v5.6 regex；v8.10 已额外做过严格复核，两者严格度不同"),
        ("缺逐题数据", "大模型 API（DeepSeek/Kimi/Claude/GPT 等）当年只存了总分，"
                  "无逐题明细，无法扣除领域，见旧表 board610.xlsx"),
    ]:
        ws3.append([k, v])
    ws3.column_dimensions["A"].width = 16
    ws3.column_dimensions["B"].width = 100

    wb.save(OUT)
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
