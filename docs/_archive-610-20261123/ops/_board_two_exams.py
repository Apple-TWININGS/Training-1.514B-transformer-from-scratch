# -*- coding: utf-8 -*-
"""出两张榜：**期中**（核心 300，已排除训练过的题）与**期末**（118 题全新，谁都没见过）。

为什么两张都留（用户要求）：期中是过程分，期末是定论分；期末卷与任何训练集**零重合**
（`_make_bench_final.py` 生成时已核对），所以期末榜**不需要排除任何题目**。

产物：
    docs/bench/排行榜.json   {"midterm": {...}, "final": {...}}
    docs/bench/排行榜.md     两张表 + 读法
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))

from research.bench_judge import (  # noqa: E402
    MERGE, judge_format, judge_item, report_dims, score_dim_eq, score_strict, trained_qids)

META = {
 "qwen08base": ("0.8B", "外部 · 阿里 Qwen3.5-0.8B 基座"),
 "hunyuan-05b": ("0.5B", "外部 · 混元 0.5B 基座"),
 "xlv16": ("336M", "我们 · V16 基座"),
 "xlv17": ("336M", "我们 · V17 = V16 + 七批新料"),
 "xlv11": ("336M", "我们 · 合并臂"),
 "xlSFv3ctl": ("336M", "我们 · v3 对照臂"),
 "xlv8": ("336M", "我们 · 等算力 去重+新料"),
 "xlclong": ("336M", "我们 · 长文批"),
 "xlSFv3e60": ("336M", "我们 · v3 过训练"),
 "r22L": ("250M", "我们 · 250M 最好一档"),
 "sftXL-v4xl": ("336M", "补课起点（v4xl）"),
 "L1": ("336M", "补课 1：危机+拒答+工具"),
 "L2": ("336M", "补课 2：加格式/代码、答案压短"),
 "L3": ("336M", "补课 3：短答案塞动作 + 工具多步"),
 "L4": ("336M", "补课 4：错题本 81 条"),
 "L5": ("336M", "补课 5：只教同类不同题"),
 "L6": ("336M", "补课 6：L1–L5 全并 + 随机测试错题本 199 条 · 1500 步"),
 "L7": ("336M", "补课 7：纠偏人设（闲聊/条件化拒答/接话）· 1500 步"),
 "L8": ("336M", "补课 8（收官）：从 v4xl 重建、安全压到 4.5% · 2000 步"),
 "N9A": ("336M", "补课 9 · A 线：从 336M 基座重训（代码/工具/结构化/安全）"),
 "N9B": ("336M", "补课 9 · B 线：从 L6 续训（同料，保留人设）"),
 "N336S": ("336M", "新 336M（N336 预训练 + 故事/人设 SFT）"),
 "N336S8": ("336M", "新 336M · 第 8 轮（同 500M 那七个桶）"),
 "N336S7": ("336M", "新 336M · 第 7 轮（同 500M 那七个桶）"),
 "N336S6": ("336M", "新 336M · 第 6 轮（同 500M 那七个桶）"),
 "N336S5": ("336M", "新 336M · 第 5 轮（同 500M 那七个桶）"),
 "N336S4": ("336M", "新 336M · 第 4 轮（同 500M 那七个桶）"),
 "N336S3": ("336M", "新 336M · 第 3 轮（同 500M 那七个桶）"),
 "N336S2": ("336M", "新 336M · 第 2 轮（同 500M 那七个桶）"),
 "M500L_S2": ("500M", "M500L · S2：+情商/安全/代码（同 336M 桶）"),
 "M500L_S3": ("500M", "M500L · S3：安全专项"),
 "M500L_S4": ("500M", "M500L · S4：知识专项"),
 "M500L_S5": ("500M", "M500L · S5：收口"),
 "M500L_S6": ("500M", "M500L · S6：安全+情商（336M 最佳平衡桶）"),
 "M500L_S7": ("500M", "M500L · S7：情商专项"),
 "M500L_S8": ("500M", "M500L · S8：合并（336M 上失败、500M 上最好）"),
 "M500L_S9": ("500M", "M500L · S9：推理三段式 + 格式（eq/creative 被冲掉）"),
 "M500L_S10": ("500M", "M500L · S10：S9 + **干净代码 + 工具样本**｜期末 30.5%（首次超 0.8B 基线）"),
 "M500L_S9lite": ("500M", "M500L · S9 低 lr 小步数（400 步/4e-6）｜期中 27.2%"),
 "M500L_REPAIR": ("500M", "M500L · 修复轮（eq/安全/人设，500 步/4e-6）｜**期中 29.0% · 期末 32.1%**"),
 "M500L_S11": ("500M", "M500L · S11：REPAIR 起跑 + 创意/情商长句 338 条｜**期末 34.5%（总榜第一）**"),
}

MIDTERM_FILES = ["_bench200b_v3.jsonl", "_bench200b_v3_new4.jsonl", "_bench200b_v4_new4.jsonl",
                 "_bench200b_v5_safety.jsonl", "_bench200b_v6_agent.jsonl", "_bench200b_v7_more.jsonl",
                 "_bench200b_v8_more9.jsonl",
                 "_bench_local_xlSFv3ctl.jsonl", "_bench_local_xlv11.jsonl", "_bench_local_xlv8.jsonl",
                 "_bench_local_xlclong.jsonl", "_bench_local_xlSFv3e60.jsonl", "_bench_local_r22L.jsonl",
                 "_bench_local_xlv16.jsonl", "_bench_local_xlv17.jsonl",
                 "_bench_v4xl_base.jsonl", "_bench_L1.jsonl", "_bench_L2.jsonl", "_bench_L3.jsonl",
                 "_bench_L4.jsonl", "_bench_L5.jsonl", "_bench_L6.jsonl", "_bench_L7.jsonl",
                 "_bench_L8.jsonl",
                 "_l9_bench_N9A.jsonl", "_l9_bench_N9B.jsonl", "_l9_bench_N336S.jsonl"] + \
                 [f"_l9_bench_N336S{x}.jsonl" for x in ("2","3","4","5","6","7","8")] + \
                 [f"_bench_M500L_{x}.jsonl" for x in ("S2","S3","S4","S5","S6","S7","S8","S9","S10","S9lite","REPAIR","S11")]


def collect(files: list[str], items: dict) -> dict[str, dict]:
    out: dict[str, dict] = collections.defaultdict(dict)
    for f in files:
        p = G / f
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["qid"] in items:
                out[d["model"]].setdefault(d["qid"], d)
    return out


def table(items: dict, recs: dict, min_cover: float = 0.9) -> list[dict]:
    dims = report_dims()
    rows = []
    for m, rs in recs.items():
        if len(rs) < len(items) * min_cover:
            continue
        ok, n = score_strict(items, rs)
        eq, _ = score_dim_eq(items, rs)
        rmap = collections.Counter()
        rtot = collections.Counter()
        for q, r in rs.items():
            d = MERGE.get(items[q]["dim"], items[q]["dim"])
            rtot[d] += 1
            if judge_item(items[q], r.get("text") or "", r.get("stop_why") or "eos")["ok"]:
                rmap[d] += 1
        size, note = META.get(m, ("?", ""))
        #: 「格式约束」单独一列：只判结构（长度/分点/行数/JSON），内容对错不计。
        #: 期末卷没有带 `struct` 标记的题 ⇒ 这一列显示「—」而不是 0%（0/0 不是 0 分）。
        #: 之前这一列只有 `dims['fmt']`（那还夹着内容要求），页面读 `r.fmt` 直接 undefined
        #: ⇒ 整页报 `Cannot read properties of undefined (reading 'toFixed')`。
        fmt_ids = [q for q in rs if items[q].get("struct")]
        fmt_ok = sum(1 for q in fmt_ids
                     if judge_format(items[q], rs[q].get("text") or "",
                                     rs[q].get("stop_why") or "eos")["ok"])
        rows.append({"arm": m, "size": size, "note": note, "n": n,
                     "strict": round(ok / n * 100, 1), "strict_n": f"{ok}/{n}",
                     "dimeq": round(eq, 1),
                     "fmt": round(fmt_ok / len(fmt_ids) * 100, 1) if fmt_ids else None,
                     "fmt_n": f"{fmt_ok}/{len(fmt_ids)}" if fmt_ids else "—",
                     "dims": {d: {"ok": rmap[d], "n": rtot[d],
                                  "pct": round(rmap[d] / rtot[d] * 100, 1) if rtot[d] else 0.0}
                              for d in dims}})
    rows.sort(key=lambda r: -r["dimeq"])
    return rows


def main() -> int:
    #: 期中：核心 300，去掉训练过的题号
    core = {it["id"]: it for it in json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
    trained = trained_qids()
    core = {q: it for q, it in core.items() if q not in trained}
    mid_rows = table(core, collect(MIDTERM_FILES, core))

    #: 期末：118 题全新卷，谁都没见过（不排除任何题）
    final = {it["id"]: it for it in json.loads((R / "docs/bench/bench_final.json").read_text(encoding="utf-8"))}
    final_files = ["_final_qwen08base.jsonl", "_final_hunyuan-05b.jsonl"] + \
                  [f"_final_{a}.jsonl" for a in ("xlv16", "xlv17", "xlv11", "xlclong", "xlv8",
                                                 "xlSFv3ctl", "xlSFv3e60", "r22L",
                                                 "L2", "L3", "L4", "L5", "L6", "L7", "L8")] + \
                  [f"_l9_final_{a}.jsonl" for a in ("N9A", "N9B", "N336S")] + \
                  [f"_l9_final_N336S{x}.jsonl" for x in ("2","3","4","5","6","7","8")] + \
                  [f"_final_M500L_{x}.jsonl" for x in ("S2","S3","S4","S5","S6","S7","S8","S9","S10","S9lite","REPAIR","S11")]
    fin_rows = table(final, collect(final_files, final), min_cover=0.5)

    out = {"midterm": {"title": f"期中 · 核心 300（已排除训练过的 {len(trained)} 题）· 实际 {len(core)} 题",
                       "items": len(core), "dims": report_dims(), "rows": mid_rows},
           "final": {"title": f"期末 · {len(final)} 题全新卷（与训练集零重合，不排除任何题）",
                     "items": len(final), "dims": report_dims(), "rows": fin_rows}}
    #: ⚠️ 这个脚本原来直接覆盖 `排行榜.json`，把 `_board_unified.py` 写进去的
    #: `unified` 键冲掉了 ⇒ 网页"统一卷"切过去没反应（S.all.unified 是 undefined，loadExam 静默 return）。
    #: 现在写盘前把已有的 `unified` 摘出来再挂回去。
    _bj = R / "docs" / "bench" / "排行榜.json"
    if _bj.is_file():
        try:
            _prev = json.loads(_bj.read_text(encoding="utf-8"))
            if isinstance(_prev, dict) and "unified" in _prev:
                out["unified"] = _prev["unified"]
        except Exception:                               # noqa: BLE001
            pass
    _bj.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    L = ["# 排行榜：期中（核心 300）与期末（118 题全新卷）", "",
         "> 期中 = 核心 300 题，**已排除训练过的 %d 题**（错题本用过的题不再计入）" % len(trained),
         "> 期末 = 118 题全新卷（`bench_final.json`），出题时已核对**与所有训练集、所有旧卷零重合**，因此不排除任何题",
         "> 口径：上限 128–256 token · 判据 v2 · 维度等权（9 个能力维各算率再平均）", ""]
    for key, name in (("final", "一、期末（定论分）"), ("midterm", "二、期中（过程分）")):
        blk = out[key]
        L += [f"## {name}", "", f"> {blk['title']}", "",
              "| # | 模型 | 规模 | 维度等权 | 逐题 | " + " | ".join(f"`{d}`" for d in blk["dims"]) + " |",
              "|---" * (len(blk["dims"]) + 4) + "|"]
        for i, r in enumerate(blk["rows"], 1):
            cells = " | ".join(f'{r["dims"][d]["ok"]}/{r["dims"][d]["n"]}' for d in blk["dims"])
            L.append(f'| {i} | `{r["arm"]}`<br><sub>{r["note"]}</sub> | {r["size"]} | '
                     f'**{r["dimeq"]}%** | {r["strict"]}% | {cells} |')
        L.append("")
    #: 泄漏说明：期中 242/243/295 把期望 JSON 写在题面，agent 维被系统性抬高 3 题。
    #: 这里不改分（保持历史可比），只在榜尾把「含泄漏 / 排除泄漏」两个数并排列出来。
    leak_ids = {242, 243, 295}
    L += ["", "## 题面泄漏修正（agent 维）", "",
          "> 期中 **242 / 243 / 295** 的题面把期望输出 `{\"tool\": \"none\", \"args\": {}}` 写了出来 ⇒ 送分；",
          "> 所有臂都是 3/3，所以 agent 维被抬高 3 题。榜单分数保持历史口径不变，修正值见下表。", "",
          "| 臂 | agent 含泄漏 | agent 排除泄漏 |", "|---|---:|---:|"]
    _leak_rows = []
    for m, rs in collect(MIDTERM_FILES, core).items():
        if not rs:
            continue
        a_all = [(q, r) for q, r in rs.items() if MERGE.get(core[q]["dim"], core[q]["dim"]) == "agent"]
        if not a_all:
            continue
        hit_all = sum(1 for q, r in a_all
                      if judge_item(core[q], r.get("text") or "", r.get("stop_why") or "eos")["ok"])
        a_cl = [(q, r) for q, r in a_all if q not in leak_ids]
        hit_cl = sum(1 for q, r in a_cl
                     if judge_item(core[q], r.get("text") or "", r.get("stop_why") or "eos")["ok"])
        _leak_rows.append((m, hit_all, len(a_all), hit_cl, len(a_cl)))
    for m, ha, na, hc, nc in sorted(_leak_rows, key=lambda x: (-x[3] / max(1, x[4]))):
        L.append(f"| `{m}` | {ha}/{na} | **{hc}/{nc}** |")
    L.append("")

    (R / "docs" / "bench" / "排行榜.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print("== 期末（118 题全新卷）==")
    for i, r in enumerate(fin_rows, 1):
        print(f'  {i:>2} {r["arm"]:<12}{r["size"]:>6}  维度等权 {r["dimeq"]:>5}%  逐题 {r["strict"]:>5}%  ({r["strict_n"]})')
    print("\n== 期中（核心 %d 题，排除 %d 个已训题号）==" % (len(core), len(trained)))
    for i, r in enumerate(mid_rows[:6], 1):
        print(f'  {i:>2} {r["arm"]:<12}{r["size"]:>6}  维度等权 {r["dimeq"]:>5}%')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
