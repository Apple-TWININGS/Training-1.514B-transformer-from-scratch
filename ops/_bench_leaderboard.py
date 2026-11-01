# -*- coding: utf-8 -*-
"""生成排行榜：所有跑过整把尺子的模型，按**维度等权**排序，附效率列。

产物：
    docs/bench/排行榜.json      网页 `/board` 直接读它（不重复算分）
    docs/bench/排行榜.md        给人看的版本

口径与 `ops/_bench_selftable.py` 一致（291 题 · 上限 256 · 判据 v2）；
效率来自 `docs/bench/_efficiency.json`（本机 CPU 实测，没测的留空）。
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))

from research.bench_judge import (trained_qids,  # noqa: E402
    check_text, judge_format, rates, report_dims, score_dim_eq, score_strict)

RUN_FILES = [
    #: 盒子上跑的（A800 · 上限 256）
    "_bench200b_v3.jsonl", "_bench200b_v3_new4.jsonl", "_bench200b_v4_new4.jsonl",
    "_bench200b_v5_safety.jsonl", "_bench200b_v6_agent.jsonl", "_bench200b_v7_more.jsonl",
    "_bench200b_v8_more9.jsonl",
    #: 本机跑的（CPU · 同口径 · 断点续跑）
    "_bench_local_xlSFv3ctl.jsonl", "_bench_local_xlv11.jsonl",
    "_bench_local_xlv8.jsonl", "_bench_local_xlclong.jsonl",
    "_bench_local_xlSFv3e60.jsonl", "_bench_local_r22L.jsonl",
    "_bench_local_xlv16.jsonl", "_bench_local_xlv17.jsonl",
    #: 补课臂（老盒子上训的，从 v4xl 出发）
    "_bench_v4xl_base.jsonl", "_bench_L1.jsonl", "_bench_L2.jsonl",
    "_bench_L3.jsonl", "_bench_L4.jsonl",
]

#: 展示用元信息（规模 / 配方一句话），让人看得懂每个点是什么
META = {
 "qwen08base": ("0.8B", "外部 · 阿里 Qwen3.5-0.8B 基座"),
 "hunyuan-05b": ("0.5B", "外部 · 混元 0.5B 基座"),
 "xlv16": ("336M", "我们 · V16 基座（78,035 条）"),
 "xlv17": ("336M", "我们 · V17 = V16 + 七批新料"),
 "xlv11": ("336M", "我们 · 合并臂（去重 + 新料全并）"),
 "xlSFv3ctl": ("336M", "我们 · v3 对照臂（不含 4 个空缺批）"),
 "xlv8": ("336M", "我们 · 等算力：去重 72% + 4,374 条新料"),
 "xlclong": ("336M", "我们 · 长文批（N=231,737）"),
 "xlSFv3e60": ("336M", "我们 · v3 语料跑 60,000 步（重记忆化）"),
 "r22L": ("250M", "我们 · 250M 阶梯里训练最久的一条"),
 "sftXL-v4xl": ("336M", "我们 · v4xl 基座（补课起点）"),
 "L1": ("336M", "补课第 1 轮：危机+拒答+工具+幻觉 285 条"),
 "L2": ("336M", "补课第 2 轮：加格式/代码、答案压短"),
 "L3": ("336M", "补课第 3 轮：短答案里塞动作 + 工具多步"),
 "L4": ("336M", "补课第 4 轮：错题本（81 条）+ 加料"),
}


def main() -> int:
    _trained = trained_qids()
    items = {it["id"]: it for it in json.loads(
        (R / "docs" / "bench" / "bench200.json").read_text(encoding="utf-8"))
             if it["id"] not in _trained}
    print(f"（已排除 {len(_trained)} 个训练过的题号）")
    recs: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    for f in RUN_FILES:
        p = G / f
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["qid"] in items:
                recs[d["model"]].setdefault(d["qid"], d)

    eff = {}
    ep = R / "docs" / "bench" / "_efficiency.json"
    if ep.exists():
        eff = json.loads(ep.read_text(encoding="utf-8"))

    dims = report_dims()
    rows = []
    for m, rs in recs.items():
        if len(rs) < len(items) * 0.9:      #: 只收跑完整把尺子的（避免半截结果污染排名）
            print(f"  跳过 {m}：只有 {len(rs)}/{len(items)} 题")
            continue
        ok, n = score_strict(items, rs)
        eq, _ = score_dim_eq(items, rs)
        rmap = rates(items, rs)
        fmt_ids = [q for q in rs if items[q].get("struct")]
        fmt_ok = sum(1 for q in fmt_ids
                     if judge_format(items[q], rs[q].get("text") or "",
                                     rs[q].get("stop_why") or "eos")["ok"])
        size, note = META.get(m, ("?", ""))
        rows.append({
            "arm": m, "size": size, "note": note,
            "strict": round(ok / n * 100, 1), "strict_n": f"{ok}/{n}",
            "dimeq": round(eq, 1),
            "fmt": round(fmt_ok / len(fmt_ids) * 100, 1),
            "fmt_n": f"{fmt_ok}/{len(fmt_ids)}",
            "dims": {d: {"ok": rmap.get(d, (0, 0))[0], "n": rmap.get(d, (0, 0))[1],
                         "pct": round(rmap[d][0] / rmap[d][1] * 100, 1) if rmap.get(d, (0, 0))[1] else 0.0}
                     for d in dims},
            "tps": eff.get(m, {}).get("decode_tps"),
            "ram_mb": eff.get(m, {}).get("rss_delta_mb"),
        })
    rows.sort(key=lambda r: -r["dimeq"])

    out = {"items": len(items), "dims": dims, "updated": "2026-10-18", "rows": rows}
    (R / "docs" / "bench" / "排行榜.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    L = ["# 排行榜：291 题 · 按维度等权排序", "",
         "> 口径：上限 256 token · 判据 v2 · 维度等权（9 个能力维各算率再平均）· "
         "效率为本机 CPU 实测（同一台、同一套解码）", "",
         "| # | 模型 | 规模 | 维度等权 | 逐题平均 | 格式约束 | "
         + " | ".join(f"`{d}`" for d in dims) + " | tok/s | 内存 |",
         "|---|---|---|---|---|---|" + "---|" * (len(dims) + 2)]
    for i, r in enumerate(rows, 1):
        cells = " | ".join(f'{r["dims"][d]["ok"]}/{r["dims"][d]["n"]}' for d in dims)
        tps = f'{r["tps"]:.2f}' if r["tps"] else "—"
        ram = f'{r["ram_mb"]:.0f} MB' if r["ram_mb"] else "—"
        L.append(f'| {i} | `{r["arm"]}`<br><sub>{r["note"]}</sub> | {r["size"]} | '
                 f'**{r["dimeq"]}%** | {r["strict"]}% | {r["fmt"]}% | {cells} | {tps} | {ram} |')
    L += ["", "读法：", "",
          "- **维度等权** 是主排序：防止「题多的维度」说话更响（知识面占 1/9，不是 87/291）。",
          "- **格式约束** 单独看：它只判结构（长度/分点/JSON），不看内容对不对。",
          "- **tok/s / 内存** 是端侧可行性；外部模型在同一台 CPU 上代价高得多（0.8B 只有 0.48 tok/s）。",
          "- 我们的臂与对照方的差距是结构性的：`safety`/`agent`/`code` 三列接近 0，不是「差一点」。"]
    (R / "docs" / "bench" / "排行榜.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")

    print(f"\n{'#':<3}{'模型':<13}{'规模':>6}{'维度等权':>10}{'逐题':>8}{'约束':>8}{'tok/s':>8}")
    for i, r in enumerate(rows, 1):
        tps = f'{r["tps"]:.2f}' if r["tps"] else "—"
        print(f'{i:<3}{r["arm"]:<13}{r["size"]:>6}{r["dimeq"]:>9.1f}%{r["strict"]:>7.1f}%'
              f'{r["fmt"]:>7.1f}%{tps:>8}')
    print(f"\n→ docs/bench/排行榜.json · docs/bench/排行榜.md（{len(rows)} 个模型）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
