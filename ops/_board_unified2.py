# -*- coding: utf-8 -*-
"""**统一卷 v2**：把「工具调用梯子」并进去，agent 维用梯子取代考卷里那 21 道旧题。

为什么并：旧 agent 21 题（期中 9 + 期末 12）判据是关键词、还混过泄题；梯子 30 题判据是完整 JSON，
且分层（易/中/难）。**只有把梯子并进同一份卷子，"总分"才反映真实交付能力。**

口径：
    统一卷 v2 = 期中 219（去掉 9 道旧 agent）+ 期末 118（去掉 12 道旧 agent）+ 梯子 30（算 agent）
              = 219-9 + 118-12 + 30 = 346 题，仍是 9 维。
    只收**三个来源都有**的臂（否则 agent 维缺失、维度等权不可比）。
"""
from __future__ import annotations

import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent
import sys as _sys; _sys.path.insert(0, str(R))
OUT_JSON = R / "docs/bench/bench_unified2.json"
BOARD = R / "docs/bench/排行榜.json"
OUT_MD = R / "docs/bench/排行榜-统一卷v2.md"


def main() -> int:
    mid = json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))
    fin = json.loads((R / "docs/bench/bench_final.json").read_text(encoding="utf-8"))
    lad = json.loads((R / "docs/bench/tool_ladder.json").read_text(encoding="utf-8"))
    from research.bench_judge import MERGE, trained_qids
    tr = trained_qids()

    items = []
    for it in mid:
        if it["id"] in tr or it["dim"] == "agent":
            continue
        d = dict(it, src="midterm", dim_raw=it["dim"])
        d["dim"] = MERGE.get(it["dim"], it["dim"])
        items.append(d)
    for it in fin:
        if it["dim"] == "agent":
            continue
        d = dict(it, src="final", dim_raw=it["dim"])
        d["dim"] = MERGE.get(it["dim"], it["dim"])
        items.append(d)
    for it in lad:
        d = {"id": it["id"], "uid": None, "src": "ladder", "dim": "agent", "dim_raw": "agent",
             "q": it["q"], "cls": f"工具梯子-{it['difficulty']}", "max_tok": 128,
             "check": {"json": (it.get("expect") or [{}])[0]} if it.get("expect") else {},
             "difficulty": it["difficulty"], "expect": it.get("expect")}
        items.append(d)
    for i, it in enumerate(items, 1):
        it["uid"] = i
    OUT_JSON.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT_JSON.relative_to(R)} · {len(items)} 题")

    by_uid = {it['uid']: it for it in items}
    # ---- 打分：三源都有的臂才收
    import collections
    import sys
    sys.path.insert(0, str(R))
    from research.bench_judge import judge_item, report_dims

    def load(rel: str) -> dict[int, dict]:
        p = R / rel
        out = {}
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    out.setdefault(int(r["qid"]), r)
        return out

    G = R / "docs" / "bench" / "ladder"      #: 梯子的结果落在 docs/bench/ladder/
    arms = {}
    for p in sorted(G.glob("ladder_*.jsonl")):
        arms.setdefault(p.stem.replace("ladder_", ""), {})["ladder"] = load(str(p.relative_to(R)))
    for name, sub in (("final", "final"), ("bench", "bench")):
        pass
    #: 期/期末结果在 docs/bench/m500l_*/ 和 _dsh_gpu/_bench_*/_final_*
    rows = []
    for arm in sorted(arms):
        ladder = arms[arm]["ladder"]
        mid_recs, fin_recs = {}, {}
        tag = arm.split("_")[1].lower() if "_" in arm else arm
        #: 外部基座（qwen/hunyuan）的期中成绩在同名多模型文件 `_bench200b_*.jsonl` 里，
        #: 一条记录自带 `model` 字段 ⇒ 这里按 model 分组后再取。
        multi_mid = pathlib.Path(r"D:\my_projects\_dsh_gpu")
        for mp in sorted(multi_mid.glob("_bench200b_*.jsonl")) + sorted(multi_mid.glob("_bench_local_*.jsonl")):
            for line in mp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("model") == arm:
                    mid_recs.setdefault(int(r["qid"]), r)

        #: ⚠️ `_dsh_gpu` 在**仓库外**，`R / rel` 会拼成 repo/_dsh_gpu/... 永远不存在（踩过）。
        _G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
        cands = [(R / f"docs/bench/m500l_{tag}/bench_{arm}.jsonl", mid_recs),
                 (R / f"docs/bench/m500l_{tag}/final_{arm}.jsonl", fin_recs),
                 (_G / f"_bench_{arm}.jsonl", mid_recs),
                 (_G / f"_final_{arm}.jsonl", fin_recs)]
        for p, dst in cands:
            if p.is_file():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        dst.setdefault(int(r["qid"]), r)
        recs = {}
        for it in items:
            if it["src"] == "midterm" and it["id"] in mid_recs:
                recs[it["uid"]] = mid_recs[it["id"]]
            elif it["src"] == "final" and it["id"] in fin_recs:
                recs[it["uid"]] = fin_recs[it["id"]]
            elif it["src"] == "ladder" and it["id"] in ladder:
                recs[it["uid"]] = {"text": ladder[it["id"]]["text"],
                                   "stop_why": "eos" if ladder[it["id"]]["ok"] else "cap"}
        if len(recs) < len(items) * 0.95:
            print(f"  跳过 {arm}（覆盖 {len(recs)}/{len(items)}）")
            continue
        ok_by, n_by = collections.Counter(), collections.Counter()
        for u, r in recs.items():
            d = by_uid[u]["dim"]
            n_by[d] += 1
            if judge_item(by_uid[u], r.get("text", ""), r.get("stop_why", "eos"))["ok"]:
                ok_by[d] += 1
        dimeq = sum(ok_by[d] / n_by[d] for d in n_by) / len(n_by) * 100
        rows.append({"arm": arm, "size": "500M" if arm.startswith("M500L") else "0.5B",
                     "note": "统一卷 v2（agent 维 = 工具梯子 30 题）", "n": len(recs),
                     "strict": round(sum(ok_by.values()) / len(recs) * 100, 1),
                     "strict_n": f"{sum(ok_by.values())}/{len(recs)}",
                     "dimeq": round(dimeq, 1), "fmt": None, "fmt_n": "—", "cover": len(recs),
                     "dims": {d: {"ok": ok_by[d], "n": n_by[d],
                                  "pct": round(ok_by[d] / n_by[d] * 100, 1)} for d in report_dims() if n_by[d]}})
    rows.sort(key=lambda r: -r["dimeq"])

    L = ["# 统一卷 v2（把工具梯子并进来）", "",
         f"> {len(items)} 题 = 期中 219−9(旧 agent) + 期末 118−12(旧 agent) + 梯子 30，仍是 9 维。",
         "> agent 维**只由梯子构成**（完整 JSON 匹配、易/中/难各 10），不再是关键词命中。", "",
         "| # | 臂 | 维度等权 | 逐题 | agent（梯子） |", "|---|---|---:|---:|---:|"]
    for i, r in enumerate(rows, 1):
        a = r["dims"].get("agent", {"ok": -1, "n": 0})
        L.append(f'| {i} | `{r["arm"]}` | **{r["dimeq"]}%** | {r["strict"]}% | {a["ok"]}/{a["n"]} |')
    L += ["", "> 只有「期中+期末+梯子」三份结果都有的臂才入榜（否则 agent 维缺失、维度等权不可比）。"]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")

    board = json.loads(BOARD.read_text(encoding="utf-8"))
    board["unified2"] = {"title": f"统一卷 v2 · {len(items)} 题（agent 维 = 工具梯子 30 题）",
                         "items": len(items), "dims": report_dims(), "rows": rows}
    BOARD.write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT_MD.relative_to(R)}")
    print(f"✓ 排行榜.json 现有键：{list(board)}")
    for i, r in enumerate(rows[:8], 1):
        print(f"  {i}. {r['arm']:<14}{r['dimeq']:>5}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
