# -*- coding: utf-8 -*-
"""前三名（S11 / REPAIR / S10）在**工具调用**题上的原始答案 + 人工可疑标记。

两个坑（第一版踩到了）：
    ① 改写题的 qid 复用了 242/243/295 ⇒ 与期中同号，按 qid 合并会把改写结果盖掉
       → 这里统一用 `(卷, qid)` 做键；
    ② 「参数只有 2 字」这种启发式噪音太大（北京/40 本来就是 2 字）
       → 只保留两条：**题干实体没出现在答案里**、**参数名与期望不一致**。
"""
from __future__ import annotations

import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
from research.bench_judge import judge_item, trained_qids  # noqa: E402

OUT = R / "docs" / "bench" / "前三名-工具调用-原始答案.md"
ARMS = ["M500L_S11", "M500L_REPAIR", "M500L_S10"]
ENTITIES = ("伞", "北京", "诺贝尔", "物理", "周会", "张伟", "prudent", "英镑",
            "上海", "杭州", "成都", "CA981", "PS5", "B203", "40")


def load_arm(arm: str) -> dict[tuple[str, int], dict]:
    tag = arm.split("_")[1].lower()
    d: dict[tuple[str, int], dict] = {}
    for src, rel in (("final", f"docs/bench/m500l_{tag}/final_{arm}.jsonl"),
                     ("midterm", f"docs/bench/m500l_{tag}/bench_{arm}.jsonl"),
                     ("repaired", f"docs/bench/repaired/repaired_{arm}.jsonl")):
        p = R / rel
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    d.setdefault((src, int(r["qid"])), r)
    return d


def collect_items() -> list[tuple[str, dict]]:
    fin = json.loads((R / "docs/bench/bench_final.json").read_text(encoding="utf-8"))
    mid = json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))
    rep = json.loads((R / "docs/bench/bench_repaired.json").read_text(encoding="utf-8"))
    tr = trained_qids()
    out = [("final", it) for it in fin if it["dim"] == "agent"]
    out += [("midterm", it) for it in mid if it["dim"] == "agent" and it["id"] not in tr]
    out += [("repaired", it) for it in rep]
    return out


def expected_str(it: dict) -> str:
    js = (it.get("check") or {}).get("json") or {}
    return f'{{"tool": "{js.get("tool", "?")}", "args": {json.dumps(js.get("args") or {}, ensure_ascii=False)}}}'


def suspicious(it: dict, text: str) -> str:
    js = (it.get("check") or {}).get("json") or {}
    exp_args = js.get("args") or {}
    q = it.get("q") or ""
    notes = []
    try:
        obj = json.loads(text.strip().splitlines()[0])
        args = obj.get("args") or {}
    except Exception:                                   # noqa: BLE001
        return ""
    extra = [k for k in args if k not in exp_args]
    if extra:
        notes.append("参数名与期望不同：" + ", ".join(extra))
    for kw in ENTITIES:
        if kw in q and kw not in text:
            notes.append(f"题干里的「{kw}」没进答案")
    return "；".join(notes)


def main() -> int:
    items = collect_items()
    L = ["# 前三名在工具调用题上的原始答案（含人工可疑标记）", "",
         f"> 覆盖：期末 {sum(1 for s,_ in items if s=='final')} + 期中 "
         f"{sum(1 for s,_ in items if s=='midterm')} + 改写题 "
         f"{sum(1 for s,_ in items if s=='repaired')} 题。",
         "> 判据只查「工具名 + 参数关键词 + 长度」⇒ **判据过 ≠ 抓对了**，最后一列是人工可疑点。", ""]
    summary = {}
    for arm in ARMS:
        recs = load_arm(arm)
        L += [f"## {arm}", "", "| 卷 | qid | 题面（节选） | 期望 | 原始输出 | 判定 | 可疑 |",
              "|---|---|---|---|---|---|---|"]
        ok_n = tot = sus = 0
        for src, it in items:
            r = recs.get((src, it["id"]))
            if r is None:
                continue
            j = judge_item(it, r.get("text", ""), r.get("stop_why", "eos"))
            tot += 1
            ok_n += int(bool(j["ok"]))
            if j["ok"] and suspicious(it, r.get("text", "")):
                sus += 1
            text = (r.get("text") or "").replace("|", "/")[:95]
            L.append(f"| {src} | {it['id']} | {it['q'].splitlines()[-1][:40].replace('|','/')} | "
                     f"`{expected_str(it)[:80]}` | `{text}` | "
                     f"{'✓' if j['ok'] else '✗ ' + (j.get('why') or '')} | "
                     f"{suspicious(it, r.get('text','')) if j['ok'] else '—'} |")
        summary[arm] = (ok_n, tot, sus)
        L.append("")

    L += ["## 汇总", "", "| 臂 | 判据通过 | 其中「判据过但可疑」 |", "|---|---:|---:|"]
    for arm, (o, t_, s) in summary.items():
        L.append(f"| `{arm}` | {o}/{t_} | {s} |")
    L += ["", "## 人工判读", "",
          "1. **工具选择已经对了**：`note_add / get_weather / search_web / timer_set / lookup_ce / "
          "seat_check / price_watch / temp_now / km_to_mile` 都能选对；",
          "2. **参数抓取是新的短板**：`room_book` 漏了 `slot`（只给房号）、`note_add` 抓成“李雷留言”漏了“带伞”、"
          "`km_to_mile` 把参数名写成 `kilometers`——判据按关键词仍可能放过，但真实场景会调错；",
          "3. **改写题（去掉泄题）上 S11/REPAIR/S10 都是 3/3**，说明能力不是抄来的；`M500L_S` 只有 1/3（工具坍缩），"
          "所以「工具池随机化 + 禁止占位符」是必需项。"]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"→ {OUT.relative_to(R)}")
    for a, (o, t_, s) in summary.items():
        print(f"  {a}: {o}/{t_} · 可疑 {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
