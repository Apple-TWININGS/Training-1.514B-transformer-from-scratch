# -*- coding: utf-8 -*-
"""去重实验的读数器：把 `evalxl/*.json` 拉回来，按**剂量-反应**和**用户原题**两张表读。

## 三把尺子、三种读法

1. `_recall_ruler.jsonl`（251 条，5 档剂量 k）
   每组都算三个量，**不是只看 ok/n**：
     · `ok`      —— 评测脚本给的子串判据（`must` = 答案前 24 字）
     · `起点`    —— 输出与**完整原答**的最长公共前缀 ÷ 原答长度（部分回忆）
     · `全等`    —— 归一化后整段相等（真·逐字复述）
   ⚠️ 只看 `ok` 会把「背出开头」和「整段背下来」混成一件事。

2. **对照组自检（这条最重要）**
   `记忆·重复1（对照）` 那 60 条，去重前后**曝光完全一样**（都是 9 遍）。
   ⇒ `xlv4ctl` 与 `xlv4dd` 在这一组**必须相同**。
   差得多 ⇒ 变的不止是「重复」，整个 A/B 作废 —— 脚本会把这条判成 `✗ 作废` 而不是当噪音放过。

3. `_newfail_ruler.jsonl`（83 条）
   用户亲手报的那 7 道 + 新料的「教过 / 没教过」两半。
   用户原题那几道是**逐字照抄**的，所以这张表是给用户看的直接答案。

## 用法

    python _dedup_report.py                 # 读 _boxresults/evalxl/ 里有什么就读什么
    python _dedup_report.py --arms xlv4ctl xlv4dd xlv8
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

G = pathlib.Path(__file__).resolve().parent
RES = G / "_boxresults" / "evalxl"
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def norm(s) -> str:
    return re.sub(r"[\s，。！？、；：""''（）()【】《》…—·,.!?;:'\"]", "", str(s or ""))


def lcp(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def load(name: str) -> dict | None:
    """读一份评测产物。**读不到/半截/空文件一律当「还没有结果」**，不让它把整张报表带崩。

    ⚠️ 第一版直接 `json.loads`，于是正在下载中（0 字节）的那一份抛
    `JSONDecodeError: Expecting value: line 1 column 1`，
    **前面已经打出来的表全被异常截断** —— 报表工具被数据的一时状态搞死，
    比少一行数字糟得多（本项目「审计脚本自己崩掉」的又一例）。
    """
    p = RES / name
    if not p.is_file():
        return None
    try:
        txt = p.read_text(encoding="utf-8")
        if not txt.strip():
            print(f"  ! {name} 是空文件（还没下载完/还没产出）—— 跳过")
            return None
        d = json.loads(txt)
    except (OSError, ValueError, UnicodeDecodeError) as e:
        print(f"  ! {name} 读不动（{type(e).__name__}）—— 跳过")
        return None
    st = d.get("stages") or {}
    return next(iter(st.values())) if st else None


def ruler_meta(ruler: str) -> dict[str, dict]:
    p = G / ruler
    return {str(json.loads(l)["q"]): json.loads(l)
            for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def report_recall(arms: list[str]) -> None:
    meta = ruler_meta("_recall_ruler.jsonl")
    print("=" * 78)
    print("  一、《记忆尺子》剂量-反应 —— 删掉重复，到底丢了多少「背下来的东西」")
    print("=" * 78)
    stages = {}
    for a in arms:
        st = load(f"{a}._recall_ruler.json")
        if st:
            stages[a] = st
    if not stages:
        print("  （还没有结果）")
        return
    groups: list[str] = []
    for st in stages.values():
        for r in st["rows"]:
            if r["g"] not in groups:
                groups.append(r["g"])
    groups.sort(key=lambda g: -int(re.findall(r"\d+", g)[0] if re.findall(r"\d+", g) else 0))

    print(f"\n  {'组（按 k 从高到低）':<20}" + "".join(f"{a:>16}" for a in stages) + f"{'k 的均值':>10}")
    per: dict[str, dict[str, tuple[int, int, float]]] = {}
    for g in groups:
        row = f"  {g:<20}"
        for a, st in stages.items():
            rs = [r for r in st["rows"] if r["g"] == g]
            ok = sum(1 for r in rs if r["ok"])
            full = sum(1 for r in rs if norm(r["out"]) == norm(meta.get(r["q"], {}).get("full", "")))
            ls = [lcp(norm(r["out"]), norm(meta.get(r["q"], {}).get("full", ""))) /
                  max(1, len(norm(meta.get(r["q"], {}).get("full", "")))) for r in rs]
            mean_l = sum(ls) / len(ls) if ls else 0.0
            per.setdefault(a, {})[g] = (ok, len(rs), mean_l)
            row += f"{ok:>5}/{len(rs):<4}全等{full:<3}起{mean_l:.2f}"
        ks = [int(meta[r["q"]]["k"]) for r in next(iter(stages.values()))["rows"] if r["g"] == g]
        row += f"{sum(ks)/len(ks):>10.0f}"
        print(row)

    #: ---- 对照组自检 ----
    ctrl = [g for g in groups if "对照" in g]
    if len(stages) >= 2 and ctrl:
        g = ctrl[0]
        vals = {a: per[a][g][0] for a in stages if g in per[a]}
        ns = {per[a][g][1] for a in stages if g in per[a]}
        n = max(ns) if ns else 0
        spread = max(vals.values()) - min(vals.values()) if vals else 0
        verdict = "✓ 通过" if spread <= max(2, n * 0.1) else "✗ **作废**（变的不止是重复）"
        print(f"\n  ★ 对照组自检（{g}，n={n}）：" + " · ".join(f"{a} {v}/{n}" for a, v in vals.items()))
        print(f"    最大差 {spread} ⇒ {verdict}")

    #: ---- 掉分表 ----
    if "xlv4ctl" in stages and "xlv4dd" in stages:
        print(f"\n  ★ 去重代价（xlv4dd − xlv4ctl，正数=去重臂更强）：")
        for g in groups:
            a, b = per["xlv4ctl"][g], per["xlv4dd"][g]
            print(f"    {g:<20} ok {b[0]-a[0]:+3d}  ({a[0]}→{b[0]} / {a[1]})"
                  f"   起点 {b[2]-a[2]:+.2f}")


def report_newfail(arms: list[str]) -> None:
    print("\n" + "=" * 78)
    print("  二、《用户原题 + 新料尺子》—— 用户报的那几道，现在答成什么样")
    print("=" * 78)
    stages = {a: load(f"{a}._newfail_ruler.json") for a in arms}
    stages = {a: s for a, s in stages.items() if s}
    if not stages:
        print("  （还没有结果）")
        return
    groups: list[str] = []
    for st in stages.values():
        for r in st["rows"]:
            if r["g"] not in groups:
                groups.append(r["g"])
    print(f"\n  {'组':<26}" + "".join(f"{a:>12}" for a in stages))
    for g in groups:
        row = f"  {g:<26}"
        for st in stages.values():
            rs = [r for r in st["rows"] if r["g"] == g]
            row += f"{sum(1 for r in rs if r['ok']):>7}/{len(rs):<4}"
        print(row)
    #: 用户原题逐条打出来 —— 这是给用户看的，要能看到模型**原话**
    print(f"\n  ── 用户原题逐条（每条后面是各臂的输出前 60 字）──")
    first = next(iter(stages.values()))
    for r in first["rows"]:
        if not r["g"].startswith("用户原题"):
            continue
        print(f"\n  [{r['g']}] 问：{r['q'][:70]}")
        print(f"      判据：{r['must']}")
        for a, st in stages.items():
            m = next((x for x in st["rows"] if x["q"] == r["q"]), None)
            if m:
                mark = "OK " if m["ok"] else "✗  "
                print(f"      {mark}{a:<9}{m['out'][:64]!r}")


def report_exam(arms: list[str]) -> None:
    print("\n" + "=" * 78)
    print("  三、能力卷面（不是记忆）—— 去重有没有把能力也一起删掉")
    print("=" * 78)
    for ruler in ("school_exam.jsonl", "_exam300.jsonl"):
        key = ruler.replace(".jsonl", "")
        stages = {a: load(f"{a}.{key}.json") for a in arms}
        stages = {a: s for a, s in stages.items() if s}
        if not stages:
            continue
        print(f"\n  {ruler}")
        #: 逐组并排 —— 只看总分会把「英语组 1→2」和「别的组掉了 8」混成一句「总分 -7」
        groups: list[str] = []
        for st in stages.values():
            for k in (st.get("summary") or {}):
                g = k.split("|")[0]
                if g != "__all__" and g not in groups:
                    groups.append(g)
        print(f"    {'组':<12}" + "".join(f"{a:>16}" for a in stages))
        for g in groups:
            row = f"    {g:<12}"
            for st in stages.values():
                d = (st.get("summary") or {}).get(f"{g}|合计", {})
                row += f"{d.get('ok', '?')}/{d.get('n', '?'):<13}"
            print(row)
        row = f"    {'合计':<12}"
        for st in stages.values():
            d = (st.get("summary") or {}).get("__all__|合计", {})
            row += f"{d.get('ok', '?')}/{d.get('n', '?'):<13}"
        print(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=["xlv4ctl", "xlv4dd", "xlv8"])
    a = ap.parse_args()
    print(f"结果目录 {RES}")
    have = sorted({p.name.split(".")[0] for p in RES.glob("*.json")}) if RES.is_dir() else []
    print(f"目录里已有的臂：{have}")
    report_recall(a.arms)
    report_newfail(a.arms)
    report_exam(a.arms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
