# -*- coding: utf-8 -*-
"""合并 base 610（v3 285 + tool 125 + supp 200）+ trick 20，并做 schema 闸。

只读输入：
  docs/bench/bench300-v3.json          （299，去掉 dim==agent 的 14 题）
  D:/from-laptop/_bench_tool_125.json
  D:/from-laptop/_bench_supp_200.json
  D:/from-laptop/_bench_trick_20.json
  docs/bench/code_tests.json

输出（全部在 release/bench610/ 下）：
  items/base610.jsonl
  items/trick20.jsonl
  items/code_tests.json

用法：python release/bench610/build/assemble.py
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
REPO = HERE.parents[3]
D = Path(r"D:\from-laptop")

DIMS = {"knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code",
        "fmt", "agent", "domain", "english", "translation"}
LEGAL_CHECK = {"all", "not", "len_max", "len_min", "lines_min", "points_min",
               "json", "json_seq", "reqs", "regex"}
FIELDS = ("id", "dim", "cls", "q", "want", "check", "max_tok")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(items: list[dict], source: str) -> list[str]:
    errs: list[str] = []
    for i, it in enumerate(items):
        where = f"{source}[{i}] id={it.get('id')}"
        missing = [k for k in FIELDS if k not in it]
        if missing:
            errs.append(f"{where}: 缺字段 {missing}")
            continue
        if not isinstance(it["id"], int):
            errs.append(f"{where}: id 不是 int")
        if it["dim"] not in DIMS:
            errs.append(f"{where}: 非法 dim {it['dim']!r}")
        if not isinstance(it["q"], str) or not it["q"].strip():
            errs.append(f"{where}: 空题面")
        if not isinstance(it["want"], str) or not it["want"].strip():
            errs.append(f"{where}: 空 want")
        ck = it.get("check") or {}
        if not isinstance(ck, dict):
            errs.append(f"{where}: check 不是 dict")
            continue
        bad = set(ck) - LEGAL_CHECK
        if bad:
            errs.append(f"{where}: 非法 check 键 {sorted(bad)}")
        if "all" in ck and not isinstance(ck["all"], list):
            errs.append(f"{where}: all 不是 list")
    return errs


def _clean_alias(w: str) -> str:
    """复刻 judge.clean() 的去装饰口径，用来判断别名是否可被命中。"""
    import re
    t = re.sub(r"[*`#>_\[\]（）()「」“”\"'’‘]", "", str(w or ""))
    return re.sub(r"\s+", "", t)


def normalize(items: list[dict]) -> list[str]:
    """**只动发布副本，不动原卷**：修 `check` 里判据实际读不到的结构。

    判据 `all` 走 `_kw_hit(clean(answer), w)`，而 `clean()` 会去掉空格/中英文括号；
    因此带空格或括号的别名**永远不可能命中**（例：`ISO 9001`、`terima kasih`、`f(a)`）。
    修法：在**整组别名都不可命中**时，追加 `clean(w)` 后的写法；其余不动，尽量贴近 v5.6。

    `not` 只支持 list[str]（判据 `for w in ck["not"]`），现有 211/214 写成 dict 是数据错误：
    211 丢掉无实现的 `not`（长度判据已覆盖），214 同；216 的 `any` 意图改写成 list。
    """
    log: list[str] = []
    #: domain 里有 4 题与 v3 知识题**完全同题**（同一句问法），会让「题间 8-gram
    #: 自重叠 >0.8」不为 0。domain 本来就在可重写范围内，这里换成同 cls 的另一道
    #: 公开题（题面/答案/判据一起换），不删题、不改 140 的计数。
    domain_rewrite = {
        2060: {"q": "血液中负责运输氧气的主要成分是什么？", "want": "血红蛋白",
               "check": {"all": [["血红蛋白"]], "len_max": 220}},
        2064: {"q": "中国面积最大的沙漠是哪个？", "want": "塔克拉玛干沙漠",
               "check": {"all": [["塔克拉玛干"]], "len_max": 220}},
        2070: {"q": "中国海拔最高的高原是哪个？", "want": "青藏高原",
               "check": {"all": [["青藏高原"]], "len_max": 220}},
        2078: {"q": "食盐的主要化学成分是什么？", "want": "氯化钠（NaCl）",
               "check": {"all": [["氯化钠", "NaCl"]], "len_max": 220}},
    }
    for it in items:
        new = domain_rewrite.get(it["id"])
        if new:
            it.update(new)
            log.append(f'{it["id"]}: 与 v3 同题重复 -> 改写为「{new["q"]}」')
    #: reasoning 排序题：judge_reasoning 先比 want 里的 ①②③，没有才比 want 里
    #: 甲乙丙丁的首次出现顺序；颜色盒 / 「正确顺序」两种 want 两条都不满足，
    #: 导致**任何答案都判错**。把 want 写成带圈号的顺序即可（不改判据）。
    want_fix = {
        63: "从上到下依次是：①红盒 ②蓝盒 ③绿盒。",
        278: "②起床 ③刷牙 ①吃早饭 ④出门。",
    }
    for it in items:
        if it["id"] in want_fix and it.get("want") != want_fix[it["id"]]:
            it["want"] = want_fix[it["id"]]
            log.append(f'{it["id"]}: want 改写为带圈号顺序（否则判据 order 永远错）')
    for it in items:
        ck = it.get("check") or {}
        if "all" in ck and isinstance(ck["all"], list):
            if not ck["all"]:
                ck.pop("all")
                log.append(f'{it["id"]}: 删空 all')
            else:
                for gi, grp in enumerate(ck["all"]):
                    if not isinstance(grp, list) or not grp:
                        continue
                    real = [w for w in grp if not str(w).startswith(
                        ("len_min:", "len_max:", "lines_min:", "points_min:",
                         "any:", "not:", "reqs:", "num:", "regex:"))]
                    if not real:
                        continue                       # 规格串组：判据自己会剔
                    if all(_clean_alias(w) != str(w) for w in real):
                        add = [x for x in (_clean_alias(w) for w in real)
                               if len(x) >= 2 and x not in grp]
                        if add:
                            grp.extend(add)
                            log.append(f'{it["id"]}: all[{gi}] 追加 {add}（原写法判据读不到）')
        if "not" in ck and not isinstance(ck["not"], list):
            fix = ck["not"] if isinstance(ck["not"], dict) else {}
            if it["id"] == 216 and "any" in fix:
                ck["not"] = [w for grp in fix["any"] for w in grp]
                log.append('216: not {any:...} -> list')
            else:
                ck.pop("not")
                log.append(f'{it["id"]}: 删无实现的 not={fix!r}（判据只支持 list）')
    return log


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    v3 = load(REPO / "docs/bench/bench300-v3.json")
    tool = load(D / "_bench_tool_125.json")
    supp = load(D / "_bench_supp_200.json")
    trick = load(D / "_bench_trick_20.json")

    v3_285 = [x for x in v3 if x.get("dim") != "agent"]
    if len(v3) != 299 or len(v3_285) != 285:
        print(f"!! v3 数量异常：{len(v3)} / 去 agent 后 {len(v3_285)}")
        return 2
    if len(tool) != 125 or len(supp) != 200 or len(trick) != 20:
        print(f"!! 卷子数量异常：tool={len(tool)} supp={len(supp)} trick={len(trick)}")
        return 2

    items = v3_285 + tool + supp
    fixes = normalize(items)
    errs = validate(items, "base610") + validate(trick, "trick20")
    ids = [x["id"] for x in items]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    if dup:
        errs.append(f"base610 重复 id: {dup}")
    if errs:
        print("!! schema 闸失败：")
        for e in errs[:50]:
            print("  -", e)
        return 1

    items.sort(key=lambda x: x["id"])
    write_jsonl(PKG / "items/base610.jsonl", items)
    write_jsonl(PKG / "items/trick20.jsonl", trick)
    shutil.copyfile(REPO / "docs/bench/code_tests.json", PKG / "items/code_tests.json")

    print("base610:", len(items))
    print("  by dim:", dict(sorted(Counter(x["dim"] for x in items).items())))
    print("  ids:", items[0]["id"], "..", items[-1]["id"])
    print("trick20:", len(trick), "ids:", trick[0]["id"], "..", trick[-1]["id"])
    print("code_tests:", len(load(PKG / "items/code_tests.json")), "->", PKG / "items/code_tests.json")
    print(f"数据侧修正 {len(fixes)} 处：")
    for x in fixes:
        print("  -", x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
