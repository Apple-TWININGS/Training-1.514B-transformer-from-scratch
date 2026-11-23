# -*- coding: utf-8 -*-
"""把 base610 + trick20 + 六个 gen_*.jsonl 合并成最终发布物。

  items/610.jsonl      base 610 + 新增（每行一题，schema 严格：7 个字段）
  items/trick20.jsonl  陷阱 20（单列）
  items/gold.jsonl     base gold + 新增 gold（judge --selftest 用）
  items/manifest.json  逐维计数 / 新增数 / 合并日志

新题 id 从 90001 起，按 dim 顺序稳定分配。
合并时再做一次 8-gram 去重（跨维度），若与 base/其他新题 >0.8 就丢弃并报错，
不会偷偷把重复题塞进发布物。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
sys.path.insert(0, str(HERE))
import genlib  # noqa: E402

ITEMS = PKG / "items"
DIMS = ["reasoning", "halluc", "eq", "english", "translation", "fmt", "longctx", "grammar"]
LEGAL = {"all", "not", "len_max", "len_min", "lines_min", "points_min",
         "json", "json_seq", "reqs", "regex"}
FIELDS = ("id", "dim", "cls", "q", "want", "check", "max_tok")


def load(p: Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    base = load(ITEMS / "base610.jsonl")
    trick = load(ITEMS / "trick20.jsonl")
    base_gold = {int(r["qid"]): r for r in load(ITEMS / "gold_base.jsonl")}
    new = []
    for d in DIMS:
        p = ITEMS / f"gen_{d}.jsonl"
        if not p.exists():
            print(f"!! 缺 {p}")
            return 1
        rows = load(p)
        print(f"  {d}: {len(rows)}")
        new.extend(rows)

    # 跨维/跨卷再查一次 8-gram（per_template 放大，不按模板卡）
    kept, dropped = genlib.dedupe(list(new), per_template=10 ** 6)
    if dropped:
        print(f"!! 合并时仍有 {len(dropped)} 题重复，拒绝发布：")
        for it, why in dropped[:20]:
            print("  -", why, "|", it["q"][:50])
        return 1

    # 按 dim 顺序 + 生成顺序编号
    new.sort(key=lambda x: DIMS.index(x["dim"]))
    for i, it in enumerate(new):
        it["id"] = 90001 + i

    all_items = base + new
    all_items.sort(key=lambda x: x["id"])
    ids = [x["id"] for x in all_items]
    if len(ids) != len(set(ids)):
        print("!! 合并后 id 重复")
        return 1

    # schema 闸
    errs = []
    for it in all_items:
        missing = [k for k in FIELDS if k not in it]
        if missing:
            errs.append(f'{it.get("id")}: 缺 {missing}')
        bad = set(it.get("check") or {}) - LEGAL
        if bad:
            errs.append(f'{it["id"]}: 非法 check {sorted(bad)}')
        if not str(it.get("q") or "").strip():
            errs.append(f'{it["id"]}: 空题')
    if errs:
        print("!! schema 失败：")
        for e in errs[:20]:
            print("  -", e)
        return 1

    with (ITEMS / "610.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for it in all_items:
            row = {k: it[k] for k in FIELDS}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # trick 原样（只保留 schema 字段）
    with (ITEMS / "trick20.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for it in trick:
            row = {k: it[k] for k in FIELDS}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # gold
    gold_rows = []
    for it in all_items:
        if it["id"] < 90001:
            rec = base_gold.get(int(it["id"]))
            if not rec:
                print(f'!! base gold 缺 {it["id"]}')
                return 1
            gold_rows.append({"qid": it["id"], "dim": it["dim"], "gold": rec["gold"],
                              "src": rec.get("src", "base")})
        else:
            gold_rows.append({"qid": it["id"], "dim": it["dim"], "gold": it["gold"],
                              "src": "generated"})
    for it in trick:
        rec = base_gold.get(int(it["id"]))
        if not rec:
            print(f'!! trick gold 缺 {it["id"]}')
            return 1
        gold_rows.append({"qid": it["id"], "dim": it["dim"], "gold": rec["gold"],
                          "src": rec.get("src", "base")})
    with (ITEMS / "gold.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in gold_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cnt = Counter(x["dim"] for x in all_items)
    new_cnt = Counter(x["dim"] for x in new)
    manifest = {"total": len(all_items), "base": len(base), "new": len(new),
                "trick": len(trick), "by_dim": dict(sorted(cnt.items())),
                "new_by_dim": dict(sorted(new_cnt.items()))}
    (ITEMS / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print(f"\ntotal={len(all_items)} base={len(base)} new={len(new)} trick={len(trick)}")
    print("by_dim:", dict(sorted(cnt.items())))
    print("new_by_dim:", dict(sorted(new_cnt.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
