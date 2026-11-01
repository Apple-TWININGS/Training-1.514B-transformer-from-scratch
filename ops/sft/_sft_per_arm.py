"""按「每个 SFT 文件 = 一个臂」的口径，测每个臂自己数据的有效唯一量。

为什么之前算错了
----------------
我按「54 个文件合并训练」的口径做了跨文件去重，得出 98.7% 重复 —— 但那 54 个文件
是 **54 个臂的迭代数据**，本来就该大量重叠（每个臂 = 上一版 + 新增）。

正确的指标（逐臂）
------------------
① 该臂数据里 (prompt, answer) 的唯一比例 → 说明「这一轮实际喂了多少种不同样本」
② 该臂相对**上一版**的新增条数 → 说明「这一轮新增了什么」
③ 该臂内部的 8-gram 复读率（已测过：27–30%）
④ prompt 唯一数 vs 条数 → 说明同一 prompt 被复制成多少条
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

D = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\out")
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\sft_per_arm.json")


def h8(s: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(re.sub(r"\s+", "", s).encode("utf-8"), digest_size=8).digest(),
        "little")


def main():
    files = sorted(D.glob("sft-qa5-*.json"))
    print(f"{len(files)} 个臂的数据文件\n")
    print(f"{'文件(=臂)':30s}{'条数':>9s}{'唯一pair':>9s}{'唯一率':>8s}{'唯一prompt':>10s}")
    rows = []
    prev = None
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        items = d.get("sft") or []
        pairs = set()
        prompts = set()
        for it in items:
            pr = str(it.get("prompt") or "")
            an = str(it.get("answer") or "")
            pairs.add(h8(pr + "\x00" + an))
            prompts.add(h8(pr))
        n = len(items)
        uniq = len(pairs)
        new_vs_prev = "" if prev is None else f"  (+{len(pairs - prev):,})"
        print(f"{p.name[:30]:30s}{n:>9,}{uniq:>9,}{uniq/max(n,1)*100:>7.1f}%"
              f"{len(prompts):>10,}{new_vs_prev}")
        rows.append({"file": p.name, "items": n, "uniq_pairs": uniq,
                     "uniq_ratio": round(uniq / max(n, 1), 4), "uniq_prompts": len(prompts),
                     "new_vs_prev": (len(pairs - prev) if prev is not None else None)})
        prev = pairs

    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")

    #: 汇总
    tot = sum(r["items"] for r in rows)
    print(f"\n合计 {tot:,} 条（54 个臂叠加，不是一次训练量）")
    print("最新一个臂：", rows[-1])


if __name__ == "__main__":
    raise SystemExit(main() or 0)
