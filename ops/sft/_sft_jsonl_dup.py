"""测 SFT jsonl 的重复度（54 个 sft-qa5-*.json / 2.26 GB）。

要看的是：
① 单文件内部的 8-gram 复读率（prompt+answer 拼起来）
② **跨文件**的精确重复：同一个 (prompt, answer) 出现在几个文件里
   —— 这最能说明老 Agent 的多轮去重有没有跨文件生效
③ kind / subject 分布，看重复集中在哪类任务
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re
from collections import Counter

OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\sft_jsonl_dup.json")
D = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\out")
SAMPLE_PER_FILE = 3000
SEED = 20261029


def h8(s: str) -> bytes:
    return hashlib.blake2b(re.sub(r"\s+", "", s).encode("utf-8"), digest_size=8).digest()


def main():
    files = sorted(D.glob("sft-qa5-*.json"))
    rng = random.Random(SEED)
    print(f"{len(files)} 个文件")

    per_file = {}
    pair_locations = {}     #: pair_hash -> [文件名...]
    kind_cnt = Counter()
    subj_cnt = Counter()
    total_items = 0

    for p in files:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"  ❌ {p.name}: {type(e).__name__}")
            continue
        items = d.get("sft") or []
        total_items += len(items)
        if not items:
            continue
        idx = list(range(len(items)))
        if len(idx) > SAMPLE_PER_FILE:
            idx = rng.sample(idx, SAMPLE_PER_FILE)
        txt_parts = []
        local_hashes = set()
        for i in idx:
            it = items[i]
            pr = str(it.get("prompt") or "")
            an = str(it.get("answer") or "")
            kind_cnt[str(it.get("kind") or "?")] += 1
            subj_cnt[str(it.get("subject") or "?")] += 1
            txt_parts.append(pr + an)
            local_hashes.add(h8(pr + "|" + an))
        blob = re.sub(r"\s+", "", "".join(txt_parts))
        g8 = [blob[i:i + 8] for i in range(max(0, len(blob) - 8))]
        uniq8 = len(set(g8)) / max(1, len(g8))
        #: 跨文件登记（只登记采样到的那部分，够估重复率）
        for hsh in local_hashes:
            pair_locations.setdefault(hsh, []).append(p.name)
        per_file[p.name] = {"items": len(items), "sampled": len(idx),
                            "uniq8": round(uniq8, 4),
                            "rep_pct": round((1 - uniq8) * 100, 2)}

    print(f"\n总条目 {total_items:,}")
    print(f"\n{'文件':34s}{'条目':>9s}{'采样':>7s}{'唯一8g':>8s}{'复读率':>8s}")
    for name, v in sorted(per_file.items(), key=lambda kv: kv[1]["uniq8"])[:14]:
        print(f"{name[:34]:34s}{v['items']:>9,}{v['sampled']:>7d}"
              f"{v['uniq8']:>8.3f}{v['rep_pct']:>7.1f}%")

    #: 跨文件重复
    multi = {h: v for h, v in pair_locations.items() if len(v) > 1}
    sampled_total = sum(v["sampled"] for v in per_file.values())
    dup_items = sum(len(v) - 1 for v in multi.values())
    print(f"\n跨文件重复：采样 {sampled_total:,} 条里有 {len(multi):,} 个 pair 出现在多个文件，"
          f"重复条目约 {dup_items:,} 条（{dup_items/max(1,sampled_total)*100:.2f}%）")

    print(f"\nkind 分布：{dict(kind_cnt.most_common(6))}")
    print(f"subject 分布：{dict(subj_cnt.most_common(6))}")

    OUT.write_text(json.dumps(
        {"files": len(files), "total_items": total_items,
         "per_file": per_file,
         "cross_file_dup_pct": round(dup_items / max(1, sampled_total) * 100, 3),
         "kind": dict(kind_cnt.most_common(12)),
         "subject": dict(subj_cnt.most_common(12))}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"\n写出 {OUT}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
