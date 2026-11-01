"""验证「迭代 SFT 能免费产出 DPO 偏好对」这个假设。

思路
----
54 个臂是迭代训出来的：同一批 prompt 在 r16 → r23 之间反复出现，答案随轮次改进。
如果同一条 prompt 在不同轮次有**不同答案**，就天然构成 (prompt, chosen=新, rejected=旧)。

要回答三件事
------------
① 迭代链上，同一 prompt 出现 ≥2 个不同 answer 的有多少条
② 这些 prompt 的答案差异有多大（完全相同就没用）
③ r16→r23 这条链的覆盖率（能覆盖多少 prompt）
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from collections import defaultdict

D = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\out")
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261029\dpo_pairs_feasibility.json")

#: 只看 r 系迭代链（v* 是按任务切的，r* 是按轮次切的）
CHAIN = [f"sft-qa5-r{i}.json" for i in range(16, 24)] + ["sft-qa5-r21.v1.json", "sft-qa5-r21.v2.json"]


def h(s: str) -> str:
    return hashlib.blake2b(re.sub(r"\s+", "", s).encode(), digest_size=8).hexdigest()


def main():
    by_prompt = defaultdict(list)          #: prompt_hash -> [(arm, answer_hash, answer)]
    order = {name: i for i, name in enumerate(CHAIN)}
    for name in CHAIN:
        p = D / name
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        items = d.get("sft") or []
        for it in items:
            pr = str(it.get("prompt") or "")
            an = str(it.get("answer") or "")
            if not pr or not an:
                continue
            by_prompt[h(pr)].append((name, h(an), an))
        print(f"  {name:26s} {len(items):>8,} 条")

    multi = {k: v for k, v in by_prompt.items() if len({a[1] for a in v}) >= 2}
    print(f"\nprompt 总数 {len(by_prompt):,}")
    print(f"其中「有 ≥2 个不同答案」的 prompt：**{len(multi):,}** "
          f"（{len(multi)/max(1,len(by_prompt))*100:.1f}%）")

    #: 统计每个这类 prompt 有几个不同答案
    dist = defaultdict(int)
    for v in multi.values():
        dist[len({a[1] for a in v})] += 1
    print("不同答案数分布（答案数: prompt 数）：",
          dict(sorted(dist.items())[:8]))

    #: 按轮次先后构造偏好对（后者为 chosen）
    pairs = 0
    samples = []
    for ph, v in multi.items():
        arms = sorted({a[0] for a in v}, key=lambda n: order.get(n, 99))
        if len(arms) < 2:
            continue
        old, new = arms[0], arms[-1]
        old_ans = next(a[2] for a in v if a[0] == old)
        new_ans = next(a[2] for a in v if a[0] == new)
        if old_ans == new_ans:
            continue
        pairs += 1
        if len(samples) < 3:
            samples.append({"older": old, "newer": new,
                            "rejected": old_ans[:120], "chosen": new_ans[:120]})

    print(f"\n可构造偏好对：**{pairs:,}** 条（同一 prompt，旧答案 rejected / 新答案 chosen）")
    print("\n样例：")
    for s in samples:
        print(f"  [{s['older']} → {s['newer']}]")
        print(f"    rejected: {s['rejected']}")
        print(f"    chosen  : {s['chosen']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"prompts": len(by_prompt), "prompts_with_multi_answers": len(multi),
                               "candidate_pairs": pairs,
                               "answer_count_dist": dict(sorted(dist.items())[:10]),
                               "samples": samples}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n写出 {OUT}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
