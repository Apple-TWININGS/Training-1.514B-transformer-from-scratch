"""按实际可用量重配平 30B 配额：凑不满的桶降下来，省出的量按余量分给够的桶。

现状（`_register_new.py` 输出）：总可用 32.52B > 配额 30.02B（108.3%），
但有 5 个桶凑不满：zh_pro 61.6% / zh_misc 76.6% / novel 38.9% / dialog 98% / instr_seed 0%。
留着不配平的话，采样器会往这些桶派 768M 的抽签份额却抽不到东西——**白白浪费 draw**，
还会让其它桶的实际比例高于配额。

做法：
  1. 每个桶 `新配额 = min(旧配额, 可用)`
  2. 省出来的量，按各桶**余量（可用−配额）**比例分回去，且不超过余量
  3. 若还分不完（理论上不会），剩下的按可用量比例摊

    python _rebalance_quota.py
"""
from __future__ import annotations

import json
import pathlib

V21 = pathlib.Path("<HOME>/v21")
PROF2 = V21 / "v21_profiles_v2.json"
QUOTA = V21 / "v21_quota_30B.json"
OUT = V21 / "v21_quota_30B_v3.json"


def main() -> int:
    prof = json.loads(PROF2.read_text())
    quota = json.loads(QUOTA.read_text())["by_bucket"]
    avail: dict[str, int] = {}
    for k, v in prof.items():
        b = v["bucket"]
        avail[b] = avail.get(b, 0) + int(v["masked_tokens"])

    new = {b: min(q, avail.get(b, 0)) for b, q in quota.items()}
    freed = sum(quota.values()) - sum(new.values())
    print(f"原配额 {sum(quota.values()):,} · 首轮后 {sum(new.values()):,} · 省出 {freed:,}")

    room = {b: avail.get(b, 0) - new[b] for b in new if avail.get(b, 0) > new[b]}
    total_room = sum(room.values()) or 1
    for _ in range(3):
        if freed <= 0:
            break
        given = 0
        for b, r in list(room.items()):
            if r <= 0 or freed <= 0:
                continue
            add = min(r, int(freed * r / total_room))
            add = min(add, freed)
            new[b] += add
            room[b] -= add
            freed -= add
            given += add
        if given == 0:
            break

    print(f"\n{'桶':12s} {'旧配额':>14s} {'可用':>14s} {'新配额':>14s} {'变化':>10s}")
    for b in sorted(quota, key=lambda x: -new[x]):
        d = new[b] - quota[b]
        print(f"{b:12s} {quota[b]:14,.0f} {avail.get(b,0):14,} {new[b]:14,.0f} {d:+14,.0f}")
    tot = sum(new.values())
    print(f"{'合计':12s} {sum(quota.values()):14,.0f} {sum(avail.values()):14,} {tot:14,.0f}")
    print(f"新配额合计 {tot/1e9:.2f}B · 可用 {sum(avail.values())/1e9:.2f}B · 覆盖 {sum(avail.values())/tot*100:.1f}%")

    OUT.write_text(json.dumps({"by_bucket": new, "target": tot,
                               "note": "按实测可用量重配平（v3）"}, indent=1,
                              ensure_ascii=False), encoding="utf-8")
    print("→", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
