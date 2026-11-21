# -*- coding: utf-8 -*-
"""v8.4 数据构建（2026-11-22）：v8.3 320k ⊕ 竖式草稿 9.8k ⊕ 口语对话加到 6%

与 v8.3（300k 配额）的差别：
  ① 并入 `scratch_vertical.jsonl`（竖式逐位推理，9,783 条，已逐题重算校验）；
  ② `open_chat` 目标占比 2% → 6%（需要新生成一批，走 `_gen_open_chat.py` 的 TARGET）；
  ③ 总量 32 万 → **34 万**；其余类别按原比例缩放，缺额优先补给体量最大的组。

去重口径与 v8.3 相同：prompt+answer 8-gram 抽样指纹；跨文件先比指纹，再按题面精去重。

用法（021 上跑）：
    python ops/sft/_build_v8_4.py --dry-run        # 先看账，不写文件
    python ops/sft/_build_v8_4.py                  # 写 /root/autodl-tmp/sft/v8_4.jsonl
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random

DEFAULT_SRC = pathlib.Path("/root/autodl-tmp/sft/v8_3.jsonl")
DEFAULT_SCRATCH = pathlib.Path("/root/repo/docs/sft/scratch_vertical.jsonl")
DEFAULT_OPEN_EXTRA = pathlib.Path("/root/open_chat2.jsonl")
DEFAULT_OUT = pathlib.Path("/root/autodl-tmp/sft/v8_4.jsonl")
TOTAL = 340_000
OPEN_SHARE = 0.06

#: 与 v8.3 保持一致，另加 arith_vertical / know_boost
GROUP_OF_EXACT = {
    "biz": "biz", "know": "know", "know_boost": "know", "arith_drill": "arith",
    "arith_vertical": "arith", "open_chat": "open_chat", "verbose": "verbose",
    "eq_safety": "safety", "danger_refuse2": "safety", "refusal": "safety",
}


def group_of(tag: str) -> str:
    t = tag or ""
    if t in GROUP_OF_EXACT:
        return GROUP_OF_EXACT[t]
    if t.startswith("api_"):
        return "biz"
    if t.startswith("code"):
        return "code"
    if t.startswith("tool"):
        return "tool"
    if t.startswith("english"):
        return "english"
    return "other"


def sig(r: dict) -> str:
    s = "".join((str(r.get("prompt") or "") + str(r.get("answer") or "")).split())
    grams = {s[i:i + 8] for i in range(0, max(1, len(s) - 8), 3)}
    h = hashlib.sha1()
    for g in sorted(grams)[:64]:
        h.update(g.encode("utf-8"))
    return h.hexdigest()


def qkey(r: dict) -> str:
    return "".join(str(r.get("prompt") or "").split())


def load_jsonl(path: pathlib.Path) -> list[dict]:
    out: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def allocate(sizes: dict[str, int], budget: int) -> dict[str, int]:
    """按现有体量比例分 budget，各自不超过自身行数；缺额再补给还有余量的组。"""
    total = sum(sizes.values()) or 1
    take = {g: min(n, int(budget * n / total)) for g, n in sizes.items()}
    while True:
        left = budget - sum(take.values())
        if left <= 0:
            break
        slack = {g: sizes[g] - take[g] for g in sizes if sizes[g] > take[g]}
        if not slack:
            break
        st = sum(slack.values())
        moved = 0
        for g, s in slack.items():
            add = min(s, max(1, int(left * s / st)))
            take[g] += add
            moved += add
            if sum(take.values()) >= budget:
                break
        if moved == 0:
            break
    #: 微调（按体量从大到小补齐/削减），保证总数正好等于 budget
    order = sorted(sizes, key=lambda g: -sizes[g])
    i = 0
    while sum(take.values()) < budget and i < 100_000:
        g = order[i % len(order)]
        if take[g] < sizes[g]:
            take[g] += 1
        i += 1
    i = 0
    while sum(take.values()) > budget and i < 100_000:
        g = order[i % len(order)]
        if take[g] > 0:
            take[g] -= 1
        i += 1
    return take


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path, default=DEFAULT_SRC, help="v8.3 jsonl")
    ap.add_argument("--scratch", type=pathlib.Path, default=DEFAULT_SCRATCH,
                    help="竖式草稿 jsonl（_build_scratch_vertical.py 的产物）")
    ap.add_argument("--open-extra", type=pathlib.Path, default=DEFAULT_OPEN_EXTRA,
                    help="新生成的口语对话（没有就跳过）")
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--total", type=int, default=TOTAL)
    ap.add_argument("--open-share", type=float, default=OPEN_SHARE)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    base = load_jsonl(args.src)
    buckets: dict[str, list[dict]] = collections.defaultdict(list)
    seen_sig: set[str] = set()
    seen_q: set[str] = set()
    dups = 0
    for r in base:
        s = sig(r)
        if s in seen_sig:
            dups += 1
            continue
        seen_sig.add(s)
        seen_q.add(qkey(r))
        buckets[group_of(r.get("tag") or "")].append(r)
    print(f"v8.3：{len(base):,} 行，去重 {dups:,}，剩 {sum(len(v) for v in buckets.values()):,}")

    def absorb(path: pathlib.Path, tag_fallback: str, label: str) -> int:
        """把附加文件并进 buckets（按指纹+题面双重去重）。"""
        if not path.exists():
            print(f"{label}：{path} 不存在，跳过")
            return 0
        added = dup = 0
        for r in load_jsonl(path):
            s = sig(r)
            if s in seen_sig or qkey(r) in seen_q:
                dup += 1
                continue
            seen_sig.add(s)
            seen_q.add(qkey(r))
            r.setdefault("tag", tag_fallback)
            buckets[group_of(r["tag"])].append(r)
            added += 1
        print(f"{label}：并入 {added:,}（重复 {dup:,}）← {path}")
        return added

    scratch_added = absorb(args.scratch, "arith_vertical", "竖式")
    open_extra = absorb(args.open_extra, "open_chat", "口语对话（新）")

    sizes = {g: len(v) for g, v in buckets.items()}
    print("并入后的组体量：", dict(sorted(sizes.items(), key=lambda kv: -kv[1])))

    open_target = int(round(args.total * args.open_share))
    open_pool = len(buckets.get("open_chat", []))
    if open_pool < open_target:
        print(f"⚠️ 口语对话只有 {open_pool:,}，够不到 {open_target:,}"
              f"（{args.open_share:.0%}）；实际占比 {open_pool/args.total:.1%}。"
              f" 要补请先跑 _gen_open_chat.py 生成到 {args.open_extra}")
        open_take = open_pool
    else:
        open_take = open_target

    #: 先定口语对话，再让其余组按体量分剩下的预算（竖式属于 arith 组，已含在内）
    budget_others = args.total - open_take
    others = {g: n for g, n in sizes.items() if g != "open_chat"}
    take = allocate(others, budget_others)

    out: list[dict] = []
    print(f"\n{'组':<10}{'可用':>9}{'选入':>9}{'占最终':>9}")
    for g in sorted(sizes, key=lambda x: -sizes[x]):
        k = open_take if g == "open_chat" else take.get(g, 0)
        pool = buckets[g]
        picked = pool if k >= len(pool) else rnd.sample(pool, k)
        out.extend(picked)
        print(f"{g:<10}{len(pool):>9,}{len(picked):>9,}{len(picked)/args.total:>8.1%}")

    rnd.shuffle(out)
    print(f"\n合计 {len(out):,} 条（目标 {args.total:,}）；"
          f"口语对话 {open_take/args.total:.1%}（新增 {open_extra:,} 条），"
          f"竖式新增 {scratch_added:,} 条")
    if args.dry_run:
        print("--dry-run：不写文件")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(r, ensure_ascii=False) for r in out))
    print(f"写出 {len(out):,} 行 → {args.out}（{args.out.stat().st_size/1e6:.0f} MB）")


if __name__ == "__main__":
    main()
