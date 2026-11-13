# -*- coding: utf-8 -*-
"""核对 quota vs 清洗后可用量（v3：用训练器自己的桶→profile 映射）2026-11-13

v1/v2 的错：我拿「桶名」当目录名去扫，而训练器里桶是「profile 列表」
（如 code → dl_code/dl_code2/code_sc/code_plus）。本版直接解析 `_train_1b_v2.py`
里的 BUCKETS 常量，按训练器真实的取数路径统计。
"""
import ast
import glob
import json
import os

TRAINER = "/root/repo/ops/train/_train_1b_v2.py"
QUOTA = "/root/v21/v21_quota_ACTIVE.json"
TARGET = 31_000_000_000
ROOTS = ["/root/autodl-tmp/corpus-v21", "/root/autodl-tmp/corpus-v20",
         "/root/autodl-tmp/corpus-v22", "/root/autodl-tmp/new4",
         "/root/autodl-tmp/corpus-clean-v4",
         "/root/autodl-tmp/skypile_worker"]


def load_buckets() -> dict:
    src = open(TRAINER, encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "BUCKETS":
            return ast.literal_eval(node.value)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", "") == "BUCKETS":
                    return ast.literal_eval(node.value)
    return {}


def tokens_of(profile: str) -> int:
    seen, tot = set(), 0
    for root in ROOTS:
        d = os.path.join(root, profile)
        if not os.path.isdir(d):
            continue
        for f in glob.glob(os.path.join(d, "**", "*.bin"), recursive=True):
            try:
                st = os.stat(f)
            except OSError:
                continue
            if st.st_ino in seen:
                continue
            seen.add(st.st_ino)
            tot += st.st_size
    return tot // 2


def main():
    buckets = load_buckets()
    raw = json.load(open(QUOTA, encoding="utf-8"))
    q = raw.get("by_bucket") if isinstance(raw.get("by_bucket"), dict) else raw
    w = {k: float(v) for k, v in q.items()}
    print(f"BUCKETS 定义 {len(buckets)} 个 · quota {len(w)} 个\n")
    print(f"{'桶':<16}{'配额':>9}{'可用':>9}{'可用/配额':>9}  profile")
    short = []
    for b, need in sorted(w.items(), key=lambda kv: -kv[1]):
        profs = buckets.get(b) or [b]
        av = sum(tokens_of(p) for p in profs)
        r = av / need if need else 0
        flag = "✅" if r >= 1.05 else ("🟡" if r >= 0.95 else "⚠️")
        if r < 0.95:
            short.append((b, need, av, r, profs))
        print(f"{b:<16}{need/1e9:>8.2f}B{av/1e9:>8.2f}B{r:>9.2f}  {flag} {','.join(profs)[:38]}")

    print(f"\n=== {len(short)} 个桶不足 ===")
    for b, need, av, r, profs in sorted(short, key=lambda x: x[3]):
        print(f"  {b:<14}配额 {need/1e9:.2f}B · 可用 {av/1e9:.2f}B（{r:.0%}）· 缺 {(need-av)/1e9:+.2f}B")
    print("\n对比清洗幅度：books_zh −5.07% · ultrafine_zh −0.91%")


if __name__ == "__main__":
    main()
