#!/bin/bash
#: 删除前核对：这些老目录里的 bin，是否都已被 v20 的某个 profile 覆盖（token 数对得上）
/root/miniconda3/bin/python - <<'PY'
import json, pathlib

T = pathlib.Path("/root/autodl-tmp")
m = json.load(open(T / "corpus-v20/manifest.json"))
by_tok = {}
for p, info in m["profiles"].items():
    by_tok.setdefault(int(info["train_tokens"]), []).append(p)

CAND = {
    "skypile_worker": ["skypile_worker"],
    "corpus-clean": ["code_plus", "cpp_plus_dd", "cosmopedia"],
    "corpus-add-1026": ["add_1027", "add_1026"],
    "v19_add": ["add_1027"],
}
for d, provs in CAND.items():
    root = T / d
    if not root.is_dir():
        continue
    bins = sorted(root.rglob("*.bin"))
    tot = sum(b.stat().st_size // 2 for b in bins)
    print(f"\n=== {d} ===")
    print(f"  {len(bins)} 个 bin · {tot:,} token")
    for b in bins[:6]:
        t = b.stat().st_size // 2
        hit = by_tok.get(t)
        print(f"    {b.name[:44]:46s} {t:>12,} tok → "
              f"{'✅ v20 有同名 token 数的 profile: ' + ','.join(hit) if hit else '⚠️ v20 里没有完全匹配的 profile'}")
    overall = by_tok.get(tot)
    print(f"  合计 {"✅ 与 v20 的 " + ",".join(overall) + " 完全一致" if overall else "⚠️ 合计值在 v20 里无匹配（可能是多个 profile 的合集）"}")
PY
