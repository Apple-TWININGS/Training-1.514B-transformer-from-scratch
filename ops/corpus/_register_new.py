"""把新切的 5 个数据集 + books v5 登记进 quota/profiles，重算覆盖。

背景：002 上 `dl_code/dl_math/dl_wiki_zh/dl_en/dl_ref` 共 **8.31B token / 40 片** 已切完，
但 `v21_profiles.json` 里没有它们 → 采样器根本看不到这些数据，等于白切。

这里做四件事：
  1. 读实扫结果 `v21_profile_tokens.json`（旧 78 个 profile 的真实可用量）
  2. 把 6 个新数据集的 token 数读进来（各自的 state/统计），映射到目标桶
  3. 输出 `v21_profiles_v2.json`（含新 profile）+ `v21_quota_30B_v2.json`（缺口重配平）
  4. 打印新覆盖表

    python _register_new.py
"""
from __future__ import annotations

import json
import pathlib

V21 = pathlib.Path("/root/v21")
AUTH = V21 / "v21_profile_tokens.json"
PROF = V21 / "v21_profiles.json"
QUOTA = V21 / "v21_quota_30B.json"

#: 新数据集 → (目标桶, 分片目录, 来源说明)
NEW = {
    "dl_code":    ("code",     "/root/autodl-tmp/corpus-v21/dl_code",    "codeparrot-clean"),
    "dl_math":    ("math",     "/root/autodl-tmp/corpus-v21/dl_math",    "proof-pile-2"),
    "dl_wiki_zh": ("wiki",     "/root/autodl-tmp/corpus-v21/dl_wiki_zh", "wikimedia/wikipedia zh"),
    "dl_en":      ("en_other", "/root/autodl-tmp/corpus-v21/dl_en",      "fineweb-edu 10BT"),
    "dl_ref":     ("zh_pro",   "/root/autodl-tmp/corpus-v21/dl_ref",     "本地文字层 PDF 60 本"),
    "books_v5":   ("books_zh", "/root/autodl-tmp/corpus-clean-v4/books_zh", "OCR 教材 1,535 本"),
}


def count_tokens(d: str) -> int:
    p = pathlib.Path(d)
    if not p.is_dir():
        return 0
    return sum(f.stat().st_size for f in p.glob("*.bin")) // 2


def main() -> int:
    auth = json.loads(AUTH.read_text())
    prof = json.loads(PROF.read_text())
    quota = json.loads(QUOTA.read_text())["by_bucket"]

    out_prof = {k: {"bucket": v["bucket"], "masked_tokens": v["masked_tokens"]}
                for k, v in auth.items()}
    #: 补上 auth 里没有、但盘上存在的（ind / stem_text）
    for extra, bucket in (("ind", "ind"), ("stem_text", "stem_text")):
        if extra not in out_prof:
            t = count_tokens(f"/root/autodl-tmp/corpus-v21/{extra}") or \
                count_tokens(f"/root/autodl-tmp/corpus-v20/{extra}")
            if t:
                out_prof[extra] = {"bucket": bucket, "masked_tokens": t}
                print(f"  补登记 {extra}: {t:,} token")

    for name, (bucket, path, note) in NEW.items():
        t = count_tokens(path)
        out_prof[name] = {"bucket": bucket, "masked_tokens": t, "note": note}
        print(f"  新登记 {name:11s} → {bucket:9s} {t:14,} token")

    #: 分桶汇总
    keep = {}
    for b, q in quota.items():
        names = [k for k, v in out_prof.items() if v["bucket"] == b]
        got = sum(out_prof[k]["masked_tokens"] for k in names)
        keep[b] = (q, got, names)

    total_q = sum(quota.values())
    total_got = sum(out_prof[k]["masked_tokens"] for k in out_prof)
    print(f"\n{'桶':12s} {'配额':>14s} {'可用':>14s} {'覆盖':>8s}")
    for b, (q, got, names) in sorted(keep.items(), key=lambda x: -x[1][0]):
        r = got / q if q else 0
        mark = "" if r >= 1 else "  ← 不够"
        print(f"{b:12s} {q:14,.0f} {got:14,} {r*100:7.1f}%{mark}  ({len(names)} profile)")
    print(f"{'合计':12s} {total_q:14,.0f} {total_got:14,} {total_got/total_q*100:7.1f}%")

    (V21 / "v21_profiles_v2.json").write_text(json.dumps(out_prof, indent=1, ensure_ascii=False),
                                              encoding="utf-8")
    (V21 / "v21_quota_30B_v2.json").write_text(json.dumps(
        {"by_bucket": quota, "target": 30_020_000_000,
         "note": "配额不变；profiles_v2 里已登记新数据集，覆盖见输出"}, indent=1,
        ensure_ascii=False), encoding="utf-8")
    print("\n→ /root/v21/v21_profiles_v2.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
