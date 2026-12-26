"""采样器实测：抽 N 次，看**桶分布**和**桶内 profile 分布**是不是真按配额走。

回答「采样怎么样」：配额写在 JSON 里，但采样器实际吐出来的比例才是训练看到的东西。

    python _sampler_audit.py --draws 3000 --out <HOME>/repo/docs/_sampler_audit.json
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

sys.path.insert(0, "<HOME>/repo")
from ops.corpus._masked_sampler import MaskedSampler  # noqa: E402

QUOTA = pathlib.Path("<HOME>/v21/v21_quota_30B.json")
PROF = pathlib.Path("<HOME>/v21/v21_profiles.json")
BUCKETS = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")


def load_buckets() -> dict[str, list[str]]:
    import ast
    src = BUCKETS.read_text(encoding="utf-8")
    start = src.index("BUCKETS: dict[str, list[str]] = ")
    return ast.literal_eval(ast.parse(src[start:]).body[0].value)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=3000)
    ap.add_argument("--need", type=int, default=2048)
    ap.add_argument("--out", default="<HOME>/repo/docs/_sampler_audit.json")
    a = ap.parse_args()

    quota = json.loads(QUOTA.read_text())["by_bucket"]
    prof = json.loads(PROF.read_text())
    pw = {k: float(v.get("kept_tokens") or 1) for k, v in prof.items()}
    buckets = load_buckets()

    s = MaskedSampler(quota, buckets, seed=20261102, profile_weights=pw)
    tot = sum(quota.values())
    seen_b = collections.Counter()
    seen_p = collections.Counter()
    #: 用"哪个 profile 的游标前进"反推实际抽到了谁
    prev = dict(s.cursor)
    n_err = 0
    for _ in range(a.draws):
        try:
            s.next_tokens(a.need)
        except Exception as exc:
            n_err += 1
            if n_err < 3:
                print("采样异常:", exc)
            break
        for p, (sh, pos) in s.cursor.items():
            if prev.get(p, (None, 0))[1] != pos:
                seen_p[p] += 1
                info = prof.get(p, {})
                seen_b[info.get("bucket") or "?"] += 1
                break
        prev = dict(s.cursor)

    print(f"抽 {sum(seen_b.values()):,} 次 · 异常 {n_err}")
    print(f"{'桶':12s} {'实测':>7s} {'配额':>7s} {'偏差':>8s}")
    bad = []
    for b, w in sorted(quota.items(), key=lambda x: -x[1]):
        want = w / tot * 100
        got = seen_b.get(b, 0) / max(sum(seen_b.values()), 1) * 100
        dev = got - want
        flag = "" if abs(dev) < 1.0 else "  ←"
        if abs(dev) >= 1.0:
            bad.append((b, round(dev, 2)))
        print(f"{b:12s} {got:6.2f}% {want:6.2f}% {dev:+7.2f}{flag}")
    print("\n偏差 >1 个点的桶:", bad or "无")
    print("桶内 profile 命中数 top10:", seen_p.most_common(10))

    out = {"draws": sum(seen_b.values()), "bucket_seen": dict(seen_b),
           "profile_seen": dict(seen_p), "buckets_dev": bad}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("→", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
