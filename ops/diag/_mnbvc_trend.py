# -*- coding: utf-8 -*-
"""mnbvc_clean 的 loss 走势（2026-11-13 11:30）"""
import collections
import io
import json
import statistics


def load():
    rows = []
    for line in io.open("/root/autodl-tmp/ckpt_31b_v2/log.jsonl", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("loss") == d.get("loss"):
            rows.append(d)
    return rows


def main():
    rows = load()
    last = rows[-1]
    print(f"最新 step {last['step']:,} · bucket {last.get('bucket')} · loss {last['loss']:.3f}")

    mn = [d for d in rows if d.get("bucket") == "mnbvc_clean"]
    bins = collections.defaultdict(list)
    for d in mn:
        bins[d["step"] // 25_000].append(d["loss"])
    print("\nmnbvc_clean 按 2.5 万步分桶（中位 / 点数）:")
    for k in sorted(bins)[-8:]:
        v = bins[k]
        print(f"  {k*25_000//1000:>4}k–{(k+1)*25_000//1000:>4}k  中位 {statistics.median(v):.3f}  n={len(v)}")

    recent = mn[-40:]
    if recent:
        print(f"\n最近 {len(recent)} 个 mnbvc_clean 点（step {recent[0]['step']:,}–{recent[-1]['step']:,}）:")
        print(f"  中位 {statistics.median([d['loss'] for d in recent]):.3f} · "
              f"最低 {min(d['loss'] for d in recent):.3f} · 最高 {max(d['loss'] for d in recent):.3f}")

    #: 同期 zh_web 对照
    zw = [d for d in rows if d.get("bucket") == "zh_web"][-40:]
    if zw:
        print(f"  对照 zh_web 最近 {len(zw)} 点中位 {statistics.median([d['loss'] for d in zw]):.3f}")

    #: 全局中位（近 200 点）看整体是否还在降
    g = [d["loss"] for d in rows[-200:]]
    print(f"\n全桶最近 200 点中位 {statistics.median(g):.3f}（step {rows[-200]['step']:,}–{rows[-1]['step']:,}）")


if __name__ == "__main__":
    main()
