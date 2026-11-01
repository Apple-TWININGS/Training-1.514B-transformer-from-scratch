# -*- coding: utf-8 -*-
"""核对 `corpus-65k` 到底有多少 token、哪几路对不上、bin 有没有半成品。

为什么要这个脚本：文档里的"13.77B"是从**旧盘点**抄下来的，而 manifest 已经变了
（`code` 那一路后来补到 1.849B）。这类数字一旦对外引用就会被追问，所以必须能一键复核：

    1. 用 manifest 的每路 `train_tokens` 求和 → 真实总量
    2. 用 bin 的**字节数 ÷ 2**（uint16）反算 token → 和 manifest 对不对得上
    3. `caps` 字段是否过期（构建参数快照，不是台账）
    4. 分词器 md5 与本地 `tokenizer65k/tokenizer.json` 是否一致

用法（在装 manifest 的机器上跑；本机跑就 --manifest 指向下载下来的那份）：
    python ops/check_corpus65k.py --manifest /root/autodl-tmp/corpus-65k/manifest.json --root /root/autodl-tmp/corpus-65k
    python ops/check_corpus65k.py --manifest D:\\my_projects\\_dsh_gpu\\_manifest_65k.json   # 只核数和口径
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import sys


def md5(path: pathlib.Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default="", help="corpus-65k 目录；给了才核 bin 的字节数")
    ap.add_argument("--doc-total", type=float, default=13.77,
                    help="文档里写的总量（B token），用来指出差了多少")
    a = ap.parse_args()

    m = json.loads(pathlib.Path(a.manifest).read_text(encoding="utf-8"))
    ps: dict = m["profiles"]
    total = sum(v.get("train_tokens", 0) for v in ps.values())
    val = sum(v.get("val_tokens", 0) for v in ps.values())

    print(f"manifest：{len(ps)} 路 · train {total / 1e9:.4f}B · val {val / 1e9:.4f}B")
    print(f"文档写的是 {a.doc_total:.2f}B ⇒ 差 {(total / 1e9) - a.doc_total:+.4f}B\n")
    print(f"{'profile':10s} {'token':>10s} {'占比':>7s} {'shards':>7s} {'bin GB':>8s} {'反算B':>8s} {'一致':>5s}")
    rows = sorted(ps.items(), key=lambda kv: -kv[1].get("train_tokens", 0))
    bad = []
    bin_total = 0.0
    for k, v in rows:
        tok = v.get("train_tokens", 0)
        share = tok / total * 100 if total else 0
        gb = 0.0
        calc = 0.0
        ok = "—"
        if a.root:
            files = list((pathlib.Path(a.root) / k).glob("*.bin"))
            gb = sum(p.stat().st_size for p in files) / 1e9
            bin_total += gb
            calc = gb * 1e9 / 2                     #: uint16 ⇒ 2 字节/token
            ratio = calc / tok if tok else 0
            ok = "✓" if 0.95 <= ratio <= 1.05 else "✗"
            if ok == "✗":
                bad.append((k, tok, calc))
        print(f"{k:10s} {tok / 1e9:9.4f}B {share:6.1f}% {len(v.get('shards', [])):7d} "
              f"{gb:8.2f} {calc / 1e9:7.4f}B {ok:>5s}")

    caps = m.get("caps") or {}
    stale = {k: (c, ps.get(k, {}).get("train_tokens", 0)) for k, c in caps.items()
             if ps.get(k) and ps[k].get("train_tokens", 0) > c * 1.01}
    if stale:
        print("\n⚠ caps 字段已过期（和实际对不上，别当台账用）：")
        for k, (cap, real) in stale.items():
            print(f"   {k}: cap {cap / 1e9:.2f}B vs 实际 {real / 1e9:.2f}B")

    tok_path = pathlib.Path(m.get("tokenizer", ""))
    if a.root:
        local = pathlib.Path(a.root).parent / "tokenizer65k" / "tokenizer.json"
        if local.is_file():
            got = md5(local)
            print(f"\n分词器 md5：manifest {m.get('tokenizer_md5')} · 实测 {got} "
                  f"{'✓' if got == m.get('tokenizer_md5') else '✗ 不一致'}")
        if bin_total:
            print(f"bin 合计 {bin_total:.2f} GB ⇒ 应含 {bin_total * 1e9 / 2 / 1e9:.4f}B token"
                  f"（manifest 写 {total / 1e9:.4f}B）")
    if bad:
        print(f"\n✗ {len(bad)} 路的字节数与 token 数差超过 5%：{bad[:5]}")
        return 1
    print("\n✓ 账对得上（或未提供 --root 未核字节）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
