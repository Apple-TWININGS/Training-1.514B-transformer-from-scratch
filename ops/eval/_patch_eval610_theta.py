# -*- coding: utf-8 -*-
"""给 _eval610.build() 补 rope_theta / meta max_seq（8K 模型评测用）。幂等。"""
from __future__ import annotations

import pathlib

P = pathlib.Path("<HOME>/repo/ops/eval/_eval610.py")

OLD = "\n".join([
    '    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=layers, n_head=n_head,',
    '                   n_kv=max(1, int(round(n_head * wk.shape[0] / wq.shape[1]))),',
    '                   hidden=int(hidden), max_seq=max_seq,',
    '                   modern=wpe is None, tie=bool(cfg.get("tie", False)))',
])

NEW = "\n".join([
    '    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=layers, n_head=n_head,',
    '                   n_kv=max(1, int(round(n_head * wk.shape[0] / wq.shape[1]))),',
    '                   hidden=int(hidden), max_seq=max_seq,',
    '                   modern=wpe is None, tie=bool(cfg.get("tie", False)),',
    '                   rope_theta=float((ck.get("meta") or {}).get("rope_theta") or 10000.0))',
])

OLD2 = "    max_seq = int(wpe.shape[0]) if wpe is not None else 4096"
NEW2 = ("    max_seq = int(wpe.shape[0]) if wpe is not None else 4096\n"
        "    max_seq = int((ck.get(\"meta\") or {}).get(\"arch_cfg\", {}).get(\"max_seq\") or max_seq)")


def main() -> int:
    t = P.read_text(encoding="utf-8")
    if "rope_theta=" in t:
        print("already patched")
        return 0
    if OLD not in t:
        print("anchor GPT500 missing")
        return 1
    t = t.replace(OLD, NEW, 1)
    if OLD2 not in t:
        print("anchor max_seq missing")
        return 1
    t = t.replace(OLD2, NEW2, 1)
    P.write_text(t, encoding="utf-8")
    print("eval610 theta patched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
