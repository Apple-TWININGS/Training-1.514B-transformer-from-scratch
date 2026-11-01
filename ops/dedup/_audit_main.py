# -*- coding: utf-8 -*-
"""审计 · 我的这一遍：**账实相符 + 每轮删了什么**（不重复 A/B 的活）

对 corpus-v16 每个 profile：
  ① 实际字节 → token（bytes/2），与 manifest 对账
  ② **全量**数 EOS → 篇数（不是抽样），与 manifest 的 docs 对账
  ③ 与 corpus-v15 同名 profile 比 token 变化（= 五轮闸在那类上砍掉多少）

输出 /root/audit_main/audit_main.json + 控制台表格。
"""
from __future__ import annotations

import json
import pathlib
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
V16 = T / "corpus-v16"
V15 = T / "corpus-v15"
OUT = pathlib.Path("/root/audit_main")
OUT.mkdir(exist_ok=True)
EOS = 1
CH = 64 * 1024 * 1024


def scan(path: pathlib.Path):
    nbytes = path.stat().st_size
    eos = 0
    last = None
    with open(path, "rb") as f:
        while True:
            b = f.read(CH)
            if not b:
                break
            a = np.frombuffer(b, dtype=np.uint16)
            eos += int(np.count_nonzero(a == EOS))
            last = int(a[-1])
    return nbytes, eos, last


def main():
    t0 = time.time()
    m16 = json.loads((V16 / "manifest.json").read_text(encoding="utf-8"))
    m15 = json.loads((V15 / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    tot_tok = tot_eos = 0
    for name in sorted(m16["profiles"]):
        files = sorted((V16 / name).glob("*.bin"))
        nb = eos = 0
        lasts = set()
        for p in files:
            b, e, last = scan(p)
            nb += b
            eos += e
            lasts.add(last)
        tok = nb // 2
        claim_tok = m16["profiles"][name]["train_tokens"]
        claim_docs = m16["profiles"][name].get("docs")
        v15_tok = m15["profiles"].get(name, {}).get("train_tokens")
        rows.append({
            "profile": name,
            "tokens": tok,
            "claim_tokens": claim_tok,
            "token_ok": tok == claim_tok,
            "docs": eos,
            "claim_docs": claim_docs,
            "docs_ok": (claim_docs is None) or (eos == claim_docs),
            "v15_tokens": v15_tok,
            "dropped_by_rounds": (v15_tok - tok) if v15_tok else None,
            "last_tokens": sorted(lasts),
            "bytes": nb,
        })
        tot_tok += tok
        tot_eos += eos
        print(f"{name:16s} tok={tok/1e6:9.1f}M 篇={eos:9,d} "
              f"账{'✅' if tok == claim_tok else '❌'} "
              f"篇{'✅' if (claim_docs is None or eos == claim_docs) else '❌'} "
              f"末token={sorted(lasts)}", flush=True)
    res = {
        "corpus": "corpus-v16",
        "profiles": len(rows),
        "total_tokens": tot_tok,
        "total_docs": tot_eos,
        "claim_total": m16["total_train_tokens"],
        "total_ok": tot_tok == m16["total_train_tokens"],
        "bad_token_profiles": [r["profile"] for r in rows if not r["token_ok"]],
        "bad_docs_profiles": [r["profile"] for r in rows if not r["docs_ok"]],
        "last_token_not_eos": [r["profile"] for r in rows if r["last_tokens"] != [EOS]],
        "rows": rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "audit_main.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n合计 {tot_tok:,} token · {tot_eos:,} 篇 · "
          f"账{'✅' if res['total_ok'] else '❌'} · "
          f"账不符 {len(res['bad_token_profiles'])} · "
          f"篇不符 {len(res['bad_docs_profiles'])} · "
          f"末token不是EOS {len(res['last_token_not_eos'])}")
    print(f"用时 {res['elapsed_s']}s")


if __name__ == "__main__":
    main()
