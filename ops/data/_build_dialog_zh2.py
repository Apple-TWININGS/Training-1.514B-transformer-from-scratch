# -*- coding: utf-8 -*-
"""把 dialog_zh 扩大到 ~1 亿 token（2026-11-22）：流式读 LCCC 全量 + NaturalConv 全量，编码成预训练桶。

为什么：现有 dialog_zh 只有 4.8M 唯一 token（×4 = 19.2M），mid 里要 5.7 遍；
补到 ~100M 唯一 token 后只要 ~1 遍，彻底消除「背对话」的风险。

LCCC 源：hf-mirror 的 lccc base（train 部分，370MB gz，1100 万段对话）
不落盘原始 gz：边下边解压边编码。
"""
import gzip
import io
import json
import pathlib
import random
import sys
import urllib.request

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/dialog_zh2")
EOS = 1
TARGET = 100_000_000
URL = ("https://hf-mirror.com/datasets/icyguard/LCCC/resolve/main/"
       "lccc_base_train.jsonl.gz")
NAT = "/root/autodl-tmp/chat_multi/naturalconv.jsonl"
rnd = random.Random(20261122)


def rows_from_lccc(max_dl: int) -> "list[str]":
    """流式下载并解析；只保留 2–8 轮的对话。"""
    out = []
    req = urllib.request.Request(URL, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = gzip.GzipFile(fileobj=resp)
        for i, line in enumerate(raw):
            if i % 200_000 == 0:
                print(f"  下载中 {i:,} 行 · 已收 {len(out):,}", flush=True)
            try:
                r = json.loads(line)
            except Exception:
                continue
            turns = r.get("dialog") or []
            if not (2 <= len(turns) <= 8):
                continue
            txt = "".join(f"问：{t}\n" if j % 2 == 0 else f"答：{t}\n"
                          for j, t in enumerate(turns))
            out.append(txt)
            if len(out) >= max_dl:
                break
    return out


def main() -> int:
    tok = Tokenizer.from_file(TOK)
    OUT.mkdir(parents=True, exist_ok=True)
    binp = OUT / "dialog_zh2-000.bin"
    total = 0
    stats = {}
    with binp.open("wb") as fo:
        #: LCCC
        got_n = 0
        try:
            texts = rows_from_lccc(max_dl=700_000)
            for txt in texts:
                ids = tok.encode(txt).ids + [EOS]
                if not (8 <= len(ids) <= 2000):
                    continue
                fo.write(np.asarray(ids, dtype=np.uint16).tobytes())
                total += len(ids)
                got_n += 1
                if total >= TARGET * 0.85:
                    break
        except Exception as exc:  # noqa: BLE001
            print("LCCC 失败:", type(exc).__name__, exc)
        stats["lccc"] = {"rows": got_n, "tokens": total}
        print(f"LCCC 收 {got_n:,} 段 · {total/1e6:.1f}M token", flush=True)

        #: NaturalConv 全量
        p = pathlib.Path(NAT)
        if p.exists():
            got2 = 0
            for line in p.open(encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                txt = str(r.get("prompt") or "") + "\n" + str(r.get("answer") or "") + "\n"
                ids = tok.encode(txt).ids + [EOS]
                if 8 <= len(ids) <= 2000:
                    fo.write(np.asarray(ids, dtype=np.uint16).tobytes())
                    total += len(ids)
                    got2 += 1
            stats["naturalconv"] = {"rows": got2}
            print(f"NaturalConv 补 {got2:,} 段 · 累计 {total/1e6:.1f}M", flush=True)

    (OUT / "state.json").write_text(json.dumps(
        {"tokens": total, "shards": [binp.name], "stats": stats,
         "note": "中文对话大桶（LCCC 全量抽样 + NaturalConv）"}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"写出 {binp} · {total/1e6:.1f}M token · {binp.stat().st_size/1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
