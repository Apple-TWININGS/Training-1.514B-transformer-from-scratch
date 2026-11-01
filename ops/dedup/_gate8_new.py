"""新 profile 的 8-gram 复读闸（v21 第二道闸）。

为什么要单独做一遍
------------------
篇级精确去重（`_xdedup_new.py`）只能抓「整篇一模一样」。真正让模型变复读机的是
**8-gram 级近似重复**：同一段模板在不同篇里反复出现。v20 的口径是
全量 9.2% / 非代码 5.3%，新采集的 wiki 与公版书必须按同一口径量一次，
否则 v21 会在不知不觉里比 v20 更脏。

抽样方式与 `ops/corpus/_audit_v20.py` 一致（每分片随机 6 个 2000-token 窗口），
所以数字可以直接和 v20 的审计报告对比。

用法
----
    python ops/dedup/_gate8_new.py --profile zhwiki_sci=/root/v21_src/zhwiki_sci \
        --profile ... --json /root/gate8_new.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import time

import numpy as np

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
WIN = 2000
WINS_PER_BIN = 6
SEED = 20261030


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="append", required=True, help="名字=目录")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    rng = random.Random(SEED)

    reps: dict[str, dict] = {}
    cross = np.zeros(0, dtype=np.uint64)
    for spec in a.profile:
        name, src = spec.split("=", 1)
        wins = []
        for b in sorted(pathlib.Path(src).glob("*.bin")):
            mm = np.memmap(b, dtype=np.uint16, mode="r")
            n = len(mm)
            if n < WIN + 2:
                del mm
                continue
            for _ in range(WINS_PER_BIN):
                off = rng.randrange(0, n - WIN - 1)
                wins.append(mm[off:off + WIN].astype(np.int64))
            del mm
        if not wins:
            say(f"  {name:18s} 采样不到（分片太小）")
            continue
        arr = np.concatenate(wins)
        text = tk.decode(arr.tolist())
        chars = max(len(text), 1)
        h = np.zeros(max(1, len(arr) - 7), dtype=np.uint64)
        q = arr.astype(np.uint64)
        for k in range(8):
            h = h * np.uint64(1000003) + q[k:k + len(h)]
        uniq8 = float(np.unique(h).size / max(1, len(h)))
        cross = np.concatenate([cross, h])
        han = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        reps[name] = {
            "sampled_tokens": int(len(arr)),
            "uniq8_ratio": round(uniq8, 4),
            "ctrl_per_1k": round(sum(1 for ch in text if ch < " " and ch not in "\n\t")
                                 / chars * 1000, 3),
            "ufffd_per_1k": round(text.count("\ufffd") / chars * 1000, 3),
            "html_per_1k": round(len(re.findall(r"<(div|span|script|p|br|a)\b", text, re.I))
                                 / chars * 1000, 3),
            "han_pct": round(han / chars * 100, 2),
            "max_line_chars": max((len(x) for x in text.splitlines()), default=0),
        }
        say(f"  {name:18s} 采样 {len(arr):7,d} tok · 唯一8gram {uniq8:.3f} · "
            f"汉字 {reps[name]['han_pct']:5.1f}%")

    cross_uniq = float(np.unique(cross).size / max(1, len(cross)))
    say(f"跨 profile 8-gram 唯一率 {cross_uniq:.4f}（v20 全量口径 0.908）")
    rep = {"profiles": reps, "cross_uniq8": round(cross_uniq, 5),
           "stamped_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
        say(f"报告 → {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
