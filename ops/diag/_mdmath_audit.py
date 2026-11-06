# -*- coding: utf-8 -*-
"""抽 md_math 被 mask=False 剔掉的篇，看是垃圾还是误杀。

判据（可复现）：
  - 长度、CJK 占比
  - 是否含数学结构：公式定界符 $...$ \\[ \\] \\( \\)
  - 是否含中文推导词：由/因为/所以/可知/定理/证明/设/得
  - 与「保留篇」的分布对比
"""
import pathlib

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
BIN = pathlib.Path("/root/autodl-tmp/corpus-v20/md_math")
MASK = pathlib.Path("/root/v21/masks/md_math/dedup_keep.npy")
N_OUT, N_IN, SHOW = 30, 6, 280

tk = Tokenizer.from_file(TOK)
sh = [b for b in sorted(BIN.glob("*.bin")) if b.stat().st_size > 1 << 20][0]
data = np.asarray(np.memmap(sh, dtype=np.uint16, mode="r"), dtype=np.int64)
ends = np.flatnonzero(data == 1)
starts = np.concatenate(([0], ends[:-1] + 1))
lengths = ends - starts
ok = lengths >= 64
starts, lengths = starts[ok], lengths[ok]
m = np.asarray(np.load(MASK, mmap_mode="r"), dtype=bool)
print("分片 %s · 篇 %d · 掩码 len=%d mean=%.4f" % (sh.name, len(starts), len(m), m.mean()))
m = m[: len(starts)]
print("保留 %d 篇 / 剔除 %d 篇" % (int(m.sum()), int((~m).sum())))

MATHY = ("$", "\\(", "\\[", "=", "\\frac")
ZH_DERIVE = ("由", "因为", "所以", "可知", "定理", "证明", "设", "得")


def stats(t):
    cjk = sum(1 for c in t if "\u4e00" <= c <= "\u9fff") / max(1, len(t))
    return {"chars": len(t), "cjk": round(cjk, 3),
            "math": any(k in t for k in MATHY),
            "derive": sum(t.count(k) for k in ZH_DERIVE)}


def show(idx_list, tag):
    print("\n=== %s ===" % tag)
    agg = []
    for k in idx_list:
        a, b = int(starts[k]), int(starts[k]) + int(lengths[k])
        t = tk.decode([int(x) for x in data[a:b]])
        s = stats(t)
        agg.append(s)
        print("  [篇 %6d] %4d 字 · CJK %.2f · 公式 %s · 推导词 %d"
              % (k, s["chars"], s["cjk"], "有" if s["math"] else "无", s["derive"]))
        print("      %s" % t.replace("\n", " ⏎ ")[:SHOW])
    return agg


falses = np.flatnonzero(~m)
trues = np.flatnonzero(m)
rng = np.random.default_rng(7)
out_idx = rng.choice(falses, size=min(N_OUT, len(falses)), replace=False)
in_idx = rng.choice(trues, size=min(N_IN, len(trues)), replace=False)

ao = show(out_idx, "被剔除（mask=False）")
ai = show(in_idx, "被保留（mask=True）")

import statistics as st
print("\n=== 汇总 ===")
print("  %-8s %10s %10s %10s %10s" % ("", "字数中位", "CJK中位", "含公式%", "推导词中位"))
for tag, a in (("剔除", ao), ("保留", ai)):
    print("  %-8s %10d %10.3f %9.0f%% %10.0f"
          % (tag, int(st.median([x["chars"] for x in a])),
             st.median([x["cjk"] for x in a]),
             100 * sum(1 for x in a if x["math"]) / len(a),
             st.median([x["derive"] for x in a])))
