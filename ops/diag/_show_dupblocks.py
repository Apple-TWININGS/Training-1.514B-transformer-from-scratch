# -*- coding: utf-8 -*-
"""看 code_plus / md_code 里「块内重复行 >30%」的块到底长什么样 —— 是垃圾还是合法代码。"""
import pathlib
import random

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
tk = Tokenizer.from_file(TOK)
BLOCK, SEED = 1024, 7

for prof in ("code_plus", "md_code"):
    ss = []
    for root in (NEW, V20):
        d = root / prof
        if d.is_dir():
            ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > (1 << 20)]
            if ss:
                break
    if not ss:
        print("%s 无分片" % prof)
        continue
    rng = random.Random(SEED)
    shown = 0
    print("\n" + "=" * 74)
    print("### %s 的高重复块（重复行占比大于 30%%）" % prof)
    for _ in range(120):
        if shown >= 3:
            break
        sh = rng.choice(ss)
        sz = sh.stat().st_size // 2
        off = rng.randrange(0, sz - BLOCK - 1)
        mm = np.memmap(sh, dtype=np.uint16, mode="r")
        ids = [int(x) for x in np.asarray(mm[off:off + BLOCK], dtype=np.int64)
               if x not in (0, 1)]
        del mm
        txt = tk.decode(ids)
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if len(lines) < 5:
            continue
        from collections import Counter
        c = Counter(lines)
        rep = sum(v for v in c.values() if v > 1)
        if rep / len(lines) <= 0.30:
            continue
        shown += 1
        top = c.most_common(4)
        print("\n  -- 重复行占比 %.0f%% · 共 %d 行 · 最常见 4 行：%s"
              % (100 * rep / len(lines), len(lines),
                 [(k[:28], v) for k, v in top]))
        print("     %s" % txt.replace("\n", " ⏎ ")[:260])
