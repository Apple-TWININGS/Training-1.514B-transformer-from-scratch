# -*- coding: utf-8 -*-
"""把 qa_v2 的脏内容换算到 **token** 单位，而不是字符单位。

做法：同一批块，先取全部 token 数 T，再把块里所有 URL / JSON 元数据子串
单独重新分词得 Tg，报 Tg/T。
（重分词会低估上下文合并，作为量级估计够用，误差方向是偏大。）
"""
import pathlib
import random
import re

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
PROF, NBLOCK, BLOCK, SEED = "qa_v2", 150, 512, 20261106

tk = Tokenizer.from_file(TOK)

#: 要剥掉的三类：URL、JSON 元数据键值、楼ID 之类
URL_RE = re.compile(r"https?://\S+")
META_RE = re.compile(
    r'(\\?"(扩展字段|源链接|楼ID|回复人|回复时间|引用ID|回答人|提问人|用户ID|回答ID|问题ID)\\?"\s*:\s*)'
    r'(\\?"[^"]*\\?"|\d+)')
BRACE_RE = re.compile(r"[{}\[\]]")
QUOTE_RE = re.compile(r"\\\"")

d = NEW / PROF
shards = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > 1 << 20]
rng = random.Random(SEED)

tot_tok = url_tok = meta_tok = 0
nb = 0
for _ in range(NBLOCK):
    sh = rng.choice(shards)
    n = sh.stat().st_size // 2
    if n <= BLOCK + 2:
        continue
    mm = np.memmap(sh, dtype=np.uint16, mode="r")
    off = rng.randrange(0, n - BLOCK - 1)
    ids = [int(t) for t in np.asarray(mm[off:off + BLOCK], dtype=np.int64) if t not in (0, 1)]
    if not ids:
        continue
    txt = tk.decode(ids)
    nb += 1
    tot_tok += len(ids)

    urls = URL_RE.findall(txt)
    if urls:
        url_tok += len(tk.encode(" ".join(urls)).ids)

    metas = [m.group(0) for m in META_RE.finditer(txt)]
    if metas:
        meta_tok += len(tk.encode(" ".join(metas)).ids)

print("qa_v2 · 抽样 %d 块" % nb)
print("  总 token（去 pad/EOS）  = %d" % tot_tok)
print("  URL 子串折算 token      = %d  (%.2f%%)" % (url_tok, 100 * url_tok / tot_tok))
print("  元数据键值折算 token     = %d  (%.2f%%)" % (meta_tok, 100 * meta_tok / tot_tok))
print("  两类相加               ≈ %.2f%%" % (100 * (url_tok + meta_tok) / tot_tok))
print("  注：URL 与元数据键值有重叠（键值里可能含 URL），相加是上界")

#: 折算到整个训练预算
DLG_SHARE = 0.0150                 #: dialog 桶占 31B
TOTAL = 31_000_000_000
lo = (url_tok + meta_tok)
frac = lo / tot_tok
print("\n折算到 31B 总预算（假设 dialog 桶占比 %.2f%%）:" % (100 * DLG_SHARE))
print("  上界 ≈ %.1fM token = 预算的 %.2f%%" % (frac * DLG_SHARE * TOTAL / 1e6, 100 * frac * DLG_SHARE))
print("  下界（只算 URL）≈ %.1fM token = 预算的 %.2f%%"
      % (url_tok / tot_tok * DLG_SHARE * TOTAL / 1e6, 100 * url_tok / tot_tok * DLG_SHARE))
