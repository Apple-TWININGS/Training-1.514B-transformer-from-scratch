# -*- coding: utf-8 -*-
"""① 抽 LCCC 样本确认内容  ② 从小说桶里抽人物对话（“…”/「…」成对）做成问答对。"""
import json
import pathlib
import random
import re

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
NOVEL_ROOTS = [pathlib.Path("/root/autodl-tmp/corpus-v21/novel"),
               pathlib.Path("/root/autodl-tmp/corpus-v20/novel"),
               pathlib.Path("/root/autodl-tmp/corpus-v21/public_domain"),
               pathlib.Path("/root/autodl-tmp/corpus-v21/books_zh")]
OUT = pathlib.Path("/root/autodl-tmp/sft/novel_dialog.jsonl")
QUOTE = re.compile(r"[“「]([^“”「」]{3,60})[”」]")
CJK = re.compile(r"[\u4e00-\u9fff]")
rnd = random.Random(20261122)
tok = Tokenizer.from_file(TOK)

#: ① LCCC 抽样
lccc = pathlib.Path("/root/autodl-tmp/chat_multi/lccc.jsonl")
if lccc.exists():
    rows = [json.loads(x) for x in lccc.read_text(encoding="utf-8").splitlines()[:5] if x.strip()]
    print("LCCC 样例：")
    for r in rows[:3]:
        print("  Q:", str(r.get("prompt"))[:70].replace("\n", " / "))
        print("  A:", str(r.get("answer"))[:70])

#: ② 小说对话抽取
pairs, seen = [], set()
n_shard = 0
for root in NOVEL_ROOTS:
    if not root.is_dir():
        continue
    shards = [f for f in sorted(root.glob("*.bin")) if f.stat().st_size > 1 << 20]
    for sh in rnd.sample(shards, min(6, len(shards))):
        n_shard += 1
        a = np.memmap(sh, dtype=np.uint16, mode="r")
        for _ in range(3):
            n = min(len(a), 300_000)
            st = rnd.randrange(0, max(1, len(a) - n))
            txt = tok.decode([int(x) for x in a[st:st + n] if int(x) != 1])
            quotes = [q.strip() for q in QUOTE.findall(txt) if CJK.search(q)]
            for i in range(len(quotes) - 1):
                q, ans = quotes[i], quotes[i + 1]
                if q == ans or len(q) < 4 or len(ans) < 4:
                    continue
                k = q[:40] + ans[:40]
                if k in seen:
                    continue
                seen.add(k)
                pairs.append({"prompt": f"问：{q}\n答：", "answer": ans, "tag": "novel_dialog"})
print(f"扫了 {n_shard} 个分片 · 抽出 {len(pairs):,} 对小说对话")

OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pairs), encoding="utf-8")
print(f"→ {OUT}（{OUT.stat().st_size/1e6:.1f} MB）")
for r in pairs[:4]:
    print("  例:", r["prompt"].replace("\n", " / ")[:60], "→", r["answer"][:50])
