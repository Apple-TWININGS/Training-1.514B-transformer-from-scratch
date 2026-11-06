# -*- coding: utf-8 -*-
"""核对：cot_math / instr_seed / dialog 三个桶里到底有多少机器元数据、多少特殊标记。

不看「有没有掩码」（基座本来就该全算 loss），只看「是不是自然文本」。
"""
import json
import pathlib
import random
import re

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
TARGETS = ["qa_v2", "dialogue", "instr_seed", "cot_math", "math_numina"]
NBLOCK, BLOCK, SEED = 300, 512, 20261106

tk = Tokenizer.from_file(TOK)

#: 机器元数据标记（qa_v2 这类爬取型问答最可能带的字段）
META_KEYS = ["扩展字段", "源链接", "楼ID", "回复人", "回答人", "提问人", "用户ID",
             "回答ID", "问题ID", "赞同", "评论数", "关注者", "来源", "quora",
             "Question", "Answer", "permalink", "author", "upvote", "http://", "https://"]
META_RE = re.compile("|".join(re.escape(k) for k in META_KEYS))
URL_RE = re.compile(r"https?://\S+")
#: 特殊标记（模型可能学会直接吐出来）
SPECIAL = ["<|begin_of_thought|>", "<|end_of_thought|>", "<|begin_of_solution|>",
           "<|end_of_solution|>", "<|user|>", "<|assistant|>", "<|eos|>", "<|pad|>",
           "<|begin_of_sentence|>"]
JSONF = re.compile(r'"[^"\n]{1,40}"\s*:\s*')


def shards_of(prof):
    for root in (NEW, V20):
        d = root / prof
        if d.is_dir():
            ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > 1 << 20]
            if ss:
                return ss, str(root.name)
    return [], "?"


out = {}
for prof in TARGETS:
    ss, root = shards_of(prof)
    if not ss:
        print("### %-14s 找不到分片" % prof)
        continue
    rng = random.Random(SEED)
    nb = 0
    chars = 0
    meta_hit = url_chars = jsonf_chars = 0
    spec_count = {s: 0 for s in SPECIAL}
    meta_key_count = {k: 0 for k in META_KEYS}
    samples = []
    for _ in range(NBLOCK):
        sh = rng.choice(ss)
        n = sh.stat().st_size // 2
        if n <= BLOCK + 2:
            continue
        mm = np.memmap(sh, dtype=np.uint16, mode="r")
        off = rng.randrange(0, n - BLOCK - 1)
        ids = [int(t) for t in np.asarray(mm[off:off + BLOCK], dtype=np.int64)
               if t not in (0, 1)]
        if not ids:
            continue
        txt = tk.decode(ids)
        nb += 1
        chars += len(txt)
        if META_RE.search(txt):
            meta_hit += 1
        for k in META_KEYS:
            meta_key_count[k] += txt.count(k)
        for m in URL_RE.finditer(txt):
            url_chars += len(m.group(0))
        for m in JSONF.finditer(txt):
            jsonf_chars += len(m.group(0))
        for s in SPECIAL:
            spec_count[s] += txt.count(s)
        if len(samples) < 3:
            samples.append((sh.name, off, txt.replace("\n", " ⏎ ")[:300]))

    out[prof] = {
        "root": root, "分片数": len(ss), "抽样块": nb, "字符数": chars,
        "含元数据关键词的块占比": round(meta_hit / max(1, nb), 4),
        "URL 字符占比": round(url_chars / max(1, chars), 6),
        "JSON 键值字符占比": round(jsonf_chars / max(1, chars), 6),
        "特殊标记计数": {k: v for k, v in spec_count.items() if v},
        "元数据关键词计数": {k: v for k, v in meta_key_count.items() if v},
    }
    print("\n" + "=" * 72)
    print("### %-14s (%s · %d 片)" % (prof, root, len(ss)))
    d = out[prof]
    print("  抽样 %d 块 / %d 字符" % (nb, chars))
    print("  含元数据关键词的块  %.1f%%" % (100 * d["含元数据关键词的块占比"]))
    print("  URL 字符占比        %.3f%%" % (100 * d["URL 字符占比"]))
    print("  JSON 键值字符占比    %.3f%%" % (100 * d["JSON 键值字符占比"]))
    print("  特殊标记            %s" % (d["特殊标记计数"] or "无"))
    print("  元数据关键词        %s" % (d["元数据关键词计数"] or "无"))
    for nm, off, t in samples:
        print("   [%s @%d] %s" % (nm, off, t))

summary = {p: {k: v for k, v in d.items() if k != "样本"} for p, d in out.items()}
pathlib.Path("/root/_qa_meta_audit.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

print("\n\n=== 汇总 ===")
print("  %-14s %8s %8s %9s %9s" % ("profile", "块数", "含元数据%", "URL%", "JSON键值%"))
for p, d in out.items():
    print("  %-14s %8d %8.1f %9.3f %9.3f"
          % (p, d["抽样块"], 100 * d["含元数据关键词的块占比"],
             100 * d["URL 字符占比"], 100 * d["JSON 键值字符占比"]))
print("\n写出 /root/_qa_meta_audit.json")
