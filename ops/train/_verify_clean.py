# -*- coding: utf-8 -*-
"""对清洗后的目录跑验收：URL / 元数据关键词 / JSON 键值 三项 + 可采量 + 人工抽检。

阈值（用户给定）
  URL 字符占比        < 0.1%
  元数据关键词块占比   < 2%
  JSON 键值字符占比    < 0.2%

用法
  python _verify_clean.py                       # 默认验 /root/autodl-tmp/new4/qa_v2_clean
  python _verify_clean.py --dir <path>
  python _verify_clean.py --before              # 打印清洗前（corpus-v21/qa_v2）对照
"""
import argparse
import pathlib
import random
import re

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
CLEAN = pathlib.Path("/root/autodl-tmp/new4/qa_v2_clean")
RAW = pathlib.Path("/root/autodl-tmp/corpus-v21/qa_v2")
NBLOCK, BLOCK, SEED = 300, 512, 20261106

META_KEYS = ["扩展字段", "源链接", "楼ID", "回复人", "回答人", "提问人", "用户ID",
             "回答ID", "问题ID", "行号", "md5", "是否重复", "是否跨文件重复",
             "quora", "permalink", "upvote"]
META_RE = re.compile("|".join(re.escape(k) for k in META_KEYS))
URL_RE = re.compile(r"https?://\S+")
JSONF = re.compile(r'"[^"\n]{1,40}"\s*:\s*')

TH = {"URL 字符占比": 0.001, "元数据关键词块占比": 0.02, "JSON 键值字符占比": 0.002}


def audit(d: pathlib.Path, label: str):
    ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > 1 << 20]
    if not ss:
        print("### %s：没有分片（%s）" % (label, d))
        return None
    tk = Tokenizer.from_file(TOK)
    rng = random.Random(SEED)
    nb = chars = meta_hit = url_chars = jsonf_chars = tok = 0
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
        tok += len(ids)
        if META_RE.search(txt):
            meta_hit += 1
        url_chars += sum(len(m.group(0)) for m in URL_RE.finditer(txt))
        jsonf_chars += sum(len(m.group(0)) for m in JSONF.finditer(txt))
        if len(samples) < 12:
            samples.append((sh.name, off, txt.replace("\n", " ⏎ ")[:260]))
    r = {
        "目录": str(d), "分片": len(ss), "抽样块": nb,
        "URL 字符占比": url_chars / max(1, chars),
        "元数据关键词块占比": meta_hit / max(1, nb),
        "JSON 键值字符占比": jsonf_chars / max(1, chars),
        "总字节": sum(b.stat().st_size for b in ss),
        "可采 token(估)": sum(b.stat().st_size for b in ss) // 2,
    }
    print("\n" + "=" * 74)
    print("### %s  (%s)" % (label, d))
    print("  分片 %d · 抽样 %d 块 / %d token / %d 字符" % (len(ss), nb, tok, chars))
    for k in TH:
        v = r[k]
        flag = "✅" if v < TH[k] else "❌"
        print("  %-20s %8.3f%%   验收线 < %.1f%%  %s"
              % (k, 100 * v, 100 * TH[k], flag))
    print("  体积 %.2f GB · 可采 token ≈ %.2fB" % (r["总字节"] / 1e9, r["可采 token(估)"] / 1e9))
    return r, samples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(CLEAN))
    ap.add_argument("--before", action="store_true")
    a = ap.parse_args()

    res = audit(pathlib.Path(a.dir), "清洗后")
    if res is None:
        return 1
    r, samples = res
    ok = all(r[k] < TH[k] for k in TH)
    print("\n  ⇒ 三项%s" % ("全部达标 ✅" if ok else "有未达标项 ❌"))

    if a.before:
        audit(RAW, "清洗前（对照）")

    print("\n=== 人工抽检 12 条 ===")
    for nm, off, t in samples:
        print("  [%s @%d] %s" % (nm, off, t))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
