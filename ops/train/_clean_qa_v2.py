# -*- coding: utf-8 -*-
"""qa_v2 元数据剥离：逐分片 decode -> 清洗 -> encode -> 写新 bin。

清洗规则（与 docs/对话与推理桶审计_20261106.md 一致）
  1. 删掉这些 JSON 字段整体（含键名与值）：扩展字段 / 回复时间 / 引用ID /
     源链接 / 楼ID / 回复人 / 回答人 / 提问人 / 用户ID / 回答ID / 问题ID
  2. 全文去除 http(s) URL
  3. 反转义 \\" -> "
  4. 清洗后 token 不足原文一半的篇丢弃（本来就是元数据墙）
  5. 清洗后不足 64 token 的篇丢弃（与采样器 `lengths >= 64` 保持一致）

用法
  python _clean_qa_v2.py --dry --shards 2      # 只看统计与前若干片段
  python _clean_qa_v2.py --limit 1             # 只跑 1 个分片（验证）
  python _clean_qa_v2.py                       # 全量
产物
  /root/autodl-tmp/new4/qa_v2_clean/qa_v2c_XXXX.bin
  /root/autodl-tmp/new4/qa_v2_clean/state.json
"""
import argparse
import json
import pathlib
import re
import time

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
SRC = pathlib.Path("/root/autodl-tmp/corpus-v21/qa_v2")
DST = pathlib.Path("/root/autodl-tmp/new4/qa_v2_clean")
EOS = 1
MIN_LEN = 64

#: 要整体删掉的字段（键 + 值），兼容原文里的转义引号
FIELDS = ("扩展字段", "回复时间", "引用ID", "源链接", "楼ID", "回复人",
          "回答人", "提问人", "用户ID", "回答ID", "问题ID")
KV_RE = re.compile(
    r'\\?"(?:' + "|".join(map(re.escape, FIELDS)) + r')\\?"\s*:\s*'
    r'(?:\\?"(?:[^"\\]|\\.)*\\?"|\d+)'
)
URL_RE = re.compile(r"https?://[^\s<>\"'\\]+")
ESC_RE = re.compile(r'\\"')
WS_RE = re.compile(r"[ \t]{2,}")
BLANK_RE = re.compile(r"\n{3,}")


def clean(text: str) -> str:
    s = KV_RE.sub(" ", text)
    s = URL_RE.sub(" ", s)
    s = ESC_RE.sub('"', s)
    s = WS_RE.sub(" ", s)
    s = BLANK_RE.sub("\n\n", s)
    return s.strip()


def split_docs(arr: np.ndarray) -> list:
    """按 EOS=1 切篇（与采样器一致：ends 是 EOS 位置，末段无 EOS 则丢弃）。"""
    ends = np.flatnonzero(arr == EOS)
    out, start = [], 0
    for e in ends:
        if e > start:
            out.append(arr[start:e])
        start = e + 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个分片")
    ap.add_argument("--dry", action="store_true", help="不写盘，只统计 + 打样本")
    a = ap.parse_args()

    tk = Tokenizer.from_file(TOK)
    if not a.dry:
        DST.mkdir(parents=True, exist_ok=True)

    shards = [b for b in sorted(SRC.glob("*.bin")) if b.stat().st_size > 1 << 20]
    if a.limit:
        shards = shards[: a.limit]
    print("待处理分片 %d 个 · 目标目录 %s" % (len(shards), DST), flush=True)

    tot_docs = out_docs = 0
    tot_tok = out_tok = 0
    dropped_frac = dropped_short = 0
    t0 = time.time()
    state = {"src": str(SRC), "dst": str(DST), "shards": [], "rules": {
        "drop_fields": list(FIELDS), "drop_url": True, "unescape": True,
        "min_keep_ratio": 0.5, "min_len": MIN_LEN}}

    for k, sh in enumerate(shards, 1):
        arr = np.asarray(np.memmap(sh, dtype=np.uint16, mode="r"), dtype=np.int64)
        docs = split_docs(arr)
        del arr
        pieces = []
        n_in = len(docs)
        tok_in = sum(len(d) for d in docs)
        d_frac = d_short = 0
        for d in docs:
            if len(d) < MIN_LEN:
                d_short += 1
                continue
            txt = tk.decode([int(t) for t in d])
            s = clean(txt)
            if not s:
                d_frac += 1
                continue
            ids = tk.encode(s).ids
            if len(ids) < MIN_LEN:
                d_short += 1
                continue
            if len(ids) < 0.5 * len(d):
                d_frac += 1
                continue
            pieces.append(np.asarray(ids, dtype=np.uint16))
            pieces.append(np.asarray([EOS], dtype=np.uint16))

        if pieces:
            flat = np.concatenate(pieces)
        else:
            flat = np.zeros(0, dtype=np.uint16)

        tot_docs += n_in
        out_docs += len(pieces) // 2
        tot_tok += tok_in
        out_tok += int((flat != EOS).sum())
        dropped_frac += d_frac
        dropped_short += d_short

        rec = {"src": sh.name, "docs_in": n_in, "docs_out": len(pieces) // 2,
               "tok_in": tok_in, "tok_out": int((flat != EOS).sum()),
               "dropped_frac": d_frac, "dropped_short": d_short}
        state["shards"].append(rec)

        if not a.dry:
            out = DST / ("qa_v2c_%04d.bin" % k)
            flat.tofile(out)
            rec["out"] = out.name
        print("  [%2d/%2d] %-34s 篇 %7d -> %7d · token %.1fM -> %.1fM"
              % (k, len(shards), sh.name[:34], n_in, rec["docs_out"],
                 tok_in / 1e6, rec["tok_out"] / 1e6), flush=True)

        if a.dry and k <= 2:
            for d in docs[:3]:
                t = clean(tk.decode([int(x) for x in d]))
                print("     清洗后样本：%s" % t.replace("\n", " ⏎ ")[:240])

    state.update({"docs_in": tot_docs, "docs_out": out_docs,
                  "tok_in": tot_tok, "tok_out": out_tok,
                  "drop_ratio": 1 - out_tok / max(1, tot_tok),
                  "elapsed_s": round(time.time() - t0, 1)})
    print("\n合计：篇 %d -> %d（%.1f%%）· token %.2fM -> %.2fM（掉 %.1f%%）· 用时 %.1f 分钟"
          % (tot_docs, out_docs, 100 * out_docs / max(1, tot_docs),
             tot_tok / 1e6, out_tok / 1e6, 100 * (1 - out_tok / max(1, tot_tok)),
             (time.time() - t0) / 60))
    if not a.dry:
        (DST / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
        print("写出 state.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
