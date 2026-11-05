# -*- coding: utf-8 -*-
"""qa_v2 元数据剥离 v3：按实测的三种真实格式处理。

实测格式（见 _diag_qa_raw.py 输出）
----------------------------------
A. 主流：问答 + Python 字面量楼层列表（**单引号**，不是 JSON）
   问：<问题>
   答：[{'楼ID': '1', '回复': '<答案>', '扩展字段': '{"回复人": "...", "源链接": "https://..."}'}, ...]
   -> 用 ast.literal_eval 解析出每层 '回复'，只保留问答正文，楼ID/扩展字段整体丢弃

B. 包装型：年报 PDF 抽文（**错装进 qa_v2**，不是问答）
   [{"行号": 0, "是否重复": false, "md5": "...", "内容": "Author: .XBRL."}, ...]
   -> 整篇丢弃（年度报告已由 annual_report 桶覆盖）

C. 纯文本问答：`问：...\\n答：...` 已是干净自然语言 -> 只去 URL

验收（对清洗产物重跑 _verify_clean.py）
  URL 字符占比 < 0.1% · 元数据关键词块占比 < 2% · JSON 键值字符占比 < 0.2%

用法
  python _clean_qa_v2.py --dry --limit 3
  python _clean_qa_v2.py --workers 4
产物：/root/autodl-tmp/new4/qa_v2_clean/qa_v2c_NNNN.bin + state.json
"""
import argparse
import ast
import json
import pathlib
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
SRC = pathlib.Path("/root/autodl-tmp/corpus-v21/qa_v2")
DST = pathlib.Path("/root/autodl-tmp/new4/qa_v2_clean")
EOS, MIN_LEN = 1, 64
MIN_RATIO = 0.5

#: 格式判定
HAS_WRAP = re.compile(r'"行号"|"是否重复"|"md5"')
HAS_QUORA = re.compile(r"'楼ID'|\"楼ID\"")
HAS_EXT = re.compile(r"'扩展字段'|\"扩展字段\"|'源链接'|\"源链接\"")

#: 格式 A 的兜底抽取（literal_eval 失败时用）
REPLY_SQ = re.compile(r"'回复'\s*:\s*'((?:[^'\\]|\\.)*)'")
REPLY_DQ = re.compile(r'"回复"\s*:\s*"((?:[^"\\]|\\.)*)"')

URL_RE = re.compile(r'(?:https?|ftp)://[^\s<>"\'\\]+'
                    r'|(?<![\w.@/-])(?:www\.)?[A-Za-z0-9-]{2,}(?:\.[A-Za-z0-9-]{2,})*'
                    r'\.(?:com|cn|net|org|io|cc|me|tv|info|xyz|top|vip|club|site|online)'
                    r'(?:/[^\s<>"\'\\]*)?')
#: 清洗后仍出现就算失败（防止"清了没清干净"）
RESID = re.compile(r"'楼ID'|\"楼ID\"|'扩展字段'|\"扩展字段\"|'源链接'|\"源链接\"|"
                   r'"?回复人"?\s*:|"?引用ID"?\s*:|"行号"|"是否重复"|"md5"')
WS = re.compile(r'[ \t]{2,}')
BLANK = re.compile(r'\n{3,}')


def _unesc(s: str) -> str:
    return (s.replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r')
             .replace("\\'", "'").replace('\\"', '"').replace('\\\\', '\\'))


def _extract_replies(s: str) -> list:
    out = []
    for m in REPLY_SQ.finditer(s):
        out.append(_unesc(m.group(1)))
    if not out:
        for m in REPLY_DQ.finditer(s):
            out.append(_unesc(m.group(1)))
    return out


def _finish(s: str) -> str:
    s = URL_RE.sub(" ", s)
    s = WS.sub(" ", s)
    s = BLANK.sub("\n\n", s)
    return s.strip()


def clean_doc(text: str):
    """返回 (清洗后文本 or None, 格式标签, 丢弃原因, 正文源长度 chars)。

    注意「正文源长度」：
      格式 A 只算抽取出的问答正文（不含 楼ID/扩展字段 这些本来就要删的东西），
      格式 C 就是原文长度。MIN_RATIO 拿它做分母，否则短答案会被外层元数据淹没。
    """
    #: B：年报 PDF 包装 -> 整篇丢
    if HAS_WRAP.search(text) and '"内容"' in text:
        return None, "B", "pdf-wrap", 0

    #: A：问答 + 楼层列表
    if HAS_QUORA.search(text) or HAS_EXT.search(text):
        head, sep, tail = text.partition("答：")
        replies = []
        try:
            obj = ast.literal_eval(tail.strip())
            if isinstance(obj, list):
                for it in obj:
                    if isinstance(it, dict) and isinstance(it.get("回复"), str):
                        replies.append(it["回复"])
        except Exception:
            replies = _extract_replies(tail)
        if not replies:
            replies = _extract_replies(text)
        if not replies:
            return None, "A", "no-reply", 0
        body = (head + sep).strip() if sep else ""
        src = body + "\n" + "\n\n".join(replies)
        return _finish(src), "A", None, len(src)

    #: C：已是自然语言
    return _finish(text), "C", None, len(text)


def process_shard(args):
    idx, path, outdir, dry = args
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    arr = np.asarray(np.memmap(path, dtype=np.uint16, mode="r"), dtype=np.int64)
    ends = np.flatnonzero(arr == EOS)
    bounds, start = [], 0
    for e in ends:
        if e > start:
            bounds.append((start, int(e)))
        start = e + 1
    del ends

    pieces = []
    n_in = tok_in = tok_out = 0
    d_short = d_ratio = d_pdf = d_noreply = d_resid = 0
    fmt = {"A": 0, "B": 0, "C": 0}
    samples = []
    for a0, a1 in bounds:
        d = arr[a0:a1]
        n_in += 1
        if len(d) < MIN_LEN:
            d_short += 1
            continue
        tok_in += len(d)
        s, tag, why, pre_len = clean_doc(tk.decode([int(t) for t in d]))
        fmt[tag] += 1
        if s is None:
            if why == "pdf-wrap":
                d_pdf += 1
            else:
                d_noreply += 1
            continue
        if RESID.search(s):
            d_resid += 1
            continue
        ids = tk.encode(s).ids
        if len(ids) < MIN_LEN:
            d_short += 1
            continue
        if pre_len and len(s) < MIN_RATIO * pre_len:
            d_ratio += 1
            continue
        pieces.append(np.asarray(ids, dtype=np.uint16))
        pieces.append(np.asarray([EOS], dtype=np.uint16))
        if len(samples) < 2:
            samples.append(s.replace("\n", " ⏎ ")[:200])
    del arr

    flat = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.uint16)
    tok_out = int((flat != EOS).sum())
    out = None
    if not dry:
        outdir.mkdir(parents=True, exist_ok=True)
        out = outdir / ("qa_v2c_%04d.bin" % idx)
        flat.tofile(out)
    return {"idx": idx, "src": path.name, "docs_in": n_in,
            "docs_out": len(pieces) // 2, "tok_in": tok_in, "tok_out": tok_out,
            "d_short": d_short, "d_ratio": d_ratio, "d_pdf": d_pdf,
            "d_noreply": d_noreply, "d_resid": d_resid, "fmt": fmt,
            "out": out.name if out else None, "samples": samples}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    shards = [b for b in sorted(SRC.glob("*.bin")) if b.stat().st_size > 1 << 20]
    if a.limit:
        shards = shards[: a.limit]
    print("分片 %d 个 · 目标 %s · workers %d%s"
          % (len(shards), DST, a.workers, " · DRY" if a.dry else ""), flush=True)

    t0 = time.time()
    tasks = [(i, sh, DST, a.dry) for i, sh in enumerate(shards, 1)]
    recs = []
    if a.workers <= 1:
        for t in tasks:
            r = process_shard(t)
            recs.append(r)
            print("  [%2d] %-30s 篇 %7d->%7d token %.1fM->%.1fM %s"
                  % (r["idx"], r["src"][:30], r["docs_in"], r["docs_out"],
                     r["tok_in"] / 1e6, r["tok_out"] / 1e6, r["fmt"]), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(process_shard, t) for t in tasks]
            for f in as_completed(futs):
                r = f.result()
                recs.append(r)
                print("  [%2d] %-30s 篇 %7d->%7d token %.1fM->%.1fM"
                      % (r["idx"], r["src"][:30], r["docs_in"], r["docs_out"],
                         r["tok_in"] / 1e6, r["tok_out"] / 1e6), flush=True)
    recs.sort(key=lambda r: r["idx"])

    tin = sum(r["tok_in"] for r in recs)
    tout = sum(r["tok_out"] for r in recs)
    din = sum(r["docs_in"] for r in recs)
    dout = sum(r["docs_out"] for r in recs)
    fm = {"A": 0, "B": 0, "C": 0}
    for r in recs:
        for k in fm:
            fm[k] += r["fmt"][k]
    print("\n合计：篇 %d -> %d（%.1f%%）· token %.2fM -> %.2fM（掉 %.1f%%）"
          % (din, dout, 100 * dout / max(1, din), tin / 1e6, tout / 1e6,
             100 * (1 - tout / max(1, tin))))
    print("格式：%s" % fm)
    print("丢弃：过短 %d · 比例不足 %d · 年报PDF %d · 无回复 %d · 仍有残留 %d"
          % (sum(r["d_short"] for r in recs), sum(r["d_ratio"] for r in recs),
             sum(r["d_pdf"] for r in recs), sum(r["d_noreply"] for r in recs),
             sum(r["d_resid"] for r in recs)))
    print("用时 %.1f 分钟" % ((time.time() - t0) / 60))

    if not a.dry:
        st = {"src": str(SRC), "dst": str(DST), "docs_in": din, "docs_out": dout,
              "tok_in": tin, "tok_out": tout, "fmt": fm,
              "rules": {"parse_python_literal": True, "drop_pdf_wrap": True,
                        "drop_url": True, "min_ratio": MIN_RATIO, "min_len": MIN_LEN},
              "shards": recs}
        (DST / "state.json").write_text(json.dumps(st, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
        print("写出 state.json")
    for r in recs[:3]:
        print("\n[%s] 样本：" % r["src"])
        for s in r["samples"]:
            print("   ", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
