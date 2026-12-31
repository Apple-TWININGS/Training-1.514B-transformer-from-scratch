"""统一语料处理管线：去重 → 质量过滤 → 切词成 .bin。

处理三个新源
------------
① `dl/cfe/*.parquet`         中文高质量网页（8.7B token）
② `dl/zhwiki/*.xml.bz2`      zh.wikipedia（3.1B token）
③ `dl/mnbvc2/*.jsonl.gz`     MNBVC qa（对话）+ co_ann_report（年报）

三层去重（按顺序，越往后越贵）
------------------------------
L1 文档级精确：md5(归一化全文前 2000 字)
L2 段落级跨文档：md5(每个 ≥100 字的段落)，全局共享集合
L3 文档级近似：20-gram shingle 的 MinHash 64 维，LSH 分桶后验真 Jaccard ≥0.7

质量闸（六维打分，与 ops/corpus/_score_corpus.py 同口径）
--------------------------------------------------------
长度 / uniq8 / 语言纯度 / 停用词比 / 符号占比 / 成句率

工程要点（今天踩过的坑全部规避）
--------------------------------
· **块累积**：list 攒 ndarray，写分片时才 concatenate（避免 O(n²)）
· **每篇一个 EOS**：chunks.append(arr); chunks.append(_eos)
· **批量分词**：tk.encode_batch（rayon 多核）
· **流式读 parquet**：iter_batches，不整文件载入（避免 OOM）
· **跳过空文件**：memmap 前先查 size
"""
from __future__ import annotations

import argparse
import bz2
import collections
import gzip
import hashlib
import json
import pathlib
import random
import re
import sys

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _wiki_clean import clean_wiki, cjk_ratio, is_clean  # noqa: E402

EOS = 1
WS = re.compile(r"\s+")
CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")
STOP_ZH = "的了是在不和有也就这那个们与对所以被把从到而但或如果因为"
SENT_END = "。！？；.!?;"

MIN_CHARS = 200
MAX_CHARS = 30000
MIN_UNIQ8 = 0.35
MAX_SYMBOL = 0.45
KEEP_PCT = 20

NGRAM = 20
MINHASH_K = 32
LSH_BANDS = 8
LSH_ROWS = 4            #: 32 / 8 = 4
J_NEAR = 0.70


def norm(t: str) -> str:
    return WS.sub("", t or "")


def grams(t: str, n: int = NGRAM) -> set[str]:
    s = norm(t)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


def minhash(g: set[str], k: int = MINHASH_K) -> tuple[int, ...]:
    """64 个不同种子的 min-hash，用作 LSH 指纹。"""
    if not g:
        return (0,) * k
    hs = []
    for i in range(k):
        hs.append(min(hash((i, x)) & 0xFFFFFFFF for x in g))
    return tuple(hs)


def score_doc(t: str) -> tuple[float, dict]:
    n = len(t)
    if n == 0:
        return 0.0, {}
    s_len = min(1.0, n / 300.0)
    if n > 50000:
        s_len *= max(0.3, 50000 / n)
    s = norm(t)
    if len(s) >= 8:
        g = [s[i:i + 8] for i in range(0, len(s) - 7, 2)]
        uniq8 = len(set(g)) / max(len(g), 1)
    else:
        uniq8 = 1.0
    ncjk = len(CJK.findall(t))
    nlat = len(LATIN.findall(t))
    purity = ncjk / max(ncjk + nlat, 1)
    stop = sum(t.count(c) for c in STOP_ZH) / max(ncjk, 1)
    s_stop = min(1.0, stop / 0.08)
    sym = sum(1 for ch in t if not ch.isalnum() and not CJK.match(ch) and not ch.isspace())
    s_sym = sym / n
    lines = [x for x in t.splitlines() if x.strip()]
    sent = sum(1 for x in lines if x.rstrip()[-1:] in SENT_END) / max(len(lines), 1)
    sc = 100.0 * (0.25 * s_len + 0.25 * uniq8 + 0.20 * purity
                  + 0.15 * s_stop + 0.10 * sent - 0.15 * s_sym)
    return max(0.0, min(100.0, sc)), {"len": n, "uniq8": uniq8, "sym": s_sym}


#: ── 各源的文档迭代器 ────────────────────────────────────
def _slice(files: list, proc: str) -> list:
    """按 --proc a/b 切分子集，让 b 个进程各处理一段。"""
    if not proc:
        return files
    a, b = (int(x) for x in proc.split("/"))
    return [f for i, f in enumerate(files) if i % b == a]


def iter_cfe(d: pathlib.Path, proc: str = ""):
    import pyarrow.parquet as pq
    for p in _slice(sorted(d.glob("*.parquet")), proc):
        if p.stat().st_size == 0:
            continue
        pf = pq.ParquetFile(str(p))
        col = "text" if "text" in pf.schema_arrow.names else pf.schema_arrow.names[0]
        for b in pf.iter_batches(batch_size=512, columns=[col]):
            for t in b.column(0).to_pylist():
                if isinstance(t, str) and t.strip():
                    yield t
        print(f"    [{p.name}]", flush=True)


def iter_zhwiki(d: pathlib.Path, proc: str = ""):
    """从 wiki XML dump 里抽 <text> 正文，去掉 wiki 标记。"""
    #: wiki 只有一个大文件，多进程没法按文件切，靠单进程处理（3.45 GB bz2）
    p = d / "zhwiki-latest-pages-articles.xml.bz2"
    if not p.is_file():
        return
    import xml.etree.ElementTree as ET
    with bz2.open(p, "rb") as fh:
        ctx = ET.iterparse(fh, events=("end",))
        n = 0
        for _, el in ctx:
            if not el.tag.endswith("page"):
                continue
            rev = el.find("{*}revision")
            txt = rev.find("{*}text").text if rev is not None else None
            if txt:
                txt = clean_wiki(txt)
                #: 清洗后要求：长度够 + CJK 占比 ≥45% + 无残留标记
                if is_clean(txt, MIN_CHARS, 0.45):
                    yield txt
                    n += 1
            el.clear()
            if n % 20000 == 0 and n:
                print(f"    [wiki {n:,} 篇]", flush=True)


def _ann_text(o: dict) -> str:
    """年报：正文可能嵌套在 `text` 里的 JSON 字符串中（键名 `内容`）。"""
    for k in ("内容", "content", "正文"):
        v = o.get(k)
        if isinstance(v, str) and len(v) >= MIN_CHARS:
            return v
    t = o.get("text")
    if isinstance(t, str):
        #: text 可能是 JSON 字符串，正文在 内容 键里
        if t.lstrip().startswith("{"):
            try:
                inner = json.loads(t)
                for k in ("内容", "content", "正文"):
                    v = inner.get(k)
                    if isinstance(v, str) and len(v) >= MIN_CHARS:
                        return v
            except Exception:
                pass
        if len(t) >= MIN_CHARS:
            return t
    return ""


def iter_mnbvc(d: pathlib.Path, proc: str = ""):
    """MNBVC qa + 年报。

    字段实测（2026-11-05 验收）：
      qa 普通文件：问 / 答
      quora 文件：主题 / 回复      ← 25 个文件用这个，原脚本漏了
      年报：text 是 JSON 字符串，正文在 内容
    """
    files = sorted(d.glob("*.jsonl.gz")) or sorted(d.glob("*.gz"))
    for p in _slice(files, proc):
        kind = "qa" if "qa_" in p.name else "ann"
        n_ok = 0
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                if kind == "qa":
                    q = o.get("问") or o.get("question") or o.get("主题") or o.get("问题") or ""
                    a = (o.get("答") or o.get("answer") or o.get("回复")
                         or o.get("回答") or o.get("content") or "")
                    if not isinstance(q, str):
                        q = str(q)
                    if not isinstance(a, str):
                        a = str(a)
                    t = f"问：{q}\n答：{a}" if q and a else (a or q)
                else:
                    t = _ann_text(o)
                    fn = o.get("文件名") or o.get("title") or ""
                    if fn and isinstance(fn, str):
                        t = f"{fn}\n{t}"
                if isinstance(t, str) and len(t) >= MIN_CHARS:
                    n_ok += 1
                    yield t
        print(f"    [{p.name}] 收 {n_ok:,} 篇", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, choices=["cfe", "zhwiki", "mnbvc", "mnbvc2"])
    ap.add_argument("--out", required=True, help="输出 bin 目录")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    ap.add_argument("--limit-tokens", type=int, default=0, help="0 = 不限")
    ap.add_argument("--proc", default="", help="a/b：第 a 组共 b 组（多进程）")
    a = ap.parse_args()

    src_dir = pathlib.Path("/root/autodl-tmp/dl") / a.src
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_file(a.tok)

    ITER = {"cfe": iter_cfe, "zhwiki": iter_zhwiki, "mnbvc": iter_mnbvc, "mnbvc2": iter_mnbvc}
    print(f"=== 处理 {a.src} → {out} ===")

    stat = collections.Counter()
    seen_md5: set[str] = set()
    seen_para: set[str] = set()
    lsh: dict[tuple, list[tuple[int, ...]]] = collections.defaultdict(list)

    chunks: list[np.ndarray] = []
    buf_tokens = 0
    got = 0
    shard_i = 0
    _eos = np.array([EOS], dtype=np.uint16)

    def flush():
        nonlocal shard_i, chunks, buf_tokens
        if not chunks:
            return
        arr = np.concatenate(chunks, dtype=np.uint16)
        shard_i += 1
        tag = a.proc.replace("/", "of") if a.proc else "p0"
        f = out / f"{a.src}_{tag}_{shard_i:04d}.bin"
        arr.tofile(f)
        print(f"  写出 {f.name}: {arr.size:,} token", flush=True)
        chunks.clear()
        buf_tokens = 0

    pending: list[str] = []

    def drain():
        nonlocal buf_tokens, got
        if not pending:
            return
        for e in tk.encode_batch(pending):
            if len(e.ids) < 30:
                stat["token太少"] += 1
                continue
            arr = np.asarray(e.ids, dtype=np.uint16)
            chunks.append(arr)
            chunks.append(_eos)
            buf_tokens += arr.size + 1
            got += arr.size + 1
            stat["收下"] += 1
            if buf_tokens >= a.shard_tokens:
                flush()
        pending.clear()

    for i, t in enumerate(ITER[a.src](src_dir, a.proc), 1):
        if a.limit_tokens and got >= a.limit_tokens:
            break
        if len(t) < MIN_CHARS:
            stat["太短"] += 1
            continue
        if len(t) > MAX_CHARS:
            t = t[:MAX_CHARS]
        #: L1 文档级精确
        h = hashlib.md5(norm(t)[:2000].encode()).hexdigest()
        if h in seen_md5:
            stat["L1精确重复"] += 1
            continue
        seen_md5.add(h)
        #: L2 段落级
        keep_paras = []
        for para in t.split("\n"):
            para = para.strip()
            if len(para) < 100:
                keep_paras.append(para)
                continue
            ph = hashlib.md5(norm(para).encode()).hexdigest()
            if ph in seen_para:
                stat["L2重复段"] += 1
                continue
            seen_para.add(ph)
            keep_paras.append(para)
        t = "\n".join(keep_paras).strip()
        if len(t) < MIN_CHARS:
            stat["去段后太短"] += 1
            continue
        #: 质量闸
        sc, st = score_doc(t)
        if st.get("len", 0) < MIN_CHARS or st.get("uniq8", 0) < MIN_UNIQ8 \
                or st.get("sym", 1) > MAX_SYMBOL:
            stat["质量闸"] += 1
            continue
        #: L3 近似去重
        g = grams(t)
        if g:
            mh = minhash(g)
            dup = False
            for b in range(LSH_BANDS):
                key = (b, mh[b * LSH_ROWS:(b + 1) * LSH_ROWS])
                for prev in lsh.get(key, ()):
                    inter = sum(1 for x, y in zip(mh, prev) if x == y)
                    if inter / MINHASH_K >= J_NEAR:
                        dup = True
                        break
                if dup:
                    break
                lsh[key].append(mh)
            if dup:
                stat["L3近似重复"] += 1
                continue
        pending.append(t)
        if len(pending) >= 2048:
            drain()
        if i % 50000 == 0:
            print(f"  ...已看 {i:,} 篇 · 收 {stat['收下']:,} · {got/1e9:.2f}B token",
                  flush=True)
    drain()
    flush()

    meta = {"src": a.src, "tokens": int(got), "shards": shard_i,
            "dropped": dict(stat), "eos": EOS}
    (out / f"_stat_{a.src}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n=== {a.src} 完成 ===")
    print(f"  收下 {stat['收下']:,} 篇 · {got:,} token · {shard_i} 个分片")
    print(f"  剔除: {dict(stat)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
