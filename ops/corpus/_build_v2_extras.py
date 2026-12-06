# -*- coding: utf-8 -*-
"""构建 extras 语料桶（百科 / 共情 / 文言风格）。

规则（2026-12-03 用户确认）：
  - 知乎（情感/心理/成功学/鸡汤）只进 empathy 桶，加事实密度过滤；不进知识桶；
  - Wikisource 文言/半文言单独 style 桶，≤ extras 总 token 10%（50M/500M）；
  - 与旧语料/新 10B 的 10-gram 重叠 >10% 的 doc/chunk 丢弃；
  - 去 wiki 标记/引用/模板/URL/广告/公众号/SEO；chunk ≥200 字；CJK 过滤。

输入 : /root/autodl-tmp/extras/{wikipedia_zh,wikisource_zh,zhihu_kol}
输出 : /root/autodl-tmp/corpus-v2-buckets/extras/{bucket}/*.bin + manifest.json
"""
from __future__ import annotations

import glob
import hashlib
import re
import sys
from multiprocessing import Pool

import numpy as np
from tokenizers import Tokenizer

ROOT = "/root/autodl-tmp"
EXTRA = ROOT + "/extras"
OUT = ROOT + "/corpus-v2-buckets/extras"
TOK_PATH = ROOT + "/tokenizer65k/tokenizer.json"
OLD_CORPUS = ROOT + "/corpus-v21"
NEW_CORPUS = ROOT + "/ladder_10b_final"
EOS = 1
NG = 10
CAPS = {
    "extra_knowledge": 300_000_000,
    "extra_empathy": 150_000_000,
    "extra_style": 50_000_000,
}
SHARD_TOKENS = 200_000_000
CHUNK_CHARS = 2000

CJK = re.compile(r"[\u4e00-\u9fff]")
CLASSICAL = re.compile(r"[之乎者也矣焉曰其乃尔吾汝]")
JUNK = re.compile(
    r"(点击|官网|责任编辑|搜狐|新浪|腾讯|网易|凤凰|扫码|关注公众号|原标题|本文来自|版权声明|"
    r"免责声明|广告|推广|爆料|投稿|未经授权|转载请注明|ICP备|公网安备|微信公众号|微信号|"
    r"来源：|编辑：|作者：|阅读：|评论)\s*[:：]?")
URL = re.compile(r"(https?://\S+|www\.\S+|\S+@\S+\.\S+)")
FACT = re.compile(r"(\d+%?|《[^》]{1,40}》|[A-Za-z]{3,})")
REF = re.compile(r"<ref[^>]*?/>|<ref[^>]*?>.*?</ref>|<!--.*?-->", re.S)
TPL = re.compile(r"\{\{[^{}]*\}\}")
LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]")
EXT = re.compile(r"\[https?://[^\s\]]+\s*([^\]]*)\]")
TAG = re.compile(r"<[^>]+>")
HEAD = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.M)

BASE = 1000003
MOD = 1 << 64
POW = np.array([pow(BASE, k, MOD) for k in range(NG)], dtype=np.uint64)
_TOK: Tokenizer | None = None
_SIG: np.ndarray | None = None


def log(*a):
    print(*a, flush=True)


def shingles(a: np.ndarray) -> np.ndarray:
    m = a.size - NG + 1
    if m <= 0:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    for k in range(NG):
        h += a[k:k + m].astype(np.uint64) * POW[k]
    return h


def sample_profile(root: str, prof: str, want: int) -> np.ndarray:
    fs = sorted(glob.glob(root + "/" + prof + "/*.bin"))
    parts, got = [], 0
    for f in fs:
        if got >= want:
            break
        try:
            a = np.fromfile(f, dtype=np.uint16, count=int(want - got))
        except OSError:
            continue
        parts.append(a)
        got += a.size
    return np.concatenate(parts) if parts else np.empty(0, np.uint16)


def build_signature() -> np.ndarray:
    import os
    arrs = []
    profs = [p for p in sorted(os.listdir(OLD_CORPUS))
             if os.path.isdir(os.path.join(OLD_CORPUS, p)) and not p.startswith(".")]
    sizes = {}
    for p in profs:
        fs = [f for f in glob.glob(os.path.join(OLD_CORPUS, p, "*.bin")) if os.path.isfile(f)]
        try:
            sizes[p] = sum(os.path.getsize(f) // 2 for f in fs)
        except OSError:
            sizes[p] = 0
    total = sum(sizes.values()) or 1
    for p, sz in sizes.items():
        if sz <= 0:
            continue
        a = sample_profile(OLD_CORPUS, p, int(40e6 * sz / total))
        if a.size > NG:
            arrs.append(shingles(a))
    nf = 0
    for f in sorted(glob.glob(NEW_CORPUS + "/*.bin")):
        if nf >= 2:
            break
        try:
            a = np.fromfile(f, dtype=np.uint16, count=10_000_000)
        except OSError:
            continue
        arrs.append(shingles(a))
        nf += 1
    return np.unique(np.concatenate(arrs) if arrs else np.empty(0, np.uint64))


def clean_noise(text: str) -> str:
    t = REF.sub("", text or "")
    t = TPL.sub("", t)
    t = TPL.sub("", t)
    t = HEAD.sub(r"\1", t)
    t = LINK.sub(r"\1", t)
    t = EXT.sub(r"\1", t)
    t = TAG.sub("", t).replace("'''", "").replace("''", "")
    t = URL.sub("", t)
    t = JUNK.sub("", t)
    t = t.replace("\u3000", " ").replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def cjk_ratio(t: str) -> float:
    return len(CJK.findall(t)) / max(1, len(t))


def fact_density(t: str) -> float:
    return len(FACT.findall(t)) / max(1, len(t)) * 100


def classical_ratio(t: str) -> float:
    return len(CLASSICAL.findall(t)) / max(1, len(CJK.findall(t)))


def chunk_text(t: str) -> list[str]:
    if len(t) <= CHUNK_CHARS:
        return [t] if len(t) >= 200 else []
    out, buf = [], ""
    for piece in re.split(r"(?<=[。！？!?\n])", t):
        if len(buf) + len(piece) > CHUNK_CHARS and buf:
            out.append(buf)
            buf = ""
        buf += piece
    if buf:
        out.append(buf)
    return [x.strip() for x in out if len(x.strip()) >= 200]


def accept(bucket: str, t: str) -> bool:
    n = len(t)
    if n < 200 or n > 6000:
        return False
    if cjk_ratio(t) < 0.45:
        return False
    if bucket == "extra_empathy" and fact_density(t) < 0.8:
        return False
    return True


def overlap_frac(ids: list[int]) -> float:
    if _SIG is None or _SIG.size == 0 or len(ids) < NG + 10:
        return 0.0
    h = shingles(np.asarray(ids, dtype=np.uint16))
    if h.size == 0:
        return 0.0
    pos = np.searchsorted(_SIG, h)
    pos[pos >= _SIG.size] = _SIG.size - 1
    return int(np.count_nonzero(_SIG[pos] == h)) / h.size


def proc_doc(job: tuple[str, str | None]) -> list[tuple[str, list[int], bytes]]:
    bucket, raw = job
    if raw is None:
        return []
    res = []
    for ch in chunk_text(clean_noise(raw)):
        if not accept(bucket, ch):
            continue
        ids = _TOK.encode(ch).ids
        if len(ids) < 60:
            continue
        if overlap_frac(ids) > 0.10:
            continue
        res.append((bucket, ids, hashlib.blake2b(ch.encode("utf-8"), digest_size=8).digest()))
    return res


# ---------------------------------------------------------------- 数据源（流式）
def iter_wikipedia():
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(EXTRA + "/wikipedia_zh/**/*.parquet", recursive=True)):
        pf = pq.ParquetFile(f)
        cols = [c for c in ("title", "text") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=1000, columns=cols):
            for row in batch.to_pylist():
                text = (row.get("title") or "") + "\n" + (row.get("text") or "")
                yield "extra_knowledge", text


def iter_wikisource():
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(EXTRA + "/wikisource_zh/**/*.parquet", recursive=True)):
        pf = pq.ParquetFile(f)
        cols = [c for c in ("title", "text") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=1000, columns=cols):
            for row in batch.to_pylist():
                text = (row.get("title") or "") + "\n" + (row.get("text") or "")
                b = "extra_style" if classical_ratio(text) >= 0.04 else "extra_knowledge"
                yield b, text


def iter_zhihu():
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(EXTRA + "/zhihu_kol/**/*.parquet", recursive=True)):
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        qc = "INSTRUCTION" if "INSTRUCTION" in names else (
            next((c for c in names if "question" in c.lower() and "id" not in c.lower()), None))
        ac = "RESPONSE" if "RESPONSE" in names else (
            next((c for c in names if "answer" in c.lower() and "id" not in c.lower()), None))
        if not qc or not ac:
            log("zhihu columns unknown:", names)
            continue
        for batch in pf.iter_batches(batch_size=1000, columns=[qc, ac]):
            for row in batch.to_pylist():
                q = str(row.get(qc) or "").strip()
                a = str(row.get(ac) or "").strip()
                if len(q) < 8 or len(a) < 150:
                    continue
                yield "extra_empathy", q[:300] + "\n" + a


class Writer:
    def __init__(self, bucket: str):
        self.bucket = bucket
        self.dir = OUT + "/" + bucket
        import os
        os.makedirs(self.dir, exist_ok=True)
        self.shard = 0
        self.cur, self.cur_tok = [], 0
        self.total = self.docs = 0
        self.hashes: set[bytes] = set()

    def add(self, ids: list[int], h: bytes) -> bool:
        if self.total >= CAPS[self.bucket] or h in self.hashes:
            return False
        self.hashes.add(h)
        self.cur.extend(ids)
        self.cur.append(EOS)
        self.cur_tok += len(ids) + 1
        self.total += len(ids) + 1
        self.docs += 1
        if self.cur_tok >= SHARD_TOKENS:
            self.flush()
        return True

    def flush(self):
        if not self.cur:
            return
        import os
        np.asarray(self.cur, dtype=np.uint16).tofile(self.dir + f"/part-{self.shard:03d}.bin")
        self.shard += 1
        self.cur, self.cur_tok = [], 0


def main():
    global _TOK, _SIG
    _TOK = Tokenizer.from_file(TOK_PATH)
    log("tokenizer ok")
    _SIG = build_signature()
    log("signature", _SIG.size)
    import shutil
    shutil.rmtree(OUT, ignore_errors=True)
    writers = {b: Writer(b) for b in CAPS}
    stats = {"raw": 0, "kept": 0}
    for name, gen in (("wiki", iter_wikipedia()), ("wikisource", iter_wikisource()),
                      ("zhihu", iter_zhihu())):
        log("=== " + name)
        with Pool(8) as pool:
            for i, res in enumerate(pool.imap_unordered(proc_doc, gen, chunksize=16)):
                stats["raw"] += 1
                for bucket, ids, h in res:
                    if writers[bucket].add(ids, h):
                        stats["kept"] += 1
                if (i + 1) % 50000 == 0:
                    log(name, i + 1, {b: w.total // 1_000_000 for b, w in writers.items()})
                if all(w.total >= CAPS[b] for b, w in writers.items()):
                    break
    import json
    import os
    man = {}
    for b, w in writers.items():
        w.flush()
        shards = [{"file": os.path.basename(f), "tokens": os.path.getsize(f) // 2}
                  for f in sorted(glob.glob(w.dir + "/*.bin"))]
        man[b] = {"shards": shards, "train_tokens": sum(s["tokens"] for s in shards),
                  "docs": w.docs, "cap": CAPS[b]}
    total = sum(v["train_tokens"] for v in man.values())
    json.dump({"bucket": "extras", "eos": EOS, "vocab_size": 65536, "tokenizer": TOK_PATH,
               "profiles": man, "total_train_tokens": total, "stats": stats},
              open(OUT + "/manifest.json", "w"), ensure_ascii=False, indent=1)
    log("DONE", {k: v["train_tokens"] // 1_000_000 for k, v in man.items()},
        "total", total // 1_000_000, stats)


if __name__ == "__main__":
    sys.exit(main())
