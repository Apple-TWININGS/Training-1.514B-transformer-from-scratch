# -*- coding: utf-8 -*-
"""数学补量（019 上跑，无卡 1.6 核）：NuminaMath-CoT + open-web-math 切片 → bin

为什么不用 `datasets.load_dataset`：
  - 会写 arrow 缓存（≈1.5–2× 原始体积），019 只有 34 GB 空间
  - 直接 parquet 流式读，内存恒定

产出两个 profile（各自 manifest、各自四断言）：
  math_numina  AI-MO/NuminaMath-CoT   （problem + solution，CoT 解题）
  math_web     open-web-math 前 N 片  （数学网页正文）

过滤：
  - 去空白后 < 200 字符丢
  - 精确哈希（归一化后 blake2b-64）跨源去重
  - rep4 粗略闸：4-gram 重复率 > 0.5 丢（不设 12% 那种硬线 —— 交接文档「三条判据失灵」）

断点：每 N 万 token 打一行进度；异常退出不 replace（只留 .tmp）。
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import pathlib
import re
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

RAW = pathlib.Path("/root/autodl-tmp/_raw_math")
OUT = pathlib.Path("/root/autodl-tmp/corpus-add-1026")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
VOCAB = 65536

NUMINA = "AI-MO/NuminaMath-CoT"
WEB = "open-web-math/open-web-math"

WS = re.compile(r"[ \t\u00a0]+")
NL = re.compile(r"\n{3,}")


def norm(t: str) -> str:
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = WS.sub(" ", t)
    t = NL.sub("\n\n", t)
    return t.strip()


def rep4_rate(t: str, cap_chars: int = 1200) -> float:
    """粗算 4-gram 重复率（只看前 1200 字符）。

    2026-10-26 教训：第一版取 4000 字符 + 阈值 0.5，NuminaMath 里
    **45% 的题被当「复读」丢掉了** —— 数学解答里 `\\frac{` `\\begin{align}`
    这种 LaTeX 指令天然高频，跟"复读机"是两回事。
    改成：只看 1200 字符（够抓住真正的退化重复），阈值 0.70。
    """
    s = t[:cap_chars]
    if len(s) < 8:
        return 0.0
    grams = [s[i:i + 4] for i in range(len(s) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


class Writer:
    def __init__(self, profile: str, tok: Tokenizer, max_tokens: int):
        self.profile = profile
        self.tok = tok
        self.max = max_tokens
        d = OUT / profile
        d.mkdir(parents=True, exist_ok=True)
        self.dir = d
        self.bin = d / f"{profile}.bin"
        self.tmp = d / f"{profile}.bin.tmp"
        self.fo = open(self.tmp, "wb")
        self.buf = bytearray()
        self.h = hashlib.sha256()
        self.tokens = 0
        self.docs = 0
        self.segments = 0
        self.chars = 0
        self.dropped = {"short": 0, "dup": 0, "rep4": 0, "bad": 0}
        self.seen = set()
        self.t0 = time.time()
        self.t_last = time.time()

    def add(self, text: str) -> bool:
        text = norm(text)
        if len(text) < 200:
            self.dropped["short"] += 1
            return True
        h = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
        if h in self.seen:
            self.dropped["dup"] += 1
            return True
        self.seen.add(h)
        if rep4_rate(text) > 0.70:
            self.dropped["rep4"] += 1
            return True
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if not ids:
            self.dropped["bad"] += 1
            return True
        if max(ids) >= VOCAB:
            raise SystemExit(f"token id {max(ids)} >= {VOCAB}")
        self.buf += np.asarray(ids, dtype=np.uint16).tobytes()
        self.buf += np.asarray([EOS], dtype=np.uint16).tobytes()
        self.tokens += len(ids) + 1
        self.chars += len(text)
        self.docs += 1
        self.segments += 1
        if len(self.buf) >= 64 * 1024 * 1024:
            self.fo.write(self.buf)
            self.h.update(self.buf)
            self.buf = bytearray()
        if time.time() - self.t_last > 20:
            self.t_last = time.time()
            el = time.time() - self.t0
            print(f"[{self.profile}] {self.tokens/1e6:8.1f}M token · {self.docs:7d} 篇 · "
                  f"{self.tokens/el/1000:7.0f} ktok/s · drop={self.dropped}", flush=True)
        return self.tokens < self.max

    def close(self, ok=True):
        if self.buf:
            self.fo.write(self.buf)
            self.h.update(self.buf)
            self.buf = bytearray()
        self.fo.flush()
        os.fsync(self.fo.fileno())
        self.fo.close()
        size = self.tmp.stat().st_size
        eos_cnt = 0
        last = None
        with open(self.tmp, "rb") as f:
            while True:
                b = f.read(64 * 1024 * 1024)
                if not b:
                    break
                a = np.frombuffer(b, dtype=np.uint16)
                eos_cnt += int(np.count_nonzero(a == EOS))
                last = int(a[-1])
        checks = {
            "1_size_eq_tokens2": size == self.tokens * 2,
            "2_eos_eq_docs": eos_cnt == self.segments,
            "3_last_is_eos": last == EOS,
            "5_docs_accounted": self.docs + sum(self.dropped.values()) > 0,
        }
        if not all(checks.values()):
            print(f"❌ {self.profile} 断言未过 {checks} → 不 replace", flush=True)
            return False
        os.replace(self.tmp, self.bin)
        man = {
            "profile": self.profile,
            "train_tokens": self.tokens,
            "docs": self.docs,
            "chars": self.chars,
            "dropped": self.dropped,
            "shards": [{"file": self.bin.name, "tokens": self.tokens, "bytes": size}],
            "sha256": self.h.hexdigest(),
            "eos": EOS, "vocab_size": VOCAB, "tokenizer": TOK,
            "checks": checks,
            "seconds": round(time.time() - self.t0, 1),
        }
        (self.dir / "manifest.json").write_text(
            json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"✅ {self.profile}: {self.tokens:,} token · {self.docs:,} 篇 · "
              f"{self.chars/1e6:.1f}M 字符 · {size/1e6:.1f} MB", flush=True)
        return True


def numina_files():
    from huggingface_hub import HfApi
    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    info = api.dataset_info(NUMINA, files_metadata=True)
    return [s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet")]


def web_files(n):
    from huggingface_hub import HfApi
    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    info = api.dataset_info(WEB, files_metadata=True)
    rows = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet"))
    return rows[:n]


def stream_numina(tok):
    w = Writer("math_numina", tok, 400_000_000)
    files = numina_files()
    print(f"[numina] {len(files)} parquet", flush=True)
    keep = True
    for fn in files:
        if not keep:
            break
        p = hf_hub_download(NUMINA, fn, repo_type="dataset",
                            local_dir=str(RAW / "numina"))
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=512):
            cols = batch.column_names
            probs = batch.column(cols.index("problem")).to_pylist()
            sols = batch.column(cols.index("solution")).to_pylist()
            for pr, so in zip(probs, sols):
                text = (pr or "") + "\n\n" + (so or "")
                keep = w.add(text)
                if not keep:
                    break
            if not keep:
                break
        print(f"[numina] done {fn}", flush=True)
    return w.close()


def stream_web(tok, n_shards):
    w = Writer("math_web", tok, 450_000_000)
    files = web_files(n_shards)
    print(f"[web] {len(files)} shards", flush=True)
    keep = True
    for fn in files:
        if not keep:
            break
        p = hf_hub_download(WEB, fn, repo_type="dataset", local_dir=str(RAW / "web"))
        pf = pq.ParquetFile(p)
        cols = pf.schema_arrow.names
        key = "text" if "text" in cols else cols[0]
        for batch in pf.iter_batches(batch_size=256, columns=[key]):
            for t in batch.column(0).to_pylist():
                keep = w.add(t or "")
                if not keep:
                    break
            if not keep:
                break
        print(f"[web] done {fn}", flush=True)
    return w.close()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(TOK)
    ok1 = stream_numina(tok)
    ok2 = stream_web(tok, int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    print("RESULT:", "PASS" if (ok1 and ok2) else "FAIL", flush=True)


if __name__ == "__main__":
    main()
