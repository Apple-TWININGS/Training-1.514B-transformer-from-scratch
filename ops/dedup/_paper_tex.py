"""`corpus-md/paper` → 只留 **`.tex` + `.bbl`**，做 profile 内去重，切 token。

## 上一版为什么产出 0

`paper` 不是论文正文，是 **arXiv 仓库里每个文件的原文 dump**：

    {来源, 仓库名, path, 文件名, ext, size, 原始编码, md5, text, 时间}

实测 ext 分布（9,888 条）：**`.eps` 50.4% + `.ps` 14.5%**（PostScript 图形）
+ `.pdf` 9.9%（其实是 XML 包装）+ 样式文件 5.2% ⇒ **86% 是图形/样式，不是正文**。
真正是正文的只有 **`.tex` 1,171 条 + `.bbl` 186 条 = 13.8%**。

上一版用「中文占比 ≥30%」判 ⇒ 英文 PostScript 全被丢，**9,888 篇全丢**。
**这是我第四次栽在「用错文体的尺子」上。**

## 这一版的口径

  · **ext 白名单**：只要 `.tex` / `.bbl`（大小写不敏感）
  · 长度 ≥500
  · **英文占比 ≥50%**（不是中文！这是英文 LaTeX 源码）
  · **逐字去重**（blake2b 精确哈希）
  · **近似去重**（64 元素 5-gram MinHash，Jaccard≥0.8）
  · **不算 rep4**（LaTeX 命令天生重复，和代码同理）

产出：`corpus-clean/paper_tex.bin`
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import re
import time

import numpy as np
from tokenizers import Tokenizer

T = pathlib.Path("/root/autodl-tmp")
EOS = 1
SHINGLE = 5
SIG = 64
THRESH = 0.8
MIN_LEN = 500
EXT_OK = {".tex", ".bbl"}
LAT = re.compile(r"[A-Za-z]")

tok = Tokenizer.from_file(str(T / "tokenizer65k" / "tokenizer.json"))
files = sorted((T / "corpus-md" / "paper").glob("*.jsonl.gz"))
out = T / "corpus-clean" / "paper_tex.bin"
print(f"[{time.strftime('%H:%M:%S')}] {len(files)} 个文件 → {out}", flush=True)


def norm(t: str) -> str:
    return re.sub(r"\s+", "", t)


def minhash(t: str) -> tuple[int, ...]:
    n = norm(t)
    if len(n) < SHINGLE * 2:
        return ()
    hs = []
    for i in range(len(n) - SHINGLE + 1):
        hs.append(int.from_bytes(hashlib.blake2b(
            n[i:i + SHINGLE].encode("utf-8"), digest_size=8).digest(), "little"))
    hs.sort()
    return tuple(hs[:SIG]) if len(hs) >= SIG else tuple(hs) + (0,) * (SIG - len(hs))


def jac(a, b) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


buckets: dict[int, list[tuple[int, ...]]] = {}
exact: set[str] = set()
fh = open(out, "wb")
buf: list[int] = []
n_in = n_ext = n_short = n_lang = n_exact = n_near = n_keep = 0
t0 = time.time()


def flush() -> None:
    global buf
    if len(buf) >= 4_000_000:
        fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
        buf = []


for f in files:
    try:
        g = gzip.open(f, "rt", encoding="utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠️ 打不开 {f.name}: {e}", flush=True)
        continue
    with g:
        batch: list[str] = []
        for line in g:
            n_in += 1
            try:
                o = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            #: ⭐ ext 白名单
            e = str(o.get("ext") or "").lower()
            if e not in EXT_OK:
                n_ext += 1
                continue
            t = str(o.get("text") or "").strip()
            if len(t) < MIN_LEN:
                n_short += 1
                continue
            #: ⭐ 英文占比（不是中文！）
            body = norm(t)
            if len(LAT.findall(body)) / max(len(body), 1) < 0.50:
                n_lang += 1
                continue
            h = hashlib.blake2b(body.encode("utf-8"), digest_size=8).hexdigest()
            if h in exact:
                n_exact += 1
                continue
            s = minhash(t)
            dup = False
            if s:
                for sb in buckets.get(s[0] >> 58, ()):
                    if jac(s, sb) >= THRESH:
                        dup = True
                        break
            if dup:
                n_near += 1
                continue
            exact.add(h)
            if s:
                buckets.setdefault(s[0] >> 58, []).append(s)
            batch.append(t)
            n_keep += 1
            if len(batch) >= 500:
                for enc in tok.encode_batch(batch):
                    if enc.ids:
                        buf.extend(enc.ids)
                        buf.append(EOS)
                batch.clear()
                flush()
        if batch:
            for enc in tok.encode_batch(batch):
                if enc.ids:
                    buf.extend(enc.ids)
                    buf.append(EOS)
            flush()
if buf:
    fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
fh.close()

ntok = out.stat().st_size // 2
print("=" * 72, flush=True)
print(f"  进            {n_in:,}", flush=True)
print(f"  ext 不在 {sorted(EXT_OK)}  {n_ext:,}", flush=True)
print(f"  过短(<{MIN_LEN})     {n_short:,}", flush=True)
print(f"  英文占比 <50%  {n_lang:,}", flush=True)
print(f"  逐字重复      {n_exact:,}", flush=True)
print(f"  近似重复      {n_near:,}", flush=True)
print(f"  **保留**      {n_keep:,} 篇 "
      f"({n_keep/max(n_in,1)*100:.1f}%)", flush=True)
print(f"  **产出 {ntok/1e9:.3f}B token** · {time.time()-t0:.0f}s", flush=True)
print(f"  → {out}", flush=True)
print("=" * 72, flush=True)
