"""**`corpus-md/paper` 的 profile 内去重** —— 去掉那 30% 的近重复。

## 为什么这篇必须单独处理

`_check_two_gaps.py` 量出来：`paper` 内部近重复 **30.0%**（Jaccard≥0.8）。
原因是论文的 preprint/final、重复投稿、同一篇多处收录。
**这一层精确哈希抓不到**（改几个字就 hash 不同），必须用 MinHash 才抓得到。

## 去重口径

  ① **逐字重复**：归一化后 blake2b 精确哈希 → 丢
  ② **近似重复**：64 元素 5-gram MinHash，Jaccard ≥0.8 → **保留先出现的那个，丢后来的**
  ③ 质量闸：正文 ≥500 字（论文本来就长）、中文占比 ≥30%
  ④ **不算 rep4**：论文有大量参考文献/公式，字符 4-gram 天生重复
     （和代码、数学同理 —— 拿中文散文的 12% 去量会全砍）

## 产出

`corpus-clean/paper_clean.bin`（**不覆盖任何东西**；原 jsonl.gz 只读）

之后要加进语料，重跑 `_build_corpus.py` 即可（它会再做一遍跨集检查）。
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
CJK = re.compile(r"[\u4e00-\u9fff]")

tok = Tokenizer.from_file(str(T / "tokenizer65k" / "tokenizer.json"))
files = sorted((T / "corpus-md" / "paper").glob("*.jsonl.gz"))
out = T / "corpus-clean" / "paper_clean.bin"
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


#: 已接受文档的签名，按首元素高 6 位分桶
buckets: dict[int, list[tuple[int, ...]]] = {}
exact: set[str] = set()

fh = open(out, "wb")
buf: list[int] = []
n_in = n_exact = n_near = n_gate = n_keep = 0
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
            ps = [str((p or {}).get("内容") or "") for p in (o.get("段落") or [])]
            t = "\n".join(x for x in ps if x).strip()
            if not t:
                t = str(o.get("内容") or o.get("text") or "").strip()
            #: ③ 质量闸
            body = norm(t)
            if len(t) < MIN_LEN or (body and len(CJK.findall(body)) / len(body) < 0.30):
                n_gate += 1
                continue
            #: ① 逐字
            h = hashlib.blake2b(body.encode("utf-8"), digest_size=8).hexdigest()
            if h in exact:
                n_exact += 1
                continue
            #: ② 近似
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
                for e in tok.encode_batch(batch):
                    if e.ids:
                        buf.extend(e.ids)
                        buf.append(EOS)
                batch.clear()
                flush()
                print(f"    已收 {n_keep:,} 篇 · 近重复累计丢 {n_near:,}", flush=True)
        if batch:
            for e in tok.encode_batch(batch):
                if e.ids:
                    buf.extend(e.ids)
                    buf.append(EOS)
            flush()
if buf:
    fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
fh.close()

ntok = out.stat().st_size // 2
print("=" * 72, flush=True)
print(f"  进         {n_in:,} 篇", flush=True)
print(f"  质量闸丢   {n_gate:,} 篇", flush=True)
print(f"  逐字重复丢 {n_exact:,} 篇", flush=True)
print(f"  **近重复丢 {n_near:,} 篇**  ← 这就是那 30%", flush=True)
print(f"  保留       {n_keep:,} 篇 "
      f"({n_keep/max(n_in,1)*100:.1f}%)", flush=True)
print(f"  产出       **{ntok/1e9:.3f}B token** "
      f"({ntok*2/1e9:.2f} GB) · {time.time()-t0:.0f}s", flush=True)
print(f"  → {out}", flush=True)
print("=" * 72, flush=True)
