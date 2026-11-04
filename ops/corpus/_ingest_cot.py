"""CoT 数学/逻辑数据 → 预训练 .bin（拼成「题目 + 逐步推导」的连续文本）。

为什么不能当 SFT 格式喂
----------------------
预训练要的是**连续文本**里的推理结构。把 `{"question","answer"}` 直接拼成
「题目 +\n + 完整推导」，模型才会学到「遇到问题先列步骤再给结论」的语体。
只喂最终答案（我们现有 math 桶里很多是这种）学不到过程。

来源
----
· MetaMathQA-395K：GSM8K/MATH 的 CoT 增广（英文，推导完整）
· MathInstruct：多源数学指令（英文）
· OpenThoughts-114k：长推理链（英文）

输出 profile：`cot_math`
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib

import numpy as np
from tokenizers import Tokenizer

DL = pathlib.Path("/root/autodl-tmp/dl/cot")
OUT = pathlib.Path("/root/autodl-tmp/cot_bins")
TOK = pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json")
EOS = 1


def iter_records(p: pathlib.Path):
    """按扩展名分流：json / jsonl / parquet。"""
    sfx = "".join(p.suffixes).lower()
    if ".parquet" in sfx:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(str(p))
        for b in pf.iter_batches(batch_size=2048):
            yield from b.to_pylist()
        return
    if sfx.endswith(".gz"):
        import gzip
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue
        return
    txt = p.read_text(encoding="utf-8", errors="replace").strip()
    if txt.startswith("["):
        for r in json.loads(txt):
            yield r
    else:
        for line in txt.splitlines():
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except Exception:
                    continue


def pick(r: dict) -> tuple[str, str]:
    """尽力从各种 schema 里取出 (问题, 解答)。"""
    q = r.get("query") or r.get("question") or r.get("problem") or r.get("instruction") or ""
    a = (r.get("response") or r.get("answer") or r.get("solution")
         or r.get("output") or r.get("rationale") or r.get("generated_solution") or "")
    return str(q).strip(), str(a).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=400_000_000)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    #: 断点续跑：新分片编号接着已有文件往后排，不覆盖
    ap.add_argument("--shard-offset", type=int, default=0)
    a = ap.parse_args()

    tk = Tokenizer.from_file(str(TOK))
    OUT.mkdir(parents=True, exist_ok=True)

    files = sorted(DL.rglob("*"))
    files = [f for f in files if f.is_file() and f.suffix.lower() in (".json", ".jsonl", ".parquet", ".gz")]
    print(f"数据文件 {len(files)} 个 · 目标 {a.target_tokens/1e6:.0f}M token")

    stat = collections.Counter()
    seen: set[str] = set()
    got = 0
    #: ⭐ 2026-11-04：**不要每篇都 np.concatenate**（O(n²) 拷贝）。
    #: 用 list 攒块，写分片时合并一次。
    chunks: list[np.ndarray] = []
    buf_tokens = 0
    shard_i = a.shard_offset
    shards = []
    _eos = np.array([EOS], dtype=np.uint16)

    def flush() -> None:
        nonlocal shard_i, chunks, buf_tokens
        if not chunks:
            return
        arr = np.concatenate(chunks, dtype=np.uint16)
        shard_i += 1
        p = OUT / f"cot_math_{shard_i:04d}.bin"
        arr.tofile(p)
        shards.append((p.name, int(arr.size)))
        print(f"  写出 {p.name}: {arr.size:,} token", flush=True)
        chunks.clear()
        buf_tokens = 0

    #: 批量分词用的暂存区（见下面 drain）
    pending: list[tuple[str]] = []

    def drain() -> None:
        """把 pending 里的文本一次性批量分词，写进 chunks。"""
        nonlocal got, buf_tokens
        if not pending:
            return
        texts = [t[0] for t in pending]
        for e in tk.encode_batch(texts):
            if len(e.ids) < 20:
                stat["token太少"] += 1
                continue
            arr = np.asarray(e.ids, dtype=np.uint16)
            chunks.append(arr)
            chunks.append(_eos)      #: ⚠️ 每篇都要带 EOS，否则整片连成一篇
            buf_tokens += arr.size + 1
            got += arr.size + 1
            stat["收下"] += 1
            if buf_tokens >= a.shard_tokens:
                flush()
        pending.clear()

    for fi, f in enumerate(files, 1):
        if got >= a.target_tokens:
            break
        n = 0
        for r in iter_records(f):
            if got >= a.target_tokens:
                break
            if not isinstance(r, dict):
                continue
            q, ans = pick(r)
            if len(q) < 8 or len(ans) < 40:
                stat["太短"] += 1
                continue
            #: 只要带推导的（至少出现一次步骤标记或等式），过滤纯答案
            low = ans.lower()
            has_steps = any(k in ans for k in ("Step", "步骤", "=", "\\(", "因此", "所以",
                                               "First", "Then", "Finally", "\\frac"))
            if not has_steps:
                stat["无推导"] += 1
                continue
            h = hashlib.md5((q[:200] + ans[:200]).encode()).hexdigest()
            if h in seen:
                stat["重复"] += 1
                continue
            seen.add(h)
            text = f"问题：{q}\n\n解答：{ans}\n\n"
            #: ⭐ 2026-11-04：**必须批量分词**。原来逐条 `tk.encode()` 是单线程，
            #: 实测 395k 条要跑一小时以上（和竞拍语料那边同一个毛病）。
            #: `encode_batch` 走 rayon 吃满多核。
            pending.append((text,))

            if len(pending) >= 2048:
                drain()
        drain()
        print(f"[{fi}/{len(files)}] {f.name[:36]} · {n:,} 条 · 累计 {got/1e6:.1f}M token", flush=True)

    if chunks:
        flush()
    meta = {"profile": "cot_math", "tokens": int(got), "items": int(stat["收下"]),
            "shards": shards, "dropped": dict(stat), "eos": EOS}
    (OUT / "_stat.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n合计 {got:,} token · {stat['收下']:,} 条 · {len(shards)} 分片")
    print(f"剔除 {dict(stat)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
