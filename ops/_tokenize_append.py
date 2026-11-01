# -*- coding: utf-8 -*-
"""搬料第 3 步：用**同一个 65k 分词器**把新文本切成 uint16 分片，并追加进 manifest。

三条硬规矩（都是我们自己的教训，不是规范要求）：

1. **文档之间插 EOS**（id=1）：现有语料就是这么切的，新分片必须一致，否则"文档边界"统计会变味；
2. **字节对账**：写完后必须 `Δbytes == 2 × Δtokens`（uint16），差一个字节就报错 —— 这条救过我们；
3. **manifest 用原子替换**：先写 `.part` 再 `os.replace`，避免中途崩掉留下半个 manifest。

产物：
    corpus-65k/<profile>/train-000NN.bin        （每片 100M token = 200 MB）
    corpus-65k/<profile>/val.bin                （2M token，和现有约定一致）
    corpus-65k/manifest.json                    （追加 profile 条目，旧条目不动）

用法：
    python ops/_tokenize_append.py --profile en_plus  --raw /root/autodl-tmp/raw/en.jsonl.gz
    python ops/_tokenize_append.py --profile code_plus --raw /root/autodl-tmp/raw/code.jsonl.gz --field code
"""
from __future__ import annotations

import argparse
import array
import gzip
import json
import os
import pathlib

import numpy as np

CORPUS = pathlib.Path("/root/autodl-tmp/corpus-65k")
TOK = pathlib.Path("/root/autodl-tmp/tok65k/tokenizer.json")
SHARD_TOKENS = 50_000_000          #: 每片 1 亿 token（200 MB）；比老语料的 2B 小，便于搬运与轮转
VAL_TOKENS = 2_000_000
EOS = 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--field", default="text")
    ap.add_argument("--limit-b", type=float, default=0.0, help="只切这么多 B token（0=全切）")
    ap.add_argument("--no-manifest", action="store_true",
                    help="不写 manifest（并行跑多路时必须开，否则互相覆盖；跑完用 _append_manifests.py 统一补）")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK))
    print(f"分词器 {TOK}（vocab {tok.get_vocab_size()}）")

    prof_dir = CORPUS / a.profile
    prof_dir.mkdir(parents=True, exist_ok=True)
    raw_root = pathlib.Path(a.raw)
    files = [raw_root] if raw_root.is_file() else sorted(raw_root.glob("*.jsonl.gz"))
    if not files:
        print(f"✗ 没有找到 {raw_root}")
        return 1

    #: ⚠️ 必须是 `array('H')` 而不是 list：list 里每个 int 28 字节，1e8 token ≈ 2.8 GB，
    #: 会打爆本机 2 GB 的 cgroup 限额（表现就是进程被 SIGKILL、目录里 0 字节）。
    shard_i, written = 0, 0
    shard_buf, val_buf = array.array("H"), array.array("H")
    limit = int(a.limit_b * 1e9) if a.limit_b else None

    def flush_shard() -> None:
        nonlocal shard_i, shard_buf
        if not shard_buf:
            return
        arr = np.array(shard_buf, dtype=np.uint16)   #: 复制一份，别留 buffer view
        p = prof_dir / f"train-{shard_i:05d}.bin"
        arr.tofile(p)
        assert p.stat().st_size == arr.size * 2, "字节对账失败"
        print(f"  → {p.name}  {arr.size:,} token · {p.stat().st_size/1e6:.0f} MB")
        shard_i += 1
        del shard_buf[:]

    #: ⭐ 用 `encode_batch` 而不是逐条 `encode`：
    #: `tokenizers` 内部用 rayon 多线程并行，112 核机器上比单条快 10 倍以上
    #: （第一版逐条 encode 只跑满 46% 一个核；按当时计划的 25B token 算要空转十几个小时，
    #: 现行预算已是 20.6B token）。
    tok.enable_truncation(max_length=20000)      #: 单文档上限，防一篇把分片撑爆
    docs = 0
    batch: list[str] = []
    BATCH = 128

    def flush_batch() -> None:
        nonlocal written, docs, shard_buf, val_buf
        if not batch:
            return
        for enc in tok.encode_batch(batch, add_special_tokens=False):
            ids = enc.ids
            docs += 1
            if len(val_buf) < VAL_TOKENS:
                val_buf.extend(ids[: VAL_TOKENS - len(val_buf)])
            shard_buf.extend(ids)
            shard_buf.append(EOS)
            written += len(ids) + 1
            if len(shard_buf) >= SHARD_TOKENS:
                flush_shard()
        batch.clear()
        print(f"  {docs:,} 篇 · {written/1e9:.3f}B token", flush=True)

    def lines_of(f: pathlib.Path):
        """逐行读；**gz 截断/损坏时容忍**：读到坏处就停，不丢已经读到的部分。

        为什么需要：`en2.jsonl.gz` 就是被中途 kill 掉的写入，`gzip -t` 报
        `unexpected end of file`。整份丢弃太浪费（前面几万篇是好的），
        所以这里捕获 gzip 的 EOF/格式错误并记一行日志。
        """
        opener = gzip.open if f.suffix == ".gz" else open
        fh = opener(f, "rt", encoding="utf-8")
        try:
            for line in fh:
                yield line
        except (EOFError, OSError, gzip.BadGzipFile) as exc:
            print(f"  ⚠️ {f.name} 读到损坏处即停（{type(exc).__name__}），已保留前文", flush=True)
        finally:
            fh.close()

    for f in files:
        if True:
            for line in lines_of(f):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = row.get(a.field) or ""
                if len(text) < 100:
                    continue
                batch.append(text)
                if len(batch) >= BATCH:
                    flush_batch()
                if limit and written >= limit:
                    break
            flush_batch()
        if limit and written >= limit:
            break
    flush_batch()
    flush_shard()

    val_arr = np.array(val_buf[:VAL_TOKENS], dtype=np.uint16)
    val_arr.tofile(prof_dir / "val.bin")
    print(f"  → val.bin  {val_arr.size:,} token")

    #: ---- manifest 追加（原子替换）；并行时跳过，事后统一补
    if a.no_manifest:
        print(f"（--no-manifest：`{a.profile}` 的分片已落盘，manifest 由 _append_manifests.py 统一补）")
        return 0
    man_p = CORPUS / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    shards = [{"file": p.name, "tokens": int(p.stat().st_size // 2)}
              for p in sorted(prof_dir.glob("train-*.bin"))]
    total = sum(s["tokens"] for s in shards)
    man.setdefault("profiles", {})[a.profile] = {"train_tokens": total, "shards": shards,
                                                 "val_tokens": int(val_arr.size)}
    tmp = man_p.with_suffix(".json.part")
    tmp.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, man_p)
    print(f"\n✓ profile `{a.profile}`：{total:,} token · {len(shards)} 片 · 已写入 manifest")
    print(f"  全部 profile 合计：{sum(v['train_tokens'] for v in man['profiles'].values())/1e9:.3f}B token")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
