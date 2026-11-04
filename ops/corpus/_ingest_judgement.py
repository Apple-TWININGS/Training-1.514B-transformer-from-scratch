"""MNBVC 裁判文书 → 预训练 .bin 分片（本地做，只传 bin）。

为什么在本地做
--------------
原始 4.1 GB gz（解压 16 GB）传 002 要 5.7 小时（200 KB/s）；
而 411M token 的 .bin 只有 **822 MB**，传 1.1 小时。所以在本地抽+切词更划算。

数据自带的质量标记（直接用，不自己造）
------------------------------------
· `是否重复文件` / `是否待查文件` → 整篇跳过
· `段落[i]["是否重复"]` / `["是否跨文件重复"]` → 该段跳过
· `低质量段落数 / 段落数` > 0.3 → 丢弃整篇
· `md5` → 跨文件段落级去重

输出
----
`shards/judgement_zh_0001.bin` …（uint16，文档间以 EOS=1 分隔），
以及 `_stat.json`。

    py _ingest_judgement.py --target-tokens 420000000
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import pathlib

import numpy as np
from tokenizers import Tokenizer

SRC = pathlib.Path(r"E:\mnbvc-dl\law")
OUT = pathlib.Path(r"D:\_work\judgement_bins")
TOK = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\tokenizer65k\tokenizer.json")
EOS = 1
MIN_CHARS, MAX_CHARS = 200, 30000
#: 单篇最多留多少 token；超过就切成多篇（不丢数据），防止 tokenize 出巨型数组把内存打爆
MAX_TOKENS_PER_DOC = 8192

#: 说理段落关键词 —— 命中这些的段落承载「法律推理结构」（如何认定事实、适用哪条法、
#: 为什么这样判），价值远高于案件事实细节（金额、身份证号、具体人名）。
#: 1B 模型容量有限，外部评审指出「具体案件细节对 1B 是噪音」，这个判断成立。
REASONING = (
    "本院认为", "本院经审查认为", "本院查明", "经审理查明", "原审认为",
    "本院不予支持", "本院予以支持", "判决如下", "裁定如下",
    "理由如下", "综上", "依照", "据此", "本院予以确认",
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=420_000_000)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    #: 断点续跑：跳过前 N 个 gz 分片（上次跑挂在第 4 个左右），
    #: 并用 --shard-offset 让新分片编号接在已有文件后面，不覆盖。
    ap.add_argument("--skip-files", type=int, default=0)
    ap.add_argument("--shard-offset", type=int, default=0)
    a = ap.parse_args()

    tk = Tokenizer.from_file(str(TOK))
    OUT.mkdir(parents=True, exist_ok=True)

    files_all = sorted(SRC.glob("*.gz"))
    files = files_all[a.skip_files:]
    print(f"分片 {len(files_all)} 个（跳过前 {a.skip_files}）· 目标 {a.target_tokens/1e6:.0f}M token")

    stat = collections.Counter()
    seen_md5: set[str] = set()
    got_tokens = 0
    buf = np.zeros(0, dtype=np.uint16)
    shard_i = a.shard_offset
    shard_paths = []

    def flush(arr: np.ndarray) -> None:
        nonlocal shard_i
        shard_i += 1
        p = OUT / f"judgement_zh_{shard_i:04d}.bin"
        arr.tofile(p)
        shard_paths.append((p.name, int(arr.size)))
        print(f"  写出 {p.name}: {arr.size:,} token", flush=True)

    for fi, f in enumerate(files, 1):
        if got_tokens >= a.target_tokens:
            break
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if got_tokens >= a.target_tokens:
                    break
                try:
                    d = json.loads(line)
                except Exception:
                    stat["坏行"] += 1
                    continue
                if d.get("是否重复文件") or d.get("是否待查文件"):
                    stat["重复/待查文件"] += 1
                    continue
                paras = d.get("段落") or []
                if not paras:
                    stat["无段落"] += 1
                    continue
                nl = d.get("低质量段落数") or 0
                if paras and nl / max(len(paras), 1) > 0.3:
                    stat["低质量过多"] += 1
                    continue
                parts, dup = [], False
                for p in paras:
                    if p.get("是否重复") or p.get("是否跨文件重复"):
                        dup = True
                        continue
                    md5 = p.get("md5")
                    if md5:
                        if md5 in seen_md5:
                            continue
                        seen_md5.add(md5)
                    t = (p.get("内容") or "").strip()
                    if t:
                        parts.append(t)
                #: ⭐ 2026-11-04：**说理段优先**。
                #: 外部评审指出「裁判文书的具体案件细节对 1B 模型是噪音，
                #: 优先保留结构清晰、说理充分的段落」。这个判断是对的：
                #: 1B 的容量有限，该学的是**法律推理结构**（如何认定事实、
                #: 适用哪条法、为什么这样判），不是某案的金额和身份证号。
                #: 做法：把说理段提到前面，其余段只在字数预算内补足。
                if parts and REASONING:
                    def is_reasoning(s: str) -> bool:
                        return any(k in s for k in REASONING)
                    reason = [s for s in parts if is_reasoning(s)]
                    other = [s for s in parts if not is_reasoning(s)]
                    #: 说理段全留；其余段补到 MAX_CHARS 的一半为止
                    budget = MAX_CHARS // 2
                    filler, used = [], 0
                    for s in other:
                        if used + len(s) > budget:
                            break
                        filler.append(s)
                        used += len(s)
                    parts = reason + filler
                    stat["说理段优先"] += 1
                text = "\n".join(parts).strip()
                if len(text) < MIN_CHARS:
                    stat["太短"] += 1
                    continue
                if len(text) > MAX_CHARS:
                    text = text[:MAX_CHARS]
                ids = tk.encode(text).ids
                if len(ids) < 50:
                    stat["token太少"] += 1
                    continue
                #: ⚠️ 2026-11-04：**超长文档要切分，不要整篇塞进去**。
                #: 曾有一篇 tokenize 出 1900 万个 token（36 MB 数组）直接把内存打爆，
                #: 整个抽取进程崩在第 11 个分片。虽然那篇没写进 bin（崩在 append 前），
                #: 但脚本不可重跑就是隐患。
                #: 切分而不是丢弃 —— 一部长判决书的内容本身是有价值的。
                if len(ids) > MAX_TOKENS_PER_DOC:
                    stat["超长已切分"] += 1
                    for s0 in range(0, len(ids), MAX_TOKENS_PER_DOC):
                        piece = np.asarray(ids[s0:s0 + MAX_TOKENS_PER_DOC], dtype=np.uint16)
                        if piece.size < 50:
                            continue
                        buf = np.concatenate((buf, piece,
                                              np.array([EOS], dtype=np.uint16)))
                        got_tokens += piece.size + 1
                        if buf.size >= a.shard_tokens:
                            flush(buf)
                            buf = np.zeros(0, dtype=np.uint16)
                    continue
                arr = np.asarray(ids, dtype=np.uint16)
                buf = np.concatenate((buf, arr, np.array([EOS], dtype=np.uint16)))
                got_tokens += arr.size + 1
                stat["收下"] += 1
                if buf.size >= a.shard_tokens:
                    flush(buf)
                    buf = np.zeros(0, dtype=np.uint16)
        print(f"[{fi}/{len(files)}] {f.name[:40]} · 累计 {got_tokens/1e6:.1f}M token · "
              f"收 {stat['收下']:,} 篇", flush=True)

    if buf.size:
        flush(buf)

    meta = {"profile": "judgement_zh", "tokens": int(got_tokens),
            "docs": int(stat["收下"]), "shards": shard_paths,
            "dropped": dict(stat), "eos": EOS}
    (OUT / "_stat.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n合计 {got_tokens:,} token · {stat['收下']:,} 篇 · {len(shard_paths)} 个分片")
    print(f"剔除 {dict(stat)}")
    print(f"→ {OUT}（{sum(p.stat().st_size for p in OUT.glob('*.bin'))/1e6:.0f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
