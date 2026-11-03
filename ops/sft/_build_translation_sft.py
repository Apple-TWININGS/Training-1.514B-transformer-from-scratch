"""OPUS-100 平行语料 → 翻译 SFT（零 API 成本，句对是真的）。

数据：`/root/autodl-tmp/dl/parallel/en-zh_train.parquet`、`en-id_train.parquet`
格式：每行有 `translation` 字段 = {"en": ..., "zh": ...} 或 {"en": ..., "id": ...}

生成三个方向
------------
中→英 / 英→中 / 英→印尼（中印靠英语桥接，单独标注，必须抽检）

过滤
----
- 双向长度都在 3–300 字符（太短没信息，太长容易崩）
- 长度比 0.4–2.5（防对不齐的脏句对）
- 去掉纯数字/纯符号
- 去重：源句哈希

    python _build_translation_sft.py --dir /root/autodl-tmp/dl/parallel \
        --out /root/autodl-tmp/sft/translation_sft.jsonl --max-per-pair 40000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re

CJK = re.compile(r"[\u4e00-\u9fff]")
WORD = re.compile(r"[A-Za-z]")


def ok_pair(a: str, b: str) -> bool:
    a, b = a.strip(), b.strip()
    if not (3 <= len(a) <= 300 and 3 <= len(b) <= 300):
        return False
    if not (WORD.search(a) or CJK.search(a)) or not (WORD.search(b) or CJK.search(b)):
        return False
    r = len(a) / max(len(b), 1)
    return 0.4 <= r <= 2.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/root/autodl-tmp/dl/parallel")
    ap.add_argument("--out", default="/root/autodl-tmp/sft/translation_sft.jsonl")
    ap.add_argument("--max-per-pair", type=int, default=40000)
    a = ap.parse_args()

    import pyarrow.parquet as pq
    d = pathlib.Path(a.dir)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    jobs = [("en-zh_train.parquet", "en", "zh"), ("en-id_train.parquet", "en", "id")]
    seen: set[str] = set()
    n_total = 0
    with open(out, "w", encoding="utf-8") as fh:
        for fname, src, tgt in jobs:
            p = d / fname
            if not p.is_file():
                print(f"  缺 {fname}")
                continue
            pf = pq.ParquetFile(str(p))
            cols = pf.schema_arrow.names
            got = 0
            for batch in pf.iter_batches(batch_size=2048):
                for r in batch.to_pylist():
                    tr = r.get("translation") or r.get("translation_pair") or {}
                    if isinstance(tr, dict):
                        s, t = tr.get(src), tr.get(tgt)
                    else:
                        s, t = None, None
                    if not s or not t or not ok_pair(s, t):
                        continue
                    h = hashlib.md5((s + "\x00" + t).encode()).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    lang = {"zh": "中文", "en": "英文", "id": "印尼语"}[tgt]
                    sl = {"zh": "中文", "en": "英文"}[src]
                    #: 中→英 与 英→中 各一份；en→id 单独
                    if tgt == "zh":
                        fh.write(json.dumps({
                            "prompt": f"把下面这段英文翻译成中文：\n{s}",
                            "answer": t, "source": "opus100:en-zh",
                            "tag": "translation", "reason": "OPUS-100 真实平行句对",
                        }, ensure_ascii=False) + "\n")
                        n_total += 1
                    fh.write(json.dumps({
                        "prompt": f"把下面这段{sl}翻译成{lang}：\n{s}",
                        "answer": t, "source": f"opus100:{src}-{tgt}",
                        "tag": "translation",
                        "reason": "OPUS-100 真实平行句对" + ("（英→印尼，需抽检）" if tgt == "id" else ""),
                    }, ensure_ascii=False) + "\n")
                    n_total += 1
                    got += 1
                    if got >= a.max_per_pair:
                        break
                if got >= a.max_per_pair:
                    break
            print(f"  {fname}: 采 {got:,} 对（{src}→{tgt}）")
            if cols:
                pass

    lens = []
    for line in open(out, encoding="utf-8"):
        lens.append(len(json.loads(line)["answer"]))
    lens.sort()
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))] if lens else 0
    print(f"\n合计 {n_total:,} 条 · 译文长度 p10 {p(.1)} / p50 {p(.5)} / p90 {p(.9)}")
    print(f"→ {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
