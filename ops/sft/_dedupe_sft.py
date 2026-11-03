"""SFT 桶全局去重：之前可能重复进过，这里一次性查清并给出干净副本。

三个层次
--------
1. **桶内精确重复**：归一化 prompt 相同（不同答案并存是常态，保留最长答案）
2. **跨桶精确重复**：同一 prompt 出现在多个桶（如 kb_facts 与 extractive 撞车）
3. **跨桶近重**：prompt 前 40 字相同（换了标点的同一问题）

不删除原件，只写一份 `buckets_dedup/`。原件保留，任何结论都能回到原文件复核。

    python _dedupe_sft.py --src docs/sft/buckets_final4 --out docs/sft/buckets_dedup
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re

WS = re.compile(r"\s+")
PREFIX_N = 40
ANSWER_PREFIX_N = 80   #: 答案前 80 字也要相同才算近重


def norm(s: str) -> str:
    return WS.sub("", s or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.jsonl"))
    print(f"源 {len(files)} 个桶")

    seen_hash: dict[str, tuple[str, int]] = {}      #: hash → (来源桶, 答案长度)
    seen_prefix: dict[str, str] = {}
    per_file = collections.OrderedDict()
    cats = collections.Counter()
    total_in = total_out = 0

    for f in files:
        kept, drop = 0, collections.Counter()
        rows_out = []
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                drop["坏行"] += 1
                continue
            p = r.get("prompt") or ""
            ans = r.get("answer") or r.get("answer_zh") or ""
            if not p.strip() or not ans.strip():
                drop["空字段"] += 1
                continue
            total_in += 1
            n = norm(p)
            h = hashlib.md5(n.encode()).hexdigest()
            pre = n[:PREFIX_N]
            if h in seen_hash:
                drop["跨/桶内精确重复"] += 1
                #: 保留答案更长的那个：把旧的替换成新的（同桶内）
                old_src, old_len = seen_hash[h]
                if len(ans) > old_len and old_src == f.name:
                    seen_hash[h] = (f.name, len(ans))
                    rows_out = [x for x in rows_out if hashlib.md5(norm(x["prompt"]).encode()).hexdigest() != h]
                    rows_out.append(r)
                    kept += 1
                continue
            if pre in seen_prefix and ans[:ANSWER_PREFIX_N] == seen_prefix[pre]:
                #: 必须「问题开头相似 **且** 答案开头也相同」才算重复。
                #: 只看问题开头会误杀法务/法规问答——它们的 prompt 天然都以
                #: 「根据《中华人民共和国…》《第一条…》」起头，但答案完全不同。
                drop["同开头近重"] += 1
                continue
            seen_hash[h] = (f.name, len(ans))
            seen_prefix[pre] = ans[:ANSWER_PREFIX_N]
            rows_out.append(r)
            kept += 1
        dst = out / f.name
        with open(dst, "w", encoding="utf-8") as fh:
            for r in rows_out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        total_out += kept
        per_file[f.name] = (kept, dict(drop))
        print(f"  {f.name:34s} 保留 {kept:6d}  剔除 {sum(drop.values()):5d}  {dict(drop)}")

    print(f"\n合计 {total_in:,} → **{total_out:,}**（去重率 {(1-total_out/max(total_in,1))*100:.1f}%）")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
