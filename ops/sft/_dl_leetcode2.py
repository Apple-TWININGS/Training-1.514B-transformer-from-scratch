#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""直接走 HTTPS 从 hf-mirror 拉 LeetCode 数据集（绕过 huggingface_hub 的缓存逻辑）。

上一版用 `hf_hub_download` 全部 `LocalEntryNotFoundError` —— 镜像 API 能通，但 hub 客户端
在解析重定向时失败。这里改成最笨也最稳的办法：`/datasets/<repo>/resolve/main/<file>` 直链下载。
"""
from __future__ import annotations

import json
import pathlib
import urllib.request

CACHE = pathlib.Path(r"D:\_leetcode_raw")
OUT = pathlib.Path("docs/sft/leetcode.jsonl")
STATS = pathlib.Path("docs/sft/leetcode_stats.md")

FILES = [
    ("newfacade/LeetCodeDataset", "LeetCodeDataset-train.jsonl"),
    ("newfacade/LeetCodeDataset", "LeetCodeDataset-test.jsonl"),
    ("greengerong/leetcode", "leetcode-train.jsonl"),
]
UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0)"}


def fetch(repo: str, fn: str) -> pathlib.Path | None:
    dst = CACHE / repo.replace("/", "__") / fn
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1000:
        print(f"  已有 {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
        return dst
    for base in ("https://hf-mirror.com", "https://huggingface.co"):
        url = f"{base}/datasets/{repo}/resolve/main/{fn}"
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            dst.write_bytes(data)
            print(f"  OK {repo}/{fn} → {dst.stat().st_size/1e6:.1f} MB（来自 {base}）")
            return dst
        except Exception as e:  # noqa: BLE001
            print(f"  失败 {base} {repo}/{fn}: {type(e).__name__}: {e}")
    return None


def main() -> int:
    got = []
    for repo, fn in FILES:
        p = fetch(repo, fn)
        if p:
            got.append(p)

    rows = []
    for p in got:
        n = 0
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                n += 1
                rows.append(d)
        print(f"  {p.name}: {n} 条")
    if not rows:
        print("一条都没下到")
        return 2

    # 字段名各家不同，做一次映射探测
    sample_keys = sorted(rows[0])[:12]
    print(f"  首条字段：{sample_keys}")

    out, seen = [], set()
    for d in rows:
        q = (d.get("problem_description") or d.get("question") or d.get("content")
             or d.get("description") or d.get("prompt") or "")
        code = ""
        for k in ("solution", "completion", "response", "answer", "code", "python", "java", "cpp"):
            v = d.get(k)
            if isinstance(v, str) and len(v) > 40:
                code = v
                break
        if not code and isinstance(d.get("solutions"), dict):
            vals = sorted((v for v in d["solutions"].values() if isinstance(v, str) and len(v) > 40),
                          key=len)
            code = vals[len(vals) // 2] if vals else ""
        if not q or len(code) < 40:
            continue
        title = d.get("problem_title") or d.get("title") or d.get("name") or ""
        diff = d.get("difficulty") or d.get("problem_difficulty") or ""
        pid = d.get("problem_id") or d.get("id") or d.get("questionId") or ""
        key = str(pid) or (title + q[:40])
        if key in seen:
            continue
        seen.add(key)
        prompt = f"用 Python 解答这道 LeetCode 题，只给代码：\n{title}"
        if pid:
            prompt += f"（#{pid}）"
        if diff:
            prompt += f"\n难度：{diff}"
        prompt += f"\n\n{q[:1500]}"
        out.append({"prompt": prompt, "answer": code,
                    "_meta": {"pid": str(pid), "difficulty": str(diff), "title": str(title)[:60]}})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    L = [len(r["answer"]) for r in out]
    STATS.write_text("\n".join([
        "# LeetCode 全量题库 → SFT（2026-10-30）", "",
        f"* 去重后 **{len(out)} 题**",
        f"* 解法长度 min {min(L)} · 中位 {sorted(L)[len(L)//2]} · max {max(L)}",
        f"* 原始 {len(rows)} 条 / {len(got)} 个文件",
    ]), encoding="utf-8")
    print(f"→ {OUT}（{len(out)} 题）· 中位解法 {sorted(L)[len(L)//2]} 字")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
