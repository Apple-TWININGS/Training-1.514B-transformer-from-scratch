#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下 LeetCode 全量题库（HF 镜像），转成 SFT 代码样本。

来源（2026-10-30 实测可用）
    newfacade/LeetCodeDataset        train/test 两个 jsonl
    greengerong/leetcode             leetcode-train.jsonl（多语言题解）

口径
----
* 只要**中文或英文题干 + 参考解法**，每题的解法保留一种（长度取中的，避免塞满 20 种语言）；
* 输出 `docs/sft/leetcode.jsonl`：`{"prompt": ..., "answer": ...}`，prompt 带题号与难度；
* 同时落 `docs/sft/leetcode_stats.md`。

用法
----
    set HF_ENDPOINT=https://hf-mirror.com
    python ops/sft/_dl_leetcode.py
"""
from __future__ import annotations

import json
import os
import pathlib

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

OUT = pathlib.Path("docs/sft/leetcode.jsonl")
STATS = pathlib.Path("docs/sft/leetcode_stats.md")
CACHE = pathlib.Path(r"D:\_leetcode_raw")


def main() -> int:
    from huggingface_hub import hf_hub_download

    CACHE.mkdir(parents=True, exist_ok=True)
    files = [
        ("newfacade/LeetCodeDataset", "LeetCodeDataset-train.jsonl"),
        ("newfacade/LeetCodeDataset", "LeetCodeDataset-test.jsonl"),
        ("greengerong/leetcode", "leetcode-train.jsonl"),
    ]
    local = {}
    for repo, fn in files:
        try:
            p = hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset",
                                local_dir=str(CACHE / repo.replace("/", "__")))
            local[f"{repo}/{fn}"] = p
            print(f"  OK {repo}/{fn} → {p}")
        except Exception as e:  # noqa: BLE001
            print(f"  失败 {repo}/{fn}: {type(e).__name__}: {e}")

    rows: list[dict] = []
    for key, p in local.items():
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
                rows.append({"source": key, "raw": d})
        print(f"  {key}: {n} 条")

    # 统一抽取：尽量拿到 题面/难度/题号/代码
    out: list[dict] = []
    for r in rows:
        d = r["raw"]
        q = (d.get("problem_description") or d.get("question") or d.get("content")
             or d.get("description") or d.get("title") or "")
        code = ""
        for k in ("solution", "answer", "code", "python", "java", "cpp"):
            v = d.get(k)
            if isinstance(v, str) and len(v) > 40:
                code = v
                break
        if not code and isinstance(d.get("solutions"), dict):
            vals = [v for v in d["solutions"].values() if isinstance(v, str) and len(v) > 40]
            vals.sort(key=len)
            code = vals[len(vals) // 2] if vals else ""
        if not q or len(code) < 40:
            continue
        title = d.get("problem_title") or d.get("title") or d.get("name") or ""
        diff = d.get("difficulty") or d.get("problem_difficulty") or ""
        pid = d.get("problem_id") or d.get("id") or d.get("questionId") or ""
        prompt = f"用 Python 解答这道 LeetCode 题，只给代码：\n{title}"
        if pid:
            prompt += f"（#{pid}）"
        if diff:
            prompt += f"\n难度：{diff}"
        prompt += f"\n\n{q[:1200]}"
        out.append({"prompt": prompt, "answer": code,
                    "_meta": {"source": r["source"], "pid": str(pid), "difficulty": str(diff)}})

    # 去重（同题号）
    seen: set[str] = set()
    uniq = []
    for r in out:
        k = r["_meta"]["pid"] or r["prompt"][:60]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in uniq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    L = [len(r["answer"]) for r in uniq]
    STATS.write_text("\n".join([
        "# LeetCode 全量题库 → SFT", "",
        f"* 抓到 **{len(uniq)}** 题（去重后）",
        f"* 解法长度：min {min(L) if L else 0} · 中位 {sorted(L)[len(L)//2] if L else 0} · max {max(L) if L else 0}",
        f"* 原始文件：{len(local)} 个",
        "", "来源文件：", *[f"* `{k}`" for k in local],
    ]), encoding="utf-8")
    print(f"→ {OUT}（{len(uniq)} 题）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
