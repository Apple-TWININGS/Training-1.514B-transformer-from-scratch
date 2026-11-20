# -*- coding: utf-8 -*-
"""合并娱乐臂训练集：docx 切块 + 既有 782 续写 + 4 段种子（2026-11-21）

去重阈值 0.8（比构建脚本的 0.6 宽，避免把同源不同段落也删掉）。
输出 docs/sft/novel_style/nvl_train_final.jsonl
"""
from __future__ import annotations

import json
import pathlib
import random
import re
import statistics

R = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")
D = R / "docs/sft/novel_style"
SCRUB = {
    "DeepSeek": "某大模型公司", "deepseek": "某大模型公司", "英伟达": "某显卡公司",
    "NVIDIA": "某显卡公司", "nvidia": "某显卡公司", "老黄": "那位穿皮衣的老板",
    "黄仁勋": "那位穿皮衣的老板", "H100": "某型号加速卡", "A100": "某型号加速卡",
    "B200": "某型号加速卡", "ChatGPT": "某聊天助手", "Qwen": "某开源模型", "Kimi": "某助手",
}


def scrub(s: str) -> str:
    for k, v in SCRUB.items():
        s = s.replace(k, v)
    return s


def sh(s: str, n: int = 8) -> set[str]:
    s = re.sub(r"\s+", "", s)
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def load(p: pathlib.Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


rows: list[dict] = []
# ① docx 切块
rows += [{"prompt": r["prompt"], "answer": scrub(r["answer"]), "src": "docx", "kind": r.get("kind")}
         for r in load(D / "nvl_from_docx.jsonl")]

# ② 既有 782 条续写（抽 350，补足数量）
old = []
for rel in ("docs/sft/novel/novel_cont_docx_545.jsonl",
            "docs/sft/novel/novel_cont_165.jsonl",
            "docs/sft/novel/novel_cont_html_72.jsonl"):
    old += load(R / rel)
random.Random(7).shuffle(old)
for r in old[:350]:
    ans = scrub(str(r.get("answer", "")))
    if len(ans) < 200:
        continue
    rows.append({"prompt": str(r.get("prompt", "请接着往下写。")), "answer": ans,
                 "src": "novel_cont", "kind": "continue"})

# ③ 四段种子（全文，作为「定义风格」的锚点）
for f in sorted(D.glob("seed_00*.md")):
    t = f.read_text(encoding="utf-8")
    if "## 原文" not in t:
        continue
    body = scrub(t.split("## 原文", 1)[1].split("## 风格拆解", 1)[0].strip())
    rows.append({"prompt": f"写一个「{f.stem}」风格的故事，第一人称，结尾反转。",
                 "answer": body, "src": "seed", "kind": "opening"})

# ④ 去重
kept, sigs, dup = [], [], 0
for r in rows:
    s = sh(r["answer"])
    if any(len(s & o) / max(1, len(s | o)) > 0.8 for o in sigs):
        dup += 1
        continue
    sigs.append(s)
    kept.append(r)

#: 给所有样本套上「风格指令」，让模型学到“风格 + 任务”绑定
STYLE_HINT = "用冷幽默、第一人称、数字具体、结尾反转的写法，"
for r in kept:
    pr = r["prompt"]
    if r.get("kind") == "continue" or pr.startswith("请接着往下写"):
        body = pr.replace("请接着往下写。", "").strip()
        r["prompt"] = STYLE_HINT + "接着往下写。\n" + body
    elif not pr.startswith(STYLE_HINT):
        r["prompt"] = STYLE_HINT + pr

random.Random(20261121).shuffle(kept)
out = D / "nvl_train_final.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

lens = [len(r["answer"]) for r in kept]
print(f"最终 {len(kept)} 条（去重丢 {dup}）· 平均 {statistics.mean(lens):.0f} 字 · 中位 {statistics.median(lens):.0f} · 最长 {max(lens)}")
from collections import Counter
print("  来源:", dict(Counter(r["src"] for r in kept)))
print("  任务:", dict(Counter(r.get("kind") for r in kept)))
print("→", out)
