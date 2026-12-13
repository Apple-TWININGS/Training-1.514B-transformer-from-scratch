# -*- coding: utf-8 -*-
"""把短答 SFT 样本改写成“结构化长答”，并做事实校验（2026-12-13）

目标：模型不仅答对，还要“讲清楚”（结论先行 + 分点依据），而不是一句话打发用户。

用法（CPU 即可）：
  python ops/sft/_gen_long_answers.py \
    --sft /root/autodl-tmp/sft/mix_v5.factfix.jsonl \
    --out /root/autodl-tmp/sft/long_regen_5k.jsonl \
    --n 5000 --workers 10 \
    --tags knowledge,know,wikidata,k12,domain_oss,domain_policy,law_qa,biz

规则：
- 只取事实型 tag、且原答案是短答（<=200 字）的样本
- 用 DeepSeek 重写为 200–500 字结构化答案（结论先行 + 2–5 点依据 + 不确定处说明）
- 重写后再做一次事实核查，通过才保留
- 输出 {"prompt","answer","tag":"long_regen","src_tag":...}
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
if not KEY:
    kp = pathlib.Path("/root/.ds_key")
    if kp.exists():
        KEY = kp.read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"

GEN_SYS = ("你是资深领域顾问，面向真实用户回答问题。要求：先给结论，再分 2–5 点说明依据/步骤/注意事项；"
           "涉及数字、法条、专有名词时给出口径；不确定的部分明确说明“不确定”，绝不编造；"
           "全文 200–500 字，用自然段落或分点，不要只写一句话，不要复述问题。")
CHK_SYS = ("你是严格事实审核员。判断答案是否存在明显事实错误（数字错、概念错、与专业/常识冲突）。有则 yes，否则 no。只输出 yes 或 no。")


def call(sys_prompt: str, user: str) -> str:
    body = {"model": "deepseek-chat", "temperature": 0.3,
            "messages": [{"role": "system", "content": sys_prompt},
                         {"role": "user", "content": user}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"].strip()


def fix_one(d):
    q = str(d.get("prompt") or "")
    try:
        ans = call(GEN_SYS, f"问题：{q[:700]}\n请给出结构化回答。")
    except Exception:
        return None
    if len(ans) < 150:
        return None
    try:
        chk = call(CHK_SYS, f"问题：{q[:400]}\n答案：{ans[:1200]}").lower()
    except Exception:
        return None
    if chk.startswith("y"):
        return None
    return {"prompt": q, "answer": ans, "tag": "long_regen", "src_tag": d.get("tag")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tags", default="knowledge,know,wikidata,k12,domain_oss,domain_policy,law_qa,biz")
    a = ap.parse_args()

    tags = set(t.strip() for t in a.tags.split(",") if t.strip())
    cands = []
    for line in pathlib.Path(a.sft).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("tag") in tags and 15 <= len(str(d.get("answer") or "")) <= 200:
            cands.append(d)
    print("候选短答:", len(cands))
    random.Random(17).shuffle(cands)
    sample = cands[: a.n]

    kept = 0
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, nd in enumerate(ex.map(fix_one, sample), 1):
            if nd:
                f.write(json.dumps(nd, ensure_ascii=False) + "\n")
                kept += 1
            if i % 200 == 0:
                print(f"  {i}/{len(sample)} kept={kept}", flush=True)
    print(f"done: {kept}/{len(sample)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
