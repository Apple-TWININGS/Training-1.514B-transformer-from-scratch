#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""MT-Bench 评测（LMSYS 的离线版，2026-11-17）

口径与官方一致：
  · 80 题 × 2 轮（第二轮的 prompt 带上第一轮的回答）
  · 裁判：MT-Bench 官方 single-answer grading 提示词，1–10 分
  · 有参考答案就参考（gpt-4 的 reference），没有就用「无参考」打分
  · 最终报 8 个类别均分与总分（官方总分 = 两轮均分再平均）

用法（在 GPU 机上）：
  python ops/eval/_mtbench.py --ckpt /root/autodl-tmp/ckpt1p5/sft_v3.pt \
      --judge-base https://api.deepseek.com/v1 --judge-model deepseek-v4-pro \
      --judge-key-env JUDGE_KEY --out /root/autodl-tmp/eval/mtbench_v3.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# ── 官方判分提示词（fastchat/llm_judge）───────────────────────────────
PROMPT_WITH_REF = """Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".

[Question]
{question}

[The Start of Reference Answer]
{ref}
[The End of Reference Answer]

[The Start of Assistant's Answer]
{answer}
[The End of Assistant's Answer]"""

PROMPT_NO_REF = """Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider helpfulness, relevance, accuracy, depth, creativity, and level of detail. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".

[Question]
{question}

[The Start of Assistant's Answer]
{answer}
[The End of Assistant's Answer]"""


# ── 模型加载（复用 610 评测的逻辑）────────────────────────────────────
def load_model(ckpt: str):
    """复用 _eval610.build（它会剥 compile/DDP 前缀、合并 arch、推 tie）"""
    sys.path.insert(0, str(ROOT))
    from ops.eval._eval610 import build  # noqa: E402
    model = build(ckpt)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    return model, tok, {}


def chat(model, tok, turns: list[str], max_new: int = 512) -> str:
    """单轮生成；turns 是已经拼好的对话历史（last 是当前 user 消息）。"""
    from ops.eval._eval610 import gen  # noqa: E402
    prompt = ""
    for i, t in enumerate(turns):
        prompt += ("问：" if i % 2 == 0 else "答：") + t + "\n"
    prompt += "答："
    return gen(model, tok, prompt, max_new=max_new)


# ── 裁判 ──────────────────────────────────────────────────────────────
def judge(base: str, key: str, model: str, prompt: str, retries: int = 4) -> float | None:
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 1024,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {key}",
                                                  "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            txt = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            m = re.search(r"\[\[(\d+(?:\.\d+)?)\]\]", txt)
            if m:
                return float(m.group(1))
            m = re.search(r"rating[^0-9]{0,12}(\d+(?:\.\d+)?)", txt, re.I)
            if m:
                return float(m.group(1))
        except Exception:  # noqa: BLE001
            time.sleep(2 * (i + 1))
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge-base", default="https://api.deepseek.com/v1")
    ap.add_argument("--judge-model", default="deepseek-v4-pro")
    ap.add_argument("--judge-key-env", default="JUDGE_KEY")
    ap.add_argument("--data-dir", default=str(ROOT / "dist/mtbench"))
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试）")
    a = ap.parse_args()

    data = pathlib.Path(a.data_dir)
    qs = [json.loads(l) for l in (data / "question.jsonl").open(encoding="utf-8")]
    refs = {}
    rp = data / "reference.jsonl"
    if rp.is_file():
        for l in rp.open(encoding="utf-8"):
            r = json.loads(l)
            refs[r.get("question_id")] = r.get("choices") or []
    if a.limit:
        qs = qs[:a.limit]

    key = os.environ.get(a.judge_key_env, "")
    if not key:
        raise SystemExit(f"没设裁判 key：{a.judge_key_env}")

    model, tok, _cfg = load_model(a.ckpt)
    print(f"{a.ckpt}: {len(qs)} 题 · 裁判 {a.judge_model}", flush=True)

    records = []
    t0 = time.time()
    for n, q in enumerate(qs, 1):
        turns = q["turns"]
        answers = []
        #: 第一轮
        a1 = chat(model, tok, [turns[0]], a.max_new)
        answers.append(a1)
        #: 第二轮（把第一轮问答拼进去）
        if len(turns) > 1:
            a2 = chat(model, tok, [turns[0], a1, turns[1]], a.max_new)
            answers.append(a2)
        scores = []
        for ti, (qt, at) in enumerate(zip(turns, answers)):
            ref = None
            if q["question_id"] in refs and ti < len(refs[q["question_id"]]):
                ref = refs[q["question_id"]][ti]["turns"][ti]
            tpl = PROMPT_WITH_REF if ref else PROMPT_NO_REF
            p = tpl.format(question=qt, ref=ref or "", answer=at)
            s = judge(a.judge_base, key, a.judge_model, p)
            scores.append(s)
        records.append({"question_id": q["question_id"], "category": q["category"],
                        "turns": turns, "answers": answers, "scores": scores})
        print(f"  [{n}/{len(qs)}] {q['category']:<11} {scores}  {int(time.time()-t0)}s", flush=True)

    #: 统计
    cats: dict[str, list[float]] = {}
    for r in records:
        for s in r["scores"]:
            if s is not None:
                cats.setdefault(r["category"], []).append(s)
    summary = {
        "ckpt": a.ckpt, "judge": a.judge_model, "n_questions": len(records),
        "categories": {k: round(sum(v) / len(v), 2) for k, v in cats.items()},
        "overall": round(sum(sum(v) for v in cats.values()) / max(1, sum(len(v) for v in cats.values())), 2),
        "records": records,
    }
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n=== MT-Bench 结果 ===")
    for k, v in sorted(summary["categories"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:<12}{v:.2f}")
    print(f"  {'总分':<12}{summary['overall']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
