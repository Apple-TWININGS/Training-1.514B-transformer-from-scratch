"""用 DeepSeek 当裁判，给 bench_100 的答案打分。

为什么必须换裁判
----------------
关键词判分在逻辑题上**结构性失效**：模型乱文里必然出现题目回显的数字
（"100万""10个数"）和泛化词（"说谎""真话"），于是被判分器当成命中。

2026-11-05 人工复核 16 题时确认：
  L10 自动 1.0 → 实际是"疯狂0的方法"
  L16 自动 1.0 → 实际只复述了题目
  L14 自动 0.5 → 实际答案是"第七名"（错）

**「提到了词」和「答对了」是两件事，关键词判分区分不了。**

裁判设计
--------
每条答案连同**参考答案 + 评分要点**一起送给裁判，要求：
  · 只输出 JSON：{"score": 0|0.5|1, "reason": "..."}
  · 严格按要点判，不因措辞不同而扣分
  · 答非所问/编造/退化 → 0

为什么便宜：200 题 × 约 1500 token ≈ 30 万 token ≈ **¥3–5**
而重新训练一次是 ¥3,857。**用 ¥5 换可信评测，是整个项目最高杠杆的动作。**

用法
----
    export DEEPSEEK_API_KEY=sk-xxx
    python _judge_bench100.py --answers a.jsonl --bench ../docs/bench/bench_100_v1.json \
        --model arm_v7b --out scored.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import re
import time
import urllib.error
import urllib.request

API = "https://api.deepseek.com/chat/completions"

JUDGE_SYSTEM = """你是严格的评测裁判。给定【题目】【参考答案】【评分要点】【选手回答】，你只输出一个 JSON：
{"score": 0 | 0.5 | 1, "reason": "不超过30字"}

判分标准：
- 1 分：结论正确，且关键推理或依据与参考答案一致（措辞不同不扣分）
- 0.5 分：方向对但结论不完整、或只答出部分要点
- 0 分：结论错误 / 答非所问 / 编造事实或条文 / 输出退化（重复、乱码、中英混杂无意义）

特别注意：
- 选手回答里出现题目原文的数字或词语，**不构成答对**
- 编造出题目里没有的实体（人名、标准号、条文）→ 直接 0
- 只复述题目、没有给出答案 → 0
只输出 JSON，不要任何其它文字。"""


def call(key: str, prompt: str, model: str, retries: int = 3) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                     {"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 120,
        "response_format": {"type": "json_object"},
    }).encode()
    for att in range(retries):
        try:
            req = urllib.request.Request(
                API, data=body,
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode())
            txt = d["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", txt, re.S)
            if not m:
                return {"score": 0, "reason": "裁判无JSON"}
            return json.loads(m.group(0))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503) and att < retries - 1:
                time.sleep(2 ** att * 2)
                continue
            return {"score": 0, "reason": f"HTTP{exc.code}"}
        except Exception as exc:
            if att == retries - 1:
                return {"score": 0, "reason": type(exc).__name__}
            time.sleep(2 ** att)
    return {"score": 0, "reason": "retry"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--bench", default="<HOME>/repo/docs/bench/bench_100_v1.json")
    ap.add_argument("--out", default="")
    ap.add_argument("--model", default="unknown")
    ap.add_argument("--judge", default="deepseek-chat")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--cats", default="logic,regs,contract,calc")
    a = ap.parse_args()

    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("DS_API_KEY")
    if not key:
        print("❌ 缺 DEEPSEEK_API_KEY")
        return 2

    bench = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    refs = {}
    for cat in ("logic", "regs", "contract", "calc"):
        for it in bench.get(cat) or []:
            ref = it.get("a") or it.get("expected") or it.get("gold") or it.get("answer") or ""
            refs[it["id"]] = {
                "cat": cat, "q": it.get("q", ""),
                "ref": json.dumps(ref, ensure_ascii=False) if not isinstance(ref, str) else ref,
                "rubric": it.get("rubric", ""),
            }

    rows = [json.loads(l) for l in pathlib.Path(a.answers).open(encoding="utf-8") if l.strip()]
    want = set(a.cats.split(","))
    todo = [r for r in rows if r.get("cat") in want]
    print(f"待判 {len(todo)} 条（类别 {sorted(want)}）· 并发 {a.concurrency}")

    def make_prompt(r: dict) -> str:
        m = refs.get(r["id"], {})
        return (f"【题目】\n{m.get('q','')}\n\n"
                f"【参考答案】\n{m.get('ref','')}\n\n"
                f"【评分要点】\n{m.get('rubric','')}\n\n"
                f"【选手回答】\n{(r.get('answer') or '')[:1500]}\n\n"
                f"请输出 JSON。")

    out_rows, t0 = [], time.time()
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(call, key, make_prompt(r), a.judge): r for r in todo}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            r = futs[fut]
            v = fut.result()
            sc = v.get("score", 0)
            try:
                sc = float(sc)
            except Exception:
                sc = 0.0
            sc = max(0.0, min(1.0, sc))
            out_rows.append({**r, "judge_score": sc, "judge_reason": str(v.get("reason", ""))[:80]})
            if i % 25 == 0:
                print(f"  {i}/{len(todo)} · {(time.time()-t0)/i:.2f}s/条", flush=True)

    #: 汇总
    per = {}
    for cat in ("logic", "regs", "contract", "calc"):
        sel = [r for r in out_rows if r["cat"] == cat]
        per[cat] = (sum(r["judge_score"] for r in sel), len(sel))
    tot = sum(v[0] for v in per.values())
    n_all = sum(v[1] for v in per.values())

    print(f"\n===== {a.model}（DeepSeek 裁判）=====")
    for cat, (s, n) in per.items():
        print(f"  {cat:9s} {s:5.1f} / {n:3d}  ({s/max(n,1)*100:5.1f}%)")
    print(f"  {'合计':9s} {tot:5.1f} / {n_all:3d}  ({tot/max(n_all,1)*100:5.1f}%)")

    out = pathlib.Path(a.out or a.answers.replace(".jsonl", ".judged.json"))
    out.write_text(json.dumps({"model": a.model, "judge": a.judge,
                               "total": tot, "max": n_all,
                               "per_category": {k: {"score": v[0], "n": v[1]}
                                                for k, v in per.items()},
                               "items": out_rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
