# -*- coding: utf-8 -*-
"""PTTB-600（长尾植物分类知识，中文单选题）评测（2026-11-18）

数据：Zenodo 22253941 的 `question_bank/pttb600_question_bank_full_with_answers.jsonl`
      600 题，字段 `stem_zh` / `options_zh`（dict A–D）/ `final_answer_key`（如 `['D']`）。
判据：四选一，支持两种打分
      `--score gen`     让它生成一个字母；
      `--score logprob` 对每个选项算 logprob 取最大（无位置偏置，推荐对外报这个）。

用法（051，GPU）：
  python ops/eval/_eval_pttb.py --ckpt /root/autodl-tmp/sft_v4.pt \
      --data /root/autodl-tmp/pttb/PTTB600_reproducibility_package/question_bank/pttb600_question_bank_full_with_answers.jsonl \
      --score logprob --out /root/autodl-tmp/pttb/sft_v4_logprob.json
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ops" / "eval"))

from _eval_mcq import build, gen_batch, score_options  # noqa: E402

LETTERS = "ABCD"


def opts_of(row: dict) -> dict[str, str]:
    raw = row.get("options_zh")
    if isinstance(raw, dict):
        return {k: str(v) for k, v in raw.items() if str(k) in LETTERS}
    txt = str(raw or "")
    return dict(re.findall(r"['\"]?([ABCD])['\"]?\s*[:：]\s*['\"](.*?)['\"](?:,|})", txt))


def render(stem: str, opts: dict[str, str]) -> str:
    body = "\n".join(f"{k}. {opts.get(k, '')}" for k in LETTERS)
    return f"问：{stem}\n{body}\n只输出一个字母（A/B/C/D），不要解释。\n答案："


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--score", default="logprob", choices=["gen", "logprob"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = [json.loads(l) for l in pathlib.Path(a.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    print(f"[{time.strftime('%H:%M:%S')}] PTTB-600：{len(rows)} 题 · score={a.score}", flush=True)

    model, tok = build(pathlib.Path(a.ckpt))
    ok, per_track, out_rows = 0, collections.Counter(), []
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]
        prompts = [render(r["stem_zh"], opts_of(r)) for r in chunk]
        if a.score == "logprob":
            #: 复用 logprob 打分：需要把选项文本塞进 chunk
            fake = [{"A": opts_of(r).get("A", ""), "B": opts_of(r).get("B", ""),
                     "C": opts_of(r).get("C", ""), "D": opts_of(r).get("D", "")} for r in chunk]
            preds = score_options(model, tok, prompts, fake)
        else:
            preds = []
            for o in gen_batch(model, tok, prompts, max_new=6):
                m = re.search(r"[ABCD]", o.strip()[:12].upper())
                preds.append(m.group(0) if m else "?")
        for r, p in zip(chunk, preds):
            gold = str(r.get("final_answer_key") or "").strip("[]'\" ")
            gold = gold[:1].upper() or "?"
            good = p == gold
            ok += good
            per_track[r.get("benchmark_track", "?")] += good
            out_rows.append({"qid": r.get("question_id"), "track": r.get("benchmark_track"),
                             "gold": gold, "pred": p, "ok": good})
        if (i // a.batch) % 10 == 0:
            print(f"  {min(i + a.batch, len(rows))}/{len(rows)}  acc={100*ok/max(1,i+len(chunk)):.1f}%", flush=True)

    acc = 100 * ok / len(rows)
    n_track = collections.Counter(r.get("benchmark_track", "?") for r in rows)
    res = {"ckpt": a.ckpt, "score": a.score, "n": len(rows), "ok": ok, "acc": round(acc, 1),
           "chance": 25.0,
           "by_track": {k: {"n": n_track[k], "ok": per_track[k],
                            "acc": round(100 * per_track[k] / n_track[k], 1)} for k in n_track},
           "pred_dist": dict(collections.Counter(r["pred"] for r in out_rows)),
           "rows": out_rows}
    pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n总分 {ok}/{len(rows)} = {acc:.1f}%（随机 25%）")
    for k, v in res["by_track"].items():
        print(f"  {k:12s} {v['ok']:3d}/{v['n']:3d} = {v['acc']:5.1f}%")
    print(f"→ {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
