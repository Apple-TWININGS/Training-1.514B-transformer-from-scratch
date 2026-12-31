# -*- coding: utf-8 -*-
"""C-Eval full val (52 subjects, 1,346 questions) for V16 on 051.

Protocol
--------
* Official C-Eval "answer-only prompt" (C-Eval README), Chinese subject name from
  the official subject_mapping.json, A-D option lines, ending with "答案：".
* --shots 0 : zero-shot (primary; matches V16's CMMLU zero-shot eval and the
              zero-shot column of the official C-Eval val table).
* --shots 5 : 5-shot, using the 5 official dev exemplars per subject
              (answer-only demos, explanations NOT included; leaderboard setting).
* Decoding : greedy, max_new=6 tokens, KV cache, fp32 model via
             /root/repo/ops/eval/_eval610.py build() -- EXACTLY the V16 CMMLU
             full script's decoding/parsing, only the prompt changes.
* Parsing  : first A/B/C/D letter in the decoded continuation (same as V16 CMMLU).

Outputs: <out>.json (summary + per-subject + per-category), <out>.jsonl (per item).

Run (on 051, /root/miniconda3/bin/python):
  python /root/autodl-tmp/_ceval_full_v16.py --shots 0 \
      --out /root/autodl-tmp/ceval/results/v16_ceval_val_0shot.json
  python /root/autodl-tmp/_ceval_full_v16.py --shots 5 \
      --out /root/autodl-tmp/ceval/results/v16_ceval_val_5shot.json
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _ceval_lib as L  # noqa: E402

CKPT = "/root/autodl-tmp/ckpt_sft_233000_v16_cmmlu_official.pt"
DATA = "/root/autodl-tmp/ceval/ceval-exam"
MAPPING = "/root/autodl-tmp/ceval/subject_mapping.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--mapping", default=MAPPING)
    ap.add_argument("--shots", type=int, default=0, choices=[0, 5])
    ap.add_argument("--max-new", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="per-subject cap for smoke tests; 0=all")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t_all = time.time()
    import pandas as pd
    import torch
    from tokenizers import Tokenizer

    sys.path.insert(0, "/root/repo")
    spec = importlib.util.spec_from_file_location("ev610", "/root/repo/ops/eval/_eval610.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    TOK = Tokenizer.from_file(ev.TOK)
    EOS = ev.EOS
    mapping = json.loads(pathlib.Path(a.mapping).read_text(encoding="utf-8"))
    data_dir = pathlib.Path(a.data)
    subjects = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    assert len(subjects) == 52, len(subjects)
    assert all(s in mapping for s in subjects)

    # load everything up-front; verify total is the full 1,346-question val split
    table = {}
    total_available = 0
    for s in subjects:
        val = pd.read_parquet(data_dir / s / "val-00000-of-00001.parquet")
        dev = pd.read_parquet(data_dir / s / "dev-00000-of-00001.parquet")
        table[s] = (val.to_dict("records"), dev.to_dict("records"))
        total_available += len(val)
    assert total_available == 1346, total_available
    if a.limit:
        print(f"[WARN] --limit {a.limit} is a SMOKE TEST ONLY, not a full-val number", flush=True)

    print(f"[{time.strftime('%H:%M:%S')}] loading model {a.ckpt} ...", flush=True)
    t_load = time.time()
    m = ev.build(a.ckpt)
    load_sec = time.time() - t_load
    dev_name = torch.cuda.get_device_name(0)
    print(f"model loaded in {load_sec:.1f}s on {dev_name} · "
          f"{sum(p.numel() for p in m.parameters())/1e6:.0f}M params", flush=True)

    @torch.no_grad()
    def gen(prompt: str, max_new: int = 6) -> str:
        # Identical to /root/autodl-tmp/pilot/_cmmlu_full_v16.py::gen
        ids = TOK.encode(prompt).ids
        out = list(ids)
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        past = None
        for _ in range(max_new):
            cur = x[:, -1:] if past is not None else x[:, -2048:]
            o = m(cur, past, use_cache=True)
            if isinstance(o, tuple):
                lg, past = (o[0], o[1]) if len(o) >= 2 else (o[0], None)
            else:
                lg, past = o, None
            nxt = int(torch.argmax(lg[0, -1]).item())
            if nxt == EOS:
                break
            out.append(nxt)
            x = torch.tensor([nxt], dtype=torch.long, device="cuda").view(1, 1)
        return TOK.decode(out[len(ids):]).strip()

    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path.with_suffix(".jsonl")
    t0 = time.time()
    ok_total = 0
    n_total = 0
    per_subject = {}
    pred_dist = collections.Counter()
    unparsed = 0
    strict_agree = 0
    strict_ok = 0
    follow = 0
    cat_rows = collections.defaultdict(lambda: {"n": 0, "ok": 0, "subj_acc": []})
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for si, s in enumerate(subjects, 1):
            val, dev = table[s]
            if a.limit:
                val = val[: a.limit]
            cn = mapping[s][1]
            cat = mapping[s][2]
            demos = dev[:5] if a.shots == 5 else ()
            assert a.shots != 5 or len(demos) == 5
            ok = 0
            ts = time.time()
            for r in val:
                prompt = L.render_prompt(r, cn, demos)
                raw = gen(prompt, a.max_new)
                gold = L.gold_letter(r)
                pred = L.parse_pred(raw)
                pred_strict = L.parse_pred_strict(raw)
                good = pred == gold
                ok += int(good)
                n_total += 1
                ok_total += int(good)
                pred_dist[pred or "?"] += 1
                unparsed += int(pred == "")
                strict_agree += int(pred_strict == pred)
                strict_ok += int(pred_strict == gold)
                follow += int(L.answer_only_follow(raw))
                f.write(json.dumps({
                    "subject": s, "category": cat, "id": int(r["id"]),
                    "gold": gold, "pred": pred, "ok": bool(good), "raw": raw,
                    "strict": pred_strict, "follow": bool(L.answer_only_follow(raw)),
                }, ensure_ascii=False) + "\n")
            f.flush()
            n = len(val)
            per_subject[s] = {"n": n, "ok": ok, "acc": ok / n,
                              "cn_name": cn, "category": cat, "sec": round(time.time() - ts, 1)}
            cat_rows[cat]["n"] += n
            cat_rows[cat]["ok"] += ok
            cat_rows[cat]["subj_acc"].append(ok / n)
            print(f"[{si:2d}/{len(subjects)}] {s:42s} {ok:3d}/{n:3d} = {100*ok/n:5.1f}%  "
                  f"({time.time()-ts:.1f}s)  [{ok_total}/{n_total}]", flush=True)

    dur = time.time() - t0
    macro = sum(v["acc"] for v in per_subject.values()) / len(per_subject)
    cats = {}
    for c, d in cat_rows.items():
        cats[c] = {"n_subjects": len(d["subj_acc"]), "n": d["n"], "ok": d["ok"],
                   "micro_acc": d["ok"] / d["n"],
                   "macro_acc": sum(d["subj_acc"]) / len(d["subj_acc"])}
    summary = {
        "ckpt": a.ckpt,
        "ckpt_size_bytes": os.path.getsize(a.ckpt),
        "tokenizer": ev.TOK,
        "dataset": "ceval/ceval-exam val split (52 subjects, full)",
        "prompt": "official C-Eval answer-only prompt (C-Eval README), 中文科目名",
        "prompt_template": ("以下是中国关于{科目}考试的单项选择题，请选出其中的正确答案。\n\n"
                            "[k-shot dev demos: 题目\\nA. ...\\nD. ...\\n答案：X\\n\\n]"
                            "{题目}\\nA. ...\\nB. ...\\nC. ...\\nD. ...\\n答案："),
        "shots": a.shots,
        "decode": {"greedy": True, "max_new": a.max_new, "kv_cache": True, "dtype": "float32",
                   "context_cap": 2048, "repetition_penalty": None, "device": "cuda"},
        "parse": "first of A/B/C/D in decoded continuation (same as V16 CMMLU full)",
        "limit_per_subject": a.limit or None,
        "n_subjects": len(subjects),
        "n_items": n_total,
        "n_ok": ok_total,
        "micro_acc": ok_total / max(1, n_total),
        "macro_acc": macro,
        "categories": cats,
        "pred_dist": dict(pred_dist),
        "unparsed": unparsed,
        "strict_parser_agree": strict_agree,
        "strict_parser_acc": strict_ok / max(1, n_total),
        "answer_only_follow_rate": follow / max(1, n_total),
        "per_subject": per_subject,
        "load_sec": round(load_sec, 1),
        "eval_sec": round(dur, 1),
        "total_sec": round(time.time() - t_all, 1),
        "sec_per_item": round(dur / max(1, n_total), 4),
        "gpu": dev_name,
        "max_gpu_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n=== C-Eval val · V16 · {a.shots}-shot ===")
    print(f"  {ok_total}/{n_total} = {100*ok_total/max(1,n_total):.2f}% (micro) · "
          f"macro {100*macro:.2f}% · subjects {len(subjects)}")
    for c, d in cats.items():
        print(f"  {c:15s} {d['ok']:4d}/{d['n']:<4d} micro {100*d['micro_acc']:5.1f}% "
              f"macro {100*d['macro_acc']:5.1f}% ({d['n_subjects']} subjects)")
    print(f"  pred_dist {dict(pred_dist)} · unparsed {unparsed} · "
          f"answer-only follow {100*follow/max(1,n_total):.1f}%")
    print(f"  load {load_sec:.1f}s · eval {dur:.1f}s ({dur/max(1,n_total):.3f}s/item) · "
          f"max gpu {summary['max_gpu_alloc_gb']} GB")
    print(f"  -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
