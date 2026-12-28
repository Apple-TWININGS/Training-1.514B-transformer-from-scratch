#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V33 DPO stage-1: self-generate 4-8 translation candidates per source sentence.

Uses the V33 SFT checkpoint (the current translation model), samples G
candidates at T=0.9 / top_p=0.95 for a stratified subset of the V33 translation
sources, and stores the source body + reference translation so COMET-22 can
score every candidate afterwards.

Output JSONL (one row per source):
  {"id", "prompt", "body", "reference", "direction", "src", "candidates": [str...],
   "tokens": [...], "gen": {...}}

Usage:
  python ops/sft/_gen_v33_dpo_candidates.py \
    --ckpt /root/autodl-tmp/experts_v23/reasoning_v33_mt.pt \
    --data /root/autodl-tmp/quality_new_experts/mt_v33/translation_v33.gated.jsonl \
    --out /root/autodl-tmp/quality_new_experts/mt_v33/dpo_generations.jsonl \
    --num-sources 600 --group 6 --max-new 96
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import pathlib
import random
import re
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EOS = 1


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def extract_body(prompt: str) -> str:
    p = str(prompt or "").strip()
    m = re.search(r"把[「“\"'](.+?)[」”\"']\s*(?:翻成|翻译成|译成)", p, re.S)
    if m:
        return m.group(1).strip()
    m = re.search(r"Translate into Chinese:\s*'(.+?)'\s*$", p, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"^[^：:\n]*[：:]\s*(.+)$", p, re.S)
    if m:
        return m.group(1).strip()
    return p


@torch.no_grad()
def sample_group(model, tok, prompt: str, group: int, max_new: int,
                 temp: float = 0.9, top_p: float = 0.95, device: str = "cuda"):
    """Same sampler as ops/train/_grpo.py: decode G candidates in one batch."""
    ids = tok.encode(prompt).ids
    if len(ids) > 3600:
        ids = ids[-3600:]
    x = torch.tensor([ids] * group, dtype=torch.long, device=device)
    past = None
    outs = [[] for _ in range(group)]
    done = [False] * group
    for _ in range(max_new):
        cur = x[:, -1:] if past is not None else x
        o = model(cur, past, use_cache=True)
        logits, past = o if isinstance(o, tuple) and len(o) == 2 else (o, None)
        nt = logits[:, -1, :].float() / max(temp, 1e-6)
        probs = torch.softmax(nt, dim=-1)
        sp, si = torch.sort(probs, descending=True, dim=-1)
        keep = torch.cumsum(sp, dim=-1) <= top_p
        keep[:, 0] = True
        mask = torch.zeros_like(keep)
        mask.scatter_(1, si, keep)
        probs = probs * mask
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        nxt = torch.multinomial(probs, 1).squeeze(1)
        for i in range(group):
            if done[i]:
                nxt[i] = EOS
            else:
                outs[i].append(int(nxt[i]))
                if int(nxt[i]) == EOS:
                    done[i] = True
        if all(done):
            break
        x = nxt.view(group, 1)
    res = []
    for gen in outs:
        body = gen[:-1] if gen and gen[-1] == EOS else gen
        res.append({"text": tok.decode(body).strip(), "tokens": len(body)})
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--num-sources", type=int, default=600)
    ap.add_argument("--group", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--min-ref-tokens", type=int, default=4)
    ap.add_argument("--max-ref-tokens", type=int, default=80)
    ap.add_argument("--max-prompt-tokens", type=int, default=260)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-log", type=int, default=20)
    a = ap.parse_args(argv)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    rng = random.Random(a.seed)

    rows = []
    with open(a.data, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("prompt") or not r.get("answer"):
                continue
            ref_tok = len(tok.encode(str(r["answer"])).ids)
            if not (a.min_ref_tokens <= ref_tok <= a.max_ref_tokens):
                continue
            if len(tok.encode(str(r["prompt"])).ids) > a.max_prompt_tokens:
                continue
            rows.append({"row": r, "ref_tok": ref_tok})

    # ---- stratified sample by (direction, src) --------------------------------
    buckets: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for x in rows:
        r = x["row"]
        buckets[(str(r.get("direction")), str(r.get("src")))].append(x)
    for v in buckets.values():
        rng.shuffle(v)
    total = sum(len(v) for v in buckets.values())
    picked: list[dict] = []
    taken: dict[tuple[str, str], int] = {}
    for k, v in sorted(buckets.items()):
        n = min(len(v), int(round(a.num_sources * len(v) / max(1, total))))
        picked.extend(v[:n])
        taken[k] = n
    # top up to num_sources from the largest remaining buckets
    while len(picked) < a.num_sources:
        room = sorted(((len(v) - taken[k], k) for k, v in buckets.items() if len(v) > taken[k]), reverse=True)
        if not room:
            break
        k = room[0][1]
        need = min(a.num_sources - len(picked), len(buckets[k]) - taken[k])
        picked.extend(buckets[k][taken[k]: taken[k] + need])
        taken[k] += need
    rng.shuffle(picked)
    print(f"[select] pool={len(rows)} buckets={len(buckets)} picked={len(picked)}", flush=True)
    print("[select] by key:", dict(collections.Counter((p["row"].get("direction"), p["row"].get("src")) for p in picked)), flush=True)

    ev = _load("ev610", "ops/eval/_eval610.py")
    model = ev.build(a.ckpt).to(a.device).eval()
    print(f"[model] loaded {a.ckpt}", flush=True)
    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_gen = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for i, x in enumerate(picked, 1):
            r = x["row"]
            prompt = str(r["prompt"])
            body = extract_body(prompt)
            torch.manual_seed(a.seed + i)
            cands = sample_group(model, tok, prompt, a.group, a.max_new, a.temp, a.top_p, a.device)
            # dedupe by text, keep order
            seen, uniq = set(), []
            for c in cands:
                t = c["text"]
                if not t or t in seen:
                    continue
                seen.add(t)
                uniq.append(c)
            rec = {
                "id": f"v33dpo_{i:05d}", "prompt": prompt, "body": body,
                "reference": str(r["answer"]),
                "direction": r.get("direction"), "src": r.get("src"),
                "candidates": [c["text"] for c in uniq],
                "tokens": [c["tokens"] for c in uniq],
                "gen": {"group": a.group, "max_new": a.max_new, "temp": a.temp,
                        "top_p": a.top_p, "seed": a.seed, "ckpt": a.ckpt},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_gen += len(uniq)
            if i % 25 == 0 or i == len(picked) or i <= 3:
                el = time.time() - t0
                print(f"  [{i}/{len(picked)}] cands={len(uniq)} · {el / i:.2f}s/src · eta {(len(picked) - i) * el / i / 60:.1f}min", flush=True)
            if i <= 3 and a.limit_log:
                print("   src:", body[:80], "| ref:", str(r["answer"])[:80], flush=True)
                for c in uniq[:3]:
                    print("   cand:", c["text"][:100], flush=True)
    print(f"[done] sources={len(picked)} candidates={n_gen} in {(time.time() - t0) / 60:.1f} min -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
