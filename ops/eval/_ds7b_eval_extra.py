# -*- coding: utf-8 -*-
"""Extra evals for Chen-Shen-7B: 610-v3en, WMT23 zh<->en (100/dir), HardBench v1 (90 items).

Usage: python ops/eval/_ds7b_eval_extra.py --which v3en,wmt,hardbench
Outputs under /root/autodl-tmp/eval/ds7b/.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
OUTDIR = pathlib.Path('/root/autodl-tmp/eval/ds7b')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _ds7b_model import generate, load_model  # noqa: E402

WS = re.compile(r"\s+")


def run_v3en(model, tok):
    out = OUTDIR / 'ds7b_chenshen_610v3en.jsonl'
    specs = [('v3', REPO / 'docs/bench/bench300-v3-1123.json', True),
             ('tool', REPO / 'dist/20261122/bench/tool_125.json', False),
             ('supp', REPO / 'dist/20261122/bench/supp_200.json', False)]
    bench = []
    for suite, p, skip_agent in specs:
        items = json.loads(p.read_text(encoding='utf-8'))
        if isinstance(items, dict):
            items = items.get('items') or items.get('questions') or []
        if skip_agent:
            items = [it for it in items if it.get('dim') != 'agent']
        if suite == 'supp':
            items = [it for it in items if it.get('dim') != 'domain']
            gp = REPO / 'docs/bench/general140_v25.jsonl'
            items += [json.loads(x) for x in gp.read_text(encoding='utf-8').splitlines() if x.strip()]
            rp = REPO / 'docs/bench/translation_en_replace6.jsonl'
            repl = {int(it['id']): it for it in
                    (json.loads(x) for x in rp.read_text(encoding='utf-8').splitlines() if x.strip())}
            items = [repl.get(int(it['id']), it) for it in items]
        bench += [(suite, it) for it in items]
    print(f'[v3en] {len(bench)} items', flush=True)
    t0 = time.time()
    with out.open('w', encoding='utf-8') as f:
        for i, (suite, it) in enumerate(bench, 1):
            ans = generate(model, tok, f"问：{it['q']}\n答：", max_new=int(it.get('max_tok') or 96))
            f.write(json.dumps({'suite': suite, 'qid': int(it['id']), 'dim': it.get('dim'),
                                'q': it['q'], 'text': ans}, ensure_ascii=False) + '\n')
            if i % 50 == 0 or i == len(bench):
                print(f'  [v3en] {i}/{len(bench)} {time.time() - t0:.0f}s', flush=True)
    print(f'[v3en] done {out} {time.time() - t0:.0f}s', flush=True)
    return out


ZH2EN = [
    "把下面这句译成英文：{body}", "请把下面这句译成英文：{body}", "译成英文：{body}",
    "把这句话翻译成英文：{body}", "把下面这句中文译成英文：{body}",
    "请将下面的句子翻译成英文：{body}", "Translate the following sentence into English: {body}",
    "Translate this sentence into English: {body}",
]
EN2ZH = [
    "把下面这句译成中文：{body}", "请把下面这句译成中文：{body}", "译成中文：{body}",
    "把这句话翻译成中文：{body}", "把下面这句英文译成中文：{body}",
    "请将下面的句子翻译成中文：{body}", "Translate the following sentence into Chinese: {body}",
    "Translate this sentence into Chinese: {body}",
]


def run_wmt(model, tok, n=100, seed=20261231, data_dir='/root/autodl-tmp/wmt23_data'):
    import pandas as pd
    out = OUTDIR / 'ds7b_chenshen_wmt23.jsonl'
    d = pathlib.Path(data_dir)
    rng = random.Random(seed)
    pairs = []
    for direction, fn, src_key, trg_key in [
        ('zh2en', 'zh-en/test-00000-of-00001.parquet', 'zh', 'en'),
        ('en2zh', 'en-zh/test-00000-of-00001.parquet', 'en', 'zh'),
    ]:
        df = pd.read_parquet(d / fn)
        col = df.columns[0]
        rows = []
        for v in df[col].tolist():
            if not isinstance(v, dict):
                continue
            s, t = str(v.get(src_key, '')).strip(), str(v.get(trg_key, '')).strip()
            if s and t:
                rows.append((s, t))
        rng.shuffle(rows)
        for s, t in rows[:n]:
            pairs.append((direction, s, t))
    rng.shuffle(pairs)
    print(f'[wmt] {len(pairs)} items', flush=True)
    t0 = time.time()
    with out.open('w', encoding='utf-8') as f:
        for i, (direction, src, ref) in enumerate(pairs, 1):
            tmpl = rng.choice(ZH2EN if direction == 'zh2en' else EN2ZH)
            prompt = tmpl.format(body=src)
            hyp = WS.sub(' ', generate(model, tok, prompt, max_new=160, ban=3)).strip()
            f.write(json.dumps({'id': f'wmt23_{i:04d}', 'direction': direction,
                                'source': src, 'reference': ref,
                                'prompt': prompt, 'hyp': hyp}, ensure_ascii=False) + '\n')
            if i % 25 == 0 or i == len(pairs):
                print(f'  [wmt] {i}/{len(pairs)} {time.time() - t0:.0f}s', flush=True)
    print(f'[wmt] done {out} {time.time() - t0:.0f}s', flush=True)
    return out


class ChatAdapter:
    """Flatten messages like OursAdapter: 要求：/问：/答： (single-turn SFT format)."""

    def __init__(self, model, tok):
        self.model = model
        self.tok = tok

    def chat(self, messages, max_new=220):
        parts = []
        for m in messages:
            role, content = m['role'], m['content']
            if role == 'system':
                parts.append('要求：' + content)
            elif role == 'user':
                parts.append('问：' + content)
            else:
                parts.append('答：' + content)
        prompt = '\n'.join(parts) + '\n答：'
        return generate(self.model, self.tok, prompt, max_new=max_new)

    def close(self):
        pass


def run_hardbench(model, tok):
    sys.path.insert(0, str(REPO / 'ops' / 'eval'))
    import _hardbench as HB  # noqa: E402
    out = OUTDIR / 'ds7b_chenshen_hardbench_v1.json'
    data_dir = REPO / 'docs' / 'bench' / 'hardbench_v1'
    dims = list(HB.DIMS)
    data = {d: json.loads((data_dir / f'{d}.json').read_text(encoding='utf-8')) for d in dims}
    adapter = ChatAdapter(model, tok)
    ws_root = pathlib.Path('/root/hardbench_ws_ds7b')
    ws_root.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for dim in dims:
        for item in data[dim]:
            t1 = time.time()
            if dim == 'agent':
                r = HB.run_agent(adapter, ws_root, item)
                r['dim'] = 'agent'
            else:
                mnew = 96 if dim in ('arith', 'table') else 220
                ans = HB.single_turn(adapter, item, max_new=mnew)
                ok, why, strict = HB.score_single(dim, item, ans)
                r = {'id': item['id'], 'dim': dim, 'success': ok, 'strict': strict,
                     'why': why, 'answer': ans[:300], 'turns': 1}
            r['secs'] = round(time.time() - t1, 2)
            rows.append(r)
        rs = [r for r in rows if r['dim'] == dim]
        print(f"  [hardbench] {dim}: {sum(1 for r in rs if r['success'])}/{len(rs)} "
              f"strict {sum(1 for r in rs if r.get('strict'))}", flush=True)
    summary = {d: {'pass': sum(1 for r in rows if r['dim'] == d and r['success']),
                   'strict': sum(1 for r in rows if r['dim'] == d and r.get('strict')),
                   'n': sum(1 for r in rows if r['dim'] == d)} for d in dims}
    report = {'name': 'ds7b_chenshen', 'bench': 'hardbench_v1', 'dims': dims,
              'summary': summary, 'total_pass': sum(v['pass'] for v in summary.values()),
              'total_n': sum(v['n'] for v in summary.values()),
              'secs': round(time.time() - t0, 1), 'rows': rows}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"[hardbench] total {report['total_pass']}/{report['total_n']} -> {out} "
          f"{report['secs']}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', default='v3en,wmt,hardbench')
    a = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    model, tok, _d = load_model()
    print('model + lora loaded', flush=True)
    for w in [x.strip() for x in a.which.split(',') if x.strip()]:
        t0 = time.time()
        if w == 'v3en':
            run_v3en(model, tok)
        elif w == 'wmt':
            run_wmt(model, tok)
        elif w == 'hardbench':
            run_hardbench(model, tok)
        else:
            raise SystemExit(f'unknown which: {w}')
        print(f'== {w} done in {time.time() - t0:.0f}s ==', flush=True)


if __name__ == '__main__':
    main()
