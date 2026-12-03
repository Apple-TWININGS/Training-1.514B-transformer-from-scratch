# -*- coding: utf-8 -*-
"""Audit corpus-v2-full-v7: quality per profile + bench contamination + dup rate.

Usage:
  python ops/corpus/_audit_v7.py --corpus /root/autodl-tmp/corpus-v2-full-v7 \
      --out /root/autodl-tmp/audit_v7.json [--docs 1500]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
BENCH_FILES = [
    "/root/autodl-tmp/bench/bench300-v3.json",
    "/root/autodl-tmp/bench/tool_125.json",
    "/root/autodl-tmp/bench/supp_200.json",
]
JUNK = re.compile(r"(点击查看|官网|责任编辑|搜狐|新浪|腾讯|网易|凤凰|扫码|关注公众号|原标题|版权声明|"
                  r"广告|推广|微信公众号|微信号|微信扫码|登录|注册)")
AGRI = re.compile(r"(养殖|饲料|育苗|施肥|农药|农技|畜禽|母猪|绵羊|蛋鸡|种植技术)")
TEMPLATE = re.compile(r"(【依据】|【资料】|【问题】|【思考】|【回答】|【结论】|【答案】)")
CJK = re.compile(r"[\u4e00-\u9fff]")


def load_bench_grams(n: int = 8) -> set[str]:
    texts = []
    for path in BENCH_FILES:
        p = pathlib.Path(path)
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for it in data:
            for k in ("q", "prompt", "question", "answer", "a"):
                v = it.get(k)
                if isinstance(v, str):
                    texts.append(v)
    grams: set[str] = set()
    for t in texts:
        t = re.sub(r"\s+", " ", t)
        for i in range(max(0, len(t) - n)):
            grams.add(t[i:i + n])
    return grams


def grams_of(text: str, n: int) -> set[str]:
    t = re.sub(r"\s+", " ", text)
    return {t[i:i + n] for i in range(max(0, len(t) - n))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/root/autodl-tmp/corpus-v2-full-v7")
    ap.add_argument("--out", default="/root/autodl-tmp/audit_v7.json")
    ap.add_argument("--docs", type=int, default=1200)
    a = ap.parse_args()
    tok = Tokenizer.from_file(TOK)
    bench = load_bench_grams()
    corpus = pathlib.Path(a.corpus)
    man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    report = {}
    for prof, info in man["profiles"].items():
        if float(info.get("sample_weight", 0)) <= 0:
            continue
        files = [corpus / prof / s["file"] for s in info.get("shards", [])]
        docs = []
        dup = collections.Counter()
        eos = 0
        tokens = 0
        for f in files:
            try:
                arr = np.fromfile(f, dtype=np.uint16, count=4_000_000)
            except OSError:
                continue
            tokens += arr.size
            eos += int((arr == 1).sum())
            idx = np.flatnonzero(arr == 1)
            st = np.concatenate(([0], idx + 1))
            take = max(1, a.docs // max(1, len(files)))
            for s, e in zip(st[:take], idx[:take]):
                if e - s < 20:
                    continue
                t = tok.decode(arr[s:e].tolist())
                docs.append(t)
                dup[hashlib.sha1(t[:400].encode("utf-8", "ignore")).hexdigest()] += 1
                if len(docs) >= a.docs:
                    break
            if len(docs) >= a.docs:
                break
        if not docs:
            continue
        chars = [len(t) for t in docs]
        cjk = sum(len(CJK.findall(t)) for t in docs) / max(1, sum(chars))
        junk = sum(1 for t in docs if JUNK.search(t)) / len(docs)
        agri = sum(1 for t in docs if AGRI.search(t)) / len(docs)
        tmpl = sum(1 for t in docs if TEMPLATE.search(t)) / len(docs)
        contam = 0
        contam_ex = []
        for t in docs:
            hit = len(grams_of(t, 8) & bench)
            if hit >= 2:
                contam += 1
                if len(contam_ex) < 3:
                    contam_ex.append({"hit": hit, "text": t[:160]})
        uniq8 = np.mean([len(set(t[i:i + 8] for i in range(max(0, len(t) - 7)))) / max(1, len(t))
                         for t in docs[:200]]) if docs else 0
        report[prof] = {
            "docs_sampled": len(docs),
            "tokens_sampled": int(tokens),
            "eos_per_ktok": round(1000 * eos / max(1, tokens), 2),
            "avg_chars": round(sum(chars) / len(chars)),
            "p10_chars": int(np.percentile(chars, 10)),
            "cjk_ratio": round(cjk, 3),
            "junk_doc_rate": round(junk, 4),
            "agri_doc_rate": round(agri, 4),
            "template_doc_rate": round(tmpl, 4),
            "dup_doc_rate": round(1 - len(dup) / len(docs), 4),
            "uniq8": round(float(uniq8), 3),
            "bench_contam_doc_rate": round(contam / len(docs), 4),
            "bench_contam_examples": contam_ex,
        }
        print(prof, json.dumps(report[prof], ensure_ascii=False)[:220], flush=True)
    pathlib.Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
