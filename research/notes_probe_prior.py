"""补充诊断：这把尺子会不会只是在量**字频先验**，而不是「知识」？

问题
----
成品多选的判据是「四个等长候选里，上下文下对数概率最高的那个」。四个候选都是**真实
答案**（来自别的条目），所以它们天生就是「语料里常见的字符串」—— 于是有一种可能：
模型并不需要懂那句话，只要挑出字符先验最高的候选就能得分。若是这样，命中率就不是
知识的读数，而是一台字频计。

做法（不改主指标，主指标仍然只有 ``notes_probe.score_mc_items`` 一份）
---------------------------------------------------------------------
1. 用**训练语料的字符一元频率**给每个候选打分：``mean_t log P(token_t)``，与主判据
   同样是长度归一化的对数概率，只是把「上下文条件」换成「无条件的字频」；
2. 于是得到一条**与模型无关的基线**：永远挑字频最高的那个候选，命中率
   = 金答案恰好是字频 argmax 的条目占比。这条基线就是这把尺子的**先验地板**；
3. 再与逐条命中向量交叉：命中率在「金答案就是字频 argmax」与「不是」两组上的差别，
   就是模型真正靠上下文贡献的那部分。

字频统计在本地做（``corpus/wiki-330m/raw/train-*.txt``，与训练用的
``corpus_version=3b93269852cf`` 同一份），不占 GPU。

用法::

    python -m research.notes_probe_prior prior --items research/results/notes-probe.json \\
        --out-json research/results/notes-probe-prior.json
    python -m research.notes_probe_prior combine \\
        --prior-json research/results/notes-probe-prior.json \\
        --eval-json research/results/notes-probe-eval.json \\
        --out-json research/results/notes-probe-prior-combined.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from data.tokenizers import load_bundle  # noqa: E402

#: 训练语料的字符表产物（与基座 checkpoint 的 ``corpus_version`` 对应）。
DEFAULT_TOKENIZER = (PROJECT / "corpus" / "wiki-330m" /
                     "tokenized-3b93269852cf" / "char-pad32000" / "tokenizer")

#: 字频统计用的原始文本。用 **train** 分片，不含 val（val 是评测用的）。
DEFAULT_RAW = PROJECT / "corpus" / "wiki-330m" / "raw"


def char_prior_counts(raw_dir: pathlib.Path, bundle) -> dict:
    """训练语料的**字符一元计数**（按分词器的 token id 记账）。

    ⚠️ 按码点计数、再映射成 token id：``char`` 家族是「每字符一个 token、无 merge」
    的 BPE（``data.tokenizers._build_char``），编码就是逐字符查表，所以码点计数与
    逐字符 ``encode`` 的结果一致 —— 换成 BPE 家族这条就不成立了。
    """
    stoi = bundle._tok.get_vocab()          # noqa: SLF001 —— 取词表正是本诊断的目的
    unk = int(stoi.get("<unk>", 0))
    counts: dict[int, int] = collections.Counter()
    n_bytes = 0
    files = sorted(raw_dir.glob("train-*.txt"))
    for p in files:
        text = p.read_text(encoding="utf-8", errors="ignore")
        n_bytes += len(text)
        codes = np.frombuffer(text.encode("utf-32-le"), dtype="<u4")
        tally = np.bincount(codes, minlength=0x110000)
        for cp in np.nonzero(tally)[0]:
            n = int(tally[cp])
            counts[int(stoi.get(chr(int(cp)), unk))] += n
        del text, codes, tally
    return {"counts": counts, "total": n_bytes, "n_files": len(files),
            "files": [p.name for p in files]}


def prior_scores(bundle, counts: dict, total: int, cand: str) -> float:
    """候选的**无条件**对数概率（长度归一化）：``mean_t log P(token_t)``。

    加一平滑：笔记里的字可能整篇不在 wiki 语料里（实测有），不平滑就是 ``-inf``，
    而 ``-inf`` 会让「金答案是不是 argmax」变成一个由 0 决定的伪问题。
    """
    ids = bundle.encode(cand)
    if not ids:
        return float("-inf")
    vocab = max(1, len(bundle._tok.get_vocab()))       # noqa: SLF001
    return sum(math.log((counts.get(i, 0) + 1) / (total + vocab)) for i in ids) / len(ids)


def load_items(path) -> list[dict]:
    """读 ``notes-probe.json`` 的 ``mc``，摊平并记住 ``subset``（同 eval 模块口径）。"""
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    out: list[dict] = []
    for family, rows in (payload.get("mc") or {}).items():
        for it in rows or []:
            row = dict(it)
            row["subset"] = "cloze" if str(family).startswith("cloze") else "code"
            out.append(row)
    return out


def build_prior(items: list[dict], bundle, corpus: dict) -> dict:
    """逐条给出「金答案在字符先验下的名次」与先验基线。"""
    counts, total = corpus["counts"], corpus["total"]
    per_item = []
    for it in items:
        scores = [prior_scores(bundle, counts, total, c) for c in it["candidates"]]
        order = sorted(range(len(scores)), key=lambda k: -scores[k])
        rank = order.index(it["correct_index"]) + 1
        per_item.append({
            "kind": it["kind"], "subset": it["subset"], "source": it["source"],
            "gold": it["answer"], "prior_rank": rank,
            "prior_argmax": rank == 1,
            "prior_scores": [round(s, 4) for s in scores],
        })
    n = len(per_item)
    argmax = sum(1 for r in per_item if r["prior_argmax"])
    hist = collections.Counter(r["prior_rank"] for r in per_item)
    out = {
        "n_items": n, "n_candidates": 4,
        "prior_only_acc": argmax / n if n else float("nan"),
        "mean_prior_rank": sum(r["prior_rank"] for r in per_item) / n if n else float("nan"),
        "prior_rank_hist": {str(k): hist[k] for k in sorted(hist)},
        "by_subset": {sub: _share([r for r in per_item if r["subset"] == sub])
                      for sub in sorted({r["subset"] for r in per_item})},
        "by_kind": {k: _share([r for r in per_item if r["kind"] == k])
                    for k in sorted({r["kind"] for r in per_item})},
        "corpus": {"total_chars": total, "n_files": corpus["n_files"],
                   "files": corpus["files"]},
        "tokenizer": {"family": bundle.family, "name": bundle.name,
                      "vocab_size": bundle.vocab_size},
        "per_item": per_item,
    }
    return out


def _share(rows: list[dict]) -> dict:
    """一组的先验基线：金答案是字频 argmax 的占比（= 「只会挑常见字」的命中率）。"""
    n = len(rows)
    if not n:
        return {"n": 0, "prior_only_acc": float("nan"), "mean_prior_rank": float("nan")}
    return {"n": n, "prior_only_acc": sum(1 for r in rows if r["prior_argmax"]) / n,
            "mean_prior_rank": sum(r["prior_rank"] for r in rows) / n}


def combine(prior: dict, ev: dict) -> dict:
    """逐条命中 × 字频先验：模型真正靠上下文贡献了多少。"""
    per_item = prior["per_item"]
    out: dict = {"n_items": len(per_item), "chance": 1.0 / prior["n_candidates"],
                 "prior_only_acc": prior["prior_only_acc"],
                 "stages": {}}
    for name, st in ev["stages"].items():
        hits = st["subsets"]["all"]["hits"]
        if len(hits) != len(per_item):
            raise ValueError(f"{name} 的逐条命中数 {len(hits)} 与先验条目数 "
                             f"{len(per_item)} 不一致 —— 两份产物不是同一批题")
        groups: dict[str, list[int]] = {"金=字频argmax": [], "金≠字频argmax": []}
        for r, h in zip(per_item, hits):
            groups["金=字频argmax" if r["prior_argmax"] else "金≠字频argmax"].append(h)
        out["stages"][name] = {
            "acc": sum(hits) / len(hits),
            "acc_gold_is_prior_argmax": (sum(groups["金=字频argmax"]) /
                                         len(groups["金=字频argmax"])
                                         if groups["金=字频argmax"] else float("nan")),
            "n_gold_is_prior_argmax": len(groups["金=字频argmax"]),
            "acc_gold_not_prior_argmax": (sum(groups["金≠字频argmax"]) /
                                          len(groups["金≠字频argmax"])
                                          if groups["金≠字频argmax"] else float("nan")),
            "n_gold_not_prior_argmax": len(groups["金≠字频argmax"]),
            "acc_minus_prior_only": sum(hits) / len(hits) - prior["prior_only_acc"],
        }
    return out


def _cmd_prior(args) -> int:
    bundle = load_bundle(pathlib.Path(args.tokenizer))
    items = load_items(args.items)
    print(f"分词器 {bundle.family}/{bundle.name} 词表 {bundle.vocab_size}；条目 {len(items)}")
    corpus = char_prior_counts(pathlib.Path(args.raw_dir), bundle)
    print(f"语料 {corpus['n_files']} 个分片、{corpus['total']:,} 字符、"
          f"{len(corpus['counts']):,} 个不同的 token id")
    res = build_prior(items, bundle, corpus)
    res["corpus"]["raw_dir"] = str(args.raw_dir)
    res["tokenizer"]["path"] = str(args.tokenizer)
    out = pathlib.Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"先验地板（只会挑字频最高的候选）：{res['prior_only_acc']:.4f}；"
          f"金答案平均字频名次 {res['mean_prior_rank']:.3f}（随机 = 2.5）")
    print(f"  → {out}")
    return 0


def _cmd_combine(args) -> int:
    prior = json.loads(pathlib.Path(args.prior_json).read_text(encoding="utf-8"))
    ev = json.loads(pathlib.Path(args.eval_json).read_text(encoding="utf-8"))
    res = combine(prior, ev)
    out = pathlib.Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"先验地板 {res['prior_only_acc']:.4f}")
    for name, d in res["stages"].items():
        print(f"  {name}: acc={d['acc']:.4f}  金=argmax {d['acc_gold_is_prior_argmax']:.4f}"
              f"(n={d['n_gold_is_prior_argmax']})  金≠argmax "
              f"{d['acc_gold_not_prior_argmax']:.4f}(n={d['n_gold_not_prior_argmax']})  "
              f"超额={d['acc_minus_prior_only']:+.4f}")
    print(f"  → {out}")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="字频先验对照：这把尺子是不是字频计")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prior", help="统计语料字频并给每条算先验名次")
    a.add_argument("--items", default=str(HERE / "results" / "notes-probe.json"))
    a.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    a.add_argument("--raw-dir", default=str(DEFAULT_RAW))
    a.add_argument("--out-json", required=True)
    a.set_defaults(fn=_cmd_prior)
    b = sub.add_parser("combine", help="先验名次 × 逐条命中")
    b.add_argument("--prior-json", required=True)
    b.add_argument("--eval-json", required=True)
    b.add_argument("--out-json", required=True)
    b.set_defaults(fn=_cmd_combine)
    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
