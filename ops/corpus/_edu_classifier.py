#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""教育价值分类器：给中文网页逐篇打一个「像教材/百科那样有用吗」的排序分。

为什么不用困惑度
----------------
* ppl 全量要 GPU 58–100 h（¥350–1000），还只能用自家模型算 ⇒ 自己给自己打分，自我循环偏置；
* 排序这件事不需要绝对概率：只要能把「教材/百科风格」排到「软文/导航/列表」前面，
  采样时按分取头部就够了，**分类器（n-gram + 线性模型）足够，且 CPU 十分钟能练完**。

口径与边界（重要）
------------------
* 分数**只用于采样排序**，不用于删除。C+D 那 0.41B 的物理裁剪走的是规则闸（`_quality_score.py`），
  不是这里；这里给的是「同一档里谁更值钱」。
* 正例（好文本）取自 v20 里公认干净的 profile：`wiki_zh` 百科、`md_book` 书、
  `md_law` 法规、`math_web` 数学、`add_1027` 理科讲义。
* 负例（差文本）取自 1% 全量质量扫描里 `score < --neg-thresh` 的网页篇（`docs.jsonl` 给了
  `p/s/o/n`，可以按 token 偏移把原文切回来），**这是有监督的、可复现的负例来源**。
* 特征：字符 2–3 gram 的 hashing（`HashingVectorizer`），**不占内存**（002 的 cgroup 只有 2 GiB），
  模型 `SGDClassifier(loss="log_loss")` 用 `partial_fit` 流式训练。

用法
----
    # 1) 训练（本机或 002 都行；-tiny 只抽 2 万篇，90 秒出第一版）
    python ops/corpus/_edu_classifier.py train --root /root/autodl-tmp/corpus-v20 \
        --tok /root/autodl-tmp/tokenizer65k/tokenizer.json \
        --neg-docs /root/qscore_web1pct/docs.jsonl --neg-thresh 0.947 \
        --out /root/clf/edu.pkl --report /root/clf/train.json

    # 2) 打分（对某个 profile 全量给每篇一个分，落 scores.npy + 分位报告）
    python ops/corpus/_edu_classifier.py score --root /root/autodl-tmp/corpus-v20 \
        --tok ... --clf /root/clf/edu.pkl --profiles skypile_worker \
        --out /root/clf/score_skypile_worker --samples 20

产物
----
    train:  <out> 模型 pickle；<report> 含 AUC、正负例均分、每轮 loss、训练篇数
    score:  <out>/scores.npy（float32，逐篇）、<out>/report.json（分位/直方图/top-bottom 样本）、
            <out>/samples.jsonl（最高 20 篇 + 最低 20 篇的正文片段，方便人眼校验）

分片约定与 `_quality_score.py` 完全一致：uint16 LE、EOS=1、EOS 结尾（v20 口径）。
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

EOS = 1
_WIN = 100_000_000  # 一次读多少 token（uint16 → 200 MB 窗口）


# ---------------------------------------------------------------- 读分片


def shard_files(root: Path, profiles: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for prof_dir in sorted(root.iterdir()):
        if not prof_dir.is_dir():
            continue
        if profiles and prof_dir.name not in profiles:
            continue
        for b in sorted(prof_dir.glob("*.bin")):
            out.append((prof_dir.name, b))
    return out


def _fadvise(path: Path) -> None:
    try:  # 002 的 page cache 也算进 2 GiB cgroup，必须主动丢
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except (AttributeError, OSError):
        pass


def iter_docs(path: Path, keep_tokens: int = 1200):
    """流式产出 (doc_idx, token_offset, ids)。EOS 切篇，按 100M token 窗口读。"""
    size = path.stat().st_size
    n_tok_total = size // 2
    pos = 0
    doc_idx = 0
    carry = np.empty(0, dtype=np.uint16)
    carry_off = 0
    while pos < n_tok_total:
        take = min(_WIN, n_tok_total - pos)
        arr = np.fromfile(path, dtype="<u2", count=take, offset=pos * 2)
        if arr.size == 0:
            break
        pos += arr.size
        buf = np.concatenate([carry, arr]) if carry.size else arr
        base_off = carry_off
        ends = np.flatnonzero(buf == EOS)
        start = 0
        for e in ends:
            seg = buf[start:int(e)]
            if seg.size:
                yield doc_idx, base_off + start, seg[:keep_tokens]
                doc_idx += 1
            start = int(e) + 1
        carry = buf[start:].copy()
        carry_off = base_off + start
        del buf, arr
        _fadvise(path)
    if carry.size:
        yield doc_idx, carry_off, carry[:keep_tokens]


def slice_doc(path: Path, off: int, n: int) -> np.ndarray:
    """按 token 偏移切一篇（负例回捞用）。"""
    return np.fromfile(path, dtype="<u2", count=n, offset=off * 2)


# ---------------------------------------------------------------- 模型


def make_vec(n_features: int):
    from sklearn.feature_extraction.text import HashingVectorizer  # noqa: PLC0415

    return HashingVectorizer(
        n_features=n_features,
        alternate_sign=False,
        norm="l2",
        analyzer="char_wb",
        ngram_range=(2, 3),
        lowercase=True,
        dtype=np.float32,
    )


def make_clf():
    from sklearn.linear_model import SGDClassifier  # noqa: PLC0415

    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=3e-6,
        learning_rate="optimal",
        random_state=0,
        average=True,
    )


# ---------------------------------------------------------------- train


def collect_positives(files, tok, per_profile: int, keep_tokens: int, rng: random.Random):
    by_prof: dict[str, list[Path]] = {}
    for name, p in files:
        by_prof.setdefault(name, []).append(p)
    texts: list[str] = []
    for name, paths in by_prof.items():
        got = 0
        stride = 1
        # 先估每片多少篇，再定抽样步长，避免把某个 profile 的前几篇全吃进来
        for p in paths:
            n_docs_est = max(1, p.stat().st_size // 2 // 600)
            stride = max(1, int(n_docs_est // max(1, per_profile // len(paths))))
            for di, _off, ids in iter_docs(p, keep_tokens):
                if di % stride:
                    continue
                if ids.size < 30:
                    continue
                texts.append(tok.decode(ids.tolist(), skip_special_tokens=True))
                got += 1
                if got >= per_profile:
                    break
            if got >= per_profile:
                break
        print(f"  正例 {name:<14} {got:>6} 篇", flush=True)
    rng.shuffle(texts)
    return texts


def collect_negatives(docs_jsonl: Path, root: Path, tok, thresh: float, limit: int,
                      keep_tokens: int, rng: random.Random):
    picked: list[tuple[Path, int, int]] = []
    shard_cache: dict[tuple[str, str], Path] = {}
    n_seen = 0
    with open(docs_jsonl, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if float(d.get("q", 1.0)) >= thresh:
                continue
            n_seen += 1
            key = (d["p"], str(d.get("s", "")))
            if key not in shard_cache:
                cands = sorted((root / d["p"]).glob("*.bin"))
                idx = int(d.get("s", 0)) if str(d.get("s", "")).isdigit() else 0
                if idx >= len(cands):
                    continue
                shard_cache[key] = cands[idx]
            picked.append((shard_cache[key], int(d["o"]), int(d["n"])))
    print(f"  负例候选 {n_seen} 篇（q<{thresh}），取 {min(limit, len(picked))}", flush=True)
    rng.shuffle(picked)
    picked = picked[:limit]
    texts: list[str] = []
    for path, off, n in picked:
        ids = slice_doc(path, off, min(n, keep_tokens))
        if ids.size < 30:
            continue
        texts.append(tok.decode(ids.tolist(), skip_special_tokens=True))
    print(f"  负例实际 {len(texts)} 篇", flush=True)
    return texts


def cmd_train(args) -> int:
    from tokenizers import Tokenizer  # noqa: PLC0415

    t0 = time.time()
    tok = Tokenizer.from_file(args.tok)
    rng = random.Random(0)
    root = Path(args.root)
    pos_profiles = [p for p in args.pos.split(",") if p]
    files = shard_files(root, pos_profiles)
    if not files:
        print(f"正例分片没找到：{pos_profiles}", file=sys.stderr)
        return 2
    print(f"正例来源 {len(files)} 片 / {sorted({n for n, _ in files})}", flush=True)
    pos = collect_positives(files, tok, args.pos_per_profile, args.tokens, rng)
    neg = collect_negatives(Path(args.neg_docs), root, tok, args.neg_thresh, args.neg_max,
                            args.tokens, rng)
    if len(pos) < 500 or len(neg) < 200:
        print(f"样本太少（正 {len(pos)} / 负 {len(neg)}），不训了", file=sys.stderr)
        return 2

    X_texts = pos + neg
    y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int8)
    order = np.arange(len(X_texts))
    rng.shuffle(order)
    X_texts = [X_texts[i] for i in order]
    y = y[order]
    n_hold = max(200, len(X_texts) // 10)
    X_tr, X_ho = X_texts[:-n_hold], X_texts[-n_hold:]
    y_tr, y_ho = y[:-n_hold], y[-n_hold:]

    vec = make_vec(args.features)
    clf = make_clf()
    batch = args.batch
    losses: list[float] = []
    for epoch in range(args.epochs):
        idx = np.arange(len(X_tr))
        rng.shuffle(idx)
        for s in range(0, len(idx), batch):
            sel = idx[s:s + batch]
            Xb = vec.transform([X_tr[i] for i in sel])
            yb = y_tr[sel]
            if epoch == 0 and s == 0:
                clf.partial_fit(Xb, yb, classes=np.array([0, 1]))
            else:
                clf.partial_fit(Xb, yb)
        losses.append(float(getattr(clf, "loss_function_", None) or 0.0))
        print(f"  epoch {epoch + 1}/{args.epochs} 完成（{len(idx)} 篇）", flush=True)

    Xh = vec.transform(X_ho)
    p_ho = clf.predict_proba(Xh)[:, 1]
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    auc = float(roc_auc_score(y_ho, p_ho))
    # 头 10% 里有多少是真正例（排序质量）
    k = max(1, len(y_ho) // 10)
    top = np.argsort(-p_ho)[:k]
    prec_top = float(y_ho[top].mean())
    pos_mean = float(p_ho[y_ho == 1].mean())
    neg_mean = float(p_ho[y_ho == 0].mean())

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "wb") as f:
        pickle.dump({"vec": vec, "clf": clf, "meta": {
            "pos_profiles": pos_profiles, "n_pos": len(pos), "n_neg": len(neg),
            "neg_thresh": args.neg_thresh, "features": args.features,
            "tokens_per_doc": args.tokens, "auc": auc,
        }}, f, protocol=4)
    rep = {
        "ok": True, "auc": round(auc, 4), "precision_top10pct": round(prec_top, 4),
        "pos_mean_score": round(pos_mean, 4), "neg_mean_score": round(neg_mean, 4),
        "n_pos": len(pos), "n_neg": len(neg), "n_train": len(X_tr), "n_hold": n_hold,
        "pos_profiles": pos_profiles, "neg_thresh": args.neg_thresh,
        "features": args.features, "seconds": round(time.time() - t0, 1),
        "model": str(outp),
    }
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------- score


def cmd_score(args) -> int:
    from tokenizers import Tokenizer  # noqa: PLC0415

    with open(args.clf, "rb") as f:
        bundle = pickle.load(f)
    vec, clf = bundle["vec"], bundle["clf"]
    tok = Tokenizer.from_file(args.tok)
    root = Path(args.root)
    profiles = [p for p in args.profiles.split(",") if p]
    files = shard_files(root, profiles)
    if not files:
        print(f"分片没找到：{profiles}", file=sys.stderr)
        return 2
    outp = Path(args.out)
    outp.mkdir(parents=True, exist_ok=True)

    scores: list[float] = []
    top: list[tuple[float, str]] = []
    bottom: list[tuple[float, str]] = []
    t0 = time.time()
    n_docs = 0
    for name, path in files:
        buf_ids: list[np.ndarray] = []
        for _di, _off, ids in iter_docs(path, args.tokens):
            if ids.size < 30:
                continue
            buf_ids.append(ids)
            if len(buf_ids) >= args.batch:
                _flush(buf_ids, vec, clf, tok, scores, top, bottom, args)
                n_docs += len(buf_ids)
                buf_ids = []
                if args.max_docs and n_docs >= args.max_docs:
                    break
        if buf_ids:
            _flush(buf_ids, vec, clf, tok, scores, top, bottom, args)
            n_docs += len(buf_ids)
        print(f"  {name}/{path.name}: 累计 {n_docs} 篇 / {time.time() - t0:.0f}s", flush=True)
        if args.max_docs and n_docs >= args.max_docs:
            break

    arr = np.array(scores, dtype=np.float32)
    np.save(outp / "scores.npy", arr)
    qs = {f"p{q}": round(float(np.percentile(arr, q)), 4) for q in (1, 5, 10, 25, 50, 75, 90, 99)} \
        if arr.size else {}
    hist, edges = np.histogram(arr, bins=10, range=(0.0, 1.0)) if arr.size else (np.zeros(10), [])
    rep = {
        "docs": int(arr.size), "seconds": round(time.time() - t0, 1),
        "mean": round(float(arr.mean()), 4) if arr.size else None,
        "percentiles": qs,
        "histogram": {"counts": [int(c) for c in hist], "edges": [round(float(e), 2) for e in edges]},
        "model": args.clf, "profiles": profiles,
    }
    (outp / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(outp / "samples.jsonl", "w", encoding="utf-8") as f:
        for s, t in sorted(top, reverse=True)[:args.samples]:
            f.write(json.dumps({"kind": "top", "score": round(s, 4), "text": t},
                               ensure_ascii=False) + "\n")
        for s, t in sorted(bottom)[:args.samples]:
            f.write(json.dumps({"kind": "bottom", "score": round(s, 4), "text": t},
                               ensure_ascii=False) + "\n")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


def _flush(buf_ids, vec, clf, tok, scores, top, bottom, args) -> None:
    texts = [tok.decode(ids.tolist(), skip_special_tokens=True) for ids in buf_ids]
    X = vec.transform(texts)
    p = clf.predict_proba(X)[:, 1]
    scores.extend(float(x) for x in p)
    for s, t in zip(p, texts):
        rec = (float(s), t[:240])
        if len(top) < args.samples:
            top.append(rec)
            top.sort(reverse=True)
        elif s > top[-1][0]:
            top[-1] = rec
            top.sort(reverse=True)
        if len(bottom) < args.samples:
            bottom.append(rec)
            bottom.sort()
        elif s < bottom[-1][0]:
            bottom[-1] = rec
            bottom.sort()


def main() -> int:
    ap = argparse.ArgumentParser(description="教育价值分类器（排序用，不删数据）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="训练")
    tr.add_argument("--root", default="/root/autodl-tmp/corpus-v20")
    tr.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    tr.add_argument("--pos", default="wiki_zh,md_book,md_law,math_web,add_1027")
    tr.add_argument("--pos-per-profile", type=int, default=8000)
    tr.add_argument("--neg-docs", default="/root/qscore_web1pct/docs.jsonl")
    tr.add_argument("--neg-thresh", type=float, default=0.947)
    tr.add_argument("--neg-max", type=int, default=12000)
    tr.add_argument("--tokens", type=int, default=1000, help="每篇取前多少 token")
    tr.add_argument("--features", type=int, default=1 << 18)
    tr.add_argument("--batch", type=int, default=512)
    tr.add_argument("--epochs", type=int, default=2)
    tr.add_argument("--out", default="/root/clf/edu.pkl")
    tr.add_argument("--report", default="/root/clf/train.json")
    tr.set_defaults(func=cmd_train)

    sc = sub.add_parser("score", help="打分")
    sc.add_argument("--root", default="/root/autodl-tmp/corpus-v20")
    sc.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    sc.add_argument("--clf", default="/root/clf/edu.pkl")
    sc.add_argument("--profiles", default="skypile_worker")
    sc.add_argument("--out", default="/root/clf/score")
    sc.add_argument("--tokens", type=int, default=1000)
    sc.add_argument("--batch", type=int, default=512)
    sc.add_argument("--max-docs", type=int, default=0)
    sc.add_argument("--samples", type=int, default=20)
    sc.set_defaults(func=cmd_score)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
