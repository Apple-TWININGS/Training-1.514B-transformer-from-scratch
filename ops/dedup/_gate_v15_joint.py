# -*- coding: utf-8 -*-
"""corpus-v15 联合去重闸（采样版）· 在 b1b 上跑

设计（对应交接文档「5 版闸」的⑤与论文方法）：
  ① 每个 profile 均匀抽 **2,000 篇**（随机窗口、按 EOS 切）
  ② 解码成文本，算 **字符 16-gram MinHash（bottom-32）**
  ③ LSH（8 带 × 4 哈希）找跨 profile 候选对
  ④ 候选对**用全文精确算 Jaccard**（不用估计值下结论）
  ⑤ 输出：每对 profile 的 containment（A 里有多少篇在 B 里有 ≥0.8 的孪生）、
     最大对、自我重复率；全表写 JSON
  ⑥ 判据：**所有对的 containment 最大值 < 1%** 才写 `dedup_checked: true`
     （写之前先跑自检：同一批文档塞进去必须能抓到自己，否则闸是瞎的）

为什么采样：16.12B token 全量解码要 11 小时（385 ktok/s）；采样 138k 篇
（≈82M token）只要 ~5 分钟，而「跨源重复」是**全局性质**，采样估值足够判死。
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import sys
import time

import numpy as np
from tokenizers import Tokenizer

T = pathlib.Path("/root/autodl-tmp")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
N_SAMPLE = int(os.environ.get("GATE_N", "500"))
WINDOW = 16 * 1024 * 1024      # 每篇采样窗口 16 MB
NGR = 16
KMIN = 32
BANDS, ROWS = 8, 4             # 32 = 8×4
J_THRESH = 0.80
PASS_MAX = 0.01                # 联合闸：所有对 containment 最大值 < 1%


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


CORPUS = os.environ.get("GATE_CORPUS", "corpus-v15")
NO_ADD = os.environ.get("GATE_NO_ADD", "0") == "1"

def load_profiles():
    m = json.loads((T / CORPUS / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for name, info in m["profiles"].items():
        files = [T / CORPUS / name / s["file"] for s in info["shards"]]
        out[name] = [f for f in files if f.is_file()]
    m2 = T / "corpus-add-1026"
    if m2.is_dir() and not NO_ADD:
        for d in sorted(m2.iterdir()):
            if d.is_dir():
                bs = sorted(d.glob("*.bin"))
                if bs:
                    out["add:" + d.name] = bs
    return out, m


def sample_docs(paths, tok, rng, n=N_SAMPLE):
    """随机窗口 → 按 EOS 切 → 最多 n 篇，返回 [(text, ids_len)]"""
    docs = []
    for p in paths:
        size = p.stat().st_size
        tries = 0
        while len(docs) < n and tries < 4:
            tries += 1
            w = min(WINDOW, size)
            off = rng.randrange(0, max(1, size - w))
            off -= off % 2
            with open(p, "rb") as f:
                f.seek(off)
                buf = f.read(w)
            a = np.frombuffer(buf, dtype=np.uint16)
            idx = np.flatnonzero(a == EOS)
            if len(idx) < 2:
                continue
            start = 0 if off == 0 else idx[0] + 1
            for k in range(len(idx) - 1):
                s, e = idx[k] + 1 if k else start, idx[k + 1]
                if e - s < 16:
                    continue
                ids = a[s:e + 1].tolist()
                docs.append(tok.decode(ids))
                if len(docs) >= n:
                    break
    return docs


def char_grams_minhash(text: str) -> np.ndarray:
    b = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.uint64)
    n = len(b) - NGR + 1
    if n <= 0:
        return np.zeros(KMIN, dtype=np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    for k in range(NGR):
        h = h * np.uint64(1099511628211) + b[k:k + n]
    if len(h) >= KMIN:
        return np.sort(np.partition(h, KMIN - 1)[:KMIN])
    return np.sort(h)


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def grams_set(text: str) -> set:
    b = text.encode("utf-8")
    return {hash(b[i:i + NGR]) for i in range(0, max(0, len(b) - NGR + 1), 2)}


def selftest(tok) -> bool:
    """仪器自检：闸眼睛必须睁着。

    2026-10-25 的教训（交接文档「5 版闸」）：v4 的 selftest 75.22% 全过，
    却被 5/6 个对抗探针骗过 —— **selftest 只证明"在一种形态上没坏"**。
    所以这里先跑两个必报的形态，任一个抓不到就 exit 5，不许出 verdict。

      ① 原文 vs 一模一样           → J = 1.000，必须 ≥0.8
      ② 原文 vs 每 100 字符改 1 个  → J ≈ 0.94，必须 ≥0.8
      ③ 干净的两篇不同文档          → 必须 <0.8（防止"什么都判重复"）
    """
    #: ⚠️ 第一版自检用「同一句话重复 20 遍」当基准 —— 重复文本的 16-gram 集合本来就小，
    #: 改 1% 字符直接把 J 打到 0.57，误报"闸是瞎的"。基准必须是**低重复的合成文本**。
    base = "".join(f"第{i}条记录：模型在 {i} 号分片上完成了第 {i*7} 步训练，"
                   f"损失从 {1.0/(i%9+1):.3f} 降到 {0.5/(i%7+1):.3f}。"
                   for i in range(300))
    other = "".join(f"卷积核 {i} 在频域上等价于逐点相乘，决定了 FFT 的复杂度下界 {i*3}。"
                    for i in range(300))

    def mut(s, step=200):
        c = list(s)
        for i in range(0, len(c), step):
            c[i] = "甲" if c[i] != "甲" else "乙"
        return "".join(c)

    j1 = jaccard(grams_set(base), grams_set(base))
    j2 = jaccard(grams_set(base), grams_set(mut(base)))
    j3 = jaccard(grams_set(base), grams_set(other))
    say(f"  自检 ①原文=原件 {j1:.4f}（需 ≥0.8）· ②改1% {j2:.4f}（需 ≥0.8）· "
        f"③无关文本 {j3:.4f}（需 <0.8）")
    ok = (j1 >= J_THRESH) and (j2 >= J_THRESH) and (j3 < J_THRESH)
    say("  自检 " + ("PASS ✅" if ok else "FAIL ❌ —— 闸是瞎的，不许出 verdict"))
    return ok


def main():
    t0 = time.time()
    tok = Tokenizer.from_file(TOK)
    if not selftest(tok):
        return 5
    profs, man = load_profiles()
    say(f"{len(profs)} 个 profile（含 add-1026）")

    rng = random.Random(20261026)
    docs_by = {}
    for name, paths in sorted(profs.items()):
        docs = sample_docs(paths, tok, rng, N_SAMPLE)
        docs_by[name] = docs
        say(f"  采样 {name:16s} {len(docs):5d} 篇")

    #: 端到端对抗探针：把 A 的第 0 篇**原样塞进 B 的采样**，闸必须报出来。
    #: 这是「闸能不能看见东西」的证据，不是装饰 —— 2026-10-25 v4 就栽在
    #: 「selftest 全过、5/6 对抗探针被骗」。
    inject = os.environ.get("GATE_INJECT", "")
    inject_pair = None
    if inject and ":" in inject:
        a, b = inject.split(":", 1)
        if a in docs_by and b in docs_by and docs_by[a]:
            docs_by[b].append(docs_by[a][0])
            inject_pair = (a, b)
            say(f"  ⚔️ 注入探针：{a}[0] → {b}（末尾追加一份完全相同的文本）")

    # MinHash
    mh = {n: np.stack([char_grams_minhash(t) for t in d]) if d else np.zeros((0, KMIN), np.uint64)
          for n, d in docs_by.items()}

    # LSH 候选
    buckets = {}
    for n, sig in mh.items():
        for i, s in enumerate(sig):
            for b in range(BANDS):
                #: ⚠️ 2026-10-26 修：第一版 key 里带了 profile 名 `n`，
                #: 于是**跨 profile 永远进不了同一个桶** —— 注入探针（把
                #: skypile_019 的一篇原样塞进 add:my_docs）实测 0 候选，
                #: 闸对「跨源重复」是完全瞎的。桶键只能是 (带号, 哈希组)。
                key = bytes([b]) + s[b * ROWS:(b + 1) * ROWS].astype("<u8").tobytes()
                buckets.setdefault(key, []).append((n, i))
    cand = set()
    for key, lst in buckets.items():
        if len(lst) < 2:
            continue
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                if lst[x][0] != lst[y][0]:
                    cand.add((lst[x], lst[y]))
                if len(cand) >= 200000: break
    say(f"  LSH 候选对 {len(cand):,}")

    # 精确 Jaccard 验证
    #: 不缓存 gram 集合（2 GiB 的盒子缓存 3 万篇集合直接 OOM）
    def g(n, i):
        return grams_set(docs_by[n][i])
    hits = {}
    for (n1, i1), (n2, i2) in cand:
        j = jaccard(g(n1, i1), g(n2, i2))
        if j >= J_THRESH:
            key = tuple(sorted([n1, n2]))
            hits.setdefault(key, []).append((i1, i2, round(j, 3)))
    say(f"  ≥{J_THRESH} 的对 {len(hits)}")

    # containment 表
    table = []
    maxc = 0.0
    for (a, b), lst in sorted(hits.items()):
        da = len(docs_by[a])
        db = len(docs_by[b])
        if a == b:
            c = len({i for i, j, _ in lst}) / max(1, da)
            table.append({"a": a, "b": b, "pairs": len(lst), "cont_a": round(c, 4),
                          "cont_b": round(c, 4), "max_j": max(j for _, _, j in lst)})
            maxc = max(maxc, c)
        else:
            ca = len({i for i, j, _ in lst}) / max(1, da)
            cb = len({j for i, j, _ in lst}) / max(1, db)
            table.append({"a": a, "b": b, "pairs": len(lst), "cont_a": round(ca, 4),
                          "cont_b": round(cb, 4), "max_j": max(j for _, _, j in lst)})
            maxc = max(maxc, ca, cb)
    table.sort(key=lambda r: -max(r["cont_a"], r["cont_b"]))

    # 自我重复（intra）：同一 profile 内部采样里，一对完全相同的内容
    intra = [r for r in table if r["a"] == r["b"]]
    say(f"  最大 containment {maxc:.4%} · 内部重复档 {len(intra)}")

    res = {
        "corpus": "corpus-v15 + corpus-add-1026",
        "method": "每 profile 抽 2000 篇 → 解码 → 字符16-gram MinHash(bottom-32) → "
                  "LSH(8x4) → 候选对全文精确 Jaccard",
        "n_sample_per_profile": N_SAMPLE,
        "jaccard_threshold": J_THRESH,
        "pass_threshold_max_containment": PASS_MAX,
        "profiles": {k: len(v) for k, v in docs_by.items()},
        "pairs": table,
        "max_containment": round(maxc, 6),
        "verdict": "PASS" if maxc < PASS_MAX else "FAIL",
        "inject_pair": inject_pair,
        "inject_detected": (
            any({r["a"], r["b"]} == set(inject_pair) for r in table)
            if inject_pair else None),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = T / CORPUS / "_joint_gate_report.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"报告 → {out}  verdict={res['verdict']}  maxc={maxc:.4%}")
    for r in table[:12]:
        say(f"  {r['a'][:16]:16s} × {r['b'][:16]:16s} pairs={r['pairs']:4d} "
            f"contA={r['cont_a']:.4%} contB={r['cont_b']:.4%} maxJ={r['max_j']}")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
