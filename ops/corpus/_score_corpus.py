"""语料质量打分器：给每篇文档算 0–100 分，并据此生成掩码。

为什么不用「二元闸」
--------------------
现在的 `_qc_rounds.py` 是按 profile 分位数卡一刀（留/丢），桶内不排序 →
采样时好数据和边缘数据**等概率**被抽中。改成打分后可以按分数加权采样。

六个维度（都不用模型，纯统计）
------------------------------
1. 长度合理性    太短没信息；过长多是日志/转储
2. uniq8        不同 8-gram / 总 8-gram —— 抓"复读机"
3. 语言纯度      目标语言文字占比 —— 抓乱码/串语种
4. 停用词比      中文「的了是在和」等频次 —— 自然语言高，代码/表格低
5. 符号占比      非文字非数字字符比 —— 抓表格碎片/代码符号堆
6. 成句率        以句末标点结尾的行占比 —— 抓断行碎片

综合分
------
    score = 100 × (0.25·长度 + 0.25·uniq8 + 0.20·语言纯度
                   + 0.15·停用词比 + 0.10·成句率 − 0.15·符号占比)

存储
----
`/root/v21/scores/<profile>/score.npy`（float16，与文档序对齐）
`/root/v21/scores/<profile>/keep.npy`（bool，同长度）

    python _score_corpus.py --profiles guten_books law_zh eng_zh
    python _score_corpus.py --profiles guten_books --dry-run   # 只看分布不写盘
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, "/root/repo")

V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
V21 = pathlib.Path("/root/autodl-tmp/corpus-v21")
SCORES = pathlib.Path("/root/v21/scores")
EOS = 1

CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")
#: 中文高频停用/虚词——自然语言里必然反复出现
STOP_ZH = "的了是在不和有也就这那个们与对所以被把从到而但或如果因为"
SENT_END = "。！？；.!?;"

MIN_CHARS = 200
MIN_UNIQ8 = 0.35          #: 硬闸：低于这个基本是复读
MAX_SYMBOL = 0.45         #: 硬闸：符号占比过高是表格/代码碎片
KEEP_PCT = 20             #: 除硬闸外，再按分位数丢掉最低 20%


def score_one(text: str, lang: str = "zh") -> tuple[float, dict]:
    n = len(text)
    if n == 0:
        return 0.0, {}
    #: 1. 长度
    s_len = min(1.0, n / 300.0)
    if n > 50000:
        s_len *= max(0.3, 50000 / n)

    #: 2. uniq8
    t = re.sub(r"\s+", "", text)
    if len(t) >= 8:
        grams = [t[i:i + 8] for i in range(0, len(t) - 7, 2)]
        uniq8 = len(set(grams)) / max(len(grams), 1)
    else:
        uniq8 = 1.0

    #: 3. 语言纯度
    ncjk = len(CJK.findall(text))
    nlat = len(LATIN.findall(text))
    if lang == "zh":
        purity = ncjk / max(ncjk + nlat, 1)
    elif lang == "en":
        purity = nlat / max(ncjk + nlat, 1)
    else:                                   # id / 混合：中文+拉丁都算"文字"
        purity = (ncjk + nlat) / max(n, 1)

    #: 4. 停用词比
    stop = sum(text.count(c) for c in STOP_ZH) / max(ncjk, 1)
    s_stop = min(1.0, stop / 0.08)          #: 8% 就算很自然

    #: 5. 符号占比
    sym = sum(1 for ch in text if not ch.isalnum() and not CJK.match(ch) and not ch.isspace())
    s_sym = sym / n

    #: 6. 成句率
    lines = [x for x in text.splitlines() if x.strip()]
    sent = sum(1 for x in lines if x.rstrip()[-1:] in SENT_END) / max(len(lines), 1)

    score = 100.0 * (0.25 * s_len + 0.25 * uniq8 + 0.20 * purity
                     + 0.15 * s_stop + 0.10 * sent - 0.15 * s_sym)
    score = max(0.0, min(100.0, score))
    return score, {"len": n, "uniq8": uniq8, "purity": purity,
                   "stop": s_stop, "sym": s_sym, "sent": sent}


def load_profile(name: str) -> pathlib.Path | None:
    for base in (V20, V21):
        d = base / name
        if d.is_dir() and any(d.glob("*.bin")):
            return d
    return None


def iter_docs(prof_dir: pathlib.Path, tk):
    for shard in sorted(prof_dir.glob("*.bin")):
        data = np.memmap(shard, dtype=np.uint16, mode="r")
        ends = np.flatnonzero(data == EOS)
        if ends.size == 0:
            del data
            continue
        starts = np.concatenate(([0], ends[:-1] + 1))
        for s, e in zip(starts.tolist(), ends.tolist()):
            toks = np.asarray(data[s:e])
            if toks.size < 30:
                continue
            yield tk.decode(toks.tolist(), skip_special_tokens=True)
        del data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--lang", default="zh", help="zh / en / id")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="每 profile 最多处理多少篇（0=全部）")
    #: 用于今天新产的 bins（不在 corpus-v20/v21 里）：直接指定分片目录
    ap.add_argument("--dir", default="", help="直接指定分片目录")
    ap.add_argument("--out-dir", default="", help="分数输出目录")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")

    for name in a.profiles:
        d = pathlib.Path(a.dir) if a.dir else load_profile(name)
        if d is None:
            print(f"  {name}: 找不到分片")
            continue
        scores, stats = [], []
        for i, text in enumerate(iter_docs(d, tk)):
            if a.limit and i >= a.limit:
                break
            sc, st = score_one(text, a.lang)
            scores.append(sc)
            stats.append(st)
        if not scores:
            print(f"  {name}: 解出 0 篇")
            continue
        arr = np.asarray(scores, dtype=np.float32)
        hard = np.array([(st["len"] >= MIN_CHARS and st["uniq8"] >= MIN_UNIQ8
                          and st["sym"] <= MAX_SYMBOL) for st in stats], dtype=bool)
        if hard.sum() > 0:
            thr = float(np.percentile(arr[hard], KEEP_PCT))
        else:
            thr = 1e9
        keep = hard & (arr >= thr)
        q = lambda p: float(np.percentile(arr, p))
        print(f"  {name:18s} {len(scores):8,d} 篇 · 均分 {arr.mean():5.1f} · "
              f"p10 {q(10):4.1f} p50 {q(50):4.1f} p90 {q(90):4.1f} · "
              f"硬闸通过 {hard.mean()*100:4.1f}% · 最终保留 {keep.mean()*100:4.1f}% "
              f"({int(keep.sum()):,} 篇)")
        if a.dry_run:
            continue
        out = (pathlib.Path(a.out_dir) / name) if a.out_dir else (SCORES / name)
        out.mkdir(parents=True, exist_ok=True)
        arr.astype(np.float16).tofile(out / "score.npy")
        keep.tofile(out / "keep.npy")
        (out / "_score_meta.json").write_text(json.dumps(
            {"profile": name, "docs": len(scores), "lang": a.lang,
             "mean": arr.mean().item(), "p50": q(50), "threshold": thr,
             "hard_pass": float(hard.mean()), "keep_rate": float(keep.mean()),
             "criteria": {"MIN_CHARS": MIN_CHARS, "MIN_UNIQ8": MIN_UNIQ8,
                          "MAX_SYMBOL": MAX_SYMBOL, "KEEP_PCT": KEEP_PCT}},
            ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
