#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""中文网页质量分闸：给 tokenized 语料逐篇打分，**只出清单，不删数据**。

为什么要有它
------------
v20 里中文网页 17.59B / 53.2%，是最胖的一块，也是复读（8-gram 21.5% 那批）的来源。
但"胖"不等于"全是垃圾"——按以前的教训（`_去重建议.md` 把 82 本不同专著判成一份），
任何"按类聚类一刀切"都会误杀。所以这里只做一件事：**逐篇打分 + 分档 + 抽样给人看**，
删不删、删哪档，等用户过完清单再决定。

打分口径（全部可解释、无模型依赖，跑得动 17B token）
------------------------------------------------------
每篇取前 `--score-tokens`（默认 1200）个 token 解码成文本，算 12 个特征，
每个特征映射成 0~1 的子分，加权求均值 = 最终分：

    punct_density      标点密度（中文标点+英文标点 / 非空白字符）
    sentence_len       平均句长（按 。！？… 切）
    function_words     虚词密度（的/了/是/在/和/...）
    uniq4              4-gram 唯一率
    dup_lines          完全重复行占比
    digit_symbol       数字+符号占比
    garble             乱码（U+FFFD / 私用区 / 长 ASCII 串 / 连续无标点串）
    newline_density    换行密度
    line_no_punct      行尾无标点比例（网页导航/菜单的典型形状）
    cjk_ratio          汉字占非空白字符比例
    template_hits      广告/模板关键词命中数
    nav_headtail       首尾 80 字里的导航词命中数

档位：A>=0.75（留）、B>=0.55（留）、C>=0.40（边缘，抽样人工看）、D<0.40（建议淘汰）。

用法
----
    # 先小样本试跑，看分档是否合理（强烈建议第一步）
    python ops/corpus/_quality_score.py --root /root/autodl-tmp/corpus-v20 \
        --profiles skypile,mnbvc --rate 0.02 --out /root/qscore_pilot

    # 全量打分（只写 keep.npy / report.json / samples.jsonl）
    python ops/corpus/_quality_score.py --root /root/autodl-tmp/corpus-v20 \
        --profiles skypile,mnbvc --out /root/qscore

产物
----
    <out>/keep.npy        每个被扫到的 doc 一个 bool（按 shard 名 + doc 序号可回溯）
    <out>/scores.npy      float32 分数
    <out>/docs.jsonl      每篇一行：profile/shard/file_off/n_tok/score/bucket/特征值（可关）
    <out>/report.json     分档统计、每 profile 保留/淘汰 token 估算、特征均值
    <out>/samples.jsonl   C 档 + D 档 + A 档各若干篇的文本片段（默认每档 200 篇）

注意
----
* 只读语料，不写、不删源文件；`--apply` 不存在，是故意的。
* 002 的 cgroup 只有 2 GiB（含 page cache），所以按 100M token 窗口读 + `fadvise(DONTNEED)`。
* 分片约定：uint16 LE、EOS=1、EOS 结尾（v20 口径）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

EOS = 1
_WIN = 50_000_000  # 一次读多少 token（uint16 → 100 MB）；从 100M 降下来，002 的 2 GiB cgroup 撑不住

# ---------------------------------------------------------------- 特征工具

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CJK_PUNCT = "，。！？；：、“”‘’（）《》〈〉—…·「」『』【】"
ASCII_PUNCT = ".,!?;:\"'()[]{}-–—/\\%$#@&*+=<>|~^_"
FUNC = "的了是在和有就不人都一上也很到说要去你会着没看好自己这那为对与而及或被把让给从向但还又"
TEMPLATE = (
    "点击查看", "版权所有", "免责声明", "更多精彩", "微信", "QQ群", "登录注册", "下一页",
    "ICP备", "客服", "扫一扫", "关注我们", "分享到", "转载请注明", "广告", "推荐阅读",
    "本文来自", "责任编辑", "原标题", "阅读原文", "打开APP", "返回顶部",
)
NAV = ("首页", "导航", "目录", "登录", "注册", "搜索", "菜单", "上一篇", "下一篇", "相关阅读",
       "推荐", "评论", "收藏", "分享", "更多", "返回")


def _piece(x: float, pts: list[tuple[float, float]]) -> float:
    """分段线性映射：pts 是 [(x0,y0),(x1,y1)...]，x 递增；超出两端取端点值。"""
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            t = (x - x0) / (x1 - x0) if x1 > x0 else 0.0
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def _ngram_uniq(text: str, n: int = 4) -> float:
    if len(text) < n * 2:
        return 1.0
    seen = set()
    total = 0
    for i in range(0, len(text) - n, 2):  # 步长 2 提速一半，不影响排序
        seen.add(text[i:i + n])
        total += 1
    return len(seen) / max(1, total)


def score_text(text: str) -> tuple[float, dict]:
    """返回 (0~1 总分, 特征字典)。特征值原样留在字典里，方便回头核对。"""
    t = text.replace("\u3000", " ")
    n = len(t)
    if n < 20:
        return 0.0, {"too_short": 1.0, "chars": n}

    stripped = "".join(t.split())
    ns = max(1, len(stripped))
    cjk = len(CJK.findall(t))
    cjk_p = sum(t.count(c) for c in CJK_PUNCT)
    ascii_p = sum(t.count(c) for c in ASCII_PUNCT)
    punct_density = (cjk_p + ascii_p) / ns

    # 句长
    parts = [p for p in re.split(r"[。！？；…\n]+", t) if p.strip()]
    sent_len = sum(len(p) for p in parts) / max(1, len(parts))

    func = sum(t.count(c) for c in FUNC) / ns
    uniq4 = _ngram_uniq(stripped, 4)

    from collections import Counter as _C
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    if lines:
        cnt = _C(lines)
        dup_lines = sum(v for v in cnt.values() if v > 3) / len(lines)
        line_no_punct = sum(1 for ln in lines if ln and ln[-1] not in CJK_PUNCT + ASCII_PUNCT) / len(lines)
        newline_density = len(lines) / max(1, ns / 40.0)
    else:
        dup_lines, line_no_punct, newline_density = 0.0, 0.0, 0.0

    # 句子级重复：网页搬运最典型的形状是同一段话反复出现（段落重复、模板套话）
    sents = [p.strip() for p in re.split(r"[。！？；…!?;\n]+", t) if len(p.strip()) >= 8]
    if sents:
        s_cnt = _C(sents)
        dup_sents = sum(v for v in s_cnt.values() if v > 1) / len(sents)
        uniq_sent = len(s_cnt) / len(sents)
    else:
        dup_sents, uniq_sent = 0.0, 0.0

    digits = sum(c.isdigit() for c in t)
    other_sym = sum((not c.isalnum()) and (not c.isspace()) and (c not in CJK_PUNCT + ASCII_PUNCT) for c in t)
    digit_symbol = (digits + other_sym) / ns

    # 乱码：替换符、私用区、超长 ASCII 串、超长无标点串
    garble = 0.0
    garble += t.count("\ufffd") / ns * 50
    garble += sum(1 for c in t if "\ue000" <= c <= "\uf8ff") / ns * 20
    long_ascii = sum(len(m.group(0)) for m in re.finditer(r"[A-Za-z0-9_\-./]{20,}", t)) / ns
    longest_run = max((len(m.group(0)) for m in re.finditer(r"[^，。！？；：、,.!?;:\n]{40,}", t)), default=0)
    garble = min(1.0, garble + long_ascii * 0.5 + (1.0 if longest_run >= 300 else 0.0) * 0.3)

    cjk_ratio = cjk / ns
    tpl = sum(t.count(k) for k in TEMPLATE)
    nav = sum(1 for k in NAV if k in (t[:80] + t[-80:]))  # 只查首尾，正文里出现"推荐"不算导航

    f = {
        "chars": n, "cjk_ratio": round(cjk_ratio, 4),
        "punct_density": round(punct_density, 4), "sent_len": round(sent_len, 1),
        "function_words": round(func, 4), "uniq4": round(uniq4, 4),
        "dup_lines": round(dup_lines, 4), "dup_sents": round(dup_sents, 4),
        "uniq_sent": round(uniq_sent, 4), "line_no_punct": round(line_no_punct, 4),
        "newline_density": round(newline_density, 3), "digit_symbol": round(digit_symbol, 4),
        "garble": round(garble, 4), "template_hits": tpl, "nav_headtail": nav,
    }

    # 子分：1.0 = 这一维看不出毛病
    s = {
        "punct": _piece(punct_density, [(0.0, 0.05), (0.004, 0.2), (0.02, 1.0), (0.18, 1.0), (0.32, 0.3)]),
        "sent": _piece(sent_len, [(0, 0.2), (6, 0.9), (12, 1.0), (90, 1.0), (220, 0.35)]),
        "func": _piece(func, [(0.0, 0.1), (0.05, 0.6), (0.12, 1.0), (0.30, 1.0), (0.45, 0.4)]),
        "uniq4": _piece(uniq4, [(0.5, 0.0), (0.7, 0.35), (0.88, 1.0), (1.0, 1.0)]),
        "dupsent": _piece(dup_sents, [(0.0, 1.0), (0.1, 1.0), (0.3, 0.5), (0.6, 0.0)]),
        "dup": _piece(dup_lines, [(0.0, 1.0), (0.1, 1.0), (0.35, 0.4), (0.6, 0.0)]),
        "digsym": _piece(digit_symbol, [(0.0, 0.9), (0.15, 1.0), (0.35, 0.6), (0.6, 0.1)]),
        "garble": _piece(garble, [(0.0, 1.0), (0.1, 0.9), (0.4, 0.3), (0.8, 0.0)]),
        "newline": _piece(newline_density, [(0.0, 1.0), (3.0, 1.0), (8.0, 0.6), (20.0, 0.2)]),
        "linepunct": _piece(line_no_punct, [(0.0, 1.0), (0.4, 1.0), (0.75, 0.4), (1.0, 0.1)]),
        "cjk": _piece(cjk_ratio, [(0.0, 0.0), (0.2, 0.3), (0.45, 0.9), (0.7, 1.0), (1.0, 1.0)]),
        "tpl": _piece(float(tpl), [(0.0, 1.0), (1.0, 0.9), (4.0, 0.4), (10.0, 0.05)]),
        "nav": _piece(float(nav), [(0.0, 1.0), (2.0, 0.9), (5.0, 0.3), (9.0, 0.05)]),
    }
    w = {
        "punct": 0.10, "sent": 0.08, "func": 0.10, "uniq4": 0.16, "dupsent": 0.14, "dup": 0.06,
        "digsym": 0.04, "garble": 0.14, "newline": 0.02, "linepunct": 0.06, "cjk": 0.06,
        "tpl": 0.02, "nav": 0.02,
    }
    base = sum(w[k] * s[k] for k in w) / sum(w.values())

    # 硬性封顶：加权平均会让"某一维烂到底"被别的维平均掉（导航文本能拿到 0.77 就是这毛病），
    # 所以对"单独出现就已经判死"的形状直接封顶，最终分 = min(base, 所有封顶值)。
    caps = []
    if punct_density < 0.004:
        caps.append(0.35)          # 没有标点 = 菜单/关键词堆/代码/表格
    if uniq4 < 0.55:
        caps.append(0.30)          # 4-gram 一半以上重复
    elif uniq4 < 0.70:
        caps.append(0.50)
    if dup_sents > 0.5:
        caps.append(0.25)          # 同一句反复出现
    elif dup_sents > 0.3:
        caps.append(0.45)
    if dup_lines > 0.4:
        caps.append(0.30)
    if tpl >= 5:
        caps.append(0.40)
    elif tpl >= 3:
        caps.append(0.55)
    if nav >= 5:
        caps.append(0.45)
    elif nav >= 3:
        caps.append(0.58)
    if n >= 200 and cjk_ratio < 0.25:
        caps.append(0.30)          # 号称中文却几乎没汉字
    if garble > 0.55:
        caps.append(0.25)
    if sent_len > 220 or longest_run >= 400:
        caps.append(0.40)
    if line_no_punct > 0.85 and len(lines) >= 5:
        caps.append(0.45)

    total = min(base, min(caps)) if caps else base
    f["sub"] = {k: round(v, 3) for k, v in s.items()}
    f["base"] = round(base, 4)
    f["caps"] = [round(c, 2) for c in caps]
    return round(total, 4), f


def bucket_of(score: float) -> str:
    if score >= 0.75:
        return "A"
    if score >= 0.55:
        return "B"
    if score >= 0.40:
        return "C"
    return "D"


# ---------------------------------------------------------------- 读分片

def shard_files(root: Path, profiles: list[str]) -> list[tuple[str, Path]]:
    out = []
    for prof_dir in sorted(root.iterdir()):
        if not prof_dir.is_dir():
            continue
        name = prof_dir.name
        if profiles and name not in profiles:
            continue
        bins = sorted(prof_dir.glob("*.bin"))
        for b in bins:
            out.append((name, b))
    return out


def iter_docs(path: Path, score_tokens: int):
    """流式产出 (doc_index, token_offset, ids_sample)。按 100M token 窗口读，EOS 切篇。"""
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
                yield doc_idx, base_off + start, seg[:score_tokens]
                doc_idx += 1
            start = int(e) + 1
        carry = buf[start:].copy()
        carry_off = base_off + start
        del buf, arr
        try:  # 002 的 page cache 也算进 2 GiB cgroup，必须主动丢
            fd = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except (AttributeError, OSError):
            pass
    if carry.size:
        yield doc_idx, carry_off, carry[:score_tokens]


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser(description="中文网页质量分闸（只出清单，不删数据）")
    ap.add_argument("--root", default="/root/autodl-tmp/corpus-v20")
    ap.add_argument("--profiles", default="", help="逗号分隔；空=扫全部 profile")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--out", default="/root/qscore")
    ap.add_argument("--rate", type=float, default=1.0, help="按 doc 均匀抽样比例（0-1）")
    ap.add_argument("--score-tokens", type=int, default=1200, help="每篇取前多少 token 打分")
    ap.add_argument("--max-docs", type=int, default=0, help="全局最多扫多少篇（0=不限）")
    ap.add_argument("--samples", type=int, default=200, help="每档导出多少篇给人工看")
    ap.add_argument("--no-docs-jsonl", action="store_true", help="不写逐篇 docs.jsonl（省盘）")
    #: ⚠️ 2026-10-31 加：002 只有 2 GiB cgroup，skypile_worker（4M+ 篇/片）一次跑完会被内核
    #: SIGKILL（日志里只有 Killed）。所以支持按分片切片跑：`--file-start 0 --file-count 1`
    #: 只跑第 0 个分片，输出落 `<out>/part_000/`，由 `_qscore_merge_parts.py` 合并。
    #: 进程退出即释放内存与 page cache，这是唯一在 2 GiB 里能跑完的办法。
    ap.add_argument("--file-start", type=int, default=-1, help="从第几个分片开始（-1=全部）")
    ap.add_argument("--file-count", type=int, default=0, help="只跑几个分片（0=到末尾）")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tok)

    root = Path(args.root)
    outp = Path(args.out)
    outp.mkdir(parents=True, exist_ok=True)
    profiles = [p for p in args.profiles.split(",") if p]
    files = shard_files(root, profiles)
    if not files:
        print(f"没找到分片：root={root} profiles={profiles}", file=sys.stderr)
        return 2
    #: 按分片切片跑（见 argparse 处的注释）：只跑一段，输出进 part_<start>/ 子目录
    if args.file_start >= 0:
        seg = files[args.file_start: args.file_start + (args.file_count or len(files))]
        if not seg:
            print(f"分片切片为空：file_start={args.file_start}", file=sys.stderr)
            return 2
        files = seg
        outp = outp / f"part_{args.file_start:03d}"
        outp.mkdir(parents=True, exist_ok=True)
        print(f"[切片] 第 {args.file_start} 起 {len(files)} 个分片 → {outp}", flush=True)
    print(f"分片 {len(files)} 个 / profile {sorted({n for n, _ in files})}", flush=True)

    #: ⚠️ 2026-10-30 改：原来用 `list[float]` / `list[bool]` 攒逐篇结果，skypile 那两片
    #: 各 5.5B token ≈ 1500 万篇 ⇒ 光这两个 list 就要 400+ MB，叠加 200 MB 读窗口，
    #: 直接把 002 的 2 GiB cgroup 撑爆（内核 SIGKILL，退出码 -9，报告都来不及写）。
    #: 换成 `array`：float32 4 B/篇、bool 1 B/篇，1500 万篇合计约 75 MB，峰值降下来一个量级。
    from array import array  # noqa: PLC0415

    scores: array = array("f")
    keep: array = array("b")
    per_prof: dict[str, dict] = {}
    feat_mean: dict[str, list[float]] = {}
    samples = {"A": [], "B": [], "C": [], "D": []}
    docs_fh = None if args.no_docs_jsonl else open(outp / "docs.jsonl", "w", encoding="utf-8")
    t0 = time.time()
    scanned = 0

    for name, path in files:
        st = per_prof.setdefault(name, {"docs": 0, "tok": 0, "buckets": {"A": 0, "B": 0, "C": 0, "D": 0}})
        n_docs_here = 0
        for doc_idx, off, ids in iter_docs(path, args.score_tokens):
            if args.rate < 1.0 and (doc_idx % 1000) / 1000.0 >= args.rate:
                continue
            text = tok.decode(ids.tolist(), skip_special_tokens=True)
            sc, feats = score_text(text)
            bk = bucket_of(sc)
            scores.append(sc)
            keep.append(1 if bk in ("A", "B") else 0)
            st["docs"] += 1
            st["tok"] += int(ids.size)
            st["buckets"][bk] += 1
            for k, v in feats.items():
                if isinstance(v, (int, float)):
                    feat_mean.setdefault(k, []).append(float(v))
            if docs_fh is not None:
                rec = {"p": name, "s": path.name, "o": int(off), "n": int(ids.size), "q": sc, "b": bk}
                rec.update({k: v for k, v in feats.items() if k != "sub"})
                docs_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if len(samples[bk]) < args.samples:
                samples[bk].append({"p": name, "s": path.name, "o": int(off), "q": sc,
                                    "t": text[:300].replace("\n", "⏎")})
            n_docs_here += 1
            scanned += 1
            if scanned % 20000 == 0:
                el = time.time() - t0
                print(f"  {scanned} docs / {el:.0f}s / {scanned/max(el,1):.0f} doc/s", flush=True)
            if args.max_docs and scanned >= args.max_docs:
                break
        print(f"  [{name}] {path.name}: {n_docs_here} docs  ({time.time()-t0:.0f}s)", flush=True)
        if args.max_docs and scanned >= args.max_docs:
            break

    if docs_fh is not None:
        docs_fh.close()

    sc_arr = np.frombuffer(scores, dtype=np.float32) if isinstance(scores, array) \
        else np.asarray(scores, dtype=np.float32)
    np.save(outp / "scores.npy", sc_arr)
    kp_arr = np.frombuffer(keep, dtype=np.int8).astype(bool) if isinstance(keep, array) \
        else np.asarray(keep, dtype=bool)
    np.save(outp / "keep.npy", kp_arr)
    with open(outp / "samples.jsonl", "w", encoding="utf-8") as fh:
        for bk in ("D", "C", "B", "A"):
            for rec in samples[bk]:
                rec["bucket_note"] = bk
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def pct(x: float) -> float:
        return float(np.percentile(sc_arr, x)) if sc_arr.size else 0.0

    tot_docs = int(sc_arr.size)
    tot_tok = sum(v["tok"] for v in per_prof.values())
    rep = {
        "root": str(root), "profiles": sorted({n for n, _ in files}), "rate": args.rate,
        "score_tokens_cap": args.score_tokens,
        "docs": tot_docs, "tokens_scored": tot_tok,
        "seconds": round(time.time() - t0, 1),
        "score_pctl": {f"p{p}": round(pct(p), 4) for p in (1, 5, 10, 25, 50, 75, 90, 99)},
        "hist": {f"{a/10:.1f}-{(a+1)/10:.1f}": int(((sc_arr >= a / 10) & (sc_arr < (a + 1) / 10)).sum())
                 for a in range(10)},
        "buckets": {bk: int(sum(1 for s in scores if bucket_of(s) == bk)) for bk in "ABCD"},
        "per_profile": per_prof,
        "feature_mean": {k: round(float(np.mean(v)), 4) for k, v in feat_mean.items() if v},
        "note": "本脚本不删数据；keep.npy 只是建议，删不删由用户裁定",
    }
    # 按分档估算淘汰量（用扫描样本里各档的 token 比例外推）
    rep["drop_tokens_est_D"] = int(sum(
        v["tok"] * (v["buckets"]["D"] / max(1, v["docs"])) for v in per_prof.values()))
    rep["drop_tokens_est_CD"] = int(sum(
        v["tok"] * ((v["buckets"]["C"] + v["buckets"]["D"]) / max(1, v["docs"])) for v in per_prof.values()))
    with open(outp / "report.json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)

    print(f"\n扫 {tot_docs} 篇 / {tot_tok:,} token / {rep['seconds']}s")
    print(f"分档 A={rep['buckets']['A']} B={rep['buckets']['B']} C={rep['buckets']['C']} D={rep['buckets']['D']}")
    print(f"分数分位 p10={rep['score_pctl']['p10']} p50={rep['score_pctl']['p50']} p90={rep['score_pctl']['p90']}")
    print(f"仅 D 档淘汰估算 {rep['drop_tokens_est_D']:,} token；C+D {rep['drop_tokens_est_CD']:,} token")
    print(f"产物：{outp}（keep.npy / scores.npy / docs.jsonl / samples.jsonl / report.json）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
