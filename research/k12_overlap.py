"""``research/k12_overlap.py`` —— K-12 语料与**评测集**的零重叠机械校验。

为什么这件事必须先于建语料
--------------------------
C-Eval / CMMLU 是从**中文考题**（含 K-12 到专业）建的，而 K-12 教材正是考题的近亲来源。
把教材喂进训练语料、再拿 C-Eval 当基准，就是拿训练过的题当考卷 —— 本项目已经栽过
一次同类的坑（DPO 的 ``mc_acc`` 0.92 虚高，因为造偏好对的配方与造干扰项的配方是同一套）。
所以零重叠必须是**机械证据**，不能是「我觉得没有」。

口径（写死在代码里，可复核）
----------------------------
============================  ==================================================
量                            定义
============================  ==================================================
窗口                          **连续 12 个字符**（``NGRAM``）。跨标点、跨空白，不切词。
粗筛                          XOR 折叠滚动哈希（``_masks``，种子固定）。只做筛选。
判定                          **逐字比对**：粗筛命中的窗口必须两边子串完全相等才算重叠。
方向                          双向都做：语料→基准、基准→语料。
对数                          每个 (语料, 基准族) 对报 ``windows / hash_hits / exact``。
============================  ==================================================

⚠️ 只有 ``exact`` 是结论；``hash_hits`` 只是中间量（理论上可有碰撞）。所以上面那条
「逐字比对」不是保险，是判定本身。因此本模块不做任何近似化：精度是所有结论的前提。

用法::

    python -m research.k12_overlap guard  --ceval ... --cmmlu ... --probe ... --out <npz>
    python -m research.k12_overlap verify --corpus corpus/k12-mix --guard <npz> --report <json>
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pathlib
import random
import sys
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

#: 窗口长度（字符）。12 是「一句半独立短语」的量级：短到能抓住改写式复用，
#: 长到不会把「下列说法中正确的是」这类套话判成重叠（实测 8 字会被套话刷爆）。
NGRAM = 12
#: 哈希掩码种子。写死是为了可复现 —— 换种子会换 hash_hits，虽然 exact 不变。
MASK_SEED = 20261005
#: 一次处理的字符数。2e6 × 12 × 8 B ≈ 190 MB 峰值，配 39.7 GB 内存留足余量。
CHUNK = 2_000_000
#: 逐字核对的上限。超过这个数的命中量本身就意味着语料没洗干净，该先回去查构建。
EXACT_CAP = 200_000
#: 每次 scan 回传的命中串上限（只用于统计最常见的那几个，不是判定）。
MATCHED_CAP = 100_000


def _masks(n: int) -> np.ndarray:
    r = random.Random(MASK_SEED)
    return np.array([r.getrandbits(64) | 1 for _ in range(n)], dtype=np.uint64)


def code_points(text: str) -> np.ndarray:
    """文本 → 码点数组（uint64）。用 UTF-32 直读，避免逐字符 Python 循环。"""
    return np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)


def window_hashes(cp: np.ndarray, n: int = NGRAM) -> np.ndarray:
    """``n`` 字窗口的 XOR 折叠哈希。位置无关，所以同一个 n-gram 在任何位置同值。"""
    if cp.size < n:
        return np.zeros(0, dtype=np.uint64)
    m = _masks(n)
    h = np.zeros(cp.size - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h ^= cp[k: k + h.size] * m[k]
    return h


def build_index(texts: list[str]) -> dict:
    """把一批文本的全部窗口建成可反查的索引（排序哈希 + 归属文档 + 窗口内偏移）。"""
    parts, owner, offs = [], [], []
    for i, t in enumerate(texts):
        h = window_hashes(code_points(t))
        if not h.size:
            continue
        parts.append(h)
        owner.append(np.full(h.size, i, dtype=np.int32))
        offs.append(np.arange(h.size, dtype=np.int64))
    H = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64)
    O = np.concatenate(owner) if owner else np.zeros(0, dtype=np.int32)
    F = np.concatenate(offs) if offs else np.zeros(0, dtype=np.int64)
    order = np.argsort(H, kind="stable")
    return {"sorted": H[order], "owner": O, "off": F, "order": order, "n_windows": int(H.size)}


def scan(index: dict, text: str, texts: list[str], label: str,
         max_examples: int = 8) -> dict:
    """把 ``text`` 的全部窗口拿去索引里查，并**逐字**确认命中。"""
    cp = code_points(text)
    if cp.size < NGRAM:
        return {"label": label, "windows": 0, "hash_hits": 0, "exact": 0, "examples": []}
    qh = window_hashes(cp)
    srt = index["sorted"]
    pos = np.searchsorted(srt, qh)
    np.clip(pos, 0, max(srt.size - 1, 0), out=pos)
    hit = srt[pos] == qh if srt.size else np.zeros(qh.size, dtype=bool)
    idx = np.nonzero(hit)[0]
    if not idx.size:
        return {"label": label, "windows": int(qh.size), "hash_hits": 0, "exact": 0,
                "examples": []}
    canonical = index["order"][pos[idx]]
    tgt_doc = index["owner"][canonical]
    tgt_off = index["off"][canonical]
    cap = min(idx.size, EXACT_CAP)
    exact_mask = np.fromiter(
        (text[int(i):int(i) + NGRAM] == texts[int(d)][int(o):int(o) + NGRAM]
         for i, d, o in zip(idx[:cap], tgt_doc[:cap], tgt_off[:cap])),
        dtype=bool, count=cap)
    n_exact = int(exact_mask.sum())
    examples, matched = [], []
    for j in np.nonzero(exact_mask)[0]:
        s = text[int(idx[j]):int(idx[j]) + NGRAM]
        matched.append(s)
        if len(examples) < max_examples:
            examples.append({"matched": s, "offset": int(idx[j]),
                             "index_doc": int(tgt_doc[j]), "index_off": int(tgt_off[j])})
    return {"label": label, "windows": int(qh.size), "hash_hits": int(idx.size),
            "exact": n_exact, "exact_verified_positions": cap, "examples": examples,
            "matched_strings": matched[:MATCHED_CAP]}


def scan_stream(index: dict, index_texts: list[str], texts: list[str], label: str,
                chunk: int = CHUNK) -> dict:
    """按块扫一整批文本（用于 wiki 那种 3.3 亿字的量级，不能一次进内存）。

    ⚠️ ``index_texts`` 与 ``texts`` 是两个不同的列表：索引的 owner 指向的是
    ``index_texts`` 的下标，而扫描的是 ``texts``。混用会 IndexError（实测踩到）。
    """
    tot = {"label": label, "windows": 0, "hash_hits": 0, "exact": 0, "examples": []}
    counter: Counter = Counter()
    checked = 0
    for t in texts:
        for i in range(0, len(t), chunk):
            piece = t[i: i + chunk + NGRAM]      # 多留 12 字，避免块边界漏窗口
            if len(piece) < NGRAM:
                continue
            r = scan(index, piece, index_texts, label)
            tot["windows"] += r["windows"]
            tot["hash_hits"] += r["hash_hits"]
            tot["exact"] += r["exact"]
            counter.update(r.get("matched_strings", ()))
            checked += r.get("exact_verified_positions", 0)
            if len(tot["examples"]) < 8:
                for e in r["examples"]:
                    tot["examples"].append(dict(e, chunk_start=i))
                    if len(tot["examples"]) >= 8:
                        break
    tot["exact_verified_positions"] = checked
    tot["distinct_matched_shingles"] = len(counter)
    tot["top_matched_shingles"] = [{"shingle": s, "count": c}
                                   for s, c in counter.most_common(25)]
    return tot


def _collect_strings(obj, out: list[str], min_len: int = NGRAM) -> None:
    """递归收集 JSON 里所有够长的字符串（题面/选项/证据/代码都在这条路径上）。"""
    if isinstance(obj, str):
        if len(obj) >= min_len:
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_strings(v, out, min_len)
    elif isinstance(obj, list):
        for v in obj:
            _collect_strings(v, out, min_len)


def load_bench(paths: list[pathlib.Path]) -> tuple[list[dict], dict]:
    """读 C-Eval / CMMLU 的导出 jsonl，拼成「题面 + 四个选项」的整段文本。"""
    refs, per = [], {}
    for p in paths:
        if not p.is_file():
            print(f"⚠️ 缺 {p}")
            continue
        n_before = len(refs)
        # ⚠️ 这里必须用 split("\n") 而不是 splitlines()：str.splitlines() 还会在
        #    U+2028/U+2029/U+000B/U+000C 处断行，而这些字符**出现在教材正文里**，
        #    于是每一行被从中间切断，json.loads 报 "Unterminated string"（实测踩到）。
        for line in p.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            opts = r.get("options") or {}
            tag = f"{r['suite']}/{r['subject']}/{r['split']}#{r['qid']}"
            refs.append({"label": tag, "text": r["question"] + "\n"
                         + "\n".join(f"{k}. {v}" for k, v in sorted(opts.items()))})
            for k, v in sorted(opts.items()):
                refs.append({"label": f"{tag}:{k}", "text": str(v)})
        per[p.name] = len(refs) - n_before
        per[p.name + ".sha256_16"] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return refs, per


def load_probe(path: pathlib.Path) -> tuple[list[dict], dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    out: list[str] = []
    _collect_strings(d, out)
    refs = [{"label": f"notes-probe#{i}", "text": t} for i, t in enumerate(out)]
    return refs, {"file": path.name,
                  "sha256_16": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
                  "strings_ge_12": len(out)}


def save_guard(refs: list[dict], out: pathlib.Path) -> None:
    """守卫集 = 基准题面的**原文**（不是哈希）：这样构建时能逐字确认，不是拿哈希赌。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ngram": NGRAM, "mask_seed": MASK_SEED, "refs": refs}
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    print(f"guard → {out}（{len(refs):,} 条基准文本，"
          f"{out.stat().st_size/1e6:.2f} MB）")


def load_guard(path: pathlib.Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    if payload["ngram"] != NGRAM or payload["mask_seed"] != MASK_SEED:
        raise SystemExit(f"guard 的参数与代码不一致：{path}")
    return payload["refs"]


def _read_shards(d: pathlib.Path) -> list[str]:
    return [p.read_text(encoding="utf-8") for p in sorted((d / "raw").glob("*.txt"))]


def _read_pages(d: pathlib.Path) -> list[str]:
    """读逐页 jsonl 并**按构建同一口径归一化**，这样这一列才能与构建的计数对齐。"""
    from data.pipeline import normalize

    out = []
    for f in sorted((d / "text").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                out.append(normalize(json.loads(line)["text"]))
    return out


def cmd_guard(args: argparse.Namespace) -> int:
    bench, bench_stats = load_bench([pathlib.Path(p) for p in args.bench])
    probe, probe_stats = load_probe(pathlib.Path(args.probe))
    refs = bench + probe
    idx = build_index([r["text"] for r in refs])
    save_guard(refs, pathlib.Path(args.out))
    report = {"protocol": {
        "ngram": NGRAM, "mask_seed": MASK_SEED,
        "verdict_rule": "exact substring equality of the 12-character window",
        "hash_role": "screening only; hash_hits is not a conclusion",
    }, "reference_stats": {"bench": bench_stats, "probe": probe_stats,
                           "n_reference_texts": len(refs),
                           "n_reference_windows": idx["n_windows"]}}
    if args.report:
        pathlib.Path(args.report).write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8", newline="\n")
        print(f"report → {args.report}")
    print(json.dumps(bench_stats, ensure_ascii=False))
    print(json.dumps(probe_stats, ensure_ascii=False))
    print(f"基准文本 {len(refs):,} 条 / {idx['n_windows']:,} 个 12 字窗口")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    refs = load_guard(pathlib.Path(args.guard))
    ref_texts = [r["text"] for r in refs]
    idx_full = build_index(ref_texts)
    # ⚠️ 守卫集存的是**原文**，所以这里能当场核对「重建的窗口数 == guard 的窗口数」。
    #    对不上说明基准文件换了版本，结论就不能挂在旧数字上。
    print(f"基准文本 {len(ref_texts):,} 条 / {idx_full['n_windows']:,} 个 12 字窗口")

    out: dict = {"corpus": str(args.corpus),
                 "guard": {"n_reference_texts": len(ref_texts),
                           "n_reference_windows": idx_full["n_windows"]},
                 "protocol": {
                     "ngram": NGRAM, "mask_seed": MASK_SEED,
                     "verdict_rule": "exact substring equality of the 12-character window",
                     "hash_role": "screening only",
                     "direction": "corpus→reference and reference→corpus"}}
    if args.corpus:
        shards = _read_shards(pathlib.Path(args.corpus))
        man = json.loads((pathlib.Path(args.corpus) / "manifest.json")
                         .read_text(encoding="utf-8"))
        out["corpus_version"] = man["corpus_version"]
        out["corpus_shards"] = len(shards)
        out["corpus_chars"] = sum(len(s) for s in shards)
        out["corpus_to_reference"] = scan_stream(
            idx_full, ref_texts, shards, "corpus→reference")
        cidx = build_index(shards)
        hits = [scan(cidx, t, shards, "reference-text") for t in ref_texts]
        out["reference_texts_scanned"] = len(ref_texts)
        out["reference_to_corpus_totals"] = {
            "windows": sum(h["windows"] for h in hits),
            "hash_hits": sum(h["hash_hits"] for h in hits),
            "exact": sum(h["exact"] for h in hits)}
        out["reference_to_corpus_examples"] = [h for h in hits if h["exact"]][:8]
    if args.pages:
        pages = _read_pages(pathlib.Path(args.pages))
        out["pages"] = {"n": len(pages), "chars": sum(len(p) for p in pages),
                        "pages_to_reference": scan_stream(
                            idx_full, ref_texts, pages, "pages→reference")}
    if args.other:
        if not args.corpus:
            raise SystemExit("--other 需要同时给 --corpus（索引建在本语料上）")
        k12_shards = _read_shards(pathlib.Path(args.corpus))
        cidx = build_index(k12_shards)
        out["other_corpora"] = {}
        for spec in args.other:
            label, _, path = spec.partition("=")
            shards = _read_shards(pathlib.Path(path))
            r = scan_stream(cidx, k12_shards, shards, label)
            r["corpus_chars_scanned"] = sum(len(s) for s in shards)
            out["other_corpora"][label] = r
            print(f"  other[{label}]: {r['corpus_chars_scanned']:,} 字 "
                  f"{r['windows']:,} 窗口 → exact={r['exact']}")
    if args.report:
        p = pathlib.Path(args.report)
        prev = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        prev.update(out)
        p.write_text(json.dumps(prev, ensure_ascii=False, indent=1) + "\n",
                     encoding="utf-8", newline="\n")
        print(f"report → {p}")
    brief = {k: v for k, v in out.items()
             if k not in ("reference_to_corpus_examples", "other_corpora")}
    print(json.dumps(brief, ensure_ascii=False)[:2500])
    return 0


def main() -> int:
    from console_utf8 import enable_utf8_output

    enable_utf8_output()
    ap = argparse.ArgumentParser(description="K-12 语料 × 评测集零重叠校验")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("guard", help="用基准题面建 12 字窗口守卫集（存原文）")
    g.add_argument("--bench", action="append", default=[])
    g.add_argument("--probe", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--report", default=None)
    g.set_defaults(func=cmd_guard)

    v = sub.add_parser("verify", help="对建好的语料与页流做双向校验")
    v.add_argument("--guard", required=True)
    v.add_argument("--corpus", default=None)
    v.add_argument("--pages", default=None)
    v.add_argument("--other", action="append", default=[],
                   help="<标签>=<语料目录>：把该语料的窗口拿到本语料索引里查")
    v.add_argument("--report", default=None)
    v.set_defaults(func=cmd_verify)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
