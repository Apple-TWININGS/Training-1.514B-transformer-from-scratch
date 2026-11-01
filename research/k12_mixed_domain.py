"""``research/k12_mixed_domain.py`` —— K-12 混排域上 `measure_fertility.py` 量不到的两件事。

为什么需要它
------------
`measure_fertility.py` 只给一个语料一个 B/token。但 K-12 是**中英数混排**的第三种文本，
它引出两个跨域 fertility 表回答不了的问题：

1. **阿拉伯数字与数学符号被切成几个 token。** 这是混排域独有的角度：wiki 里几乎没有
   ``+ × ÷ ∫ π``，代码里几乎没有中文量词。符号本身是**单个字符**，所以这一列与语料规模
   无关、只与词表有关 —— 但它是不是「1 个 token」直接决定一篇课文里的公式要付多少 token。

2. **`normalize()` 版本差异到底值多少。** `b88e9b0` 之前 normalize 会把行首缩进压成
   1 个空格；wiki / code 两份语料是修复**前**建的，K-12 是修复**后**建的。混用两份就
   等于把规范化器的差异读成域的差异。这里用**同一段文本**分别过两版 normalize，
   把限定从一句话变成一个数。

⚠️ 旧版 normalize **不手抄**：从 ``git show b88e9b0^:data/pipeline.py`` 取历史文件、
   切出它的定义段 exec，直接调它自己的 ``normalize``。手抄一份会在下次改动时静默漂移，
   而漂移的后果是「限定值」本身错了。

用量控制：K-12 全文 926 万字符，本模块只取**前 N 个字符**（默认 20 万）。逐字符编码
本地实测约 21–47 K 字符/秒，全文 × 8 分词器要一个多小时，而本模块要的是**符号切分**
与**规范化器差值**，两者都不需要全文。

用法::

    python -m research.k12_mixed_domain --out research/results/k12-mixed-domain.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from data.pipeline import MANIFEST_NAME, normalize  # noqa: E402
from data.tokenizers import load_bundle  # noqa: E402

#: 任务点名要量的几个符号排在最前，其余是它们在课文里必然同现的近邻。
PROBE_CHARS = list("+-×÷=∫π") + list("0123456789") + list("²³¹½⁰") + \
    list("≈≠≤≥±−√∞∝∂∇°′″%‰∠⊥∥△∴∵∈∉⊂∪∩∑∏") + \
    list("αβγδεθλμρστφχψωΔΣΩ") + list("()[]{}/|^_*<>.,:;!?") + \
    list("＋－＝％（）【】、。，") + list("xyznabcfg")

#: 短表达式：把「符号各切几个 token」拼成「一条式子一共几个 token」。
PROBE_EXPRS = ["3+5=8", "12÷4=3", "2×3=6", "1/2+1/3=5/6", "x²+2x+1=0",
               "π≈3.14", "a²+b²=c²", "sin30°=0.5", "100%", "∫₀¹x²dx",
               "1+2+3+…+100", "−3<x≤7", "x∈R", "√2≈1.414", "5!=120"]

#: 数字长度阶梯：看 token 数按「几位数」增长还是按「整个数值」增长。
PROBE_NUMBERS = ["7", "42", "365", "2026", "12345", "987654321", "1000000000"]

DIGIT_RUN = re.compile(r"\d+")


def load_pre_fix_normalize(rev: str = "b88e9b0^") -> tuple[object | None, dict]:
    """从 git 取 ``rev`` 那一版的 ``data/pipeline.py`` 并返回它的 ``normalize``。

    历史文件整份 import 会拉起 torch（几十秒、几百 MB），而这里只要那个纯字符串函数，
    所以按「从 ``_ZERO_WIDTH`` 到 ``def doc_id``」切出定义段单独 exec。

    Returns:
        ``(callable_or_None, meta)``。取不到时返回 ``None`` 并把原因写进 meta ——
        调用方必须把这个失败**写进产物**，而不是静默退回一个没有限定值的报告。
    """
    meta: dict = {"rev": rev, "available": False}
    try:
        src = subprocess.run(["git", "show", f"{rev}:data/pipeline.py"],
                             cwd=str(PROJECT), capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        meta["error"] = f"{type(e).__name__}: {e}"
        return None, meta
    if src.returncode != 0:
        meta["error"] = (src.stderr or "").strip()[:200]
        return None, meta

    text = src.stdout
    cut = text.index("_ZERO_WIDTH")
    end = text.index("def doc_id", cut)
    ns: dict = {"re": re, "pathlib": pathlib, "sys": sys}
    exec(compile(text[cut:end], f"<pipeline@{rev}>", "exec"), ns)  # noqa: S102
    meta.update(available=True,
                source_sha1=hashlib.sha1(text.encode("utf-8")).hexdigest()[:12])
    return ns["normalize"], meta


def _bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def measure_one(bundle, text: str) -> dict:
    """用一个分词器切一段文本（口径与 `measure_fertility.py` 相同）。"""
    ids = bundle.encode(text)
    nb = _bytes(text)
    return {"tokens": len(ids), "bytes": nb, "chars": len(text),
            "bytes_per_token": nb / max(len(ids), 1),
            "chars_per_token": len(text) / max(len(ids), 1)}


def symbol_table(bundles: dict, sample: str) -> dict:
    """逐符号：在样本里的出现次数 + 每个分词器切出几个 token。"""
    rows = []
    for ch in dict.fromkeys(PROBE_CHARS):
        row = {"ch": ch, "codepoint": f"U+{ord(ch):04X}",
               "count_in_sample": sample.count(ch), "tokens": {}, "errors": {}}
        for name, b in bundles.items():
            try:
                row["tokens"][name] = len(b.encode(ch))
            except Exception as e:
                row["errors"][name] = f"{type(e).__name__}: {e}"
        rows.append(row)
    return {"probe_chars": rows,
            "n_single_token_by_tokenizer": {
                name: sum(1 for r in rows if r["tokens"].get(name) == 1)
                for name in bundles},
            "n_chars": len(rows)}


def number_table(bundles: dict, sample: str) -> dict:
    """数字：字面量阶梯 + 语料里真实数字串的「几个 token 一位数」。"""
    literal = {s: {n: len(b.encode(s)) for n, b in bundles.items()} for s in PROBE_NUMBERS}
    all_runs = DIGIT_RUN.findall(sample)
    runs = all_runs[:20000]
    per_digit: dict = {}
    for name, b in bundles.items():
        td = []
        for r in runs:
            try:
                td.append(len(b.encode(r)) / len(r))
            except Exception:
                continue
        per_digit[name] = {
            "n_runs": len(td),
            "tokens_per_digit_mean": sum(td) / max(len(td), 1),
            "tokens_per_digit_min": min(td) if td else None,
            "tokens_per_digit_max": max(td) if td else None,
        }
    return {"literals": literal,
            "digit_runs_in_sample": len(all_runs),
            "digit_runs_measured": len(runs),
            "run_length_hist": dict(sorted(Counter(len(r) for r in runs).items())[:12]),
            "per_digit": per_digit}


def expression_table(bundles: dict) -> dict:
    """短表达式：整条式子几个 token，以及每字符几个 token。"""
    out = []
    for expr in PROBE_EXPRS:
        row = {"expr": expr, "chars": len(expr), "tokens": {}, "per_char": {},
               "errors": {}}
        for name, b in bundles.items():
            try:
                n = len(b.encode(expr))
                row["tokens"][name] = n
                row["per_char"][name] = n / len(expr)
            except Exception as e:
                row["errors"][name] = f"{type(e).__name__}: {e}"
        out.append(row)
    return {"probe_exprs": out}


def normalize_delta(bundles: dict, pre_fix, sources: dict[str, str]) -> dict:
    """同一段文本过两版 normalize，量 token 数与 B/token 各差多少。

    ⚠️ 必须把**每个变体自己的字节数**一起记下来。只记 token 数会漏掉一个陷阱：
    旧版把行首缩进压成 1 个空格，**字节与 token 同时减少** —— 只看 token 数会
    把「文本变短了」读成「分词器变细了」，两个方向的结论正好相反。
    """
    out: dict = {"per_source": {}}
    for label, raw in sources.items():
        rec: dict = {"raw_chars": len(raw), "raw_bytes": _bytes(raw),
                     "variants": {"raw": raw}}
        for key, fn in (("pre_fix", pre_fix), ("fixed", normalize)):
            rec["variants"][key] = fn(raw) if fn else None
        a, bb = rec["variants"].get("pre_fix"), rec["variants"].get("fixed")
        if a is not None and bb is not None:
            # 「为什么差」也要有数字：两版输出不同的**行数**，就是行首缩进被压掉的行数。
            la, lb = a.split("\n"), bb.split("\n")
            rec["lines"] = len(lb)
            rec["lines_differing"] = sum(1 for x, y in zip(la, lb) if x != y)
            rec["pre_fix_chars"], rec["fixed_chars"] = len(a), len(bb)
        for name, b in bundles.items():
            cell: dict = {}
            for key, text in rec["variants"].items():
                if text is None:
                    cell[key] = None
                    continue
                try:
                    m = measure_one(b, text)
                except Exception as e:
                    cell[key] = f"ERR {type(e).__name__}"
                    continue
                cell[key] = m["tokens"]
                cell[f"{key}_bytes"] = m["bytes"]
                cell[f"{key}_bytes_per_token"] = m["bytes_per_token"]
            a, bb = cell.get("pre_fix_bytes_per_token"), cell.get("fixed_bytes_per_token")
            if isinstance(a, float) and isinstance(bb, float) and bb:
                cell["pre_fix_vs_fixed_pct"] = 100 * (a / bb - 1)
            rec[name] = cell
        rec.pop("variants")
        out["per_source"][label] = rec
    return out


def _head(path: pathlib.Path, n: int) -> str:
    return path.read_text(encoding="utf-8")[:n]


def _sources(corpus: pathlib.Path, cap: int) -> dict[str, str]:
    """两份对照：K-12 的**修复后**产物、wiki 的**修复前**产物（后者用于证明不可复原）。

    ⚠️ 两者回答的是不同的问题。K-12 那份是「把修复后的产物再过一遍旧 normalize」，
    等于该语料在修复前会是什么样 —— 这是可复原的。wiki 那份本身已经是旧 normalize
    的产物，旧版再过一遍逐字节不变（幂等），所以它只能证明 wiki 列**无法**回溯重算。
    """
    return {"k12_val": _head(corpus / "raw" / "val-00000.txt", cap),
            "wiki_val_pre_fix": _head(PROJECT / "corpus" / "wiki-330m" / "raw"
                                      / "val-00000.txt", cap)}


def main() -> int:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="K-12 混排域：数学符号切分 + normalize 版本差值")
    ap.add_argument("--corpus", default="corpus/k12-mix")
    ap.add_argument("--wiki-tokenized", default="corpus/wiki-330m/tokenized-3b93269852cf")
    ap.add_argument("--sample-chars", type=int, default=200_000)
    ap.add_argument("--extra-source", action="append", default=[],
                    help="<标签>=<目录>：把该目录下 *.txt 全读进来，做同样的两版对照")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    corpus = PROJECT / args.corpus
    manifest = json.loads((corpus / MANIFEST_NAME).read_text(encoding="utf-8"))
    tok_root = PROJECT / args.wiki_tokenized
    names = sorted(p.name for p in tok_root.iterdir() if p.is_dir())

    sample = _head(corpus / "raw" / "train-00000.txt", args.sample_chars)
    print(f"K-12 {corpus.name}  version={manifest['corpus_version']}  "
          f"样本 {len(sample):,} 字符（train-00000 的前 {args.sample_chars:,}）")

    bundles: dict = {}
    meta: dict = {}
    for name in names:
        try:
            b = load_bundle(tok_root / name / "tokenizer")
            bundles[name] = b
            meta[name] = {"vocab_size": int(b.vocab_size),
                          "family": getattr(b, "family", "?")}
        except Exception as e:
            meta[name] = {"error": f"{type(e).__name__}: {e}"}
    print(f"分词器 {len(bundles)}/{len(names)} 个可用: {', '.join(bundles)}")

    pre_fix, pf_meta = load_pre_fix_normalize()
    print(f"历史 normalize（{pf_meta['rev']}）: "
          + ("已取到" if pf_meta["available"] else f"取不到 —— {pf_meta.get('error')}"))

    sources = _sources(corpus, args.sample_chars)
    for spec in args.extra_source:
        label, _, path = spec.partition("=")
        sources[label] = "\n\n".join(
            p.read_text(encoding="utf-8") for p in sorted(pathlib.Path(path).glob("*.txt")))
        print(f"  额外对照 [{label}] {len(sources[label]):,} 字符")

    result = {
        "corpus": args.corpus,
        "corpus_version": manifest["corpus_version"],
        "stats": manifest.get("stats", {}),
        "sample_chars": len(sample),
        "sample_source": "corpus/<语料>/raw/train-00000.txt 的前 N 字符",
        "tokenizers": meta,
        "math_symbols": symbol_table(bundles, sample),
        "numbers": number_table(bundles, sample),
        "expressions": expression_table(bundles),
        "normalize_versions": {**pf_meta,
                               **normalize_delta(bundles, pre_fix, sources)},
    }
    if args.out:
        out = PROJECT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
