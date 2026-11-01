"""标准套件小切片 × 训练语料的**逐字**重叠检查（12 字符窗口）。

为什么这件事非做不可
--------------------
本项目已经栽过一次「拿训练过的题当考卷」：DPO 的 ``mc_acc`` 冲到 **0.92**，原因是造
偏好对的配方与造干扰项的配方是同一套 —— 数字漂亮，含义为零。另有 K-12 语料
（``corpus/k12-mix``）已经建好，而 C-Eval / CMMLU 正是从**中文考题**建的，K-12 教材
是考题的近亲来源。所以「标准套件测的是没见过的题」必须是**机械证据**，不能是感觉。

三条口径
--------
1. 窗口 = **连续 12 个字符**（``k12_overlap.NGRAM``），跨标点、跨空白、不切词。
2. 粗筛（XOR 折叠哈希）只是筛选；**判定是逐字比对** —— 两边 12 字必须完全相等。
   只有 ``exact`` 是结论。
3. ⚠️ **必须有对照基线**：题面里「下列说法中正确的是」这类套话天然会撞。所以同一次
   扫描同时对三份语料做 —— K-12 train、wiki train 采样、**wiki val**。wiki val 是
   评测集而非训练集，它与题面的重叠率就是「中文题干常见搭配」的**偶然命中底**。
   没有这条底，「重叠 N 条」既可能是污染，也可能只是套话。

⚠️ 内存约束：本机跑着别的进程，只按块建索引（一次 2e6 窗口 ≈ 40 MB），扫完即释放。

用法：
    python -m research.bench_contamination --out-json research/results/bench-contamination.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402

from research.k12_overlap import NGRAM, build_index, scan  # noqa: E402
from research.std_bench_cpu import LETTERS, load_suite  # noqa: E402

DEFAULT_CACHE = pathlib.Path(r"D:\my_projects\_dsh_gpu\std-bench-cache")
#: 一次建索引的字符数。2e6 窗口 ≈ 8+4+8+8 B ≈ 56 MB，配 39.7 GB 机器留足余量。
CHUNK = 2_000_000
#: wiki train 只取前这么多字符 —— 3.3 亿字全扫要十几分钟，而这是**采样**检查，
#: 报告里必须写明是采样，不能冒充全量。
WIKI_TRAIN_SAMPLE = 30_000_000


def item_text(it: dict) -> str:
    """题面 = 题干 + 四个选项。选项也是题面的一部分，漏掉就等于漏检一半。"""
    opts = "\n".join(f"{c}. {it['options'][c]}" for c in LETTERS)
    return f"{it['question']}\n{opts}"


def _chunks(text: str, size: int = CHUNK):
    for i in range(0, len(text), size):
        yield text[i: i + size + NGRAM]


def longest_run(offsets: list[int], ngram: int = NGRAM) -> int:
    """把命中窗口的**题目文本偏移**排序，返回最长连续段覆盖的字符数。

    连续 k 个偏移（逐个 +1）意味着窗口滑动，覆盖 ``k + ngram - 1`` 个字逐字相同。
    ⚠️ 这条量比「命中窗口数」有用得多：12 字窗口命中 20 次可能是 20 处套话，
    也可能是一整段 31 字的照抄 —— 只有连续段长度能区分这两者。
    """
    if not offsets:
        return 0
    srt = sorted(set(offsets))
    best = cur = 1
    for a, b in zip(srt, srt[1:]):
        cur = cur + 1 if b == a + 1 else 1
        best = max(best, cur)
    return best + ngram - 1


def scan_corpus(name: str, paths: list[pathlib.Path], items: list[dict], *,
                max_chars: int | None = None) -> dict:
    """把语料按块建索引，逐条题面扫。返回**逐题**重叠数（这样才谈得上「哪几题被污染」）。

    ⚠️ 文件是**逐个读**的：wiki train 全部约 822 MB，一次性 ``read_text`` 在只剩
    几 GB 的机器上会把别的进程挤爆。上限 ``max_chars`` 也在这里生效。

    ⚠️ **两个计数必须分开报**：``per_item_counts`` 是「按块累加的命中窗口数」，
    同一个题目窗口在多个块里各命中一次就会被**重复计数**；``distinct_positions``
    是去重后的**不同题目位置数**。前者会随语料变长而膨胀，只有后者和
    「逐题命中/未命中」才是干净的口径。
    """
    per_item = [0] * len(items)
    offs: list[set[int]] = [set() for _ in items]
    matched: dict[str, int] = {}
    windows = 0
    seen_chars = 0
    texts_cache = [item_text(it) for it in items]
    stop = False
    for path in paths:
        if stop:
            break
        raw = path.read_text(encoding="utf-8", errors="replace")
        for piece in _chunks(raw):
            if max_chars is not None and seen_chars >= max_chars:
                stop = True
                break
            seen_chars += len(piece)
            idx = build_index([piece])
            windows += idx["n_windows"]
            for k, txt in enumerate(texts_cache):
                r = scan(idx, txt, [piece], name, max_examples=20_000)
                if r["exact"]:
                    per_item[k] += r["exact"]
                    offs[k].update(e["offset"] for e in r["examples"])
                    for s in r.get("matched_strings", ()):
                        matched[s] = matched.get(s, 0) + 1
            del idx
        del raw
    hit_items = [k for k, v in enumerate(per_item) if v]
    return {"corpus": name, "index_windows": windows, "chars_scanned": seen_chars,
            "n_items": len(items), "n_items_with_overlap": len(hit_items),
            "overlap_item_rate": len(hit_items) / max(1, len(items)),
            "total_exact_windows": sum(per_item),
            "total_distinct_positions": sum(len(o) for o in offs),
            "max_run_chars": max((longest_run(list(o)) for o in offs), default=0),
            "per_item_counts": per_item,
            "distinct_positions": [len(o) for o in offs],
            "hit_items": [{"subject": items[k]["subject"], "qid": items[k]["qid"],
                           "suite": items[k]["suite"], "exact": per_item[k],
                           "distinct": len(offs[k]),
                           "max_run_chars": longest_run(list(offs[k]))}
                          for k in hit_items],
            "top_shingles": sorted(({"s": s, "n": n} for s, n in matched.items()),
                                   key=lambda d: -d["n"])[:15],
            "sampled": max_chars is not None}


def main() -> int:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="标准套件 × 训练语料的重叠检查")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--per-subject", type=int, default=5)
    ap.add_argument("--suites", nargs="+", default=["ceval", "cmmlu"])
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    items: list[dict] = []
    suite_info = {}
    for s in a.suites:
        d = load_suite(s, pathlib.Path(a.cache), a.per_subject)
        suite_info[s] = {"n_subjects": d["n_subjects"], "n_items": len(d["main"])}
        items.extend(d["main"])
    print(f"题数 {len(items)}（{suite_info}）", flush=True)

    k12 = PROJECT / "corpus" / "k12-mix" / "raw"
    k12_paths = sorted(k12.glob("*.txt"))
    wiki = PROJECT / "corpus" / "wiki-330m" / "raw"
    wiki_train = sorted(wiki.glob("train-*.txt"))
    wiki_val = sorted(wiki.glob("val-*.txt"))

    out = {"n_items": len(items), "ngram": NGRAM, "suites": suite_info,
           "item_text_definition": "题干 + 四选项（含选项，避免漏检一半）",
           "scans": {}}
    for label, paths, cap in (
            ("k12-mix train+val（K-12 语料，全量）", k12_paths, None),
            (f"wiki-330m train（预训练语料，前 {WIKI_TRAIN_SAMPLE // 10**6}M 字**采样**）",
             wiki_train, WIKI_TRAIN_SAMPLE),
            ("wiki-330m val（**对照基线**：评测集，不是训练集）", wiki_val, None)):
        r = scan_corpus(label, paths, items, max_chars=cap)
        out["scans"][label] = r
        print(f"  {label}: 语料 {r['chars_scanned']:,} 字 / 索引 {r['index_windows']:,} 窗口 → "
              f"命中 {r['n_items_with_overlap']}/{r['n_items']} 题 "
              f"({r['overlap_item_rate']:.2%})，共 {r['total_exact_windows']} 个 12 字窗口",
              flush=True)

    logs = out["scans"]["k12-mix train+val（K-12 语料，全量）"]
    ref = out["scans"]["wiki-330m val（**对照基线**：评测集，不是训练集）"]
    out["verdict"] = {
        "k12_overlap_items": logs["n_items_with_overlap"],
        "k12_overlap_rate": logs["overlap_item_rate"],
        "baseline_overlap_items": ref["n_items_with_overlap"],
        "baseline_overlap_rate": ref["overlap_item_rate"],
        "excess_over_baseline": logs["overlap_item_rate"] - ref["overlap_item_rate"],
        "reading": ("K-12 与对照基线之差 = 超出「中文题干常见搭配」之上的额外重叠。"
                    "差额接近 0 ⇒ 无法断定 K-12 污染了标准套件；"
                    "差额显著为正 ⇒ 必须报出来并逐题列出。"),
    }
    pj = pathlib.Path(a.out_json)
    pj.parent.mkdir(parents=True, exist_ok=True)
    pj.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {pj}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
