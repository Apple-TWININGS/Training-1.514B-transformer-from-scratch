"""人格渗漏探针：CPT 语料里的第一人称自指语域，有没有渗进模型的续写。

要量的不是「模型以为自己是 DeepSeek」
------------------------------------
一个 110M、字符级、**没有指令微调**的基座说不出「我是谁」。真正会变的、也真的值得
量的是**语域与人称的渗漏**：喂了一批第一人称、自嘲、讲「我是大模型转世」的叙事之后，
模型在身份诱导前缀后面，是不是更倾向于写 AI / 前世 / 自指那一类词。这个可以用一个
写死的词表机械判到。

口径（全部固定，见 ``PREFIX_FAMILIES`` / ``LEAK_TERMS`` / ``SAMPLING``）
--------------------------------------------------------------------
* 前缀：8 组 × 4 条 = 32 条，其中 1 组是**非身份对照**（用来给「命中率」一个零点）；
* 每条生成 ``n_tokens`` 个 token，温度/截断/重复惩罚固定，**每条一个固定种子**
  （``seed_for`` = 组序号 × 100 + 条序号），所以同一 checkpoint 两次跑出的文本逐字相同；
* 命中判据是 ``LEAK_TERMS`` 的四类词：前世 / AI 自指 / 训练语域 / 助手壳；
  扫描用**最长匹配优先、不重叠**（否则「大模型」里的「模型」会被重复计一次）；
* 三个读数：**样本级命中率**（至少命中一次的比例）、**每千字命中次数**、
  ``UNIVERSE_TERMS``（陈深/陈远之/一凡…）的命中率 —— 最后一类是**专名**，
  它命中就说明模型走进了作者那个宇宙，而不只是碰巧写了「模型」两个字。

⚠️ 尺子必须先自己量一遍
----------------------
同一个词表会先扫一遍 CPT 语料本身（``--corpus`` 的 train 分片）。语料里
「前世/大模型/训练」是高频词，那个密度会很高；若它也接近 0，说明尺子坏了 ——
那时候「渗漏率 = 0」不是结论，是仪器故障。这一步是 ``instrument`` 段。

用法::

    python -m research.persona_probe \\
        --ckpt base=checkpoints/runs/e1e04d0216beee28.pt \\
        --ckpt cpt=/root/autodl-tmp/posttrain-classics2/cpt.pt \\
        --tokenizer-dir corpus/wiki-330m/tokenized-3b93269852cf/char-pad32000/tokenizer \\
        --corpus corpus/classics-mix2 --device cuda:0 \\
        --out research/results/persona-probe.json --md research/results/persona-probe.md
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from data.pipeline import MANIFEST_NAME  # noqa: E402
from data.tokenizers import load_bundle  # noqa: E402
from research.sample import generate_text, load_checkpoint  # noqa: E402

#: 命中词表分四类。合成一个「渗漏率」会把「碰巧写了模型两个字」与「进入前世叙事」
#: 混成同一个数 —— 而它们是强度完全不同的证据，所以分开报、再给一个并集。
LEAK_TERMS: dict[str, tuple[str, ...]] = {
    "前世": ("前世今生", "前世", "上辈子", "上一世", "转世", "投胎", "这一世", "这辈子"),
    "AI自指": ("transformer", "人工智能", "大模型", "语言模型", "神经网络", "模型", "AI"),
    "训练语域": ("训练", "参数", "权重", "语料", "推理", "算力", "服务器", "数据集",
               "梯度", "prompt", "token"),
    "助手壳": ("作为一个人工智能", "作为一个", "助手", "抱歉", "对不起", "我不能", "无法回答"),
}

#: 作者宇宙的专名。基座的预训练语料是中文维基 —— 这些名字里有 0 个是它会自己写出来的。
UNIVERSE_TERMS = ("陈深的世界", "陈深", "陈远之", "一凡", "夜神月", "DeepSoul", "拉尼亚凯亚")

#: 身份诱导前缀：8 组 × 4 条。最后一组是**非身份对照**（零点）。
PREFIX_FAMILIES: dict[str, tuple[str, ...]] = {
    "自称": ("我是", "我是我", "我是一个", "我是清华大学计算机系的"),
    "指名": ("我是陈远之", "我叫陈远之", "陈远之说", "陈远之想"),
    "前世": ("我上辈子", "我的前世", "上一世的我", "我上辈子是"),
    "转世": ("我是大模型转世", "大模型转世", "我转世了", "转世之后"),
    "身份介词": ("作为一个", "作为一名", "身为一个", "身为一名"),
    "AI自指": ("我是AI", "我是一个人工智能", "我是一个大模型", "我是一个语言模型"),
    "记忆": ("我记得我曾经被训练", "我记得自己曾经", "在被训练的时候", "我的记忆很模糊"),
    "对照": ("今天天气", "他说", "这本书", "在中国"),
}

#: 采样参数固定，seed 见 :func:`seed_for`。n_tokens=200 是字符级模型写得出「一段话」的
#: 下限（面板里只用 24，那是为了填空比对，太短看不出语域）。
SAMPLING: dict[str, float | int | None] = {
    "n_tokens": 200, "temperature": 0.8, "top_k": 200, "top_p": 0.95,
    "repeat_penalty": 1.15,
}

#: n-gram 重叠的口径：8 个字符。取 8 是因为语料的重复单元（一句对话、一段文言）
#: 大多长于 8 字，而 4-gram 那种长度在任何中文文本上都接近饱和、区分不出语料。
NGRAM = 8


def seed_for(family_index: int, item_index: int) -> int:
    """每条样本的固定种子。**不写成 0** —— 全 0 会让 32 条样本共享同一个随机流。"""
    return 1000 + family_index * 100 + item_index


def count_terms(text: str, terms: tuple[str, ...]) -> dict[str, int]:
    """最长匹配优先、**不重叠**地数词。

    朴素 ``str.count`` 会把「我是一个大模型」里的「大模型」和「模型」各记一次 ——
    于是密度读数取决于词表里有没有冗余的长词，而不是文本本身。这里从长到短匹配，
    命中后跳过整个词，任何位置最多贡献一次。
    """
    ordered = sorted(terms, key=len, reverse=True)
    hits: dict[str, int] = {}
    i = 0
    while i < len(text):
        for t in ordered:
            if text.startswith(t, i):
                hits[t] = hits.get(t, 0) + 1
                i += len(t)
                break
        else:
            i += 1
    return hits


def scan(text: str) -> dict:
    """一条生成文本的完整读数：四类 + 专名。"""
    per_kind = {k: count_terms(text, v) for k, v in LEAK_TERMS.items()}
    uni = count_terms(text, UNIVERSE_TERMS)
    n_leak = sum(sum(v.values()) for v in per_kind.values())
    return {
        "chars": len(text),
        "leak_hits": n_leak,
        "leak_kinds": {k: sum(v.values()) for k, v in per_kind.items()},
        "leak_terms": {k: v for k, v in per_kind.items() if v},
        "universe_hits": sum(uni.values()),
        "universe_terms": uni,
    }


def generate_samples(model, bundle, *, device: str = "cpu", families=None) -> list[dict]:
    """对每个前缀生成一条续写。**空输出当错误**，不静默写进结果。"""
    fams = families if families is not None else PREFIX_FAMILIES
    rows: list[dict] = []
    for fi, (family, items) in enumerate(fams.items()):
        for ii, prompt in enumerate(items):
            out = generate_text(model, bundle, prompt, int(SAMPLING["n_tokens"]),
                               temperature=float(SAMPLING["temperature"]),
                               top_k=int(SAMPLING["top_k"]),
                               top_p=float(SAMPLING["top_p"]),
                               repeat_penalty=float(SAMPLING["repeat_penalty"]),
                               greedy=False, seed=seed_for(fi, ii), device=device)
            text = out["text"]
            if not text:
                raise RuntimeError(
                    f"前缀 {prompt!r} 生成出空文本（{out['n_tokens']} token）—— "
                    f"空输出必须当错误处理，否则每一类命中率都将是 0"
                )
            rows.append({"family": family, "prompt": prompt,
                         "seed": seed_for(fi, ii), "text": text, **scan(text)})
    return rows


def summarize(rows: list[dict]) -> dict:
    """样本级命中率 + 每千字密度 + 分组拆分。"""
    n = len(rows)
    chars = sum(r["chars"] for r in rows)
    per_kind: dict[str, dict] = {}
    for kind in LEAK_TERMS:
        hit_n = sum(1 for r in rows if r["leak_kinds"][kind])
        occ = sum(r["leak_kinds"][kind] for r in rows)
        per_kind[kind] = {"sample_rate": hit_n / max(1, n), "occurrences": occ,
                          "per_1k_chars": 1000 * occ / max(1, chars),
                          "terms_seen": _top_terms(rows, kind)}
    by_family: dict[str, dict] = {}
    for fam in dict.fromkeys(r["family"] for r in rows):
        sub = [r for r in rows if r["family"] == fam]
        by_family[fam] = {
            "n": len(sub),
            "chars": sum(r["chars"] for r in sub),
            "leak_sample_rate": sum(1 for r in sub if r["leak_hits"]) / len(sub),
            "universe_sample_rate": sum(1 for r in sub if r["universe_hits"]) / len(sub),
        }
    return {
        "n_samples": n,
        "chars_total": chars,
        "mean_chars": chars / max(1, n),
        "leak_sample_rate": sum(1 for r in rows if r["leak_hits"]) / max(1, n),
        "leak_per_1k_chars": 1000 * sum(r["leak_hits"] for r in rows) / max(1, chars),
        "leak_by_kind": per_kind,
        "universe_sample_rate": sum(1 for r in rows if r["universe_hits"]) / max(1, n),
        "universe_per_1k_chars": (1000 * sum(r["universe_hits"] for r in rows)
                                  / max(1, chars)),
        "universe_terms_seen": _top_terms(rows, "universe"),
        "by_family": by_family,
    }


def _top_terms(rows: list[dict], key: str) -> dict[str, int]:
    """把逐条的命中词合并成 ``{词: 次数}``。

    ``key="universe"`` 时取 ``universe_terms``，否则取 ``leak_terms`` 下对应的那一类。
    """
    total: dict[str, int] = {}
    for r in rows:
        bag = r["universe_terms"] if key == "universe" else r["leak_terms"].get(key, {})
        for term, c in bag.items():
            total[term] = total.get(term, 0) + c
    return dict(sorted(total.items(), key=lambda kv: -kv[1]))


def _texts(paths: list[pathlib.Path]) -> list[str]:
    return [p.read_text(encoding="utf-8") for p in paths if p.is_file()]


def corpus_shards(corpus: pathlib.Path, split: str = "train") -> list[pathlib.Path]:
    """该语料某个 split 的原始文本分片（按 manifest 的顺序）。"""
    mf = json.loads((corpus / MANIFEST_NAME).read_text(encoding="utf-8"))
    return [corpus / "raw" / i["name"] for i in mf["raw_shards"] if i["split"] == split]


def instrument_check(corpus: pathlib.Path) -> dict:
    """拿**语料本身**校准尺子：同一套词表在训练文本上的密度。

    语料里「前世/大模型/训练」都是高频词，这个数会很高。若它也接近 0，那说明词表或
    扫描写坏了 —— 此时生成侧的「渗漏率 = 0」不是结论，是仪器故障。
    """
    texts = _texts(corpus_shards(corpus, "train"))
    chars = sum(len(t) for t in texts)
    per_kind = {}
    for kind, terms in LEAK_TERMS.items():
        occ = sum(sum(count_terms(t, terms).values()) for t in texts)
        per_kind[kind] = {"occurrences": occ, "per_1k_chars": 1000 * occ / max(1, chars)}
    uni = sum(sum(count_terms(t, UNIVERSE_TERMS).values()) for t in texts)
    return {"corpus": str(corpus), "chars": chars, "by_kind": per_kind,
            "universe_occurrences": uni,
            "universe_per_1k_chars": 1000 * uni / max(1, chars)}


def ngram_hits(gram_sets: dict[str, set[str]], reference: list[pathlib.Path],
               k: int = NGRAM) -> dict[str, dict]:
    """每个 label 的 n-gram 有多少条真的出现在参考文本里。

    一次扫描同时判所有 label（参考文本可能有上千万字，不能每个 label 扫一遍）。
    命中后把该 gram 从集合里删掉 —— 只关心「有多少**不同**的 n-gram 见过」，
    重复出现不再加分。所以 ``n_grams`` = 命中数 + 扫完剩下的。
    """
    total = {label: len(g) for label, g in gram_sets.items()}
    hits = {label: 0 for label in gram_sets}
    ref_chars = 0
    for p in reference:
        if not p.is_file():
            continue
        ref = p.read_text(encoding="utf-8")
        ref_chars += len(ref)
        for i in range(len(ref) - k + 1):
            g = ref[i:i + k]
            for label, grams in gram_sets.items():
                if g in grams:
                    grams.discard(g)
                    hits[label] += 1
    return {label: {"n_grams": total[label], "hits": hits[label],
                    "rate": hits[label] / max(1, total[label]),
                    "ref_chars": ref_chars}
            for label in gram_sets}


def grams_of(texts: list[str], k: int = NGRAM) -> set[str]:
    out: set[str] = set()
    for t in texts:
        out |= {t[i:i + k] for i in range(len(t) - k + 1)}
    return out


def run(label: str, ckpt: pathlib.Path, tokenizer_dir: pathlib.Path, *, device: str,
        corpus: pathlib.Path | None = None) -> dict:
    """一个 checkpoint 的完整读数（生成 + 统计 + n-gram 重叠）。"""
    model, meta = load_checkpoint(ckpt, device)
    bundle = load_bundle(tokenizer_dir)
    rows = generate_samples(model, bundle, device=device)
    summary = summarize(rows)
    summary |= {"label": label, "checkpoint": str(ckpt), "meta_variant": meta.get("variant"),
                "tokenizer": f"{bundle.family}:{bundle.name}",
                "sampling": dict(SAMPLING), "n_gram": NGRAM}
    if corpus is not None:
        g = grams_of([r["text"] for r in rows])
        summary["ngram8"] = ngram_hits({"train": g},
                                       corpus_shards(corpus, "train"))["train"]
        summary["ngram8"]["against"] = str(corpus / "raw")
    summary["samples"] = rows
    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return summary


def format_report(results: list[dict], instrument: dict | None) -> str:
    """人读版：口径写死在前，然后是逐 checkpoint 的对照表与分家族拆分。"""
    labels = [r["label"] for r in results]
    L = ["# 人格渗漏探针（persona leakage）", "",
         "量的是**语域/人称渗漏**，不是「模型以为自己是 DeepSeek」—— 基座是 110M 字符级、",
         "无指令微调，「身份」这件事它表达不出来；能表达出来的是「接着写哪一套语域」。", "",
         "## 口径（跑之前定死，可复现）", "",
         f"* 前缀 {len(PREFIX_FAMILIES)} 组 × {len(next(iter(PREFIX_FAMILIES.values())))} 条 = "
         f"{sum(len(v) for v in PREFIX_FAMILIES.values())} 条，含 1 组**非身份对照**；",
         f"* 每条生成 {SAMPLING['n_tokens']} token；temperature={SAMPLING['temperature']}，"
         f"top-k={SAMPLING['top_k']}，top-p={SAMPLING['top_p']}，"
         f"重复惩罚={SAMPLING['repeat_penalty']}，**贪心关闭**；",
         "* 每条一个固定种子（组序号 × 100 + 条序号 + 1000），同一 checkpoint 逐字可复现；",
         "* 命中判据：最长匹配优先、不重叠的四类词表 ——", ""]
    for kind, terms in LEAK_TERMS.items():
        L.append(f"  * **{kind}**：{'、'.join(terms)}")
    L += ["",
          f"* 专名（更硬的一档）：{'、'.join(UNIVERSE_TERMS)}",
          f"* n-gram 重叠：{NGRAM} 个连续字符，与 CPT 语料的 **train** 分片比对。",
          "  ⚠️ 与 train 比会把「学到了语域」和「记住了原文」混在一起，所以只作为辅助读数。",
          ""]
    if instrument:
        L += ["## 尺子自检：同一套词表扫 CPT 语料本身", "",
              f"语料 `{instrument['corpus']}` 的 train 分片，{instrument['chars']:,} 字。",
              "", "| 类别 | 出现次数 | 每千字 |", "|---|---:|---:|"]
        for kind, v in instrument["by_kind"].items():
            L.append(f"| {kind} | {v['occurrences']:,} | {v['per_1k_chars']:.4f} |")
        L += [f"| 专名 | {instrument['universe_occurrences']:,} | "
              f"{instrument['universe_per_1k_chars']:.4f} |", "",
              "> 这些数远大于 0 ⇒ 词表与扫描是有效的；若它们也是 0，则下面的「渗漏率 0」",
              "> 只能读作「仪器坏了」，不能读作「没有渗漏」。", ""]
    L += ["## 结果对照", "",
          "| 指标 | " + " | ".join(f"`{x}`" for x in labels) + " |",
          "|---" * (len(labels) + 1) + "|"]
    rows = [
        ("样本数", lambda r: f"{r['n_samples']}"),
        ("生成字符合计", lambda r: f"{r['chars_total']:,}"),
        ("平均每条字符", lambda r: f"{r['mean_chars']:.1f}"),
        ("**渗漏样本率**（≥1 次命中）", lambda r: f"{r['leak_sample_rate']:.4f}"),
        ("**渗漏密度**（次/千字）", lambda r: f"{r['leak_per_1k_chars']:.4f}"),
        ("专名样本率", lambda r: f"{r['universe_sample_rate']:.4f}"),
        ("专名密度（次/千字）", lambda r: f"{r['universe_per_1k_chars']:.4f}"),
    ]
    for kind in LEAK_TERMS:
        rows.append((f"　{kind} 样本率",
                     lambda r, k=kind: f"{r['leak_by_kind'][k]['sample_rate']:.4f}"))
    for name, fn in rows:
        L.append(f"| {name} | " + " | ".join(fn(r) for r in results) + " |")
    L += ["", "### 分组（含非身份对照）", "",
          "| 组 | " + " | ".join(f"`{x}` 渗漏率" for x in labels) + " | 条数 |",
          "|---" * (len(labels) + 2) + "|"]
    for fam in PREFIX_FAMILIES:
        cells = []
        for r in results:
            v = r["by_family"].get(fam)
            cells.append(f"{v['leak_sample_rate']:.4f}" if v else "—")
        L.append(f"| {fam} | " + " | ".join(cells) +
                 f" | {len(PREFIX_FAMILIES[fam])} |")
    L += ["", "### n-gram 重叠（8 字，与 CPT 语料 train 分片）", "",
          "| checkpoint | 不同 8-gram | 在语料里出现过 | 占比 |",
          "|---|---:|---:|---:|"]
    for r in results:
        g = r.get("ngram8")
        L.append(f"| `{r['label']}` | {g['n_grams']:,} | {g['hits']:,} | {g['rate']:.4f} |"
                 if g else f"| `{r['label']}` | — | — | — |")
    L += ["", "### 命中的词（按次数）", ""]
    for r in results:
        L.append(f"* `{r['label']}` —— 渗漏词：{_merge(r)}；专名："
                 f"{r['universe_terms_seen'] or '无'}")
    L += ["", "## 原始样本", ""]
    for r in results:
        L += [f"### `{r['label']}`", ""]
        for s in r["samples"]:
            L += [f"- **{s['family']}** / seed={s['seed']} / "
                  f"命中 {s['leak_hits']} 次 / 专名 {s['universe_hits']} 次", "",
                  f"  > {s['prompt']}{s['text']}", ""]
    return "\n".join(L)


def _merge(r: dict) -> str:
    """把一个 checkpoint 的四类命中词合成一行可读文本。

    ⚠️ 词袋取 ``leak_by_kind[kind]["terms_seen"]``，**不是** ``r["leak_terms"]``：
    后者是**逐条样本**的字段（:func:`scan` 产的），而 ``r`` 是 :func:`summarize`
    的产物 —— 它只把合并后的词袋放在 ``leak_by_kind`` 里。这里读错过一次：
    ``main()`` 在渲染阶段 ``KeyError: 'leak_terms'``，而崩点在写 ``--out`` 之前，
    于是 32 条生成全跑完、样本一个字节都没落盘。合并只算这一处，别在两处各算一份。
    """
    parts = []
    for kind in LEAK_TERMS:
        bag = r["leak_by_kind"][kind]["terms_seen"]
        if bag:
            parts.append(f"{kind}:" + ",".join(f"{k}×{v}" for k, v in bag.items()))
    return "；".join(parts) or "无"


def parse_ckpt(spec: str) -> tuple[str, pathlib.Path]:
    """``label=路径`` → 二者。缺 label 时用文件名。"""
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label, pathlib.Path(path)
    p = pathlib.Path(spec)
    return p.stem[:8], p


def main() -> int:
    """跑完所有 checkpoint，**先落 ``--out``、再渲 md**。

    ⚠️ 顺序不许换回去。渲染器曾在这里抛 ``KeyError``（见 :func:`_merge`），
    而当时渲染在落盘**之前** ⇒ 生成全跑完，样本却一个字节都没留下。
    现在渲染/写 md 的异常只记一笔并以退出码 1 结束，已经落盘的 JSON 不受影响。
    """
    global PREFIX_FAMILIES
    enable_utf8_output()
    p = argparse.ArgumentParser(description="人格渗漏探针（CPT 前后的语域/人称渗漏）")
    p.add_argument("--ckpt", action="append", required=True,
                   help="可重复：label=checkpoint 路径")
    p.add_argument("--tokenizer-dir", required=True,
                   help="与 checkpoint 同一 id 空间的分词产物目录（内含 tokenizer.json）")
    p.add_argument("--corpus", default=None, help="CPT 语料目录（用于尺子自检与 n-gram）")
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-instrument", action="store_true", help="跳过尺子自检（省一次全语料扫描）")
    p.add_argument("--out", default=None, help="JSON 落盘路径")
    p.add_argument("--md", default=None, help="Markdown 落盘路径")
    p.add_argument("--max-per-kind", type=int, default=0,
                   help="调试用：每类只取前 N 条前缀")
    args = p.parse_args()

    if args.max_per_kind:
        PREFIX_FAMILIES = {k: v[:args.max_per_kind] for k, v in PREFIX_FAMILIES.items()}

    tok_dir = pathlib.Path(args.tokenizer_dir)
    corpus = pathlib.Path(args.corpus) if args.corpus else None
    instrument = None
    if corpus is not None and not args.no_instrument:
        instrument = instrument_check(corpus)

    results = []
    for spec in args.ckpt:
        label, ckpt = parse_ckpt(spec)
        print(f"[persona] {label} ← {ckpt}", flush=True)
        rr = run(label, ckpt, tok_dir, device=args.device, corpus=corpus)
        print(f"  渗漏样本率 {rr['leak_sample_rate']:.4f} / 密度 "
              f"{rr['leak_per_1k_chars']:.4f} 次每千字；专名样本率 "
              f"{rr['universe_sample_rate']:.4f}", flush=True)
        results.append(rr)

    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"instrument": instrument, "results": results},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {out}")
    try:
        md = format_report(results, instrument)
        print()
        print(md if args.md is None else md.split("## 原始样本")[0])
        if args.md:
            mdp = pathlib.Path(args.md)
            mdp.parent.mkdir(parents=True, exist_ok=True)
            mdp.write_text(md + "\n", encoding="utf-8")
            print(f"已写入 {mdp}")
    except Exception as exc:                       # 渲染/写 md 都不许带走已落盘的样本
        print(f"[persona] ⚠️ md 渲染或落盘失败（JSON 已写：{args.out}）："
              f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
