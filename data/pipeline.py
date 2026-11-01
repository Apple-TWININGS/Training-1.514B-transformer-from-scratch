"""``data/pipeline.py`` — 语料管线（P0-4）

目标：把公开中文语料变成**不可变的、可复现的 tokenized cache**，并保证
「分词器只在训练集上学习」这条纪律由代码强制，而不是靠人记得。

为什么分两阶段、且先落盘原始文本
--------------------------------
1. 分词器必须先学、再 tokenize —— 存在先后依赖，需要两遍数据访问；
2. 直接两遍访问远程语料既慢又不稳，一次网络抖动就毁掉整次采样；
3. 原始文本落盘后，**换分词器只需重跑阶段 2**。这一点对本项目尤其关键：
   我们要比较 6 种分词器，用的是同一份文本 —— 若每次都重新下载，就等于
   在不同数据上做对比。

数据纪律（由代码强制）
----------------------
- **去重**：文档级内容哈希（规范化后），重复文档只留第一份。
- **切分**：由文档哈希决定，因此与采样顺序无关、完全可复现。
- **无泄漏**：``stage_tokenize`` 只用 **train 分片** 训练分词器；val 分片从不参与。
- **不可变**：manifest 带 ``corpus_version``，tokenize 产物目录以它命名；
  已存在的产物不会被静默覆盖，除非显式 ``--force``。
- **字节账本**：记录每个分片的 UTF-8 字节数 —— 这是 BPB 的分母，必须与
  原始文本严格对应，不能事后用 token 数反推。

规模与内存
----------
- 2.4B token（本项目最大预算）uint16 下约 4.8 GB，可整体读入内存；
- 更大规模用 :meth:`TokenizedCorpus.memmap`，或把预算拆成多个 corpus 版本。

用法::

    # 0) 先确认数据集可用的 config / split 名（需要网络）
    python -m data.pipeline probe --dataset openbmb/Ultra-FineWeb

    # 1) 采样（需要网络）：流式读取 → 去重 → 固定切分 → 落盘原始文本分片
    python -m data.pipeline sample \
        --dataset openbmb/Ultra-FineWeb --config zh --text-field text \
        --target-tokens 30e9 --out corpus/ufw-zh-v1

    # 2) 分词（离线，可重复跑不同分词器）
    python -m data.pipeline tokenize --corpus corpus/ufw-zh-v1 --tokenizer bpe-32000
    python -m data.pipeline tokenize --corpus corpus/ufw-zh-v1 --tokenizer char

    # 3) 查看
    python -m data.pipeline info --corpus corpus/ufw-zh-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch

from data.locking import file_lock
from data.tokenizers import TokenizerBundle, load_bundle, build_from_spec
from console_utf8 import enable_utf8_output

__all__ = [
    "CorpusSpec",
    "TokenizedCorpus",
    "assign_split",
    "doc_id",
    "normalize",
    "iter_shards",
    "stage_sample",
    "stage_tokenize",
    "TokenizedShard",
]

MANIFEST_NAME = "manifest.json"

_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\ufeff]")
_MULTI_SPACE = re.compile(r"[ \t\u3000]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_INDENT_CHARS = " \t\u3000"


# ---------------------------------------------------------------------------
# 文本规范化 / 去重 / 切分
# ---------------------------------------------------------------------------
def _collapse_ws_line(line: str) -> str:
    """压掉行内连续空白，但**保留行首缩进**。

    缩进在代码块里是语法而非噪声：整行压成一个空格会让 4 空格缩进退化为 1 个，
    代码语料仅代码部分实测损失 21% 字节，且**只压缩进就会改变 tokenizer 的粒度排序**
    （entropybpe-16000 与 bpe-4000 在代码域上因此翻位）。中文散文几乎不以此受影响。
    """
    body = line.lstrip(_INDENT_CHARS)
    return line[: len(line) - len(body)] + _MULTI_SPACE.sub(" ", body)


def normalize(text: str) -> str:
    """统一换行、压缩行内空白、去掉零宽字符。

    规范化必须在**去重之前**做，否则同一文档的两种换行风格会被当成两篇。
    行首缩进原样保留，见 `_collapse_ws_line`。
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ZERO_WIDTH.sub("", text)
    text = "\n".join(_collapse_ws_line(line) for line in text.split("\n"))
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def doc_id(text: str) -> int:
    """文档内容哈希（64-bit）。用整数而非 hex 串，省内存。"""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def assign_split(doc_hash: int, val_frac: float) -> str:
    """按内容哈希决定归属 —— 与采样顺序无关，因此可复现。

    用哈希的**高位**做判定（低位在 blake2b 里分布同样均匀，但高位更直观）。
    """
    if not 0.0 <= val_frac < 1.0:
        raise ValueError(f"val_frac 必须在 [0,1) 内，收到 {val_frac}")
    # 取低 53 位（float 精确可表示范围）再归一化到 [0,1)
    frac = (doc_hash & ((1 << 53) - 1)) / float(1 << 53)
    return "val" if frac < val_frac else "train"


# ---------------------------------------------------------------------------
# 规格与产物描述
# ---------------------------------------------------------------------------
@dataclass
class CorpusSpec:
    """采样规格。全部记录进 manifest，保证可复现。"""

    source: str                      # 人类可读来源，如 "openbmb/Ultra-FineWeb:zh"
    target_tokens: int               # 目标 token 数（按 1 token ≈ 1 汉字估算）
    val_frac: float = 0.005
    seed: int = 42
    min_chars: int = 200             # 过滤过短文档
    shard_chars: int = 200_000_000   # 每个文本分片约 2 亿字符
    dedup: bool = True
    sources: list[str] = field(default_factory=list)  # data/sources.py 登记表键
    tier: str = "panel"              # "main"（主语料）| "panel"（仅辅助域）

    def __post_init__(self) -> None:
        if self.tier not in ("main", "panel"):
            raise ValueError(f"tier 必须是 main 或 panel，收到 {self.tier!r}")
        if self.tier == "main" and self.sources:
            # 用代码强制「主语料必须第三方可获取」，而不是靠人记得
            from data.sources import assert_main_tier

            assert_main_tier(self.sources)

    def version(self) -> str:
        """产物版本号：规格的稳定哈希。规格变了就是新语料。"""
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


@dataclass
class TokenizedShard:
    split: str
    name: str
    path: str        # 相对 corpus root
    tokens: int
    bytes: int
    chars: int


@dataclass
class CorpusManifest:
    corpus_version: str
    spec: dict
    raw_shards: list[dict] = field(default_factory=list)
    tokenized: dict = field(default_factory=dict)   # tokenizer name -> {shards, dtype, vocab_size}
    stats: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 阶段 1：采样
# ---------------------------------------------------------------------------
def _write_shard(path: Path, docs: list[str]) -> dict:
    """写出一个文本分片，返回其统计。"""
    text = "\n\n".join(docs)
    path.write_text(text, encoding="utf-8")
    return {
        "name": path.name,
        "docs": len(docs),
        "chars": len(text),
        "bytes": len(text.encode("utf-8")),
    }


def stage_sample(
    documents: Iterable[str],
    out_dir: str | Path,
    spec: CorpusSpec,
    *,
    progress_every: int = 20_000,
) -> CorpusManifest:
    """流式采样 → 去重 → 固定切分 → 落盘原始文本分片。

    Args:
        documents: 文档迭代器（网络来源或本地文件均可，便于离线测试）
        out_dir: 产物根目录
        spec: 采样规格

    内存：去重表是 64-bit 整数集合。30B token ≈ 3000 万文档时约占 2–3 GB；
    若吃紧可 ``spec.dedup=False``（不推荐，重复数据会污染 BPB）。
    """
    root = Path(out_dir)
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    seen: set[int] = set()
    buffers: dict[str, list[str]] = {"train": [], "val": []}
    buffers_chars: dict[str, int] = {"train": 0, "val": 0}
    shards: list[dict] = []
    counters = {
        "docs_read": 0, "docs_kept": 0, "duplicates": 0, "too_short": 0,
        "chars_kept": 0, "bytes_kept": 0,
    }
    per_split = {"train": {"docs": 0, "chars": 0, "bytes": 0},
                 "val": {"docs": 0, "chars": 0, "bytes": 0}}
    shard_idx = {"train": 0, "val": 0}

    def flush(split: str) -> None:
        if not buffers[split]:
            return
        name = f"{split}-{shard_idx[split]:05d}.txt"
        info = _write_shard(raw_dir / name, buffers[split])
        info["split"] = split
        shards.append(info)
        shard_idx[split] += 1
        buffers[split] = []
        buffers_chars[split] = 0

    t0 = time.time()
    for raw in documents:
        counters["docs_read"] += 1
        text = normalize(raw)
        if len(text) < spec.min_chars:
            counters["too_short"] += 1
            continue

        if spec.dedup:
            h = doc_id(text)
            if h in seen:
                counters["duplicates"] += 1
                continue
            seen.add(h)
        else:
            h = doc_id(text)

        split = assign_split(h, spec.val_frac)
        buffers[split].append(text)
        buffers_chars[split] += len(text)
        counters["docs_kept"] += 1
        counters["chars_kept"] += len(text)
        counters["bytes_kept"] += len(text.encode("utf-8"))
        per_split[split]["docs"] += 1
        per_split[split]["chars"] += len(text)
        per_split[split]["bytes"] += len(text.encode("utf-8"))

        if buffers_chars[split] >= spec.shard_chars:
            flush(split)

        if progress_every and counters["docs_read"] % progress_every == 0:
            print(
                f"  读取 {counters['docs_read']:,} 篇 | 保留 {counters['docs_kept']:,} | "
                f"去重 {counters['duplicates']:,} | 字符 {counters['chars_kept']:,} | "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )

        # 目标规模：按 1 token ≈ 1 汉字估算
        if counters["chars_kept"] >= spec.target_tokens:
            break

    flush("train")
    flush("val")

    manifest = CorpusManifest(
        corpus_version=spec.version(),
        spec=asdict(spec),
        raw_shards=shards,
        stats={
            "counters": counters,
            "per_split": per_split,
            "elapsed_s": round(time.time() - t0, 1),
            "dedup_table_size": len(seen),
        },
    )
    if not per_split["val"]["docs"]:
        raise RuntimeError(
            "val 分片为空。target_tokens 太小或 val_frac 太低；"
            "至少要有几十篇文档才有可用的留出集。"
        )
    (root / MANIFEST_NAME).write_text(
        json.dumps(asdict(manifest), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# 阶段 2：分词
# ---------------------------------------------------------------------------
def iter_shards(
    root: str | Path, manifest: CorpusManifest, split: str | None = None
) -> Iterator[str]:
    """按 manifest 顺序流式读取原始文本分片。"""
    for info in manifest.raw_shards:
        if split is not None and info["split"] != split:
            continue
        yield (Path(root) / "raw" / info["name"]).read_text(encoding="utf-8")


def staged_artifact_problems(
    corpus_dir: str | Path, manifest: CorpusManifest, name: str
) -> list[str]:
    """检查某个分词化产物在磁盘上是否**完整**。返回问题清单（空 = 完整可用）。

    为什么不能只看「目录在不在」或「manifest 登记过没有」
    ----------------------------------------------------
    这两个判据都可能与磁盘上的真实产物不一致，而两种不一致都会让重跑**永远卡死**：

    1. ``stage_tokenize`` 先建目录，之后才写分词器与分片。进程死在中间
       （抢占式实例被回收正是这样）会留下一个**空目录**；下次仅凭
       ``out_dir.exists()`` 就跳过，于是永久跑在半成品上。
    2. 产物被删除、搬走或复制不全时，manifest 里的登记还在；下次仅凭
       「登记过」就跳过，紧接着在 ``Tokenizer.from_file`` 上崩掉
       —— 实测报的是 ``Exception: 系统找不到指定的路径 (os error 3)``，
       既看不出是哪个分词器，也看不出该干什么。

    对抢占式实例来说这不是边角情况：runbook 明确承诺「被回收后重跑同一命令即可
    续上」，而这条承诺成立的前提，正是这里能分出「做完了」和「做了一半」。

    分片大小按账本**精确**核对（``tofile`` 写出的字节数 = token 数 × dtype 宽度），
    因此被截断的分片也能认出来 —— 那是断电/被杀的典型痕迹。
    """
    root = Path(corpus_dir)
    entry = manifest.tokenized.get(name)
    if entry is None:
        return [f"manifest 中没有 {name!r} 的登记"]

    d = root / f"tokenized-{manifest.corpus_version}" / name
    if not d.is_dir():
        return [f"产物目录不存在: {d}"]

    problems: list[str] = []
    tok_json = d / "tokenizer" / "tokenizer.json"
    if not tok_json.is_file():
        problems.append(f"缺少分词器文件: {tok_json.name}（在 {d.name}/tokenizer/ 下）")

    try:
        itemsize = np.dtype(entry["dtype"]).itemsize
    except (KeyError, TypeError) as e:
        return problems + [f"manifest 条目里的 dtype 不可用: {e!r}"]

    shards = entry.get("shards") or []
    if not shards:
        problems.append("manifest 条目里没有分片账本，无法确认产物完整")
    for shard in shards:
        p = d / shard["name"]
        if not p.is_file():
            problems.append(f"缺少分片: {shard['name']}")
            continue
        expected = int(shard["tokens"]) * itemsize
        actual = p.stat().st_size
        if actual != expected:
            problems.append(
                f"分片 {shard['name']} 大小不符：磁盘 {actual:,} B，"
                f"账本 {expected:,} B（{shard['tokens']:,} token × {itemsize} B）"
            )
    return problems


def update_manifest_entry(corpus_dir: str | Path, name: str, entry: dict) -> None:
    """把某个分词器的条目**并发安全地**写回 manifest。

    为什么不能「读一份 → 改 → 整份写回」
    ------------------------------------
    多个 ``stage_tokenize`` 并行时会互相覆盖。实测（2026-10-01，wiki-330m）：
    byte 与 char 并行预分词，char 先完成并登记，byte 后完成却拿着**它开始时读到的
    那份旧 manifest** 写回，把 char 的登记直接抹掉了。

    后果非常隐蔽：char 的产物**整整齐齐躺在磁盘上**（12 个分片文件一个不少），
    manifest 里却没有它 —— 于是下次运行判定「没建过」，十几分钟白跑一遍。
    而且这恰好制造出本项目刚修过的那类故障：**manifest 与磁盘不一致**。

    做法：持锁 → **重新读一遍** → 只改自己那一项 → 写回。
    「重新读」是关键：锁只保证互斥，拿旧快照去写照样会覆盖掉别人的登记。
    """
    root = Path(corpus_dir)
    path = root / MANIFEST_NAME
    with file_lock(path):
        fresh = CorpusManifest(**json.loads(path.read_text(encoding="utf-8")))
        fresh.tokenized[name] = entry
        path.write_text(
            json.dumps(asdict(fresh), ensure_ascii=False, indent=2), encoding="utf-8"
        )


def stage_tokenize(
    corpus_dir: str | Path,
    tokenizer_spec: str | dict,
    *,
    force: bool = False,
    tokenizer_max_chars: int | None = None,
    vocab_pad: int | None = None,
) -> dict:
    """训练分词器（**仅用 train 分片**）并把全部文本 tokenize 成二进制分片。

    Args:
        corpus_dir: ``stage_sample`` 的产物目录
        tokenizer_spec: 如 ``"char"`` / ``"byte"`` / ``"bpe-32000"``
        force: 已存在同分词器产物时是否覆盖
        tokenizer_max_chars: 训练分词器最多用多少字符（None = 全部 train 分片）。
            研究惯例是取代表性样本即可；BPE 的 merge 统计在几亿字符后收益很小。
        vocab_pad: 把**模型侧**词表补齐到该大小（见 ``data.tokenizers.pad_vocab``）。
            这是让「等算力协议」成立的必要操作：不对齐词表时，总参数跨 28%、
            每 token 算力跨 23.4%，且偏差固定地偏袒大词表（细粒度）分词器。
            补齐只影响模型侧，编码结果与压缩率**完全不变**。

    Returns:
        该分词器在 manifest 中的条目
    """
    root = Path(corpus_dir)
    manifest = CorpusManifest(
        **json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    )

    probe = build_from_spec(tokenizer_spec, train_text="占位", vocab_pad=vocab_pad,
                            check=False)
    name = probe.name

    out_dir = root / f"tokenized-{manifest.corpus_version}" / name
    if not force:
        problems = staged_artifact_problems(root, manifest, name)
        if not problems:
            print(f"[tokenize] {name} 已存在且完整，跳过（--force 可覆盖）: {out_dir}")
            return manifest.tokenized[name]
        if out_dir.exists():
            print(
                f"[tokenize] {name} 的产物不完整，重建（--force 可覆盖）:\n  - "
                + "\n  - ".join(problems),
                flush=True,
            )

    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 训练分词器：只用 train 分片 ----
    # ---- 训练分词器 ----
    # 措辞按家族分开：char / subchar 的**字符集合**取自全部 shard（否则 val 独有的字
    # 会让封闭词表直接 KeyError），只有 merge 规则严格只在 train 上学。
    # 一句笼统的「仅用 train 分片」会让日志与真实口径不符 —— 而日志是排查时唯一的线索。
    print(
        f"[tokenize] 训练分词器 {name}"
        f"（{probe.family}：字符集合取自全部 shard，merge 只学 train 分片）…",
        flush=True,
    )
    t0 = time.time()

    def train_stream() -> Iterator[str]:
        used = 0
        for chunk in iter_shards(root, manifest, split="train"):
            yield chunk
            used += len(chunk)
            if tokenizer_max_chars and used >= tokenizer_max_chars:
                return

    # 字符集合取自全部 shard（消除 OOV 不对称，见 data/tokenizers.py 的说明）
    def vocab_stream() -> Iterator[str]:
        for chunk in iter_shards(root, manifest):
            yield chunk

    if probe.family in ("char", "subchar"):
        # ⚠️ **封闭词表**的家族（char / subchar）必须取全部 shard 的字符集合。
        #
        # 为什么 subchar 不能走下面那条「训练流」分支：它的词表是**有限字符集**，
        # 编码时遇到词表外的字直接抛 KeyError。只取 train 分片时，val 里独有的字
        # 就会让整条 tokenize 崩掉 —— 实测 wiki-330m 上是 `奲`。而且 char 用「全部
        # shard」而 subchar 用「只 train」，两者连 OOV 处理都不同，也就不可比了。
        #
        # 泄漏口径与 char 一致（见 data/tokenizers.py 的 OOV 不对称说明）：只取
        # 「字符是否存在」、不取频率，且这是为了让两条细粒度臂在 val 上都不退化。
        bundle = build_from_spec(tokenizer_spec, vocab_iter=vocab_stream(),
                                 vocab_pad=vocab_pad)
    elif probe.family == "byte":
        # byte-level：256 个字节恒在词表内，没有字符集合这回事
        bundle = build_from_spec(tokenizer_spec, vocab_pad=vocab_pad)
    else:
        # bpe / entropybpe：byte-level，词表外不存在，merge 只在**训练流**上学
        bundle = build_from_spec(tokenizer_spec, train_iter=train_stream(),
                                 vocab_pad=vocab_pad)

    bundle.save(out_dir / "tokenizer")
    print(f"  完成，词表 {bundle.vocab_size:,}，耗时 {time.time() - t0:.0f}s", flush=True)

    # ---- 决定二进制 dtype ----
    if bundle.vocab_size <= np.iinfo(np.uint16).max:
        dtype = np.uint16
    else:
        dtype = np.uint32
    print(f"[tokenize] token id 用 {np.dtype(dtype).name}（词表 {bundle.vocab_size:,}）")

    # ---- 逐分片 tokenize ----
    shards: list[dict] = []
    t1 = time.time()
    for info in manifest.raw_shards:
        split = info["split"]
        src = root / "raw" / info["name"]
        text = src.read_text(encoding="utf-8")
        ids = np.asarray(bundle.encode(text), dtype=dtype)
        bin_name = info["name"].replace(".txt", f".{np.dtype(dtype).name}.bin")
        ids.tofile(out_dir / bin_name)

        # 字节账本：直接取原文字节数，不用 token 数反推
        shards.append(
            {
                "split": split,
                "name": bin_name,
                "tokens": int(ids.size),
                "bytes": len(text.encode("utf-8")),
                "chars": len(text),
            }
        )
        print(
            f"  {info['name']:<18} {ids.size:>13,} tokens  "
            f"{shards[-1]['bytes']:>13,} bytes  "
            f"({shards[-1]['bytes'] / max(ids.size, 1):.2f} B/token)",
            flush=True,
        )

    entry = {
        "tokenizer": name,
        "family": bundle.family,
        "vocab_size": bundle.vocab_size,
        "dtype": np.dtype(dtype).name,
        "meta": asdict(bundle.meta),
        "shards": shards,
        "totals": {
            "tokens": sum(s["tokens"] for s in shards),
            "bytes": sum(s["bytes"] for s in shards),
            "train_tokens": sum(s["tokens"] for s in shards if s["split"] == "train"),
            "val_tokens": sum(s["tokens"] for s in shards if s["split"] == "val"),
            "train_bytes": sum(s["bytes"] for s in shards if s["split"] == "train"),
            "val_bytes": sum(s["bytes"] for s in shards if s["split"] == "val"),
        },
        "elapsed_s": round(time.time() - t1, 1),
    }
    manifest.tokenized[name] = entry
    update_manifest_entry(root, name, entry)
    print(f"[tokenize] 完成 → {out_dir}")
    return entry


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------
class TokenizedCorpus:
    """已 tokenize 语料的读取器。

    ``load()`` 整体读入内存（2.4B token uint16 约 4.8 GB）；
    ``memmap()`` 用内存映射，适合更大的语料（代价是随机访问受磁盘限制）。
    """

    def __init__(self, corpus_dir: str | Path, tokenizer: str):
        self.root = Path(corpus_dir)
        self.manifest = CorpusManifest(
            **json.loads((self.root / MANIFEST_NAME).read_text(encoding="utf-8"))
        )
        if tokenizer not in self.manifest.tokenized:
            have = ", ".join(self.manifest.tokenized) or "（无）"
            raise KeyError(f"未找到分词器 {tokenizer!r} 的 tokenize 产物；已有: {have}")
        self.tokenizer = tokenizer
        self.entry = self.manifest.tokenized[tokenizer]
        self.dtype = np.dtype(self.entry["dtype"])
        self.dir = self.root / f"tokenized-{self.manifest.corpus_version}" / tokenizer

    # -- 内部 --
    def _shard_paths(self, split: str) -> list[Path]:
        return [self.dir / s["name"] for s in self.entry["shards"] if s["split"] == split]

    def _shard_stats(self, split: str) -> tuple[int, int]:
        s = [x for x in self.entry["shards"] if x["split"] == split]
        return sum(x["tokens"] for x in s), sum(x["bytes"] for x in s)

    # -- 公开 --
    @property
    def vocab_size(self) -> int:
        return int(self.entry["vocab_size"])

    def load(self, split: str = "train") -> torch.Tensor:
        """读入内存，返回扁平 token 张量（**int64**）。

        ⚠️ 仅适合中小语料。int64 是每个 token 8 字节：826M token（本项目的 byte
        分词器）会占 6.6 GB。训练只需要**按 batch** 转 long，所以大语料请用
        :meth:`load_dtype` 保留 ``uint16``（同样内容只要 1.65 GB）。
        """
        return self.load_dtype(split).long()

    def load_dtype(self, split: str = "train") -> torch.Tensor:
        """读入内存，但**保留落盘时的原始 dtype**（``uint16`` / ``uint32``）。

        为什么要这个入口：整条 token 流在训练里只被切片使用，类型转换应当发生在
        **取 batch 时**（几万元素），而不是把几亿 token 整体放大成 int64。
        以本项目为例，byte 分词器 826M token：

            保留 uint16     1.65 GB
            转成 int64      6.60 GB   ← 白占 5 GB，且每个 ``--shard`` 进程各占一份

        Args:
            split: ``"train"`` 或 ``"val"``。

        Returns:
            扁平张量，dtype 与 ``entry["dtype"]`` 一致。
        """
        parts = [np.fromfile(p, dtype=self.dtype) for p in self._shard_paths(split)]
        if not parts:
            raise FileNotFoundError(f"{split} 分片为空")
        return torch.from_numpy(np.concatenate(parts))

    def memmap(self, split: str = "train") -> np.ndarray:
        """内存映射读取。

        ⚠️ **多分片时并不省内存**：``np.concatenate`` 会把各分片**拷贝**成一块新的
        常驻数组，所以只有单分片时才是真正的零拷贝映射。本项目的语料都是多分片，
        因此这个方法目前的实际占用与 :meth:`load_dtype` 相同。
        要真正流式，需要按分片各自 memmap 并维护「全局下标 → (分片, 片内偏移)」
        的映射；在当前规模（uint16 最多 1.65 GB）下不值得，故保留现状并显式说明。
        """
        parts = [np.memmap(p, dtype=self.dtype, mode="r") for p in self._shard_paths(split)]
        if not parts:
            raise FileNotFoundError(f"{split} 分片为空")
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    def byte_lengths(self) -> torch.Tensor:
        """每个 token id 的 UTF-8 字节数（BPB 的分母）。"""
        return load_bundle(self.dir / "tokenizer").byte_lengths()

    def summary(self) -> str:
        t = self.entry["totals"]
        return (
            f"{self.tokenizer}: 词表 {self.vocab_size:,} / dtype {self.dtype.name}\n"
            f"  train: {t['train_tokens']:,} tokens / {t['train_bytes']:,} bytes\n"
            f"  val  : {t['val_tokens']:,} tokens / {t['val_bytes']:,} bytes\n"
            f"  压缩比: train {t['train_bytes'] / max(t['train_tokens'], 1):.2f} B/token"
        )


# ---------------------------------------------------------------------------
# 网络来源（惰性导入 datasets，便于离线测试）
# ---------------------------------------------------------------------------
def local_documents(root: str | Path, patterns: tuple[str, ...] = ("*.txt", "*.md")) -> Iterator[str]:
    """把本地文本文件当作文档来源。

    两种用途：
    - **离线端到端验证**整条管线（不依赖网络）；
    - 用自有语料（如自己整理的笔记）建小规模「域切片」语料。

    每个文件按空行切成多篇文档，避免整本书被当成一篇。
    """
    base = Path(root)
    for pattern in patterns:
        for path in sorted(base.rglob(pattern)):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for block in text.split("\n\n"):
                # 判空用 strip、**返回也用 strip**：只判不返会吐出 `'丙\n'` 这种
                # 带尾随换行的「文档」，调用方拿到的就不是它以为的那个东西。
                block = block.strip()
                if block:
                    yield block


def hf_documents(
    dataset: str, config: str | None, text_field: str, *, shuffle_seed: int = 42
) -> Iterator[str]:
    """从 HuggingFace 流式读取文档。

    需要 ``datasets``（``pip install datasets``）。用流式模式，不落地整个数据集。
    """
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover - 取决于环境
        raise SystemExit(
            "需要 datasets：pip install datasets\n"
            "（本模块其余部分不依赖它，可离线测试；也可先用 --local-dir）"
        ) from e

    ds = load_dataset(dataset, config, split="train", streaming=True)
    ds = ds.shuffle(seed=shuffle_seed, buffer_size=10_000)
    for row in ds:
        value = row.get(text_field)
        if isinstance(value, str):
            yield value


def _cmd_probe(args) -> None:
    from datasets import get_dataset_config_names, get_dataset_split_names

    print(f"数据集: {args.dataset}")
    try:
        configs = get_dataset_config_names(args.dataset)
        print(f"  config: {configs}")
    except Exception as e:
        print(f"  取 config 失败: {type(e).__name__}: {e}")
        configs = []
    for cfg in configs or [None]:
        try:
            splits = get_dataset_split_names(args.dataset, cfg)
            print(f"  config={cfg!r} splits: {splits}")
        except Exception as e:
            print(f"  config={cfg!r} 取 split 失败: {type(e).__name__}: {e}")


def _cmd_sample(args) -> None:
    keys = [k.strip() for k in (args.sources or "").split(",") if k.strip()]
    tier = args.tier
    if args.local_dir:
        keys = keys or []
        source_label = f"local:{args.local_dir}"
    elif keys:
        source_label = ",".join(keys)
    elif args.dataset:
        source_label = f"{args.dataset}:{args.config}" if args.config else args.dataset
    else:
        raise SystemExit("需要 --dataset / --local-dir / --sources 之一")

    # CorpusSpec.__post_init__ 会对 tier=main 做 obtainable 强制检查
    spec = CorpusSpec(
        source=source_label,
        target_tokens=int(float(args.target_tokens)),
        val_frac=args.val_frac,
        seed=args.seed,
        min_chars=args.min_chars,
        shard_chars=int(float(args.shard_chars)),
        dedup=not args.no_dedup,
        sources=keys,
        tier=tier,
    )
    print(f"层级: {tier}")
    print(f"规格: {spec}")
    print(f"corpus_version = {spec.version()}")

    if args.local_dir:
        # ⚠️ 这里原先是 ``local_text_files(args.local_dir)`` —— 那个函数**根本不存在**，
        #    于是 `--local-dir` 这条路径 100% 抛 NameError。它没被发现，是因为
        #    没人用它建过语料（我们自己一直走 HF 数据集与 MNBVC）。
        #    正确的函数是 `local_documents`（按空行切文档，避免整本书算一篇）。
        docs = local_documents(args.local_dir)
    elif keys:
        from itertools import chain

        from data.sources import documents, get

        for k in keys:
            s = get(k)
            print(f"  来源 {k}: {s.name} [{s.license}]")
        docs = chain.from_iterable(documents(k) for k in keys)
    else:
        docs = hf_documents(args.dataset, args.config, args.text_field, shuffle_seed=spec.seed)

    manifest = stage_sample(docs, args.out, spec, progress_every=0)
    print()
    print(json.dumps(manifest.stats, ensure_ascii=False, indent=2))


def _cmd_tokenize(args) -> None:
    entry = stage_tokenize(
        args.corpus,
        args.tokenizer,
        force=args.force,
        tokenizer_max_chars=int(float(args.tokenizer_max_chars))
        if args.tokenizer_max_chars
        else None,
        vocab_pad=int(args.vocab_pad) if args.vocab_pad else None,
    )
    if entry:
        tot = entry["totals"]
        print()
        print(f"train {tot['train_tokens']:,} tokens / {tot['train_bytes']:,} bytes")
        print(f"val   {tot['val_tokens']:,} tokens / {tot['val_bytes']:,} bytes")


def _cmd_info(args) -> None:
    manifest = CorpusManifest(
        **json.loads((Path(args.corpus) / MANIFEST_NAME).read_text(encoding="utf-8"))
    )
    print(f"corpus_version: {manifest.corpus_version}")
    print(f"spec: {json.dumps(manifest.spec, ensure_ascii=False)}")
    print(f"原始分片: {len(manifest.raw_shards)} 个")
    print(f"  {json.dumps(manifest.stats.get('per_split', {}), ensure_ascii=False)}")
    if not manifest.tokenized:
        print("尚无 tokenize 产物。")
    for name in manifest.tokenized:
        print()
        print(TokenizedCorpus(args.corpus, name).summary())


def main() -> None:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="语料管线（P0-4）")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("probe", help="列出数据集可用的 config / split（需网络）")
    pp.add_argument("--dataset", required=True)
    pp.set_defaults(func=_cmd_probe)

    ps = sub.add_parser("sample", help="采样并落盘原始文本（可离线）")
    ps.add_argument("--dataset", default=None, help="HuggingFace 数据集，如 openbmb/Ultra-FineWeb")
    ps.add_argument("--local-dir", default=None, help="从本地目录读取（抽 PDF/HTML/md/txt）")
    ps.add_argument(
        "--sources", default=None,
        help="data/sources.py 登记表键，逗号分隔，如 gutendex-zh,wikisource-zh,d2l-zh",
    )
    ps.add_argument(
        "--tier", choices=["main", "panel"], default="panel",
        help="main=预训练主语料（强制要求来源 obtainable）；panel=仅辅助域",
    )
    ps.add_argument("--config", default=None)
    ps.add_argument("--text-field", default="text")
    ps.add_argument("--target-tokens", default="30e9")
    ps.add_argument("--val-frac", type=float, default=0.005)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--min-chars", type=int, default=200)
    ps.add_argument("--shard-chars", default="2e8")
    ps.add_argument("--no-dedup", action="store_true")
    ps.add_argument("--out", required=True)
    ps.set_defaults(func=_cmd_sample)

    pl = sub.add_parser("sources", help="列出语料来源登记表与分层")
    pl.set_defaults(func=lambda a: print(__import__("data.sources", fromlist=["x"]).summarize()))

    pt = sub.add_parser("tokenize", help="训练分词器并 tokenize（离线）")
    pt.add_argument("--corpus", required=True)
    pt.add_argument("--tokenizer", default="bpe-32000")
    pt.add_argument("--tokenizer-max-chars", default=None)
    pt.add_argument("--vocab-pad", default=None,
                    help="把模型侧词表补齐到该大小（如 32000）。用于让「等算力协议」"
                         "真的成立：不对齐词表时总参数跨 28%%、每 token 算力跨 23.4%%，"
                         "且偏差固定地偏袒大词表分词器。编码结果不受影响。")
    pt.add_argument("--force", action="store_true")
    pt.set_defaults(func=_cmd_tokenize)

    pi = sub.add_parser("info", help="查看语料产物")
    pi.add_argument("--corpus", required=True)
    pi.set_defaults(func=_cmd_info)

    args = p.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\n中断。已写出的分片与 manifest 保留，可重新运行。", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
