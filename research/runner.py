"""``research/runner.py`` —— 单次训练，输出可直接入表的完整指标。

与 ``train.py`` 的区别（为什么不能直接用 ``train.py`` 做研究）
------------------------------------------------------------
============  ==========================  ==============================
问题          ``train.py``                ``runner.py``
============  ==========================  ==============================
学习率        恒定 ``3e-3``，无 warmup     warmup + cosine（放大模型的前提）
精度          纯 fp32                     CUDA 上自动 bf16 autocast
批量          单批                        梯度累积（有效 batch 可放大）
指标          **PPL（跨分词器不可比）**    **BPB**（可跨分词器比较）+ PPL
留出集        每次重采样 20 个 batch      固定窗口，seed 无关，可复现
算力/成本    无                          FLOPs、卡时、¥ 自动记录
参数量        「约 0.6M」                 总/非嵌入分开，便于等参数对齐
============  ==========================  ==============================

用法::

    from research.runner import run_one

    result = run_one({"model": {"n_layer": 6}, "train": {"steps": 200}}, seed=0)
    print(result["val_bpb"])
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
# checkpoint 落盘根目录。单独成常量是为了让测试能重定向它 ——
# 直接 monkeypatch PROJECT 会连语料路径解析一起改掉。
CHECKPOINT_ROOT = PROJECT / "checkpoints"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.tokenizers import build_from_spec  # noqa: E402
from models.gpt import GPT, GPTConfig  # noqa: E402
from research.bpb import (  # noqa: E402
    bits_per_byte,
    mean_nll_per_token,
    ppl_from_mean_nll,
)
from research.compositional import build_probe_sets  # noqa: E402
from research.flops import (  # noqa: E402
    cost_cny,
    gpu_hours,
    param_breakdown,
    train_flops,
)

# ---- 默认配置。规模代号 S/M/L 见 研究方案/工程路线图.md 2.1 ----
DEFAULTS: dict = {
    "model": {
        "n_layer": 4,
        "n_head": 4,
        "n_embd": 128,
        "block_size": 128,
        "dropout": 0.0,
    },
    "train": {
        "steps": 200,
        "batch": 8,
        "grad_accum": 1,
        "lr": 3e-3,
        "min_lr_ratio": 0.1,
        "warmup_steps": 20,
        "weight_decay": 0.01,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "eval_every": 50,
    },
    "data": {
        "corpus": "docs/reports/training_data.txt",
        # 取值："char" | "byte" | "bpe-<vocab_size>"（如 "bpe-16000"）
        # 解析见 data/tokenizers.py 的 build_from_spec
        "tokenizer": "char",
        "seq_len": 128,
        "val_frac": 0.1,
        "eval_windows": 8,
        # ---- 探针（见 research/compositional.py）----
        # 由语料机械导出，与分词器无关，因此不存在「挑数据」的可能
        "probes": True,
        "probe_window": 512,
        "probe_n_per_group": 32,
        # 零假设对照的独立配对重复数（见 compositional.build_probe_sets 的 null_reps）。
        # 1 = 历史行为（只有 null_a/null_b）；≥6 才能把「配对实现的方差」
        # 从「系统偏置」里分出来。探针不重训，代价只有 R 倍探针窗口。
        "probe_null_reps": 1,
        # 交叉组的**窗口抽样**重复数（见 compositional 的 window_reps）。
        # 1 = 只有主组；≥4 才能量出「换一批窗口，组间差会变多少」——
        # 而全项目的判决正压在那四个组间差上。
        "probe_window_reps": 1,
        # 要保存 checkpoint 的 seed 列表（默认不存：L 档每个约 440 MB，全存 8 GB）。
        # 不存就没法回答「不同分词器写出来的东西有什么不同」——定性例子是这类论文的标配。
        "save_checkpoint_seeds": [],
    },
    "cost": {
        "price_per_gpu_hour": 2.0,
        "assumed_tflops": 40.0,
    },
    # ⚠️ 这一段**故意**也在 `_RUN_ID_EXCLUDED_TOP_LEVEL` 里（和 cost 同理）：
    #    它只决定「怎么跑」，不决定「跑出什么」。若它进哈希，加一个 save_every
    #    就会让**全部历史 run_id 变掉**，而 `existing_ids` 是靠 run_id 判断
    #    「哪些跑过了」—— 于是已完成的实验会被整批重跑（改价格时踩过一次，
    #    见上面那段注释）。
    "runtime": {
        # >0 = 每 N 步存一次中间 checkpoint（0 = 只有跑完那一次，历史行为）。
        # 为什么需要：预训练原先只在末尾存一次盘，而抢占式实例/余额关机说断就断 ——
        # 实测一次跑到 143,000/150,000 步（≈¥94）的 run 就是这么全灭的。
        "save_every": 0,
        # ⚠️ True = 若有 `<run_id>.last.pt` 就从中断处接着跑（恢复 RNG 即可逐位接上）。
        "resume": False,
    },
}


# ---- CUDA 版 torch 的安装来源 —— **只有这一处**（报错提示与文档必须说同一个 URL） ----
# cu128 而不是 cu126：训练机镜像的 CUDA 上限是 12.8；且 cu126 的 wheel 不含
# Blackwell(sm_120) 的 kernel，在那种卡上会以 "no kernel image is available" 直接失败。
CUDA_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
CUDA_TORCH_PIN = "2.11.0+cu128"
CUDA_INSTALL_HINT = (
    f"pip install torch=={CUDA_TORCH_PIN} --index-url {CUDA_TORCH_INDEX}"
)


# 本进程内的缓存：分词器+编码结果（键含语料路径、分词器描述、val_frac）与探针套件。
# 探针只依赖 (语料, 窗口参数)，与分词器无关。
_TOKEN_CACHE: dict = {}
_PROBE_CACHE: dict = {}


def deep_merge(base: dict, override: dict) -> dict:
    """递归合并字典；override 中的 None 视为「不覆盖」。"""
    out = deepcopy(base)
    for k, v in (override or {}).items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


# run_id 里**不该**出现的字段：它们只影响报告/预算，不影响训练出来的东西。
# ⚠️ 实测：改一次 `cost.price_per_gpu_hour` 会让 18 个 run_id 全变，而 `existing_ids`
#    靠 run_id 判断哪些跑过 —— 于是**改价格就会让已完成的实验全部重跑**。
_RUN_ID_EXCLUDED_TOP_LEVEL = ("cost", "runtime")


def make_run_id(cfg: dict, seed: int) -> str:
    """配置 + seed 的稳定哈希。幂等跳过重复运行的基础。

    只哈希**影响训练结果**的字段：语料、分词器、模型、优化器、数据切分参数。
    纯预算字段（``cost``）被排除，否则改一次单价就会让整个矩阵重跑
    （见上方 ``_RUN_ID_EXCLUDED_TOP_LEVEL`` 的说明）。
    """
    payload = json.dumps(
        {
            "cfg": {k: v for k, v in cfg.items()
                    if k not in _RUN_ID_EXCLUDED_TOP_LEVEL},
            "seed": seed,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def corpus_version_of(corpus: str | Path) -> str:
    """目录语料的 ``corpus_version``（manifest 里的内容哈希）；取不到时返回空串。

    ⚠️ **为什么必须把它记进结果文件**：
    :func:`make_run_id` 只哈希**配置里的语料路径字符串**（``corpus/md-mix``），
    不含内容哈希。于是在**同一个路径上重建出内容完全不同的语料时，run_id 不变** ——
    sweep 据此认为「已完成」而静默跳过，磁盘上留下的仍是旧语料的结果，
    而报告上一切正常、没有任何异常可看。

    本项目已经真的在同一个路径上重建过一次 md-mix（配额修正那一次），
    只是旧语料恰好**没跑出任何 run** 才没出事。记下内容版本之后，
    续跑时才有可能发现「id 一样但语料换了」。

    不用把 ``manifest.json`` 写死在这里：那是 ``data.pipeline.MANIFEST_NAME`` 的副本，
    而这个仓库已经因为「同一个常量存在多份副本」被坑过多次。
    """
    from data.pipeline import MANIFEST_NAME

    p = Path(corpus)
    if not p.is_absolute():
        p = PROJECT / p
    m = p / MANIFEST_NAME
    if not m.is_file():
        return ""
    try:
        return str(json.loads(m.read_text(encoding="utf-8")).get("corpus_version") or "")
    except (OSError, ValueError, AttributeError):
        return ""


# ---- 分词与数据 ----
def split_by_bytes(text: str, val_frac: float) -> tuple[str, str]:
    """按**字节**切分训练段 / 留出段，切点落在字符边界上。

    为什么不按字符或 token 切：

    - BPB 的分母是字节数，等算力协议要求跨分词器「按字节对齐」；
    - 按 *token* 切会让不同分词器实际拿到的数据量不同（词表越大约 token 越少），
      而「序列长度 / 词表大小 / 训练 token 数」三者的混淆正是本研究要拆开的对象。
    """
    total_bytes = len(text.encode("utf-8"))
    target = int(total_bytes * (1.0 - val_frac))
    acc = 0
    for i, ch in enumerate(text):
        if acc >= target:
            return text[:i], text[i:]
        acc += len(ch.encode("utf-8"))
    return text, ""


def _read_split_text(corpus: Path, split: str) -> str:
    """读取目录语料的某个切分，保持 ``stage_sample`` 已定的边界。

    沿用 pipeline 的切分而不是在这里重新切 —— 否则探针统计与评测边界会和
    ``corpus_version`` 的记录不一致。
    """
    raw = corpus / "raw"
    parts = [
        p.read_text(encoding="utf-8", errors="ignore")
        for p in sorted(raw.glob(f"{split}-*.txt"))
    ]
    return "\n\n".join(parts)


def _load_tokenized(corpus: Path, spec, vocab_pad: int | None = None):
    """尝试走 ``data/pipeline.py`` 的**磁盘**分词化产物。

    为什么必须走这条路（这是 P0-4，曾是放大语料的第一号阻塞项）：
    ``load_tokens`` 早先自己在内存里 ``encode`` 整段语料，而该做法实测在
    330M 字语料上单进程峰值约 **14 GB**（byte 21.2 字节/字符、char 34.5 字节/字符），
    4 个 ``--shard`` 并行就是 **56 GB**；而且那份缓存在进程内、跨重启失效，
    抢占回收一次就要把那 2.5–4 小时重付一遍。

    磁盘产物由 ``stage_tokenize`` 生成：逐分片编码、按 ``uint16`` 落盘、并把分词器
    本身存下来。于是分词化只付一次，常驻内存降到约 1.6 GB。

    Returns:
        ``(TokenizedCorpus, TokenizerBundle)``；若不是 pipeline 产物则返回 ``None``。
    """
    from data.pipeline import (
        MANIFEST_NAME,
        CorpusManifest,
        TokenizedCorpus,
        stage_tokenize,
        staged_artifact_problems,
    )
    from data.tokenizers import TokenizerBundle, load_bundle, build_from_spec

    manifest_path = corpus / MANIFEST_NAME
    if not manifest_path.exists():
        return None

    # 用占位文本构造一个探针，只为拿到规范化的分词器名（补过词表会带 -padNNNNN 后缀，
    # 因此补与不补是**两个不同的缓存条目**，不会互相覆盖）
    name = build_from_spec(spec, train_text="占位", vocab_pad=vocab_pad, check=False).name
    manifest = CorpusManifest(**json.loads(manifest_path.read_text(encoding="utf-8")))

    # ⚠️ 判据是「磁盘上真的有一个完整产物」，不是「manifest 登记过」——
    # 两者会不一致（产物被删/搬走、复制不全、上次被杀在中间），
    # 而只信 manifest 的后果是直接崩在 Tokenizer.from_file 上，
    # 且永远重跑不出结果（详见 data.pipeline.staged_artifact_problems）。
    problems = staged_artifact_problems(corpus, manifest, name)
    if problems:
        print(
            f"[tokens] {corpus.name} 的 {name} 分词化产物不可用，开始构建"
            f"（逐分片落盘，只付一次）…\n  - " + "\n  - ".join(problems),
            flush=True,
        )
        stage_tokenize(corpus, spec, vocab_pad=vocab_pad)

    try:
        tc = TokenizedCorpus(corpus, name)
    except KeyError:
        return None

    tokenizer_dir = tc.dir / "tokenizer"
    if not (tokenizer_dir / "tokenizer.json").is_file():
        # 走到这里说明刚 stage 过却仍然缺文件 —— 直接给出可执行的下一步，
        # 而不是让它烂在 Tokenizer.from_file 的 "os error 3" 里。
        raise FileNotFoundError(
            f"{name} 的产物缺少 {tokenizer_dir / 'tokenizer.json'}，"
            f"而 stage_tokenize 刚刚执行过。请检查磁盘权限与剩余空间，"
            f"或手动重建：python -m data.pipeline tokenize "
            f"--corpus {corpus} --tokenizer {spec} --force"
        )
    return tc, load_bundle(tokenizer_dir)


def load_tokens(cfg: dict):
    """读取语料 → (train tokens, val tokens, 字节表, 词表大小, 语料路径, 分词器信息)。

    两条路径：

    - **目录语料**（pipeline 产物）：走 ``stage_tokenize`` 的磁盘缓存，逐分片
      ``uint16`` 落盘，常驻内存约 1.6 GB，且跨进程/重启复用。见 :func:`_load_tokenized`。
    - **单文件语料**（冒烟测试用的小文件）：整段载入内存，路径简单、规模小。

    数据纪律（详见 ``data/tokenizers.py`` 与 ``PROVENANCE.md``）：

    - **BPE 的 merge 规则只在训练段上学习**，留出集不参与分词器训练（防泄漏）；
    - 字符级的「字符集合」取自整份语料，以消除 OOV 不对称 —— 否则评测集一旦出现
      训练集没有的字，字符级会退化成 ``<unk>`` 而 byte-level BPE 永无 OOV，
      这个差异会被误读成「分词粒度」的效应。

    ⚠️ 返回的张量**保留落盘的 dtype**（``uint16``），不是 int64。训练侧在取 batch
    时才转 long（几万元素），避免把整条 826M token 的流放大成 6.6 GB。调用方若直接
    把它喂给 ``nn.Embedding`` / ``cross_entropy``，必须先 ``.long()``。
    """
    corpus = PROJECT / cfg["data"]["corpus"]
    if not corpus.exists():
        raise FileNotFoundError(f"语料不存在: {corpus}")

    # 同一份语料 + 同一分词器 + 同一 seed 的编码结果是确定的，而 sweep 里
    # 6 个分词器 × 3 个 seed 会重复跑 3 次同一个分词器。不缓存的话，
    # BPE 训练与整段语料编码会被重复做 18 次 —— pilot 规模下就是十几分钟白烧。
    # ⚠️ ``vocab_pad`` 必须进 cache_key：补过词表与没补是**两个实验条件**
    # （模型侧词表不同 ⇒ 总参数与每 token 算力都不同），混用就是把两个条件搅在一起。
    vocab_pad = cfg["data"].get("vocab_pad")
    cache_key = (
        str(corpus),
        json.dumps(cfg["data"]["tokenizer"], sort_keys=True, ensure_ascii=False),
        float(cfg["data"]["val_frac"]),
        int(vocab_pad) if vocab_pad else 0,
    )
    if cache_key in _TOKEN_CACHE:
        return _TOKEN_CACHE[cache_key]

    if corpus.is_dir():
        raw = corpus / "raw"
        if not raw.is_dir():
            raise FileNotFoundError(f"目录语料缺少 raw/ 子目录: {corpus}")

        train_text = _read_split_text(corpus, "train")
        val_text = _read_split_text(corpus, "val")
        if not train_text or not val_text:
            raise ValueError(
                f"目录语料缺少 train/val 分片: {corpus}\n"
                f"  train={len(train_text)} 字符, val={len(val_text)} 字符"
            )

        tokenized = _load_tokenized(corpus, cfg["data"]["tokenizer"], vocab_pad)
        if tokenized is not None:
            # ---- 路径 A：磁盘缓存（P0-4）----
            tc, bundle = tokenized
            train_ids = tc.load_dtype("train")   # 保留 uint16，取 batch 时再转 long
            val_ids = tc.load_dtype("val")
            totals = tc.entry["totals"]
            tok_info = {
                "name": bundle.name,
                "family": bundle.family,
                # 真实词表（编码用）与模型词表（建模型用）分开报告 ——
                # 补齐后两者不同，混报会让参数表算错
                "vocab_size": bundle.vocab_size,
                "model_vocab_size": bundle.model_vocab_size,
                "trained_on": bundle.meta.trained_on,
                "train_tokens": int(totals["train_tokens"]),
                "val_tokens": int(totals["val_tokens"]),
                "train_bytes": int(totals["train_bytes"]),
                "val_bytes": int(totals["val_bytes"]),
                "token_source": str(tc.dir),
            }
            loaded = LoadedCorpus(
                train_ids=train_ids,
                val_ids=val_ids,
                byte_table=bundle.byte_lengths(),
                vocab_size=bundle.model_vocab_size,
                corpus_path=str(corpus),
                tokenizer_info=tok_info,
                bundle=bundle,
                train_text=train_text,
                val_text=val_text,
            )
            _TOKEN_CACHE[cache_key] = loaded
            return loaded

        # ---- 路径 B：无 pipeline manifest 的目录语料，退化为整段载入 ----
        # 仅在语料目录缺少 manifest.json 时走到这里。
        text = train_text + "\n\n" + val_text
    else:
        text = corpus.read_text(encoding="utf-8", errors="ignore")
        if not text:
            raise ValueError(f"语料为空: {corpus}")
        train_text, val_text = split_by_bytes(text, float(cfg["data"]["val_frac"]))
        if not val_text:
            raise ValueError("按字节切分后留出集为空：请调小 val_frac 或换更大语料")
        # 注意：**不要**把 text 换成 train/val 的拼接 —— text 是给 char 词表用的
        # 原文，插入分隔符会改变字符集合的来源。

    # 非目录语料（冒烟测试的小文件、或没有 manifest 的目录）走整段载入。
    # 这条路对大语料是**已知不可用**的：实测 330M 字语料下单进程峰值约 14 GB。
    warn = (
        f"[tokens] {corpus} 未走磁盘分词化缓存，正在整段载入内存。"
        f"若语料超过约 1e8 token 会耗尽内存 —— 请用 data.pipeline sample 生成"
        f"带 manifest 的目录语料。"
    )
    print(warn, flush=True)

    bundle = build_from_spec(
        cfg["data"]["tokenizer"], train_text=train_text, vocab_text=text,
        vocab_pad=vocab_pad,
    )

    train_ids = torch.tensor(bundle.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(bundle.encode(val_text), dtype=torch.long)
    tok_info = {
        "name": bundle.name,
        "family": bundle.family,
        "vocab_size": bundle.vocab_size,
        "model_vocab_size": bundle.model_vocab_size,
        "trained_on": bundle.meta.trained_on,
        "train_tokens": int(train_ids.numel()),
        "val_tokens": int(val_ids.numel()),
        "train_bytes": len(train_text.encode("utf-8")),
        "val_bytes": len(val_text.encode("utf-8")),
        "token_source": "in-memory",
    }
    loaded = LoadedCorpus(
        train_ids=train_ids,
        val_ids=val_ids,
        byte_table=bundle.byte_lengths(),
        vocab_size=bundle.model_vocab_size,
        corpus_path=str(corpus),
        tokenizer_info=tok_info,
        bundle=bundle,
        train_text=train_text,
        val_text=val_text,
    )
    _TOKEN_CACHE[cache_key] = loaded
    return loaded

@dataclass
class LoadedCorpus:
    """``load_tokens`` 的产物。

    之所以打包成 dataclass 而不是长 tuple：这里同时需要**分词后的张量**和**原始文本**
    （后者用于构造探针），字段一多，位置元组极易搞错顺序且不会报错。
    """

    train_ids: torch.Tensor
    val_ids: torch.Tensor
    byte_table: torch.Tensor
    vocab_size: int
    corpus_path: str
    tokenizer_info: dict
    bundle: object          # data.tokenizers.TokenizerBundle
    train_text: str
    val_text: str


@torch.no_grad()
def evaluate_probes(
    model,
    bundle,
    probe_suite,
    byte_table: torch.Tensor,
    block_size: int,
    device: torch.device,
) -> dict:
    """在各探针集合上计算 BPB。

    长文本按 ``block_size`` 切成**不重叠**的块独立前向 —— 这是标准的 BPB 评测做法
    （nanoGPT 同款）。块间不共享上下文，但**所有分词器受到完全相同的待遇**，
    因此组间/分词器间的比较依然公平。

    Returns:
        ``{探针名: {"bpb", "n_tokens", "n_bytes", "mean_score"}}``
    """
    model.eval()
    out: dict[str, dict] = {}
    for name, ps in probe_suite.sets.items():
        ids = list(bundle.encode(ps.text))
        if len(ids) < 2:
            out[name] = {"bpb": float("nan"), "n_tokens": len(ids), "n_bytes": 0,
                         "mean_score": ps.mean_score}
            continue
        total_nll = 0.0
        total_bytes = 0
        n_tok = 0
        ids_t = torch.tensor(ids, dtype=torch.long)
        for start in range(0, len(ids) - 1, block_size):
            x = ids[start : start + block_size]
            y = ids[start + 1 : start + block_size + 1]
            # 最后一块的 y 会比 x 短一个（尾部没有下一个 token 可预测），
            # 必须按较短者对齐，否则 cross_entropy 会报
            # "Expected input batch_size (N) to match target batch_size (N-1)"。
            n = min(len(x), len(y))
            if n < 2:
                continue
            x, y = x[:n], y[:n]
            xb = torch.tensor([x], dtype=torch.long, device=device)
            yb = torch.tensor([y], dtype=torch.long, device=device)
            logits, _ = model(xb)
            # 位置 i 的 logits 预测位置 i+1；已按 n 对齐
            loss = F.cross_entropy(logits[0], yb[0], reduction="sum")
            total_nll += float(loss)
            n_tok += n
            total_bytes += int(byte_table[torch.tensor(y, dtype=torch.long)].sum())
        # ⚠️ 符号：total_nll 已经是**正的**交叉熵（= -log p），因此这里**不能**再加负号。
        # 早先版本写成 (-total_nll / ln2) / n_bytes，导致 BPB 全是负数，
        # 而负数 BPB 是物理上不可能的 —— 见下方的显式断言。
        bpb = (total_nll / math.log(2)) / total_bytes if total_bytes else float("nan")
        if bpb == bpb and bpb < 0:
            raise AssertionError(
                f"探针 {name!r} 算出负 BPB ({bpb:.4f})。BPB 必须 ≥ 0 —— "
                f"总 NLL={total_nll:.3f} 字节={total_bytes}。"
                f"这几乎一定是符号写反了（见 bpb.py 的 bits_per_byte）。"
            )
        out[name] = {
            "bpb": bpb,
            "n_tokens": n_tok,
            "n_bytes": total_bytes,
            "mean_score": ps.mean_score,
        }
    model.train()
    return out


# 组间差的两类 —— **键名与分类的唯一来源**（早先散在 aggregate 与 probe_gaps 两处，
# 各改一处就悄悄错位）。判决只认主轴（交叉组）：单轴对混入了 n-gram 覆盖度。
GAP_PAIRS: dict[str, tuple[str, str]] = {
    "rare_minus_common": ("rare", "common"),
    "bound_minus_free": ("bound", "free"),
    "long_word_minus_short_word": ("long_word", "short_word"),
    # 交叉对：把可预测性扣掉后的稀有度效应
    "rare_free_minus_common_free": ("rare_free", "common_free"),
    "rare_bound_minus_common_bound": ("rare_bound", "common_bound"),
    # 零假设对照：两组在稀有度与 PMI 上**构造性匹配**，真实差异为 0。
    # 因此这个差值就是「纯度量假象 + 噪声」的**实测值** —— 用来校验
    # 「扣掉字节密度假象」那个修正到底对不对（见 pilot_analysis 的字节密度一节）。
    "null_a_minus_null_b": ("null_a", "null_b"),
}

# 主轴 = 交叉组 = **判决依据**
CROSSED_GAP_KEYS: tuple[str, ...] = (
    "rare_free_minus_common_free",
    "rare_bound_minus_common_bound",
)
# 对照 = 零假设组。**不是假说检验**，只做标定，绝不进判决。
CONTROL_GAP_KEYS: tuple[str, ...] = ("null_a_minus_null_b",)
# 副轴 = 单轴组 = 仅作对照，不参与结论
SINGLE_AXIS_GAP_KEYS: tuple[str, ...] = tuple(
    k for k in GAP_PAIRS
    if k not in CROSSED_GAP_KEYS and k not in CONTROL_GAP_KEYS
)

GAP_LABELS: dict[str, str] = {
    "rare_minus_common": "稀有−常见",
    "bound_minus_free": "固定搭配−自由组合",
    "long_word_minus_short_word": "长词−短词",
    "rare_free_minus_common_free": "稀有−常见（自由组合）",
    "rare_bound_minus_common_bound": "稀有−常见（固定搭配）",
    "null_a_minus_null_b": "零假设对照（真实差异应为 0）",
}

# 零假设对照的**重复**组名：``null_a_1`` / ``null_b_1`` … （第 0 组无后缀）。
# 见 research/compositional.py 的 null_reps：配对相同、只重掷硬币，
# 用来把「配对实现的方差」与「系统偏置」分开。
_NULL_REP_RE = re.compile(r"^null_a_(\d+)$")
# 通用后缀：任何组名 _<数字> 结尾都算一个重复版本（rare_free_1、bound_2、…）
_REP_SUFFIX_RE = re.compile(r"^(?P<base>.+)_(?P<rep>\d+)$")


def _rep_variants(base: str, probe_bpb: dict) -> list[tuple[int, str]]:
    """``base`` 的重复版本（``base_1`` / ``base_2`` …），按序号升序。"""
    out = []
    for k in probe_bpb:
        m = _REP_SUFFIX_RE.match(k)
        if m and m.group("base") == base:
            out.append((int(m.group("rep")), k))
    return sorted(out)


def replicate_gap_pairs(probe_bpb: dict) -> list[tuple[str, tuple[str, str]]]:
    """**所有**带重复后缀的组间差对 —— 主轴、副轴、零假设三类全覆盖。

    为什么必须**动态**找：重复数由探针套件决定（``window_reps`` / ``null_reps``）。
    写死一张表意味着「加了重复但忘了改表」会静默失效 —— 数据里明明有 R 组，
    分析却只看得到主组，而报告上不会有任何异常。这个项目已经因为
    「同一件事存在多份副本」被坑过多次。

    返回 ``[(gap_key, (组A, 组B)), ...]``，每个主键的重复按序号升序。

    ⚠️ 键名格式是 ``<组A>_<r>_minus_<组B>_<r>``（例如
    ``null_a_1_minus_null_b_1``、``rare_free_1_minus_common_free_1``），
    **不是** ``<主键>_<r>``。两种写法都说得通，但已入库的
    ``pilot-nullrep*.jsonl`` 用的是前者，改格式会让那批数据里的键变成孤儿。
    """
    out: list[tuple[str, tuple[str, str]]] = []
    for _, (a, b) in GAP_PAIRS.items():
        ra = dict(_rep_variants(a, probe_bpb))
        rb = dict(_rep_variants(b, probe_bpb))
        for r in sorted(set(ra) & set(rb)):
            out.append((f"{ra[r]}_minus_{rb[r]}", (ra[r], rb[r])))
    return out


def null_replicate_pairs(probe_bpb: dict) -> list[tuple[str, tuple[str, str]]]:
    """零假设对的重复版本（含无后缀的第 0 组）。

    保留这个更窄的接口是因为 ``pilot_analysis`` 的零点分析专门用它；
    全类型的重复由 :func:`replicate_gap_pairs` 给出。

    ⚠️ 这些键**不是假说检验**，不进 :data:`CROSSED_GAP_KEYS`，
    也不进 :data:`SINGLE_AXIS_GAP_KEYS` —— 重复只做方差估计，不参与判决。
    """
    out: list[tuple[str, tuple[str, str]]] = []
    if "null_a" in probe_bpb and "null_b" in probe_bpb:
        out.append(("null_a_minus_null_b", ("null_a", "null_b")))
    reps = sorted(int(m.group(1)) for m in map(_NULL_REP_RE.match, probe_bpb) if m)
    for r in reps:
        a, b = f"null_a_{r}", f"null_b_{r}"
        if b in probe_bpb:
            out.append((f"null_a_{r}_minus_null_b_{r}", (a, b)))
    return out


def probe_gaps(probe_bpb: dict) -> dict:
    """把探针对折算成「组间 BPB 差」。

    **这才是要比较的量**：细粒度分词若保留字符级信息，它在强组合性文本上的劣势
    应当更小，即差值更小。绝对 BPB 会被词表大小、序列长度等平凡因素主导。

    三组单轴对之外还有一组**交叉对**（见 ``research/compositional.py``）：

    - ``rare_minus_common``：稀有度效应，但混入了可预测性差异；
    - ``rare_free_minus_common_free``：**在低 PMI 半区内部**看稀有度效应 ——
      可预测性被固定住，因此 n-gram 覆盖度解释不了它。这是支持 H2 的关键量；
    - ``rare_bound_minus_common_bound``：同上，但在高 PMI 半区内部，用作稳健性检验。

    ⚠️ **组间差本身也不是免检的。** 实测：整体 BPB 单独就解释了
    ``rare_bound_minus_common_bound`` 组间差 **77.4%** 的方差，于是原始差与 BPB
    的相关是 +0.943，而归一化差（差 ÷ 整体 BPB）只有 **+0.029**。要看结论请用
    :mod:`research.pilot_analysis`，它对这一点有专门处理。
    """
    gaps: dict[str, float] = {}
    for key, (a, b) in GAP_PAIRS.items():
        if a in probe_bpb and b in probe_bpb:
            va, vb = probe_bpb[a]["bpb"], probe_bpb[b]["bpb"]
            if va == va and vb == vb:  # 排除 nan
                gaps[key] = va - vb
    # 重复对（``rare_free_1`` / ``null_a_1`` / …）不在 GAP_PAIRS 里 —— 见
    # replicate_gap_pairs 的说明。它们不做判决，只用来估计**抽样方差**：
    # window_reps 量窗口抽样，null_reps 量配对实现的抽样。
    for key, (a, b) in replicate_gap_pairs(probe_bpb):
        if key in gaps:
            continue
        va, vb = probe_bpb[a]["bpb"], probe_bpb[b]["bpb"]
        if va == va and vb == vb:
            gaps[key] = va - vb
    return gaps


def fixed_windows(length: int, seq_len: int, n_windows: int) -> list[int]:
    """在给定长度上取确定性的窗口起点（seed 无关 → 可复现）。"""
    span = length - seq_len - 1
    if span < 1:
        raise ValueError(f"数据太短：length={length}, seq_len={seq_len}")
    if n_windows <= 1:
        return [span // 2]
    starts = {int(round(i * span / (n_windows - 1))) for i in range(n_windows)}
    return sorted(max(0, min(s, span)) for s in starts)


def get_batch(data: torch.Tensor, batch: int, seq_len: int, device: torch.device):
    """从扁平 token 流中随机裁剪一批 (x, y)。

    保留 ``train.py`` 的扁平张量做法——``data/dataset.py`` 的 ``CharDataset``
    用 Python list 预存全部重叠窗口，是 O(N) 内存，语料放大后不可用。
    """
    ix = torch.randint(0, len(data) - seq_len - 1, (batch,))
    xb = torch.stack([data[i : i + seq_len] for i in ix])
    yb = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix])
    # 主存里的 token 流是 uint16（省内存，见 load_tokens），但 nn.Embedding 与
    # cross_entropy 需要 long。转换放在这一步：只有 batch × seq_len 个元素。
    return xb.to(device).long(), yb.to(device).long()


# ---- 学习率 ----
def lr_at(step: int, base_lr: float, warmup: int, total: int, min_ratio: float) -> float:
    """线性 warmup + cosine 衰减到 ``base_lr * min_ratio``。

    ``train.py`` 用的是恒定学习率，在 85M/d=768 规模下会立刻发散——
    这是放大模型的第一号阻塞项（工程路线图 1.4 第 1 项）。
    """
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    if total <= warmup:
        return base_lr
    prog = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


# ---- 断点续跑 ----
# 恢复 model/opt/step + **全局 torch RNG** 就能逐位接上（`get_batch` 用 `torch.randint`、
# `lr_at` 只依赖 step、`evaluate` 起点固定）—— 不需要重放数据，详见 tests/test_resume.py。
# ⚠️ 实测教训：原先只在跑完存一次盘，一次跑到 143,000/150,000 步的 run 被余额关机打断，
# 约 ¥94 蒸发、一个权重都没留下 ⇒ 长跑没有续跑就是赌博。
RESUME_VERSION = 1


def save_resume(path: pathlib.Path, payload: dict) -> None:
    """原子落盘：先写 ``.tmp`` 再 rename。

    ⚠️ 必须原子 —— 被强杀时留下**半个 checkpoint** 比没有 checkpoint 更坏：
    它看起来是可用的，恢复时会安静地加载出坏权重。rename 在同一文件系统内是原子的。
    """
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _rng_state(use_amp: bool) -> dict:
    st = {"torch": torch.get_rng_state()}
    if use_amp and torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _restore_rng(st: dict, use_amp: bool) -> bool:
    """恢复 RNG；返回是否真的恢复了（缺字段就退回「从种子重来」并说明）。"""
    ok = False
    if st.get("torch") is not None:
        torch.set_rng_state(st["torch"])
        ok = True
    if use_amp and st.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])
    return ok


# ---- 主流程 ----
def _resolve_device(device: str | torch.device) -> torch.device:
    """把设备描述规范化 —— 特别是给不带序号的 ``"cuda"`` 补上当前设备号。

    为什么必须有这一步
    ------------------
    ``torch.device("cuda").index`` 是 ``None``，而 ``torch.cuda.set_device()``
    在 torch 2.11 上**拒绝**无序号设备，直接抛：

        ValueError: Expected a torch.device with a specified index or an integer,
                    but got: cuda

    要命的是 runbook 里让人照抄的就是 ``--device cuda``（单卡那条命令不带 ``:0``）。
    所以这不是边缘情况，而是**照着文档抄就会当场炸**，且炸在第一个 run 上。
    实测就是被 pilot-smoke 抓住的（多卡路径用 ``cuda:$i`` 反而没事，
    所以这个 bug 藏得住 —— 只有单卡那一条命令会踩）。

    ``device.index is None`` 时取 ``torch.cuda.current_device()``，语义上
    就是「用当前那张卡」，与用户的直觉一致。
    """
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def run_one(cfg: dict, seed: int, device: str | None = None, verbose: bool = False) -> dict:
    """跑一次训练并返回完整指标字典。"""
    cfg = deep_merge(DEFAULTS, cfg)
    t_cfg, m_cfg, d_cfg, c_cfg = (
        cfg["train"],
        cfg["model"],
        cfg["data"],
        cfg["cost"],
    )

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif str(device).startswith("cuda") and not torch.cuda.is_available():
        # ⚠️ **绝不静默回退到 CPU。** 显式要求 cuda 却拿不到，说明装的是 CPU 版
        # torch（例如 requirements.lock.txt 里的 torch==...+cpu），或者机器没有 GPU。
        # 静默回退会让一个 6 分钟的实验变成 58 小时，且完全不报错。
        raise RuntimeError(
            f"指定了 device={device!r}，但 CUDA 不可用。\n"
            f"  torch 版本: {torch.__version__}\n"
            f"  这里**故意报错而不是回退 CPU**：两者速度差约三个数量级。\n"
            f"  云端请装 CUDA 版 torch，例如：\n"
            f"    {CUDA_INSTALL_HINT}"
        )
    dev = _resolve_device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    use_amp = dev.type == "cuda"
    if verbose:
        if dev.type == "cuda":
            print(
                f"    [device] {torch.cuda.get_device_name(dev)}  "
                f"bf16 autocast 已开启  torch {torch.__version__}"
            )
        else:
            print(f"    [device] CPU（无 CUDA）torch {torch.__version__}")

    torch.manual_seed(seed)
    if use_amp:
        torch.cuda.manual_seed_all(seed)

    loaded = load_tokens(cfg)
    data, val_data = loaded.train_ids, loaded.val_ids
    token_bytes, vocab_size, corpus_path, tok_info = (
        loaded.byte_table, loaded.vocab_size, loaded.corpus_path, loaded.tokenizer_info
    )

    seq_len = d_cfg["seq_len"]
    if seq_len > m_cfg["block_size"]:
        raise ValueError(f"seq_len={seq_len} 超过 block_size={m_cfg['block_size']}")

    # 留出集在 split_by_bytes 处已固定（与 seed 无关），这里不再二次切分
    train_data = data
    val_starts = fixed_windows(len(val_data), seq_len, d_cfg["eval_windows"])
    train_starts = fixed_windows(len(train_data), seq_len, d_cfg["eval_windows"])

    gpt_cfg = GPTConfig(
        vocab_size=vocab_size,
        n_layer=m_cfg["n_layer"],
        n_head=m_cfg["n_head"],
        n_embd=m_cfg["n_embd"],
        block_size=m_cfg["block_size"],
        dropout=m_cfg["dropout"],
    )
    model = GPT(gpt_cfg).to(dev)
    params = param_breakdown(model)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=t_cfg["lr"],
        betas=(t_cfg["beta1"], t_cfg["beta2"]),
        weight_decay=t_cfg["weight_decay"],
    )

    @torch.no_grad()
    def evaluate(split: torch.Tensor, starts: list[int]):
        """在固定窗口上评测 → (累计 NLL[nat], token 数, 字节数)。"""
        model.eval()
        nll = 0.0
        n_tok = 0
        n_byte = 0
        for s in starts:
            xb = split[s : s + seq_len].unsqueeze(0).to(dev).long()
            yb = split[s + 1 : s + seq_len + 1].unsqueeze(0).to(dev).long()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, _ = model(xb)
            loss = F.cross_entropy(
                logits[0].float(), yb[0], reduction="sum"
            )
            nll += float(loss)
            n_tok += yb.numel()
            n_byte += int(token_bytes[yb[0].cpu()].sum())
        model.train()
        return nll, n_tok, n_byte

    # ---- 探针套件：**在训练开始前就建好** ----
    # 每个评测点都算一次，才能回答「相同整体 BPB 下组合性劣势是否更小」。只在末尾测，
    # 是在不同 BPB 的模型之间比组间差，而字节密度项实测占 BPE 组间差的 121–192%。
    # 探针只依赖 (语料, 窗口参数) 且已缓存，提前建几乎免费（每点约 0.3 s）。
    probe_suite = None
    probe_version = ""
    if d_cfg.get("probes", True):
        try:
            # ⚠️ 缓存键必须包含**每一个**会改变探针套件的参数。
            #    漏一个的后果不是报错，而是「配置改了、跑出来的还是旧套件」——
            #    null_reps 尤其危险：数据里只有第 0 组，而报告不会显示任何异常，
            #    于是「重复配对」这个诊断会静静地永远不可用。
            pk = (corpus_path, int(d_cfg.get("probe_window", 512)),
                  int(d_cfg.get("probe_n_per_group", 32)),
                  int(d_cfg.get("probe_null_reps", 1)),
                  int(d_cfg.get("probe_window_reps", 1)))
            if pk not in _PROBE_CACHE:
                # 大语料上 bigram_pmi 是 Python 逐字符循环，28M 字就要几十秒，
                # 18 个 run 重复算就是白烧近一小时 —— 所以必须缓存。
                _PROBE_CACHE[pk] = build_probe_sets(
                    loaded.val_text, loaded.train_text,
                    window=pk[1], n_per_group=pk[2],
                    null_reps=pk[3], window_reps=pk[4],
                )
            probe_suite = _PROBE_CACHE[pk]
            probe_version = probe_suite.version
        except ValueError as e:
            # 语料不适合做探针（如拉丁/数字占比过高）不应让整个 run 失败
            if verbose:
                print(f"    [probe] 跳过：{e}")
    # [[step, val_bpb, {gap_key: value}], ...] —— 沿途的探针轨迹
    probe_curve: list[list] = []

    model.train()
    t0 = time.time()
    best_bpb = float("inf")
    losses: list[tuple[int, float]] = []
    # train 侧同频记录：等 token 协议下各分词器覆盖的**文本量**差好几倍，epoch 高的
    # 可能靠记忆取胜。只有两条曲线并排才看得见「val 回升而 train 继续降」（见 §3.3）。
    losses_train: list[tuple[int, float]] = []
    steps = t_cfg["steps"]
    accum = max(1, int(t_cfg["grad_accum"]))

    # ---- 断点续跑：从 <run_id>.last.pt 接着跑（runtime.save_every / runtime.resume）----
    # ⚠️ `runtime` 是**顶层**段且**不进 run_id 哈希**（见 _RUN_ID_EXCLUDED_TOP_LEVEL）：
    #    进哈希的话，加一个 save_every 会让全部历史 run_id 变掉 → `existing_ids` 以为
    #    那些实验没跑过 → 整批重跑。第一版还写错过段名（`d_cfg.get("runtime")`，
    #    而 d_cfg = cfg["data"]）⇒ save_every 恒为 0，tests/test_resume.py 当场抓到。
    rt_cfg = cfg.get("runtime") or {}
    try:
        save_every = int(rt_cfg.get("save_every") or 0)
    except (TypeError, ValueError):
        save_every = 0
    do_resume = bool(rt_cfg.get("resume"))
    _ckpt_dir = CHECKPOINT_ROOT / "runs"
    _ckpt_dir.mkdir(parents=True, exist_ok=True)
    _rid = make_run_id(cfg, seed)
    last_path = _ckpt_dir / f"{_rid}.last.pt"
    #: ⚠️ `best.pt`：防「尖峰正好落在保存点上」。2026-10-11 实测 XL 在 step 128000
    #: 出现瞬时损失尖峰（train_bpb 1.08 → 3.00，下一个 eval 就回到 1.11），而 128000
    #: 正是 `save_every` 的保存点 ⇒ `last.pt` 被覆盖、126000 的健康权重再也拿不回来。
    #: 只存权重不存优化器（4.0 G → 约 1.4 G），格式同收尾产物 `{rid}.pt`，可直接当
    #: `--init`。详见 docs/engineering-traps.md「瞬时尖峰覆盖保存点」一节。
    best_path = _ckpt_dir / f"{_rid}.best.pt"

    def _model_artifact(step_no: int, bpb: float, val_step: int = -1) -> dict:
        """与收尾产物同格式的**纯权重**快照（无 opt / rng ⇒ 不能续跑，只能回滚）。"""
        return {
            "model": model.state_dict(),
            "config": {
                "vocab_size": int(vocab_size),
                "n_layer": int(m_cfg["n_layer"]),
                "n_head": int(m_cfg["n_head"]),
                "n_embd": int(m_cfg["n_embd"]),
                "block_size": int(m_cfg["block_size"]),
                "dropout": float(m_cfg["dropout"]),
            },
            "meta": {
                "run_id": _rid,
                "variant": cfg.get("_variant", "unnamed"),
                "seed": int(seed),
                "tokenizer_spec": str(d_cfg["tokenizer"]),
                "tokenizer_name": str(tok_info.get("name", "")),
                "vocab_pad": int(vocab_size),
                "corpus": str(d_cfg.get("corpus", "")),
                "step": int(step_no),
                "val_bpb": float(bpb),
                #: ⚠️ **验证是在哪一步做的**。缺了这个字段，`val_bpb` 就是个孤立的分数，
                #: 读者会默认它属于 `step` —— 而两者经常不是同一步（见续跑快照那段）。
                "val_step": int(val_step),
                "kind": "best-snapshot",
            },
        }

    def _save_best(step_no: int, bpb: float, why: str, val_step: int = -1) -> None:
        #: 复用 `save_resume` 的**原子写**（tmp + rename）—— 尖峰/强杀随时可能发生，
        #: 存一个「看起来能用但其实是半截」的 best 比没有更糟。
        save_resume(best_path, _model_artifact(step_no, bpb, val_step))
        print(f"    [best] step {step_no}  val_bpb {bpb:.6f}"
              f"{'' if val_step < 0 else f'（测于 step {val_step}）'}  ({why}) → "
              f"{best_path.name} ({best_path.stat().st_size / 1e6:.0f} MB)", flush=True)

    start_step, wall_before = 0, 0.0
    if do_resume and last_path.is_file():
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        opt.load_state_dict(st["opt"])
        start_step = int(st.get("step") or 0)
        wall_before = float(st.get("wall_s") or 0.0)
        losses = [tuple(x) for x in (st.get("losses") or [])]
        losses_train = [tuple(x) for x in (st.get("losses_train") or [])]
        probe_curve = list(st.get("probe_curve") or [])
        best_bpb = float(st.get("best_bpb", float("inf")))
        got_rng = _restore_rng(st.get("rng") or {}, use_amp)
        print(f"    [resume] 从 {last_path.name} 的 step {start_step}/{steps} 接着跑"
              f"（前面已用 {wall_before / 3600:.2f} 卡时；RNG {'已恢复' if got_rng else '缺字段，退回种子重来'}）",
              flush=True)
    elif do_resume:
        print(f"    [resume] 没有 {last_path.name}，从头开始", flush=True)

    #: ★ 还没有 best 副本时，**续跑的第一时间先存一份「手上确实有的最好副本」**。
    #:   理由：记录里的 `best_bpb`（如 1.0631）对应的那份权重**已经不存在了**
    #:   （被尖峰覆盖过）。若非要等下一次刷新记录才存，那么在「最需要副本」的
    #:   这段时间里依然没有副本 —— 而尖峰正是随时可能再来的东西。
    #:   ⚠️ meta 里如实写它的 step 与 val_bpb，**不冒充历史最优**。
    if do_resume and last_path.is_file() and not best_path.is_file():
        #: ⚠️ `losses[-1]` 是**上一次验证**的记录，它的 step 通常小于 `start_step`：
        #:    验证每 2000 步一次、存档每 `save_every` 步一次，两者不同频。2026-10-11
        #:    实测 step 130000 存档时最近一次验证是 step 128000（尖峰，val_bpb 2.9905）
        #:    ⇒ 健康权重被标成 `val_bpb 2.99`，所以要另写 `val_step`。
        #:    详见 docs/engineering-traps.md「losses[-1] 是上次验证」一节。
        _last_val_step = int(losses[-1][0]) if losses else -1
        _last_bpb = float(losses[-1][1]) if losses else float("nan")
        _save_best(start_step, _last_bpb,
                   "续跑时还没有 best 副本，先存当前这把"
                   + ("" if _last_val_step < 0 else
                      f"；注意这份 val_bpb 是 step {_last_val_step} 测的，"
                      f"不是 step {start_step} 的"),
                   val_step=_last_val_step)

    for step in range(start_step, steps):
        lr = lr_at(step, t_cfg["lr"], t_cfg["warmup_steps"], steps, t_cfg["min_lr_ratio"])
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            xb, yb = get_batch(train_data, t_cfg["batch"], seq_len, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, _ = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
            (loss / accum).backward()
        if t_cfg["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
        opt.step()

        # 周期性落盘：被强杀/A800 余额关机时最多丢 save_every 步。
        # 落盘内容足够「逐位接上」：model + opt + step + RNG（见 save_resume 的说明）。
        if save_every and (step + 1) % save_every == 0:
            save_resume(last_path, {
                "version": RESUME_VERSION,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "step": step + 1,
                "rng": _rng_state(use_amp),
                "wall_s": wall_before + (time.time() - t0),
                "losses": losses, "losses_train": losses_train,
                "probe_curve": probe_curve, "best_bpb": best_bpb,
                "run_id": _rid,
                "config": {"vocab_size": int(vocab_size), "n_layer": int(m_cfg["n_layer"]),
                           "n_head": int(m_cfg["n_head"]), "n_embd": int(m_cfg["n_embd"]),
                           "block_size": int(m_cfg["block_size"]),
                           "dropout": float(m_cfg["dropout"])},
            })
            print(f"    [ckpt] step {step + 1} → {last_path.name} "
                  f"({last_path.stat().st_size / 1e6:.0f} MB)", flush=True)

        if t_cfg["eval_every"] and ((step + 1) % t_cfg["eval_every"] == 0 or step + 1 == steps):
            vn, vt, vb = evaluate(val_data, val_starts)
            b = bits_per_byte(vn, vb)
            losses.append((step + 1, b))
            #: ★ 刷新记录 → 立刻存一份**纯权重**快照。必须先判 `b < best_bpb` 再更新它：
            #:   原来的 `best_bpb = min(best_bpb, b)` 一步就把「是不是新纪录」丢了。
            if b < best_bpb:
                best_bpb = b
                _save_best(step + 1, b, "刷新 val_bpb 记录")
            # train 侧评测与 val 同规模（同窗口数），开销相对整段训练可忽略
            if t_cfg.get("eval_train", True):
                trn, trt, trb = evaluate(train_data, train_starts)
                losses_train.append((step + 1, bits_per_byte(trn, trb)))
            # ---- 沿途探针：这才是「匹配 BPB 比较」的原料 ----（见上方 probe_suite）
            if probe_suite is not None:
                try:
                    pb_i = evaluate_probes(
                        model, loaded.bundle, probe_suite, token_bytes,
                        m_cfg["block_size"], dev,
                    )
                    probe_curve.append([step + 1, b, probe_gaps(pb_i)])
                except ValueError:
                    pass
            if verbose:
                gap = (
                    f"  train_bpb {losses_train[-1][1]:.4f}  "
                    f"差 {b - losses_train[-1][1]:+.4f}"
                    if losses_train
                    else ""
                )
                print(
                    f"    step {step + 1:>6}/{steps}  lr {lr:.2e}  "
                    f"val_nll {mean_nll_per_token(vn, vt):.4f}  val_bpb {b:.4f}{gap}"
                )

    wall = wall_before + (time.time() - t0)
    vn, vt, vb = evaluate(val_data, val_starts)
    tn, tt, tb = evaluate(train_data, train_starts)

    # ---- 探针评测：这是「两个排序是否不一致」的检验载体 ----
    # 探针由语料机械导出，不含分词器信息 ⇒ 不可能挑数据。循环内每点都算过
    # ⚠️ 末次评测点就是 steps（`(step+1) % eval_every == 0`），不必再前向一遍。
    probe_bpb: dict = {}
    gaps: dict = {}
    if probe_curve:
        last_step, last_bpb, last_gaps = probe_curve[-1]
        # 组间差先由轨迹托底 —— 即使下面重算失败，分析要的那个量也不会丢
        gaps = dict(last_gaps)
        try:
            # 末值仍需完整的各组 BPB（轨迹里只留了组间差）：分析里的「字节密度」
            # 要用 n_tokens/n_bytes，它们不随训练变化，取一次即可。
            probe_bpb = evaluate_probes(
                model, loaded.bundle, probe_suite, token_bytes,
                m_cfg["block_size"], dev,
            )
            recomputed = probe_gaps(probe_bpb)
            # 一致性自检：轨迹末点与这里重算的必须是同一个数。
            # ⚠️ `vb` 是**字节数**不是 BPB。第一版写成 `abs(last_bpb - vb)`，被这条
            #    自检当场抓出来（6.0548 vs 1172）。
            final_bpb = bits_per_byte(vn, vb)
            if last_step != steps or abs(last_bpb - final_bpb) > 1e-6:
                raise AssertionError(
                    f"probe_curve 末点与最终评测不一致："
                    f"step={last_step} vs {steps}，"
                    f"val_bpb={last_bpb} vs {final_bpb}"
                )
            for k, v in recomputed.items():
                if k in last_gaps and abs(v - last_gaps[k]) > 1e-4:
                    raise AssertionError(
                        f"探针组间差自我不一致：{k} 轨迹末点 {last_gaps[k]} "
                        f"vs 重算 {v}"
                    )
            gaps = recomputed
        except ValueError as e:
            # 语料不适合做探针（如拉丁/数字占比过高）不应让整个 run 失败
            if verbose:
                print(f"    [probe] 末次重算失败，组间差取轨迹末点：{e}")

    # ---- 可选：保存 checkpoint ----
    # ⚠️ 早先什么都不存，于是没法回答「不同分词器写出来的东西有什么不同」——而定性
    #    例子是「字符组合能力」这个主张最直接的证据，比探针上的 BPB 差值直观。
    # 默认只存指定 seed：L 档每个约 440 MB，6 变体 × 3 seed 全存是 8 GB。
    ckpt_rel = None
    want_seeds = d_cfg.get("save_checkpoint_seeds") or []
    try:
        want_seeds = [int(s) for s in want_seeds]
    except (TypeError, ValueError):
        want_seeds = []
    if int(seed) in want_seeds:
        # ⚠️ checkpoint 根目录是**独立常量**，不要就地写 `PROJECT / "checkpoints"`。
        #    测试要把产物重定向到临时目录，若直接 monkeypatch PROJECT，
        #    会连**语料路径解析**一起改掉（`load_corpus` 也用 PROJECT），
        #    于是测试会因为找不到语料而失败 —— 症状与 checkpoint 毫无关系，
        #    排查起来会绕远路。本仓库踩过这个（tests/test_checkpoint.py）。
        ckpt_dir = CHECKPOINT_ROOT / "runs"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        rid = make_run_id(cfg, seed)
        ckpt_path = ckpt_dir / f"{rid}.pt"
        torch.save({
            "model": model.state_dict(),
            "config": {
                "vocab_size": int(vocab_size),
                "n_layer": int(m_cfg["n_layer"]),
                "n_head": int(m_cfg["n_head"]),
                "n_embd": int(m_cfg["n_embd"]),
                "block_size": int(m_cfg["block_size"]),
                "dropout": float(m_cfg["dropout"]),
            },
            # ⚠️ 生成时要重建分词器，而这两个字段不是一回事：
            #    tokenizer_spec（"bpe-16000"）给 build_from_spec；
            #    tokenizer_name（"char-pad32000"，补齐后的产物名）只用于显示。
            #    早先只存 name ⇒ parse_spec 抛「无法解析 tokenizer 描述」。
            "meta": {
                "run_id": rid,
                "variant": cfg.get("_variant", "unnamed"),
                "seed": int(seed),
                "tokenizer_spec": str(d_cfg["tokenizer"]),
                "tokenizer_name": str(tok_info.get("name", "")),
                "vocab_pad": int(d_cfg["vocab_pad"]) if d_cfg.get("vocab_pad") else 0,
                "corpus": str(corpus_path),
                "corpus_version": corpus_version_of(corpus_path),
                "val_bpb": bits_per_byte(vn, vb),
            },
        }, ckpt_path)
        ckpt_rel = str(ckpt_path)
        if verbose:
            print(f"    [ckpt] {ckpt_path.name}  "
                  f"{ckpt_path.stat().st_size / 1e6:.0f} MB")

    tokens_seen = steps * t_cfg["batch"] * accum * seq_len
    fl = train_flops(
        params.non_embedding,
        tokens_seen,
        m_cfg["n_layer"],
        m_cfg["n_embd"],
        m_cfg["block_size"],
        # ⚠️ 必须传 vocab_size：输出投影（d→V）每 token 6·V·d，按非嵌入参数算的
        #    6ND 不含它。漏掉会**按词表大小系统性低估算力**（L 档 V=32000 时约
        #    23%），于是记录下来的 gpu_hours / cost_cny 与实际不符 ——
        #    而这两个数会进论文的算力表。
        #    用 model_vocab_size：补齐过词表时它才是真正的模型侧词表。
        vocab_size=vocab_size,
    )
    gh = gpu_hours(fl, c_cfg["assumed_tflops"])

    # ---- 差异过拟合诊断 ----
    # 1) 最终的 train/val 差：正数且越大，说明模型越在记忆训练集。
    # 2) val 是否已回升：末点明显高于历史最优即说明训练后期在验证集上变差。
    #    各分词器这个量若差异很大，则「BPB 排序」里混进了过拟合，必须披露。
    final_train_bpb = bits_per_byte(tn, tb)
    final_val_bpb = bits_per_byte(vn, vb)
    val_bpb_rising = bool(
        best_bpb < float("inf") and final_val_bpb > best_bpb + 1e-4
    )

    return {
        "run_id": make_run_id(cfg, seed),
        "variant": cfg.get("_variant", "unnamed"),
        "seed": seed,
        "device": str(dev),
        "corpus": corpus_path,
        # 语料的**内容**版本。`corpus` 只是个路径，重建后同名不同内容，
        # 而 run_id 只看路径 —— 见 corpus_version_of 的说明。
        "corpus_version": corpus_version_of(corpus_path),
        # 保存下来的 checkpoint 路径（未保存时为 None）。生成定性例子要用它。
        "checkpoint": ckpt_rel,
        "corpus_tokens": int(train_data.numel() + val_data.numel()),
        "vocab_size": vocab_size,
        "tokenizer": tok_info,
        "params": params.as_dict(),
        "tokens_seen": tokens_seen,
        "flops": fl,
        "gpu_hours_est": gh,
        "cost_cny_est": cost_cny(gh, c_cfg["price_per_gpu_hour"]),
        "train_nll": mean_nll_per_token(tn, tt),
        "train_bpb": bits_per_byte(tn, tb),
        "val_nll": mean_nll_per_token(vn, vt),
        "val_bpb": bits_per_byte(vn, vb),
        "val_ppl": ppl_from_mean_nll(mean_nll_per_token(vn, vt)),
        "probe_version": probe_version,
        "probe_bpb": probe_bpb,
        "probe_gaps": gaps,
        # 沿途探针轨迹 [[step, val_bpb, {gap_key: value}], ...]：有了它才能做
        # 「匹配整体 BPB 的比较」（见 pilot_analysis.py 的「字节密度混淆」一节）。
        "probe_curve": probe_curve,
        "best_val_bpb": best_bpb,
        "curve": losses,
        # train 侧同频曲线 + 两个过拟合标量：供 aggregate 判断「BPB 排序是否被
        # 差异过拟合污染」（见本文件 losses_train 处的说明）。
        "curve_train": losses_train,
        "overfit_gap": final_val_bpb - final_train_bpb,
        "val_bpb_rising": val_bpb_rising,
        "wall_s": wall,
        "tokens_per_s": tokens_seen / wall if wall > 0 else 0.0,
        "config": cfg,
    }
