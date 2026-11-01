"""research/position_loss.py — 位置 loss 尺子：模型究竟有没有在用上下文。

为什么要有这把尺子
------------------
BPB / NLL 都是**平均**量：一个只学到字频的模型和一个真在用上下文的模型可以落在
同一个 BPB 上。2026-08-22 那个 stage-0 玩具就是活例 —— 它的 NLL 6.45 与字符
unigram 6.452 几乎相等，而单看 PPL 122 是看不出来的。位置 loss 把它们分开：
因果模型在第 i 位只看得到前 i+1 个 token，所以**真在用上下文，后段就一定比前段
容易**；拉不开（增益 ≈ 0）就说明它没有在用。

口径（写死；改口径等于换一把尺子）
----------------------------------
- 窗口：val token 流**头部**的连续切片，``n_windows`` 个**不重叠**窗口，每个长
  ``block_size``，起点 ``k * block_size`` —— 与 seed、与随机采样无关。
- ``front8`` = 位置 0–7 的逐位置平均 loss；``back64`` = 最后 64 位的。
- **上下文增益 = back64 − front8**（nat）。**负 = 后段更容易 = 用了上下文。**
- 误差棒走**配对**口径：先按窗口算 ``gain_w``，再报 ``mean ± std/sqrt(n)``。
- 同一批窗口上跑 uniform / unigram / bigram / trigram 基线（只看上文）。

⚠️ 位置 0 的模型只有 **1** 个 token 的上文，而 bigram 也恰好只有 1 个 —— 所以
bigram 曲线在位置 0 与其他位置同水平，**基线本身没有位置增益**。基线给的是
**绝对水平**的参照系，不是形状参照系。

⚠️ 精度：只在 A800（sm_80）上跑，amp 写进产物。跨机 bf16 不可比（同权重同输入，
5090 的 bf16 偏离自己 fp32 达 +1.90%，A800 只 0.17%，折成 BPB +0.0231）。

用法::
    python -m research.position_loss --all-l --toy --amp bf16 \\
        --out research/results/position-loss.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from models.gpt import GPT, GPTConfig  # noqa: E402
from research.bpb import bits_per_byte, ppl_from_mean_nll  # noqa: E402
from research.sample import load_checkpoint, resolve_tokenizer  # noqa: E402

#: 锁定口径：前 8 位 vs 后 64 位。与外部诊断（2026-10-05）用的位置段一致。
FRONT = 8
BACK = 64
#: 默认窗口数；小语料（玩具的 val 只有约 1.1e4 token）会被实际可用数截断。
DEFAULT_WINDOWS = 1024
#: 基线：平滑强度的搜索网格（在计数前缀末尾的留出片上选，见 tune_smoothing）。
ALPHA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
#: unigram 的加性平滑强度，固定为 Laplace 的 1（未见字的代价见产物 oov_targets）。
NGRAM_BETA = 1.0
#: 留出片长度上限；n-gram 的 α 在这个片上选，不碰 val。
DEV_TOKENS = 1_000_000
#: n-gram 计数取自 train 流的**头部**这么多 token。8.2e8 全量跑一遍要十几分钟，
#: 而 6.4e7 个 token 对 bigram/trigram 的估计已经收敛（调 α 也在同一前缀上做）。
COUNT_CAP = 64_000_000
#: 报表用的位置分带。block_size=128 的玩具只会用到前 4 带。
BANDS = ((0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256),
         (256, 512), (512, 1024))


# ---------------------------------------------------------------- 数据与窗口
def tokenized_dir(corpus_root: pathlib.Path, version: str, name: str,
                  pad: int = 0) -> pathlib.Path:
    """定位某分词器的磁盘产物目录。

    ⚠️ 目录名未必等于 ``meta.tokenizer_name``：``bpe-32000`` 的自然词表恰好等于
    补齐目标，旧产物没有 ``-pad32000`` 后缀。两边都试，只信实有目录。
    """
    base = corpus_root / f"tokenized-{version}"
    for cand in ([name, f"{name}-pad{pad}"] if pad else [name]):
        d = base / cand
        if d.is_dir():
            return d
    raise FileNotFoundError(
        f"找不到 {name!r} 的 tokenize 产物（试过 {base}/{{{name}, {name}-pad{pad}}}）"
    )


def load_split_ids(d: pathlib.Path, split: str, cap: int | None = None) -> np.ndarray:
    """读取某切分的 ``uint16`` 分片（按文件名序拼接），返回 int64 流。

    ``cap`` 只读前这么多 token。byte 臂的 train 流有 8.2e8 个 token，全量转 int64
    就是 6.6 GB，而 n-gram 计数只取头部 6.4e7 个 —— 所以按需截断。
    """
    parts = sorted(d.glob(f"{split}-*.uint16.bin"))
    if not parts:
        raise FileNotFoundError(f"{d} 下没有 {split}-*.uint16.bin")
    out: list[np.ndarray] = []
    got = 0
    for p in parts:
        n = int(p.stat().st_size // 2)
        if cap is not None:
            n = min(n, cap - got)
        if n <= 0:
            break
        out.append(np.fromfile(p, dtype="<u2", count=n).astype(np.int64))
        got += n
    return np.concatenate(out)


def window_starts(n_tokens: int, block_size: int, n_windows: int) -> list[int]:
    """不重叠窗口起点：``0, block_size, 2*block_size, ...``（确定性、无采样）。

    非重叠是刻意的：重叠窗口会让相邻位置共享同一批文本，误差棒会假性变小。
    """
    usable = (n_tokens - 1) // block_size
    n = min(int(n_windows), int(usable))
    if n < 2:
        raise ValueError(f"可用窗口只有 {n} 个（n_tokens={n_tokens}, "
                         f"block_size={block_size}）—— 位置 loss 无从谈起")
    return [k * block_size for k in range(n)]


# ------------------------------------------------------------------ 模型侧
@torch.no_grad()
def per_position_model(model: GPT, ids: np.ndarray, starts: list[int],
                       device: torch.device, use_amp: bool, batch: int = 8,
                       byte_table: torch.Tensor | None = None) -> dict:
    """固定窗口上的逐位置 NLL（teacher forcing），以及逐窗口的前后段差。

    Returns:
        ``{per_position, gains, nll, n_tokens, n_bytes}``；``per_position[i]`` 是
        「给定前 i+1 个 token 预测第 i+1 个」的平均 NLL。
    """
    T = model.config.block_size
    pos_sum = np.zeros(T, dtype=np.float64)
    gains = np.empty(len(starts), dtype=np.float64)
    means = np.empty(len(starts), dtype=np.float64)
    nll = 0.0
    n_tok = 0
    n_byte = 0
    tensor = torch.from_numpy(ids)

    for b0 in range(0, len(starts), batch):
        ss = starts[b0:b0 + batch]
        x = torch.stack([tensor[s:s + T] for s in ss]).to(device)
        y = torch.stack([tensor[s + 1:s + 1 + T] for s in ss]).to(device)
        # 逐样本算 loss：logits 是 (B, T, 32000)，整个 batch 一起 .float() 会
        # 多占约 1 GB（B=8/T=1024/V=32000），逐样本峰值只有 1/8。
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, _ = model(x)
        for i in range(x.size(0)):
            li = F.cross_entropy(logits[i].float(), y[i], reduction="none").double()
            li_np = li.cpu().numpy()
            pos_sum += li_np
            gains[b0 + i] = li_np[T - BACK:].mean() - li_np[:FRONT].mean()
            means[b0 + i] = li_np.mean()
            nll += float(li_np.sum())
            n_tok += T
            if byte_table is not None:
                n_byte += int(byte_table[y[i].cpu()].sum())

    return {
        "per_position": pos_sum / len(starts),
        "gains": gains, "window_means": means,
        "nll": nll, "n_tokens": n_tok, "n_bytes": n_byte,
    }


@torch.no_grad()
def repo_convention_stats(model: GPT, ids: np.ndarray, block_size: int,
                          device: torch.device, use_amp: bool,
                          byte_table: torch.Tensor | None,
                          counts: tuple[int, ...] = (16, 64, 1024)) -> dict:
    """按仓库**既有口径**（``research.runner.fixed_windows``：跨整段 val 均匀铺开）算 NLL/BPB。

    ⚠️ 为什么必须并报：同一份权重在两套窗口口径下给出的 BPB 可以差 0.03 以上，
    而论文要争的最小 Δ 只有 0.0019（``pilot-l.jsonl`` 的 bpe-16000 vs bpe-32000）。
    L 档 char seed0 的记账值是 **64 窗口的 1.4273**，后训练面板的 base 行是
    **16 窗口的 1.4099** —— 两个数都不是「权重不同」，是同一权重换了一把尺子。
    所以任何 BPB 不写口径就不能进表。
    """
    from research.runner import fixed_windows

    out: dict = {}
    for n in counts:
        starts = fixed_windows(int(ids.size), block_size, n)
        nll = 0.0
        n_tok = 0
        n_byte = 0
        tensor = torch.from_numpy(ids)
        for s in starts:
            xb = tensor[s:s + block_size].unsqueeze(0).to(device)
            yb = tensor[s + 1:s + 1 + block_size].unsqueeze(0).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, _ = model(xb)
            nll += float(F.cross_entropy(logits[0].float(), yb[0], reduction="sum"))
            n_tok += int(yb.numel())
            if byte_table is not None:
                n_byte += int(byte_table[yb[0].cpu()].sum())
        key = f"repo{n}"
        out[f"{key}_nll"] = round(nll / n_tok, 6)
        out[f"{key}_ppl"] = round(ppl_from_mean_nll(nll / n_tok), 4)
        if n_byte:
            out[f"{key}_bpb"] = round(bits_per_byte(nll, n_byte), 6)
    return out


@torch.no_grad()
def panel_convention_stats(model: GPT, ids: np.ndarray, block_size: int,
                           device: torch.device, use_amp: bool,
                           byte_table: torch.Tensor | None,
                           n_win: int = 16) -> dict:
    """复刻**后训练面板**的 BPB 口径：16 个窗口，起点 ``(len(val) // 16) * w``。

    ⚠️ 这**不是** ``fixed_windows``：后者按 ``round(i*span/(n-1))`` 铺开、最后一窗贴到
    val 末尾；面板的步长是整除，最后一窗落在 ``len - len//16`` 处。两套「16 窗口」
    因此不是同一个集合 —— 这就是 ``paper/tables.md`` Table 17 的 base 行
    ``1.4099`` 与 ``pilot-l.jsonl`` 的 ``1.4273`` 之间那 0.0156 BPB 的出处。
    出处：``research/posttrain.py:441-451``。
    """
    data = np.asarray(ids, dtype=np.int64)
    seq = min(1024, block_size)
    n = max(1, min(n_win, data.size // max(1, seq)))
    nll = 0.0
    n_byte = 0
    for w in range(n):
        s = (data.size // n) * w
        xb = torch.from_numpy(data[s:s + seq]).unsqueeze(0).to(device)
        yb = torch.from_numpy(data[s + 1:s + 1 + seq]).unsqueeze(0).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, _ = model(xb)
        nll += float(F.cross_entropy(logits[0].float(), yb[0], reduction="sum"))
        if byte_table is not None:
            n_byte += int(byte_table[yb[0].cpu()].sum())
    out = {"panel16_windows": n}
    if n_byte:
        out["panel16_bpb"] = round(bits_per_byte(nll, n_byte), 6)
    return out


@torch.no_grad()
def perturbation_probe(model: GPT, ids: np.ndarray, starts: list[int],
                       device: torch.device, use_amp: bool,
                       n_probe: int = 8) -> dict:
    """改**第 0 个** token，量最后一位 logits 的最大绝对变化。

    这是位置 loss 之外的独立一把尺子：因果注意力允许最后一位看到第 0 位，
    所以只要模型真在读它，改动**必然**传播过去。实测 0.00000 = 最后一位
    对第一个 token 完全不敏感 —— 不是「权重小」，是没连上。
    """
    T = model.config.block_size
    tensor = torch.from_numpy(ids)
    deltas = []
    for s in starts[:n_probe]:
        x = tensor[s:s + T].unsqueeze(0).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            ref, _ = model(x)
        x2 = x.clone()
        x2[0, 0] = (x[0, 0] + 1) % model.config.vocab_size
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            alt, _ = model(x2)
        d = (alt[0, -1].float() - ref[0, -1].float()).abs()
        deltas.append({"max_abs_logit_delta": float(d.max()),
                       "mean_abs_logit_delta": float(d.mean())})
    return {
        "n_probe": len(deltas),
        "max_abs_logit_delta": max(d["max_abs_logit_delta"] for d in deltas),
        "median_abs_logit_delta": float(np.median(
            [d["max_abs_logit_delta"] for d in deltas])),
        "per_window": deltas,
    }


# ------------------------------------------------------------------ 基线侧
def _lookup(uq: np.ndarray, cnt: np.ndarray, q: np.ndarray) -> np.ndarray:
    """有序键 + 计数 → 查询计数（未命中 = 0）。"""
    if uq.size == 0:
        return np.zeros(q.shape, dtype=np.float64)
    idx = np.clip(np.searchsorted(uq, q), 0, uq.size - 1)
    return np.where(uq[idx] == q, cnt[idx], 0).astype(np.float64)


def build_counts(seq: np.ndarray, vocab_size: int) -> dict:
    """uni / bi / tri 计数表（``seq`` 已经是**计数用**的前缀）。

    三个阶必须共用同一个前缀，否则 ``c(x)`` 与 ``c(x,y)`` 不同源、条件概率不归一。
    """
    uni = np.bincount(seq, minlength=vocab_size).astype(np.float64)
    bi_uq, bi_cnt = np.unique(seq[:-1] * vocab_size + seq[1:], return_counts=True)
    tri_uq, tri_cnt = np.unique(
        (seq[:-2] * vocab_size + seq[1:-1]) * vocab_size + seq[2:],
        return_counts=True)
    return {"n": int(seq.size), "uni": uni,
            "bi": (bi_uq, bi_cnt.astype(np.float64)),
            "tri": (tri_uq, tri_cnt.astype(np.float64))}


def _p_uni(counts: dict, vocab_size: int, beta: float) -> np.ndarray:
    """加性平滑的 unigram。``beta`` 固定为 1（Laplace）—— 它决定「未见字」的代价，
    而未见字的比例直接写进产物的 ``oov_targets``，读者能自己判断这一项多大。"""
    return (counts["uni"] + beta) / (counts["uni"].sum() + beta * vocab_size)


def _seq_losses(counts: dict, p_uni: np.ndarray, seq: np.ndarray, vocab_size: int,
                alpha_bi: float, alpha_tri: float):
    """连续流上的 uni/bi/tri 逐 token NLL（第 i 位只用前 i 个 token）。"""
    x, y = seq[:-1], seq[1:]
    loss_u = -np.log(p_uni[y])
    p_bi = ((_lookup(*counts["bi"], x * vocab_size + y) + alpha_bi * p_uni[y])
            / (counts["uni"][x] + alpha_bi))
    loss_b = -np.log(p_bi)
    a, b, y2 = seq[:-2], seq[1:-1], seq[2:]
    c_ab = _lookup(*counts["bi"], a * vocab_size + b)
    p_bi2 = (c_ab + alpha_bi * p_uni[y2]) / (counts["uni"][b] + alpha_bi)
    p_tri = ((_lookup(*counts["tri"], (a * vocab_size + b) * vocab_size + y2)
              + alpha_tri * p_bi2) / (c_ab + alpha_tri))
    return loss_u, loss_b, -np.log(p_tri)


def tune_smoothing(counts: dict, dev: np.ndarray, vocab_size: int) -> dict:
    """在留出片上网格搜 α_bi / α_tri —— 平滑强度不许手工拍。

    ⚠️ 拍了会得到反直觉的假象：玩具（V=1899，计数 9e4 token）用 α=1 时
    trigram 4.9035 **差于** bigram 4.7662。「更长的上下文反而更差」是 Dirichlet
    在稀疏三阶上把单个观测抬到 p≈0.5 造成的，不是 n-gram 的性质。
    """
    dev = np.asarray(dev, dtype=np.int64)
    p_uni = _p_uni(counts, vocab_size, NGRAM_BETA)
    best = {"alpha_bi": ALPHA_GRID[0], "alpha_tri": ALPHA_GRID[0]}
    loss_b, loss_t = None, None
    for a_bi in ALPHA_GRID:
        _, lb, lt = _seq_losses(counts, p_uni, dev, vocab_size, a_bi, 1.0)
        if loss_b is None or lb.mean() < loss_b.mean():
            best["alpha_bi"], loss_b, loss_t = a_bi, lb, lt
    for a_tri in ALPHA_GRID:
        lt = _seq_losses(counts, p_uni, dev, vocab_size, best["alpha_bi"], a_tri)[2]
        if lt.mean() < loss_t.mean():
            best["alpha_tri"], loss_t = a_tri, lt
    best["dev_nll"] = {"bigram": round(float(loss_b.mean()), 6),
                       "trigram": round(float(loss_t.mean()), 6)}
    return best


def ngram_per_position(counts: dict, p_uni: np.ndarray, x: np.ndarray, y: np.ndarray,
                       vocab_size: int, alpha_bi: float, alpha_tri: float):
    """在**同一批窗口**上算 uni/bi/tri 的逐位置 NLL（只看上文）。

    递推式 Dirichlet 平滑：``p_3(y|a,b) = (c_aby + α·p_2(y|b)) / (c_ab + α)``。
    位置 0 只有 1 个上文 ⇒ 三阶退化成二阶（「只看上文」的必然结果，不是补丁）。

    Returns:
        ``({阶: 逐位置均值}, {阶: 逐窗口前后段差})`` —— 后者用来给基线报误差棒，
        否则「基线是平的」这句话没有可检验的量。
    """
    loss_u = -np.log(p_uni[y])
    p_bi = ((_lookup(*counts["bi"], x * vocab_size + y) + alpha_bi * p_uni[y])
            / (counts["uni"][x] + alpha_bi))
    loss_b = -np.log(p_bi)
    a = np.concatenate([x[:, :1], x[:, :-1]], axis=1)
    c_ab = _lookup(*counts["bi"], a * vocab_size + x)
    p_bi2 = (c_ab + alpha_bi * p_uni[y]) / (counts["uni"][x] + alpha_bi)
    p_tri = ((_lookup(*counts["tri"], (a * vocab_size + x) * vocab_size + y)
              + alpha_tri * p_bi2) / (c_ab + alpha_tri))
    loss_t = -np.log(p_tri)
    loss_t[:, 0] = loss_b[:, 0]
    matrices = {"unigram": loss_u, "bigram": loss_b, "trigram": loss_t}
    curves = {k: v.mean(axis=0) for k, v in matrices.items()}
    gains = {k: v[:, -BACK:].mean(axis=1) - v[:, :FRONT].mean(axis=1)
             for k, v in matrices.items()}
    means = {k: v.mean(axis=1) for k, v in matrices.items()}
    return curves, gains, means


def ngram_curves(train_ids: np.ndarray, val_x: np.ndarray, val_y: np.ndarray,
                 vocab_size: int, cap: int = COUNT_CAP) -> dict:
    """建计数 + 在留出片上定 α + 在同一批 val 窗口上算基线曲线。

    α 在**计数前缀末尾**的留出片上选（out-of-sample），最终计数表用**全部**前缀
    重建 —— 否则玩具要切掉 1e4/1e5 = 10% 的计数，unigram 水平被无端抬高 0.09 nat
    （实测 6.4399 → 6.5322，OOV val 目标 37 → 99）。
    """
    seq = np.asarray(train_ids[:cap], dtype=np.int64)
    dev_n = max(1024, min(DEV_TOKENS, seq.size // 10))
    dev_counts = build_counts(seq[:-dev_n], vocab_size)
    smooth = tune_smoothing(dev_counts, seq[-dev_n:], vocab_size)

    counts = build_counts(seq, vocab_size)
    p_uni = _p_uni(counts, vocab_size, NGRAM_BETA)
    curves, gains, means = ngram_per_position(
        counts, p_uni, val_x, val_y, vocab_size,
        smooth["alpha_bi"], smooth["alpha_tri"])
    targets = counts["uni"][val_y]
    out = {"n_count_tokens": counts["n"], "n_dev_tokens": int(dev_n),
           "train_tokens_available": int(np.size(train_ids)), "smoothing": smooth,
           "oov_targets": int((targets == 0).sum()),
           "oov_fraction": round(float((targets == 0).mean()), 8),
           "unigram_beta": NGRAM_BETA}
    out.update(curves)
    out["gains"] = {
        k: {"context_gain": round(float(g.mean()), 6),
            "se_paired": round(float(g.std(ddof=1) / math.sqrt(g.size)), 6)}
        for k, g in gains.items()}
    out["block_levels"] = {k: block_levels(m) for k, m in means.items()}
    return out


def ngram_windows(ids: np.ndarray, starts: list[int], block_size: int):
    """把窗口取成 (n_windows, T) 的 x / y（``y`` 是 x 右移一位）。"""
    tensor = torch.from_numpy(ids)
    x = torch.stack([tensor[s:s + block_size] for s in starts]).numpy()
    y = torch.stack([tensor[s + 1:s + 1 + block_size] for s in starts]).numpy()
    return x, y


# ------------------------------------------------------------------ 摘要
def band_means(per_position: np.ndarray) -> dict:
    out = {}
    for lo, hi in BANDS:
        if lo >= len(per_position):
            break
        hi = min(hi, len(per_position))
        out[f"{lo}-{hi - 1}"] = round(float(per_position[lo:hi].mean()), 6)
    return out


def block_levels(window_means: np.ndarray, block: int = 128) -> list[float]:
    """把逐窗口均值按 128 个窗口一块切开 → 看清**水平**沿 val 前缀漂移多少。

    ⚠️ 为什么要报这个：固定前缀口径下，整段均值是个点估计，而它的含义完全取决于
    「前缀有多长」。实测 char 变体上前 128 个窗口的 unigram 是 6.6288、前 1024 个
    是 6.7395（差 0.11 nat，远大于配对 SE 0.03）。所以水平不能读到小数第 4 位。
    """
    wm = np.asarray(window_means, dtype=np.float64)
    if wm.size < block * 2:
        return [round(float(wm.mean()), 6)]
    return [round(float(wm[i:i + block].mean()), 6)
            for i in range(0, wm.size - block + 1, block)]


def curve_stats(per_position: np.ndarray, gains: np.ndarray | None = None) -> dict:
    """把曲线压成锁定口径的摘要：front8 / back64 / 上下文增益（+配对误差棒）。"""
    pp = np.asarray(per_position, dtype=np.float64)
    T = pp.size
    front = float(pp[:FRONT].mean())
    back = float(pp[T - BACK:].mean())
    out = {
        "block_size": int(T),
        "front8": round(front, 6),
        "back64": round(back, 6),
        "back8": round(float(pp[T - 8:].mean()), 6),
        "context_gain": round(back - front, 6),
        "context_gain_sym8": round(float(pp[T - 8:].mean()) - front, 6),
        "pos0": round(float(pp[0]), 6),
        "pos1_8": round(float(pp[1:FRONT].mean()), 6),
        "pos_last": round(float(pp[-1]), 6),
        "bands": band_means(pp),
        "per_position": [round(float(v), 6) for v in pp],
        "context_gain_definition": "mean(loss[block_size-64:]) - mean(loss[0:8]) [nat]",
    }
    if gains is not None and len(gains) > 1:
        g = np.asarray(gains, dtype=np.float64)
        out["context_gain_se_paired"] = round(float(g.std(ddof=1) / math.sqrt(g.size)), 6)
        out["gain_per_window_std"] = round(float(g.std(ddof=1)), 6)
    return out


def summarize_model(name: str, stats: dict, meta: dict, block_size: int,
                    n_windows: int, use_amp: bool, probe: dict | None = None) -> dict:
    """模型侧一行报表（数字全部来自 stats，不做二次加工）。"""
    nll = stats["nll"] / stats["n_tokens"]
    row = {
        "id": name,
        "variant": meta.get("variant"),
        "run_id": meta.get("run_id"),
        "checkpoint": meta.get("checkpoint_path"),
        "tokenizer": meta.get("tokenizer_name"),
        "vocab_size_model": meta.get("vocab_size"),
        "block_size": block_size,
        "n_windows": n_windows,
        "n_tokens": stats["n_tokens"],
        "n_params": meta.get("n_params"),
        "amp": "bf16" if use_amp else "fp32",
        "mean_nll": round(nll, 6),
        "ppl": round(ppl_from_mean_nll(nll), 4),
        "recorded_val_bpb": meta.get("recorded_val_bpb"),
        "meta_val_bpb_inherited": meta.get("meta_val_bpb"),
    }
    if stats["n_bytes"]:
        row["bpb"] = round(bits_per_byte(stats["nll"], stats["n_bytes"]), 6)
    row.update(curve_stats(stats["per_position"], stats["gains"]))
    row["block_levels"] = block_levels(stats["window_means"])
    if probe is not None:
        row["perturbation"] = probe
    return row


# ------------------------------------------------------------------ 加载
def _meta_of(path: pathlib.Path, base_bpb: float | None) -> tuple[dict, dict]:
    """读 checkpoint 的 config + meta。

    ⚠️ ``recorded_val_bpb`` **只在** ``pilot-l.jsonl`` 里真有这个 run 时才填
    （即 ``base_bpb is not None``）。后训练阶段的 checkpoint 是从基座**继承** meta 的，
    它的 ``meta.val_bpb`` 是**基座的**读数、不是它自己的 —— 拿它当读数会把
    CPT/SFT/DPO 的 BPB 全写成 1.4273（实测 2026-10-05）。继承值单独放在
    ``meta_val_bpb`` 里，只作痕迹。
    """
    raw = torch.load(path, map_location="cpu", weights_only=True)
    m = dict(raw.get("meta") or {})
    meta = dict(m)
    meta["vocab_size"] = raw["config"]["vocab_size"]
    meta["recorded_val_bpb"] = base_bpb
    meta["meta_val_bpb"] = m.get("val_bpb")
    meta["inherited_run_id"] = m.get("run_id")
    return raw, meta


def run_research_checkpoint(path: pathlib.Path, corpus_root: pathlib.Path,
                            n_windows: int, device: torch.device, amp: str,
                            batch: int, recorded_bpb: float | None,
                            n_probe: int, baselines: bool = True) -> tuple[dict, dict]:
    """跑一个 research 侧 checkpoint（char/byte/bpe-*/后训练阶段），返回 (模型行, 基线行)。

    ``baselines=False`` 时只算模型侧：n-gram 基线只取决于（语料, 分词器, 窗口集），
    同一分词器的后训练阶段重复算是白烧几分钟。
    """
    raw, meta = _meta_of(path, recorded_bpb)
    model = GPT(GPTConfig(**raw["config"]))
    model.load_state_dict(raw["model"], strict=True)
    model.eval().to(device)
    meta["n_params"] = int(model.num_params())
    meta["checkpoint_path"] = str(path)

    name = str(meta.get("tokenizer_name") or "byte")
    d = tokenized_dir(corpus_root, str(meta["corpus_version"]), name,
                      int(meta.get("vocab_pad") or 0))
    val_ids = load_split_ids(d, "val")
    starts = window_starts(val_ids.size, model.config.block_size, n_windows)

    bundle = resolve_tokenizer(meta, corpus_root.parent)
    byte_table = bundle.byte_lengths()
    use_amp = amp == "bf16"
    stats = per_position_model(model, val_ids, starts, device, use_amp, batch,
                               byte_table)
    row = summarize_model(path.stem, stats, meta, model.config.block_size,
                          len(starts), use_amp,
                          perturbation_probe(model, val_ids, starts, device,
                                             use_amp, n_probe))
    row["val_tokens_total"] = int(val_ids.size)
    row["tokenized_dir"] = str(d)
    row.update(repo_convention_stats(model, val_ids, model.config.block_size,
                                     device, use_amp, byte_table))
    row.update(panel_convention_stats(model, val_ids, model.config.block_size,
                                      device, use_amp, byte_table))

    if not baselines:
        return row, {"id": path.stem, "skipped": "n-gram 基线按分词器复用，见 char 基座那一行"}
    train_ids = load_split_ids(d, "train", cap=COUNT_CAP + 2)
    x, y = ngram_windows(val_ids, starts, model.config.block_size)
    ngram = ngram_curves(train_ids, x, y, model.config.vocab_size)
    base = {"id": path.stem, "tokenizer": name,
            "vocab_size_model": model.config.vocab_size,
            "vocab_size_real": int(bundle.vocab_size),
            "n_windows": len(starts),
            "n_count_tokens": ngram["n_count_tokens"],
            "oov_targets": ngram["oov_targets"],
            "oov_fraction": ngram["oov_fraction"],
            "gains": ngram["gains"],
            "smoothing": ngram["smoothing"]}
    for order in ("unigram", "bigram", "trigram"):
        curve = ngram[order]
        st = curve_stats(curve)
        base[order] = round(float(curve.mean()), 6)
        base[f"{order}_front8"] = st["front8"]
        base[f"{order}_back64"] = st["back64"]
    base["uniform_model_vocab"] = round(math.log(model.config.vocab_size), 6)
    base["uniform_real_vocab"] = round(math.log(float(bundle.vocab_size)), 6)
    return row, base


def run_toy(path: pathlib.Path, data_file: pathlib.Path, n_windows: int,
            device: torch.device, amp: str, batch: int,
            n_probe: int, baselines: bool = True) -> tuple[dict, dict]:
    """跑 stage-0 玩具（根目录 ``train.py`` 的产物）。

    ⚠️ 严格复刻 ``train.py`` 的数据路径：词表 ``build_vocab(整份文本)``、编码顺序
    不变、val = 末尾 ``val_ratio`` 段。换一种切法就不是同一把尺子了。
    """
    from data.dataset import build_vocab, encode

    text = data_file.read_text(encoding="utf-8", errors="ignore")
    char_to_idx, _ = build_vocab(text)
    data = encode(text, char_to_idx)
    n_val = int(len(data) * 0.1)
    val_ids = data[-n_val:].numpy()

    raw = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**raw["config"]))
    model.load_state_dict(raw["model"], strict=True)
    model.eval().to(device)
    starts = window_starts(val_ids.size, model.config.block_size, n_windows)
    use_amp = amp == "bf16"

    # 玩具是字符级，1 token = 1 个 UTF-8 字符；BPB 只用它的字节长度做参照。
    id_to_char = {v: k for k, v in char_to_idx.items()}
    byte_table = torch.tensor(
        [len(id_to_char[i].encode("utf-8")) for i in range(len(char_to_idx))],
        dtype=torch.long)

    stats = per_position_model(model, val_ids, starts, device, use_amp, batch,
                               byte_table)
    meta = {"variant": "stage-0-toy", "run_id": "best_char_gpt",
            "tokenizer_name": f"char-{len(char_to_idx)}",
            "vocab_size": model.config.vocab_size,
            "n_params": int(model.num_params()),
            "checkpoint_path": str(path),
            "recorded_val_bpb": None}
    row = summarize_model("stage-0 玩具 best_char_gpt.pth", stats, meta,
                          model.config.block_size, len(starts), use_amp,
                          perturbation_probe(model, val_ids, starts, device,
                                             use_amp, n_probe))
    row["corpus_chars"] = int(len(data))
    row["train_tokens"] = int(len(data) - n_val)
    row["val_tokens_total"] = int(n_val)
    row.update(repo_convention_stats(model, val_ids, model.config.block_size,
                                     device, use_amp, byte_table))
    row.update(panel_convention_stats(model, val_ids, model.config.block_size,
                                      device, use_amp, byte_table))

    x, y = ngram_windows(val_ids, starts, model.config.block_size)
    if not baselines:
        return row, {"id": "stage-0 玩具", "skipped": "按 --no-baselines 跳过"}
    train_ids = data[: len(data) - n_val].numpy()
    ngram = ngram_curves(train_ids, x, y, model.config.vocab_size,
                         cap=int(train_ids.size))
    base = {"id": "stage-0 玩具", "tokenizer": f"char-{len(char_to_idx)}",
            "vocab_size_model": model.config.vocab_size,
            "vocab_size_real": len(char_to_idx),
            "n_windows": len(starts),
            "n_count_tokens": ngram["n_count_tokens"],
            "oov_targets": ngram["oov_targets"],
            "oov_fraction": ngram["oov_fraction"],
            "gains": ngram["gains"],
            "smoothing": ngram["smoothing"]}
    for order in ("unigram", "bigram", "trigram"):
        curve = ngram[order]
        st = curve_stats(curve)
        base[order] = round(float(curve.mean()), 6)
        base[f"{order}_front8"] = st["front8"]
        base[f"{order}_back64"] = st["back64"]
    base["uniform_model_vocab"] = round(math.log(model.config.vocab_size), 6)
    base["uniform_real_vocab"] = round(math.log(float(len(char_to_idx))), 6)
    return row, base


def l_variants(results_jsonl: pathlib.Path) -> list[pathlib.Path]:
    """L 档 6 个 checkpoint 的路径，取自 ``pilot-l.jsonl`` 的 ``checkpoint`` 字段。

    ⚠️ 产物会漂移：实测 2026-10-05 那台机器上的 ``pilot-l.jsonl`` 有 18 个 run
    （3 个 seed），而磁盘上只留了 6 个 seed-0 权重。缺失的**大声报出来**而不是
    静默少跑两个变体 —— 「少跑了一个臂」在一张表里是看不出来的。
    """
    out: list[pathlib.Path] = []
    missing: list[str] = []
    seen: set[str] = set()
    for line in results_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rid = json.loads(line).get("run_id")
        if not rid or rid in seen:
            continue
        seen.add(rid)
        path = PROJECT / "checkpoints" / "runs" / f"{rid}.pt"
        (out if path.is_file() else missing).append(path)  # type: ignore[arg-type]
    if missing:
        print(f"[posloss] ⚠️ pilot-l.jsonl 记录了 {len(seen)} 个 run，但本机没有这 "
              f"{len(missing)} 个权重，已跳过：{[p.stem for p in missing]}", flush=True)
    return out


def recorded_bpb_map(results_jsonl: pathlib.Path) -> dict[str, float]:
    out = {}
    for line in results_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if d.get("run_id"):
                out[d["run_id"]] = d.get("val_bpb")
    return out


def markdown_table(rows: list[dict], bases: list[dict]) -> str:
    """由产物现算的报表（报告直接引用这一段，不许手抄）。"""
    head = ("| 模型 | 词表 | 窗口 | mean NLL | PPL | front8 | back64 | "
            "**上下文增益** | 配对 SE | 位置0 | 末位 |\n")
    sep = "|---|---|---|---|---|---|---|---|---|---|---|\n"
    lines = [head, sep]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['vocab_size_model']} | {r['n_windows']} | "
            f"{r['mean_nll']:.4f} | {r['ppl']:.2f} | {r['front8']:.4f} | "
            f"{r['back64']:.4f} | **{r['context_gain']:+.4f}** | "
            f"{r.get('context_gain_se_paired', float('nan')):.4f} | "
            f"{r['pos0']:.4f} | {r['pos_last']:.4f} |\n")
    lines += ["\n| 基线（同一批窗口） | 词表 | uniform | unigram | bigram | trigram | "
              "unigram 增益 | bigram 增益 | trigram 增益 |\n",
              "|---|---|---|---|---|---|---|---|---|\n"]
    for b in bases:
        if "gains" not in b:
            lines.append(f"| {b['id']} | — | — | — | — | — | — | — | — |\n")
            continue
        g = b["gains"]
        lines.append(
            f"| {b['id']} | {b['vocab_size_real']} | {b['uniform_model_vocab']:.4f} | "
            f"{b['unigram']:.4f} | {b['bigram']:.4f} | {b['trigram']:.4f} | "
            f"{g['unigram']['context_gain']:+.4f} ± {g['unigram']['se_paired']:.4f} | "
            f"{g['bigram']['context_gain']:+.4f} ± {g['bigram']['se_paired']:.4f} | "
            f"{g['trigram']['context_gain']:+.4f} ± {g['trigram']['se_paired']:.4f} |\n")
    return "".join(lines)


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="位置 loss 尺子（逐位置 NLL + 上下文增益）")
    p.add_argument("--checkpoint", action="append", default=[],
                   help="research 侧 checkpoint（可重复）")
    p.add_argument("--all-l", action="store_true", help="pilot-l.jsonl 里的 6 个变体")
    p.add_argument("--no-baselines", action="store_true",
                   help="跳过 n-gram 基线（同一分词器的后训练阶段不必重算，省几分钟）")
    p.add_argument("--toy", action="store_true", help="stage-0 玩具 best_char_gpt.pth")
    p.add_argument("--toy-checkpoint", default="checkpoints/best_char_gpt.pth")
    p.add_argument("--toy-data", default="docs/reports/training_data.txt")
    p.add_argument("--corpus-root", default="corpus/wiki-330m")
    p.add_argument("--windows", type=int, default=DEFAULT_WINDOWS)
    p.add_argument("--amp", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--n-probe", type=int, default=8)
    p.add_argument("--out", default="research/results/position-loss.json")
    p.add_argument("--md", default="research/results/position-loss.md")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    device = torch.device(args.device)
    if args.amp == "bf16" and device.type != "cuda":
        raise SystemExit("bf16 只允许在 CUDA 上跑（CPU 上不做 bf16 autocast）")
    ckpts = [pathlib.Path(c) for c in args.checkpoint]
    if args.all_l:
        ckpts += l_variants(PROJECT / "research" / "results" / "pilot-l.jsonl")
    bpb_map = recorded_bpb_map(PROJECT / "research" / "results" / "pilot-l.jsonl")

    rows, bases = [], []
    failures: list[dict] = []
    t0 = time.time()

    def _run(label: str, fn) -> None:
        """跑一个模型；失败**记录下来并继续**，不让一个 checkpoint 毁掉整批结果。

        实测 2026-10-05：stage-0 玩具的权重不在这台机器上，抛异常发生在写产物之前，
        于是 6 个已经跑完的 11 万参数模型的数字**全丢了**。产物要落盘才算数。
        """
        print(f"[posloss] {label} …", flush=True)
        try:
            r, b = fn()
        except Exception as e:  # noqa: BLE001 —— 一个臂的失败不该带走整张表
            failures.append({"id": label, "error": f"{type(e).__name__}: {e}"})
            print(f"  ✗ 失败 {type(e).__name__}: {e}", flush=True)
            return
        rows.append(r)
        bases.append(b)
        print(f"  增益 {r['context_gain']:+.4f} ± "
              f"{r.get('context_gain_se_paired', float('nan')):.4f} nat "
              f"| front8 {r['front8']:.4f} → back64 {r['back64']:.4f} "
              f"| NLL {r['mean_nll']:.4f} | BPB {r.get('bpb')}", flush=True)

    for c in ckpts:
        # 记录值优先取 pilot-l.jsonl（那是论文引用的那个数），没有就退回 checkpoint
        # 自己的 meta —— 这个 checkpoint 里本来就存了 val_bpb。
        _run(c.name, lambda c=c: run_research_checkpoint(
            c, PROJECT / args.corpus_root, args.windows, device, args.amp,
            args.batch, bpb_map.get(c.stem), args.n_probe, not args.no_baselines))
    if args.toy:
        _run(f"stage-0 玩具 {args.toy_checkpoint}", lambda: run_toy(
            pathlib.Path(args.toy_checkpoint), PROJECT / args.toy_data,
            args.windows, device, "fp32", args.batch, args.n_probe,
            not args.no_baselines))

    payload = {
        "schema": "position-loss/1",
        "generated_by": "research/position_loss.py",
        "protocol": {
            "front": FRONT, "back": BACK, "windows": args.windows,
            "window_policy": "val token 流头部、不重叠、长度 = block_size、起点 k*block_size",
            "amp": args.amp, "device": str(device),
            "ngram_alpha_grid": list(ALPHA_GRID), "ngram_beta": NGRAM_BETA,
            "count_cap": COUNT_CAP, "dev_tokens": DEV_TOKENS,
            "context_gain": "mean(loss[block_size-64:]) - mean(loss[0:8]) [nat]",
            "note": "负增益 = 后段更容易 = 用了上下文；基线在同一批窗口上现算",
        },
        "env": {"torch": torch.__version__,
                "gpu": (torch.cuda.get_device_name(device)
                        if device.type == "cuda" else "cpu"),
                "python": sys.version.split()[0],
                "host": "A800 (sm_80)"},
        "elapsed_s": round(time.time() - t0, 1),
        "failures": failures,
        "models": rows,
        "baselines": bases,
    }
    out = PROJECT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    md = PROJECT / args.md
    md.write_text(markdown_table(rows, bases), encoding="utf-8")
    print(f"\n[posloss] 写入 {out}\n[posloss] 写入 {md}")
    print(markdown_table(rows, bases))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
