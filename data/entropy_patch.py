"""BLT 式**熵驱动动态分块**：分块算法本身（不依赖模型，模型只提供熵）。

立场（要写进论文的那句）
------------------------
完整 BLT（局部编码器 + 潜在 transformer + 局部解码器）改的是**架构**，不是分词器 ——
在本项目的等算力协议里不可比。所以这条臂取其中**可以被当作分词器的那部分**：
用一个小 byte 级模型给出的**逐字节熵**决定边界，得到动态分块，再在分块内部跑 BPE。
这正是 Hu et al. 2025（Entropy-Driven Pre-Tokenization for BPE）站的位置，
而他们自己写明「接入 LLM 训练」是 future work。

算法（BLT 原文的做法）
----------------------
从左到右扫：若当前字节的熵**超过阈值 θ**，就在这里断开（该字节成为新块的起点）。
块长因此随内容变化：可预测的片段（常用词、重复结构）合成长块，
不可预测处（专名、生僻字、代码）切得碎。

为什么把算法与模型分开
----------------------
分块是纯函数（熵序列 → 边界），而熵来自模型。分开之后：
  * 算法可以在没有 GPU、没有模型的情况下被完整测试；
  * 换熵的来源（不同的小模型、不同规模）不需要动算法。
边界规则含糊过一次就够贵了 —— 它错了会让**所有**下游数字都错，而看不出异常。
"""

from __future__ import annotations

import argparse
import math
import sys
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402

#: 熵的单位：模型给出的通常是 **nats**（交叉熵的默认单位）。BLT 用 nats + 阈值 θ。
#: 这里不做单位换算 —— 但必须显式声明，否则「θ=1.5」在不同单位下差 1.44 倍，
#: 而两者的分块长度分布看起来都「挺合理」。
UNIT = "nats"


def patch_boundaries(entropies: list[float], threshold: float) -> list[int]:
    """熵序列 → 块起点下标（含 0）。

    规则：第 ``i`` 个字节的熵 > θ ⇒ ``i`` 是一个新块的起点。
    ``i=0`` 恒为起点（否则第一块没有起点，块边界就漏了一段 —— 而下游只会
    看到「块少了一个」，不会知道为什么）。

    numpy 数组走**向量化**快路径：分块要对整份语料逐字节做一遍，纯 Python 循环是
    这条路上唯一的瓶颈（GB 级文本下是小时量级）。两条路径的一致性由
    ``tests/test_entropy_ngram.py::test_vectorized_boundaries_match_the_loop`` 钉住 ——
    快路径一旦与参考实现分叉，分块边界就会静默变化，而所有下游数字跟着变。
    """
    if entropies is None or len(entropies) == 0:
        return []
    if hasattr(entropies, "dtype") and hasattr(entropies, "shape"):
        idx = np.nonzero(entropies[1:] > threshold)[0] + 1
        return [0] + [int(i) for i in idx]
    out = [0]
    for i, h in enumerate(entropies):
        if i == 0:
            continue
        # ``i > out[-1]`` 恒真（下标严格递增），保留是为了让改动不动摇原语义。
        if h > threshold and i > out[-1]:
            out.append(i)
    return out


def spans_from_boundaries(boundaries: list[int], n: int) -> list[tuple[int, int]]:
    """起点列表 → ``[(start, end), ...]``，且**必须铺满** ``[0, n)``。"""
    if not boundaries:
        return []
    out = []
    for k, s in enumerate(boundaries):
        e = boundaries[k + 1] if k + 1 < len(boundaries) else n
        out.append((s, e))
    return out


def calibrate_threshold(entropies: list[float], target_mean_len: float,
                        lo: float | None = None, hi: float | None = None,
                        iters: int = 60) -> float:
    """二分找一个 θ，使平均块长接近 ``target_mean_len``。

    为什么要校准而不是拍一个 θ：不同语料/不同熵模型的熵尺度不同，
    而**块长决定每 token 覆盖多少字节** —— 那是与 BPE 词表大小直接对应的量。
    不校准就变成「拿粒度不同的两个东西比 BPB」，而那种比较正是本项目要拆掉的混淆。

    单调性：θ 越大 ⇒ 越过阈值的字节越少 ⇒ 块越长。二分据此收缩。
    """
    if entropies is None or len(entropies) == 0:
        raise ValueError("熵序列为空，无法校准")
    lo = min(entropies) - 1e-9 if lo is None else lo
    hi = max(entropies) + 1e-9 if hi is None else hi

    def mean_len(theta: float) -> float:
        b = patch_boundaries(entropies, theta)
        return len(entropies) / max(1, len(b))

    if mean_len(lo) > target_mean_len >= mean_len(hi):
        pass                      # 目标在可达区间内，正常二分
    for _ in range(iters):
        mid = (lo + hi) / 2
        if mean_len(mid) < target_mean_len:      # 块太短 → 阈值要更大
            lo = mid
        else:
            hi = mid
    # ⚠️ 二分收敛到的是「空隙边界」，未必是**可达集合里**最接近目标的那个。
    #    熵取值离散（真实模型也只给出有限个值），空隙可以很大：实测目标 6 字节/块时
    #    可达的只有 4.9 与 59，二分交给我们的 θ 给出 59 —— 差 10 倍，而且不报错，
    #    只是每个 token 覆盖的字节数静默偏大（那正是「拿粒度不同的两个东西比 BPB」）。
    #    所以两端都算一遍，返回更接近目标的那个。
    cands = [(abs(mean_len(x) - target_mean_len), x) for x in (lo, hi)]
    return min(cands)[1]


class EntropyPatcher:
    """把「文本 → 逐字节熵」的函数包成分词器可用的分块器。"""

    def __init__(self, entropy_fn, threshold: float, encoding: str = "utf-8"):
        self.entropy_fn = entropy_fn
        self.threshold = float(threshold)
        self.encoding = encoding

    def patches(self, text: str) -> list[tuple[int, int]]:
        """返回**字节**区间的列表，且严格铺满整段文本。"""
        b = text.encode(self.encoding)
        ent = self.entropy_fn(text)
        if len(ent) != len(b):
            # 熵必须逐**字节**给。长度不符是这类实现最常见的静默错误：
            # 按字符给熵时中文会短 3 倍，而分块照样跑得下去、块长也「看起来正常」。
            raise ValueError(
                f"熵序列长度 {len(ent)} ≠ 字节数 {len(b)} —— 熵必须逐字节给出"
                f"（按字符给会让中文短约 3 倍，而分块不会报错）"
            )
        return spans_from_boundaries(patch_boundaries(ent, self.threshold), len(b))

    def assert_covers(self, text: str) -> None:
        """铺满 + 不重叠 + 顺序 —— 分块的硬不变量。"""
        b = text.encode(self.encoding)
        ps = self.patches(text)
        if not ps:
            if b:
                raise AssertionError("文本非空却没有产出任何块")
            return
        if ps[0][0] != 0 or ps[-1][1] != len(b):
            raise AssertionError(f"块没有铺满文本：{[ps[0][0], ps[-1][1]]} vs [0, {len(b)}]")
        for (s, e), (s2, _e2) in zip(ps, ps[1:]):
            if e != s2:
                raise AssertionError(f"块不连续：{e} != {s2}")
            if e <= s:
                raise AssertionError(f"空块或逆序块：({s}, {e})")

    def mean_patch_bytes(self, text: str) -> float:
        ps = self.patches(text)
        return len(text.encode(self.encoding)) / max(1, len(ps))



class ByteLMEntropy:
    """用一个小 byte 级 GPT 给出**逐字节** next-byte 熵（nats）。

    做法：把文本按 UTF-8 编成字节序列（本项目 byte 分词器的约定：字节 ``b`` ↔ id ``b+1``），
    一次前向拿到每个位置的预测分布，再取「真实下一个字节」的负对数概率 ——
    那就是该位置的熵（teacher forcing 下与自回归推理一致）。

    ⚠️ 熵必须是**逐字节**的：EntropyPatcher 会拒绝长度不符的熵序列。按字符给熵时
    中文会短约 3 倍，分块照样跑、块长也「看起来正常」，只是每块覆盖的文本少了三倍。
    """

    def __init__(self, model, device=None, chunk: int = 2048):
        import torch

        self.torch = torch
        self.model = model
        self.device = device or torch.device("cpu")
        self.chunk = int(chunk)
        self.model.eval()

    def __call__(self, text: str) -> list[float]:
        torch = self.torch
        data = text.encode("utf-8")
        ids = torch.tensor([[b + 1 for b in data]], dtype=torch.long, device=self.device)
        # ⚠️ 自回归只给得出 n-1 个熵（第 i 个字节的熵要由前文预测）。分块需要
        #    「每个字节位置一个」，所以第 0 位补均匀先验 log(V)：
        #    它语义上是「无上下文时的意外度」，而位置 0 恒为块起点 ⇒ 对结果无影响。
        import math

        out: list[float] = [math.log(max(2, int(self.model.config.vocab_size)))]
        with torch.no_grad():
            step = max(1, min(self.chunk, ids.shape[1] - 1))
            for start in range(0, max(1, ids.shape[1] - 1), step):
                seg = ids[:, start:start + step + 1]
                if seg.shape[1] < 2:
                    break
                logits, _ = self.model(seg[:, :-1])
                logp = torch.log_softmax(logits[0].float(), dim=-1)
                tgt = seg[0, 1:]
                out.extend((-logp[torch.arange(tgt.numel()), tgt]).tolist())
        return out



class NGramByteEntropy:
    """确定性的 order-k **字节** n-gram 熵源（纯计数，不训练神经网络）。

    为什么需要它，而不是直接用 :class:`ByteLMEntropy`
    ------------------------------------------------
    BLT 原文的熵来自一个在大规模语料上训练过的 byte 级 transformer。本项目有两条硬约束
    挡在前面：

    1. **熵源不能是被比较的模型之一。** 否则「分词器比较」里混进了「熵模型质量」，
       而我们要测的是粒度/边界，不是谁的小模型训得好。
    2. **分块必须在 tokenize 时离线完成**，且要对整份语料逐字节算一遍。这要求熵源
       在没有 GPU、没有训练流程的条件下也能复现。

    一个 order-2 的字节计数模型同时满足两条：它只用训练分片、逐进程逐平台可复现
    （不涉及任何随机初始化），且在 numpy 下对 GB 级文本仍是向量化的。

    ⚠️ 它是**弱**熵源，这一点必须写进论文。好在 θ 是按「平均块长」校准的
    （见 :func:`calibrate_threshold`），所以**粒度是被控住的**：这条臂检验的是
    **边界落在哪里**，而不是 BLT 的建模质量。要换更强的熵源，只需要换 ``entropy_fn``
    —— 算法与熵源是分开的，这正是本模块开头那条设计。

    熵的定义与 :class:`ByteLMEntropy` 保持一致：位置 ``i`` 的值是**真实字节**在给定
    前文下的惊讶度 ``-log p(b_i | 前 order 个字节)``（nats），不是分布熵。两者混用会让
    θ 的含义静默改变，而两条臂的分块看起来都「挺合理」。
    """

    #: 位置无上下文（或上下文未见过）时的取值：256 个字节上的均匀先验。
    UNIFORM = math.log(256.0)

    def __init__(self, order: int = 2, alpha: float = 0.5):
        if order not in (1, 2):
            # 表是稠密的 ``256**order × 256``：order=3 就是 16.7M 行 ≈ 17 GB，
            # 不是「慢一点」而是根本装不下。宁可在这里显式拒绝。
            raise ValueError(
                f"order 只支持 1 或 2（表大小 256**order×256；order=3 约 17 GB），收到 {order}"
            )
        self.order = int(order)
        self.alpha = float(alpha)
        self.n_keys = 256 ** self.order
        self._flat = np.zeros(self.n_keys * 256, dtype=np.int64)
        self._tail = b""
        self.n_bytes = 0
        self._logp: np.ndarray | None = None
        self._seen_mask = np.zeros(self.n_keys, dtype=bool)
        self.seen_keys = 0

    # ------------------------------------------------------------- 计数
    def _keys(self, b: np.ndarray) -> np.ndarray:
        """位置 ``order..n-1`` 的上下文键（最近一个字节的权重最低）。"""
        n = int(b.size)
        k = np.zeros(n - self.order, dtype=np.int64)
        for j in range(self.order):
            k += b[self.order - 1 - j : n - 1 - j].astype(np.int64) << (8 * j)
        return k

    def observe_bytes(self, data: bytes) -> int:
        """累计一段字节的统计。跨调用保留 ``order`` 个字节的尾部，使流式喂入连续。"""
        if self._logp is not None:
            raise RuntimeError("已 finalize，不能再喂数据（表已冻结）")
        if not data:
            return 0
        buf = self._tail + bytes(data)
        if len(buf) > self.order:
            b = np.frombuffer(buf, dtype=np.uint8)
            flat = self._keys(b) * 256 + b[self.order :].astype(np.int64)
            self._flat += np.bincount(flat, minlength=self.n_keys * 256)
        self._tail = buf[-self.order :]
        self.n_bytes += len(data)
        return len(data)

    def observe_text(self, text: str) -> int:
        return self.observe_bytes(text.encode("utf-8"))

    def finalize(self) -> "NGramByteEntropy":
        """把计数变成对数概率表。之后 ``observe_*`` 会拒绝再喂数据。"""
        if self._logp is not None:
            return self
        counts = self._flat.reshape(self.n_keys, 256).astype(np.float64)
        seen = counts.sum(axis=1) > 0
        self.seen_keys = int(seen.sum())
        self._seen_mask = seen            # 65 KB，供稀疏落盘用（见 save）
        probs = (counts + self.alpha) / (counts.sum(axis=1, keepdims=True) + self.alpha * 256)
        self._logp = np.log(probs).astype(np.float32)
        self._flat = None          # 立刻放掉 ~134 MB（order=2）
        return self

    def _ensure(self) -> np.ndarray:
        if self._logp is None:
            raise RuntimeError("还没 finalize()：先 observe_* 再 finalize()")
        return self._logp

    # ------------------------------------------------------------- 熵
    def entropies(self, text: str) -> np.ndarray:
        """逐**字节**的熵（nats），长度 == ``len(text.encode('utf-8'))``。

        前 ``order`` 个位置没有完整上下文，取均匀先验 —— 它们恒为块起点（位置 0）
        或紧邻块起点，对分块结果的影响是局部的、确定的。**冷启动**（不用跨文档的
        尾部上下文）是刻意的：同一段文本分块结果不依赖它前面是什么，否则
        「同一篇文档单独跑」与「在分片里跑」会得到不同 token 序列，缓存与可复现性
        都会失效。
        """
        logp = self._ensure()
        b = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        n = int(b.size)
        out = np.full(n, self.UNIFORM, dtype=np.float32)
        if n > self.order:
            k = self._keys(b)
            # ⚠️ 取负号。表里存的是 log p（≤0），而分块的 θ 与 :class:`ByteLMEntropy`
            #    一样是在**惊讶度**尺度上（≥0）。少了这个负号，所有熵都是负数、
            #    全部低于任何正 θ，于是「每字节一块」或「整段一块」—— 分块照样跑完，
            #    只是这条臂静默退化成别的什么东西。
            out[self.order :] = -logp[k, b[self.order :].astype(np.int64)]
        return out

    def __call__(self, text: str) -> np.ndarray:
        """满足 ``EntropyPatcher`` 的 ``entropy_fn`` 协议。"""
        return self.entropies(text)

    # ------------------------------------------------------------- 持久化
    def save(self, path) -> pathlib.Path:
        """只存**见过**的上下文行（稀疏）。

        order=2 的稠密表是 65,536×256 个 float16 ≈ 33 MB，而真实中文语料见过的上下文
        通常只有一两万行；稠密存法把一个分词器产物撑到几十 MB，且 90% 是平滑噪声。
        未见过的键在加载后取均匀先验 —— 与平滑公式给出的那一行**恰好相同**
        （``alpha/(0+alpha·256) = 1/256``），所以稀疏化不改变任何取值。
        """
        logp = self._ensure()
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        seen = np.nonzero(self._seen_mask)[0]
        np.savez_compressed(
            path,
            order=np.asarray([self.order], dtype=np.int64),
            alpha=np.asarray([self.alpha], dtype=np.float64),
            n_bytes=np.asarray([self.n_bytes], dtype=np.int64),
            keys=seen.astype(np.int32),
            logp=logp[seen].astype(np.float32),
        )
        return path

    @classmethod
    def load(cls, path) -> "NGramByteEntropy":
        z = np.load(path)
        obj = cls(order=int(z["order"][0]), alpha=float(z["alpha"][0]))
        obj.n_bytes = int(z["n_bytes"][0])
        logp = np.full((obj.n_keys, 256), cls.UNIFORM, dtype=np.float32)
        keys = z["keys"].astype(np.int64)
        # 存 float32、不存 float16，是为了让「落盘再加载」与「内存里那份」**逐位相同**：
        # 熵只要在 θ 附近差 1e-3，块边界就会翻，token 序列跟着变，而磁盘上的缓存
        # 是内存那份写的 —— 两者分叉就是一种静默的复现性事故。
        logp[keys] = z["logp"].astype(np.float32)
        obj._logp = logp
        obj._flat = None
        obj._seen_mask[keys] = True
        obj.seen_keys = int(keys.size)
        return obj

    def __repr__(self) -> str:
        return (
            f"NGramByteEntropy(order={self.order}, alpha={self.alpha}, "
            f"bytes={self.n_bytes}, seen_keys={self.seen_keys})"
        )


# ---------------------------------------------------------------------------
# 按字符对齐：熵是按字节给的，原始边界可能落在一个 UTF-8 字符中间
# ---------------------------------------------------------------------------
def char_byte_starts(text: str, encoding: str = "utf-8") -> list[int]:
    """每个字符的字节起点（升序），末尾附 ``len(bytes)`` 作哨兵。"""
    starts = []
    pos = 0
    for ch in text:
        starts.append(pos)
        pos += len(ch.encode(encoding))
    starts.append(pos)
    return starts


def snap_to_char_starts(boundaries: list[int], text: str,
                        encoding: str = "utf-8") -> list[int]:
    """把字节边界**前移**到字符起点：严格递增、保序、绝不切开一个字符。

    为什么必须对齐：论文 §5.5 刚量化了「byte 分词器在等 token 预算下连最后一个
    字符都写不完」（7/12 条输出以 U+FFFD 收尾）。会从中间切开字符的分词器，
    会让这条臂与其它臂的比较掺进同一个问题 —— 而那不是我们要测的东西。

    ⚠️ 实测教训：上一版用集合 + 去重实现，把 24 个边界折叠成了 **1 块**。
    「整段一块」不报错、块长也是个正常值，所以这种错误只会在跟别的臂对比时才暴露。
    这里用有序表 + bisect，并在追加时强制严格递增。
    """
    import bisect

    if not boundaries:
        return []
    n = len(text.encode(encoding))
    starts = char_byte_starts(text, encoding)
    out: list[int] = []
    for s in boundaries:
        i = bisect.bisect_left(starts, s)          # 第一个 ≥ s 的字符起点
        t = min(starts[min(i, len(starts) - 1)], n)
        if not out or t > out[-1]:
            out.append(t)
    if not out or out[0] != 0:
        out.insert(0, 0)
    return out


def char_aligned_patches(patcher: "EntropyPatcher", text: str) -> list[tuple[int, int]]:
    """按字符对齐后的分块（字节区间）：严格铺满、无空块。"""
    n = len(text.encode(patcher.encoding))
    if n == 0:
        return []
    raw = patch_boundaries(patcher.entropy_fn(text), patcher.threshold)
    snapped = snap_to_char_starts(raw, text, patcher.encoding)
    return [(s, e) for s, e in spans_from_boundaries(snapped, n) if e > s]



def patch_words(patcher: "EntropyPatcher", text: str) -> list[str]:
    """按字符对齐的块 → 文本片段列表（BPE 的「词」）。

    为什么用文本片段而不是字节片段：本仓库的 BPE / char 分词器都在**文本**层面
    工作，喂字节就要另造一套映射，而两条臂之间多一层不必要的差异。

    ⚠️ 前提是块不切开字符 —— 由 :func:`char_aligned_patches` 保证。若哪天有人把
    对齐去掉，''.join 就拼不回原文（译码会出替换字符），而那种错误会一路传到
    BPB 的分母上。下面的断言就是为了让它在**当场**暴露，而不是等对比结果时才怀疑。
    """
    b = text.encode(patcher.encoding)
    out = []
    for s, e in char_aligned_patches(patcher, text):
        out.append(b[s:e].decode(patcher.encoding))
    if "".join(out) != text:
        raise AssertionError(
            "分块拼不回原文 —— 说明块切开了字符（或丢/重了字节）。"
            "BPB 的分母建立在这条不变量上，不能带着它往下跑。"
        )
    return out


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="熵驱动动态分块（算法本身，不下模型）")
    p.add_argument("--text", default="汉字组合性：清华大学计算机系，2024 年。")
    p.add_argument("--threshold", type=float, default=2.0)
    p.add_argument("--target-mean-bytes", type=float, default=4.0)
    args = p.parse_args()

    # 演示用：熵 = 该字节在 256 值上的「意外度」占位（不是真模型）。
    # 真熵来自小 byte 级模型，见模块 docstring；这里只为把算法与不变量的用法跑通。
    def fake_entropy(text: str) -> list[float]:
        b = text.encode("utf-8")
        return [float(x % 7) * 0.5 for x in b]

    patcher = EntropyPatcher(fake_entropy, args.threshold)
    patcher.assert_covers(args.text)
    ent = fake_entropy(args.text)
    theta = calibrate_threshold(ent, args.target_mean_bytes)
    p2 = EntropyPatcher(fake_entropy, theta)
    print(f"  单位 {UNIT}；演示熵（占位）")
    print(f"  θ={args.threshold}: 块 {len(patcher.patches(args.text))} 个，"
          f"平均 {patcher.mean_patch_bytes(args.text):.2f} 字节/块")
    print(f"  校准到 {args.target_mean_bytes} 字节/块 → θ={theta:.4f}，"
          f"实际 {p2.mean_patch_bytes(args.text):.2f}")
    print(f"  覆盖不变量 ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
