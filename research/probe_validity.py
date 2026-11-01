"""``research/probe_validity.py`` —— 探针的**构念效度**检验：它测的是组合能力，还是 n-gram 覆盖？

为什么必须先做这件事
--------------------
组合性探针是把整个研究的判决权交给它的：pilot 的结论就是「BPB 排序」与
「探针排序」是否一致。如果探针本身测的不是组合能力，那个判决毫无意义 ——
而这一层错误**在训练数据里看不出来**，只能靠外部参照。

两类具体威胁
------------
1. **浅层模式匹配被误判成组合能力。** 探针的文本是机械地从字符频率与 bigram PMI
   构造的，因此组间的差异可能只反映**一元/二元统计量**（哪些字常见、哪些字常相邻），
   而不是「能不能把字组合起来理解」。一个只学会 n-gram 的模型照样能拉开组间差距。

2. **记忆被误判成能力。** 我们的三组探针里有一组是 ``rare vs common`` —— 那**本身
   就是记忆轴**。把语料背下来的模型在 common 组上天然占优。

检验办法（都是推理，不训练，很便宜）
------------------------------------
**(a) 打乱字符顺序的对照组。** 同一组文本，把字符顺序随机打乱：字数不变、字节数不变、
一元统计量不变，**只有组合结构被破坏**。

- 若强模型在打乱文本上的 BPB 与原文接近 → 它没在用组合结构，而我们的组间差距
  很可能也只是统计量差异（探针失效）；
- 若原文明显低于打乱文本 → 模型确实在用顺序/组合信息（探针有基础）。

**(b) 能力单调性。** 用**已知能力递增**的多个预训练模型各测一遍。若探针测的是组合
能力，``bound_minus_free`` 这类差距应随模型变强而**收窄**；若各尺寸上差距基本不动，
说明它测的是与能力无关的伪影。

**(c) 随机权重下界。** 未训练的模型给出 BPB 的噪声底 —— 组间差距若与它同量级，
说明信号没超过噪声。

用法::

    python -m research.probe_validity --corpus corpus/wiki-330m \\
        --model Qwen/Qwen2.5-0.5B --model Qwen/Qwen2.5-1.5B
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from console_utf8 import enable_utf8_output

__all__ = [
    "external_byte_lengths",
    "shuffle_chars",
    "score_text_bpb",
    "GroupScore",
    "validate",
]

SHUFFLE_SEED = 20261013


# ---------------------------------------------------------------------------
# 外部分词器的字节表（BPB 的分母）
# ---------------------------------------------------------------------------
def external_byte_lengths(tokenizer) -> torch.Tensor:
    """HF 分词器每个 token id 的 UTF-8 字节数。

    ⚠️ **不要**用 ``len(tokenizer.decode([i]).encode("utf-8"))``：单个 token 常常是
    不完整的 UTF-8 序列，``decode`` 会得到 U+FFFD（3 字节），使字节数**系统性虚高**，
    而且误差随粒度变细而增大。这与 ``data/tokenizers.py`` 里记录的坑是同一个。

    正确做法（byte-level BPE，Qwen / GPT-2 系）：token 字符串的**字符数即字节数**，
    因为 ByteLevel 预处理把每个字节映射成一个 unicode 字符。tiktoken 风格的分词器
    可能直接返回 ``bytes``，那就取 ``len``。

    做了**字节守恒自检**：任一自检失败即抛错，不静默产出错误的 BPB。
    """
    vocab_size = len(tokenizer)
    table = torch.zeros(vocab_size, dtype=torch.long)

    converted = tokenizer.convert_ids_to_tokens(list(range(vocab_size)))
    for i, tok in enumerate(converted):
        if tok is None:
            table[i] = 0          # 词表里的空位，不计入分母
        elif isinstance(tok, bytes):
            table[i] = len(tok)
        else:
            table[i] = len(tok)   # ByteLevel 映射下 1 字符 = 1 字节

    # 守恒自检：用一段混合文本验证 Σ 字节 == 原文字节
    for probe in ("清华大学计算机系\nThe quick brown fox 跳过了 3 只懒狗。", "abc 你好 123"):
        ids = tokenizer(probe, add_special_tokens=False)["input_ids"]
        got = int(table[ids].sum())
        want = len(probe.encode("utf-8"))
        if got != want:
            raise AssertionError(
                f"字节守恒失败：token 字节省 {got} != 原文字节 {want}\n"
                f"  词表 {vocab_size}，分词器 {type(tokenizer).__name__}\n"
                f"  说明 per-token 字节长度的算法对这个分词器不成立 —— "
                f"此时算出的 BPB 不可用，必须先修字节表。"
            )
    return table


# ---------------------------------------------------------------------------
# 打乱对照
# ---------------------------------------------------------------------------
def shuffle_chars(text: str, seed: int = SHUFFLE_SEED) -> str:
    """把字符顺序随机打乱。

    保留：字符多重集（⇒ 一元统计量与**总字节数**都不变）
    破坏：所有组合/顺序结构（⇒ 语法、词、搭配全部消失）

    因为字符多重集不变，原文本与打乱文本的 UTF-8 字节数**完全相等**，
    所以两者的 BPB 可以直接比较，分母差异为零。
    """
    chars = list(text)
    random.Random(seed).shuffle(chars)
    return "".join(chars)


# ---------------------------------------------------------------------------
# 打分
# ---------------------------------------------------------------------------
@torch.no_grad()
def score_text_bpb(model, tokenizer, byte_table, text: str, device) -> tuple[float, int]:
    """返回 ``(bpb, n_bytes)``。

    取整段文本，第一个 token 不计（它没有前文可预测）。分母用**目标 token 的字节数
    之和**，而不是整段文本的字节数 —— 后者会把第一个 token 的字节也计进去，
    虽然偏差很小且在各组间一致，但没有理由引入它。
    """
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    if ids.numel() < 2:
        return float("nan"), 0
    ids = ids.to(device)
    logits = model(input_ids=ids.unsqueeze(0)).logits[0]
    # 位置 i 的 logits 预测位置 i+1
    loss = F.cross_entropy(logits[:-1].float(), ids[1:], reduction="sum")
    total_bytes = int(byte_table[ids[1:].cpu()].sum())
    if total_bytes == 0:
        return float("nan"), 0
    bpb = float(loss) / math.log(2) / total_bytes
    if not (bpb == bpb) or bpb < 0:  # NaN 或负值都是错的
        raise AssertionError(f"算出非法 BPB={bpb}（必须 ≥ 0）")
    return bpb, total_bytes


@dataclass
class GroupScore:
    """一个探针组在某个模型上的得分。"""

    name: str
    bpb_real: float
    bpb_shuffled: float
    n_bytes: int = 0

    @property
    def order_gain(self) -> float:
        """顺序/组合结构的增益 = 打乱后 BPB − 原文 BPB（bit/byte）。

        越大说明模型越依赖组合结构；接近 0 说明它基本只看一元统计量。
        """
        return self.bpb_shuffled - self.bpb_real


@dataclass
class ModelReport:
    model_id: str
    groups: dict[str, GroupScore] = field(default_factory=dict)

    def gap(self, a: str, b: str) -> float:
        """``bpb[a] − bpb[b]``；``a`` 是预期更差的那组。"""
        if a not in self.groups or b not in self.groups:
            return float("nan")
        return self.groups[a].bpb_real - self.groups[b].bpb_real

    @property
    def mean_order_gain(self) -> float:
        vals = [g.order_gain for g in self.groups.values()]
        return sum(vals) / len(vals) if vals else float("nan")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _load_probe_text(corpus: Path, window: int, n_per_group: int):
    from research.compositional import build_probe_sets

    raw = corpus / "raw"
    val_text = "\n\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in sorted(raw.glob("val-*.txt"))
    )
    train_text = "\n\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in sorted(raw.glob("train-*.txt"))
    )
    return build_probe_sets(val_text, train_text, window=window, n_per_group=n_per_group)


def validate(
    model_ids: list[str],
    corpus: Path,
    *,
    window: int = 512,
    n_per_group: int = 32,
    device: str | None = None,
    max_chars_per_text: int = 2000,
) -> list[ModelReport]:
    """对每个外部模型测一遍探针，并给出打乱对照。

    Args:
        model_ids: HF 模型 id，按**预期能力递增**排列（用于看单调性）。
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    suite = _load_probe_text(corpus, window, n_per_group)

    reports: list[ModelReport] = []
    for mid in model_ids:
        print(f"\n[probe-validity] {mid}（{dev}）…", flush=True)
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32)
        model.eval().to(dev)
        table = external_byte_lengths(tok)

        rep = ModelReport(model_id=mid)
        for name, ps in suite.sets.items():
            text = ps.text[:max_chars_per_text]
            b_real, nb = score_text_bpb(model, tok, table, text, dev)
            b_shuf, _ = score_text_bpb(model, tok, table, shuffle_chars(text), dev)
            rep.groups[name] = GroupScore(name, b_real, b_shuf, nb)
            print(f"    {name:<28} real {b_real:.4f}  shuffled {b_shuf:.4f}  "
                  f"order_gain {b_shuf - b_real:+.4f}", flush=True)
        reports.append(rep)

        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return reports


def format_report(reports: list[ModelReport]) -> str:
    out: list[str] = []
    out.append("探针构念效度：原文 BPB / 打乱对照 BPB（bit per byte，越低越好）")
    out.append("")
    names = list(reports[0].groups) if reports else []
    head = "| 模型 | " + " | ".join(f"{n} 原文" for n in names) + " | 平均顺序增益 |"
    out.append(head)
    out.append("|---|" + "---:|" * (len(names) + 1))
    for r in reports:
        cells = " | ".join(f"{r.groups[n].bpb_real:.3f}" for n in names)
        out.append(f"| {r.model_id} | {cells} | {r.mean_order_gain:+.3f} |")

    out += ["", "**顺序增益**（打乱后 − 原文）：越大说明模型越依赖组合结构；", ""]
    out.append("| 模型 | " + " | ".join(f"{n}" for n in names) + " |")
    out.append("|---|" + "---:|" * len(names))
    for r in reports:
        cells = " | ".join(f"{r.groups[n].order_gain:+.3f}" for n in names)
        out.append(f"| {r.model_id} | {cells} |")

    out += ["", "**能力单调性**：更强模型的关键差距应当收窄（或至少不反向）。", ""]
    # ⚠️ 这里的键必须是**探针组的真实名字**。早先写成 "rare_minus_common" 这种
    # 拼接名，gap() 查不到就静默返回 NaN —— 表看起来正常，其实一行数据都没有。
    gaps = [("rare", "common", "rare − common"),
            ("bound", "free", "bound − free"),
            ("long_word", "short_word", "long − short word")]
    out.append("| 模型 | " + " | ".join(label for _, _, label in gaps) + " |")
    out.append("|---|" + "---:|" * len(gaps))
    for r in reports:
        cells = " | ".join(f"{r.gap(a, b):+.4f}" for a, b, _ in gaps)
        out.append(f"| {r.model_id} | {cells} |")
    return "\n".join(out)


def main() -> None:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="探针构念效度检验（打乱对照 + 能力单调性）")
    ap.add_argument("--corpus", default="corpus/wiki-330m")
    ap.add_argument("--model", action="append", required=True,
                    help="HF 模型 id，可重复；按预期能力递增排列")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--n-per-group", type=int, default=32)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    reports = validate(args.model, Path(args.corpus), window=args.window,
                       n_per_group=args.n_per_group, device=args.device)
    print()
    print(format_report(reports))


if __name__ == "__main__":
    main()
