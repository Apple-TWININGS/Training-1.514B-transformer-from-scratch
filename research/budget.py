"""``research/budget.py`` —— 成本数字的**唯一来源**：从 sweep 配置算出卡时与费用。

为什么需要这个模块
------------------
「同一个数字在多处写着、改一处漏一处」在这个项目里已经造成三次误导：

1. ``docs/research-plan.md`` §1.3 的算力表停在「RTX 4090 / ¥2 卡时 / L 档 120M 参数」，
   而全项目实际用的是 **A800 / ¥8 卡时 / L 档 85.06M 非嵌入参数** —— 差约 4 倍。
2. 那张过期表被别的读者（包括另一个模型）据以判断「pilot 只要 7.8 GPU 小时」，
   而实际是 140 —— 差 18 倍。
3. ``train_flops`` 漏了输出投影，所有成本被低估 2.2 倍，而那个数同时出现在
   三个 sweep 配置的注释、runbook、README、路线图里，改一处要改六处。

**根治办法不是「记得同步」，而是让数字只有一个来源。** sweep 配置本身就是计划
（它写着 steps / batch / seq_len / 价格 / 吞吐假设），本模块从配置里读出这些量，
用 ``research.flops`` 算出结果，再把结果**生成**进文档的标记块：

.. code-block:: markdown

    <!-- BEGIN GENERATED: pilot-costs -->
    （本模块生成，请勿手改）
    <!-- END GENERATED: pilot-costs -->

于是文档里的数字**不可能是手抄的**，而 :func:`check` 会保证它不会漂移。
``tests/test_budget.py`` 把它接进测试套件。

用法::

    python -m research.budget                # 打印
    python -m research.budget --write        # 写进文档的标记块
    python -m research.budget --check        # 校验是否一致（不一致则退出码非 0）
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from models.gpt import GPT, GPTConfig
from research.flops import cost_cny, gpu_hours, param_breakdown, train_flops
from console_utf8 import enable_utf8_output

__all__ = ["Stage", "load_stages", "render_table", "check", "write", "BLOCK_NAME"]

PROJECT = Path(__file__).resolve().parent.parent
SWEEPS = PROJECT / "research" / "sweeps"
BLOCK_NAME = "pilot-costs"

BEGIN = f"<!-- BEGIN GENERATED: {BLOCK_NAME} -->"
END = f"<!-- END GENERATED: {BLOCK_NAME} -->"

# 要生成的阶段（顺序即展示顺序）。冒烟不在内 —— 它只有 2048 token，没有预算意义。
STAGE_FILES = ["pilot-s.yaml", "pilot-m.yaml", "pilot-l.yaml",
               # 基线臂自成一套协议（三档同协议那条不变量不允许它塞进 pilot-s），
               # 但它同样要有**生成**的成本数字 —— 否则基线预算只能靠嘴报。
               "pilot-base-s.yaml"]

# 承载生成块的文档。缺标记的文件会被 :func:`check` 报出来（而不是静默跳过），
# 否则「以为在自动同步、其实没接上」是更糟的状态。
#
# `docs/research-plan.md` 是 2026-10-03 加进来的：它的 §1.3 一直有一张**手写**的
# 算力表，写着 L 档 55 TFLOPS / 6.96 卡时 / ¥56，而配置里的 `assumed_tflops`
# 早已是实测的 132.0、单价是实付的 ¥5.59。规划文档里的数字没人校对，
# 于是它漂了几个月 —— 现在它与 README/runbook 共用同一个生成块。
# ⚠️ 2026-10-12：`README.md` → `docs/running.md`。README 拆成「门面 + docs/」之后，
# 成本表随「怎么跑」那一节搬进了 `docs/running.md`，生成块必须跟着搬 ——
# 块不在文档里就等于「以为在自动同步、其实根本没接上」，而那比数字过期更糟。
DOC_FILES = [
    "docs/running.md",
    # 2026-11-23：runbook-pilot 曾归档进 _archive-20261123；2026-12-31 文档清理删掉了旧归档，
    # 现行 runbook 回到 docs/runbook-pilot.md（生成块随之回去），这里跟着指回现行文件。
    "docs/runbook-pilot.md",
]

WALL_CARDS = (1, 4)


@dataclass
class Stage:
    """一个 sweep 配置折算出的预算。"""

    name: str
    n_layer: int
    n_embd: int
    block_size: int
    non_embedding: int
    tokens_per_run: int
    n_runs: int
    tflops: float
    price: float
    vocab_pad: int | None

    @property
    def gpu_hours_per_run(self) -> float:
        fl = train_flops(
            self.non_embedding, self.tokens_per_run, self.n_layer, self.n_embd,
            self.block_size, vocab_size=self.vocab_pad or 0,
        )
        return gpu_hours(fl, self.tflops)

    @property
    def gpu_hours_total(self) -> float:
        return self.gpu_hours_per_run * self.n_runs

    @property
    def cost(self) -> float:
        return cost_cny(self.gpu_hours_total, self.price)


def _non_embedding(n_layer: int, n_head: int, n_embd: int, block_size: int) -> int:
    """非嵌入参数量。

    在 **meta 设备**上建模型只为数参数：按真实 dims 实例化会真分配权重
    （L 档 85M 尚可，7B 档就是 26 GB、90 秒）。
    """
    with torch.device("meta"):
        m = GPT(GPTConfig(vocab_size=1, n_layer=n_layer, n_head=n_head,
                          n_embd=n_embd, block_size=block_size, dropout=0.0))
    pb = param_breakdown(m)
    return pb.total - pb.embedding - pb.positional


def load_stages(sweeps_dir: Path = SWEEPS) -> list[Stage]:
    """把每个 pilot 配置折算成一个 :class:`Stage`。

    所有输入都来自配置本身，本模块不持有任何手抄的常数。
    """
    out: list[Stage] = []
    for fname in STAGE_FILES:
        path = sweeps_dir / fname
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        d = cfg["defaults"]
        m, t, dat, c = d["model"], d["train"], d["data"], d["cost"]
        steps = int(t["steps"])
        batch = int(t["batch"])
        accum = int(t.get("grad_accum", 1))
        seq = int(dat["seq_len"])
        n_variants = len(cfg["variants"])
        n_seeds = len(cfg["seeds"])
        out.append(
            Stage(
                name=cfg["name"],
                n_layer=int(m["n_layer"]),
                n_embd=int(m["n_embd"]),
                block_size=int(m["block_size"]),
                non_embedding=_non_embedding(int(m["n_layer"]), int(m["n_head"]),
                                             int(m["n_embd"]), int(m["block_size"])),
                tokens_per_run=steps * batch * accum * seq,
                n_runs=n_variants * n_seeds,
                tflops=float(c["assumed_tflops"]),
                price=float(c["price_per_gpu_hour"]),
                vocab_pad=dat.get("vocab_pad"),
            )
        )
    return out


def _wall(hours: float) -> str:
    if hours < 48:
        return f"{hours:.0f} 小时"
    return f"{hours / 24:.1f} 天"


def _fmt_price(price: float) -> str:
    """单价格式化：整数就写整数，带小数就保留两位。

    写成 `f"{price:.0f}"` 会把 5.59 显示成「¥6/卡时」—— 一个**看起来精确、
    其实是错的**数字。这个项目已经因为「文档里的数字与真实值不一致」中过三次，
    所以宁可显示 5.59，也不显示一个取整后的 6。
    """
    return f"{price:g}" if float(price).is_integer() else f"{price:.2f}"


def render_table(stages: list[Stage]) -> str:
    """渲染成 markdown。**这是唯一被允许写这些数字的地方。**"""
    lines = [
        "> 本表由 `python -m research.budget --write` 从 `research/sweeps/*.yaml` "
        "生成，**请勿手改**。",
        "> 配置里的 `steps` / `batch` / `seq_len` / `cost` 是唯一来源；"
        "改配置后重跑该命令即可。",
        "",
        "| 阶段 | 层/维度 | 非嵌入参数 | token/run | run 数 | 卡时/run | 卡时合计 | 费用 | "
        + " | ".join(f"{c} 卡墙钟" for c in WALL_CARDS) + " |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"
        + "---:|" * len(WALL_CARDS),
    ]
    for s in stages:
        walls = " | ".join(_wall(s.gpu_hours_total / c) for c in WALL_CARDS)
        lines.append(
            f"| `{s.name}` | {s.n_layer}/{s.n_embd} | {s.non_embedding:,} | "
            f"{s.tokens_per_run:,} | {s.n_runs} | {s.gpu_hours_per_run:.2f} | "
            f"**{s.gpu_hours_total:.0f}** | **¥{s.cost:,.0f}** | {walls} |"
        )
    lines += [
        "",
        f"（按 A800 ¥{_fmt_price(stages[0].price)}/卡时 —— 实测租用价，"
        f"不是市场参考价；吞吐取各配置的 `assumed_tflops`，"
        f"S/L 为实测、M 为推断，见 `research/scales.py` 的说明。"
        f"词表按 `vocab_pad` 补齐后计算 —— 输出投影 `6·V·d` 必须计入，"
        f"漏掉会随词表系统性低估算力。）",
        "",
        "> ⚠️ **实际可用算力是 1 张卡。** 「4 卡墙钟」一列由 `research/budget.py` 的 "
        "`WALL_CARDS = (1, 4)` 生成，是**假设值** —— 本项目**没有任何 4 卡机器**，"
        "那台 4×5090 已关机且 bf16 跨机不可比（偏差 +0.0231 BPB，见 "
        "`docs/runbook-pilot.md` §6.9），而本项目要争的最小效应只有 0.0019 BPB。"
        "**一切墙钟与费用估算都要读「1 卡」那一列。**",
    ]
    return "\n".join(lines)


def _replace_block(text: str, body: str) -> tuple[str, bool]:
    """把标记块之间的内容替换为 ``body``。返回 (新文本, 是否发生改动)。"""
    i = text.find(BEGIN)
    j = text.find(END)
    if i < 0 or j < 0 or j < i:
        raise ValueError("找不到完整的生成标记块")
    new = text[: i + len(BEGIN)] + "\n" + body + "\n" + text[j:]
    return new, new != text


def check(files: list[Path] | None = None) -> list[str]:
    """校验文档中的生成块与配置一致。返回问题列表（空 = 一致）。"""
    body = render_table(load_stages())
    problems: list[str] = []
    for rel in (files or [PROJECT / f for f in DOC_FILES]):
        p = Path(rel)
        if not p.exists():
            problems.append(f"{p} 不存在")
            continue
        text = p.read_text(encoding="utf-8")
        if BEGIN not in text or END not in text:
            problems.append(
                f"{p} 缺少生成标记块 —— 文档与配置之间没有自动同步，"
                f"数字迟早会漂移（这已经发生过三次）"
            )
            continue
        i = text.find(BEGIN) + len(BEGIN)
        j = text.find(END)
        if text[i:j].strip() != body.strip():
            problems.append(
                f"{p} 的生成块与 sweep 配置**不一致**："
                f"运行 `python -m research.budget --write` 重新生成"
            )
    return problems


def write(files: list[Path] | None = None) -> None:
    body = render_table(load_stages())
    for rel in (files or [PROJECT / f for f in DOC_FILES]):
        p = Path(rel)
        text = p.read_text(encoding="utf-8")
        new, changed = _replace_block(text, body)
        if changed:
            p.write_text(new, encoding="utf-8")
        print(f"  {'已更新' if changed else '无需改动'}  {p.relative_to(PROJECT)}")


def main() -> None:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="从 sweep 配置生成成本表（唯一来源）")
    ap.add_argument("--write", action="store_true", help="写进文档的生成块")
    ap.add_argument("--check", action="store_true", help="校验一致性，不一致则退出码非 0")
    args = ap.parse_args()

    if args.check:
        problems = check()
        for p in problems:
            print(f"✗ {p}", file=sys.stderr)
        if problems:
            sys.exit(1)
        print("✓ 文档中的成本表与 sweep 配置一致")
        return

    if args.write:
        write()
        return

    print(render_table(load_stages()))


if __name__ == "__main__":
    main()
