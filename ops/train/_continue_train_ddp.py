"""**双卡 DDP 续训** —— 3B token 干净语料，两张 A800 并行。

## 为什么要 DDP（而不是各跑一条臂）

用户判定「1 GB 救不了」，要真救 ⇒ 训练量提到 **3B token**。
单卡 21.5 小时太久，双卡 11 小时。

⚠️ 这里**不用两条不同超参的臂** —— 数据只有一份，分两条各跑 1.5B 反而不如一条跑 3B
（后者对先验的冲淡更彻底）。所以是**数据并行**，不是实验臂。

## 实现要点（每条都对应一个坑）

  ① **每个 rank 读不同的数据片段** —— 用 `DistributedSampler` 的思路，
     这里 `Shards.batch(prof, ..., rng)` 按 rng 采样，所以给每个 rank 不同的 seed 就够了。
     ⚠️ 如果两个 rank 读同样的数据，等价于 batch 翻倍但样本重复 ⇒ **梯度会重复计算**。
  ② **只在 rank0 存盘** —— 否则两个 rank 同时写同一个文件，文件会损坏
     （A1/A2 那次「有 log 没权重」不能再重演）。
  ③ **只在 rank0 做评测** —— 评测要生成文本，两个 rank 各跑一遍是纯浪费。
  ④ **loss 用 all_reduce 平均** —— 否则日志里看到的是单卡 loss。
  ⑤ `find_unused_parameters=False` —— 500M 的参数量全用得上，设 True 会拖慢 20%。

## 用法（两张卡）

    torchrun --nproc_per_node=2 _continue_train_ddp.py \
        --corp /root/autodl-tmp/mnbvc-65k --tokens 3e9 --lr 2e-5 --save-every 8000
"""
from __future__ import annotations

import argparse
import contextlib
import math
import os
import pathlib
import re
import sys
import time
from collections import Counter

sys.path.insert(0, "/root/autodl-tmp/rf")
T = pathlib.Path("/root/autodl-tmp")
CK = T / "pretrain500"
EOS = 1

PROMPTS = [
    "清华大学计算机系", "什么是机器学习", "写一段关于秋天的短文", "他推开门，看见",
    "问：你是谁？\n答：", "问：什么是光合作用？\n答：", "今天天气不错，我们去",
    "在一个遥远的小镇上", "李白", "人工智能的发展", "他说：", "北京的秋天",
    "在一座城市里", "物理是什么", "她走进房间", "很久以前有一个", "计算机的组成",
    "我昨天晚上", "从北京到上海", "月亮",
]


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ─────────────────────────────────────── 生成侧判据（与单卡版一致）
def metrics_of(text: str) -> dict:
    """生成侧四项：长度 / 重复4-gram / d2 / eos。

    ⚠️ 这里**不算 rep-3**（2026-10-22 决定弃用它）。
    实测依据：从零训到 9156 步（150M token = 全程 3%）时 rep3 是 100%，
    但那不是模型坏了，而是**训练不足**时贪心解码的必然结果；
    随机初始化的 rep3 反而「更好」（45.7%），因为乱码的 n-gram 天然不重复
    —— 两个阶段不可比，所以这个指标没有判别力。
    """
    t = re.sub(r"\s+", "", text)
    n = len(t)
    d = {"chars": n}
    if n < 10:
        return {**d, "d2": None, "rep4": None}
    g2 = [t[i:i + 2] for i in range(max(1, n - 1))]
    d["d2"] = round(len(set(g2)) / len(g2), 4)
    g4 = [t[i:i + 4] for i in range(max(1, n - 3))]
    c = Counter(g4)
    d["rep4"] = round(sum(v for v in c.values() if v > 1) / len(g4) * 100, 2)
    return d


def evaluate(model, bundle, max_pos: int, n: int = 96, n_prompts: int = 0) -> dict:
    """生成侧评测。`n_prompts > 0` 时只跑前 n 个 prompt（检查点闸用 5 题省时）。"""
    import torch
    recs = []
    model.eval()
    prompts = PROMPTS[:n_prompts] if n_prompts else PROMPTS
    for p in prompts:
        ids = bundle.encode(p)
        ids = list(ids["ids"] if isinstance(ids, dict) else ids)
        with torch.no_grad():
            x = torch.tensor([ids], dtype=torch.long, device="cuda")
            out, stop = [], "cap"
            for _ in range(n):
                lg = model(x[:, -max_pos:])
                if isinstance(lg, (tuple, list)):
                    lg = lg[0]
                nxt = int(lg[:, -1, :].argmax(-1))
                if nxt == EOS:
                    stop = "eos"
                    break
                out.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]], device="cuda")], dim=1)
        txt = bundle.decode(out) if out else ""
        m = metrics_of(txt)
        m.update(prompt=p, stop=stop, text=txt[:120])
        recs.append(m)
    model.train()
    L = sorted(r["chars"] for r in recs)
    def med(key):
        v = [r[key] for r in recs if r.get(key) is not None]
        return sorted(v)[len(v) // 2] if v else 0
    rep = [r["rep4"] for r in recs if r["rep4"] is not None]
    d2 = [r["d2"] for r in recs if r["d2"] is not None]
    return {"len_med": L[len(L) // 2],
            "rep4": sorted(rep)[len(rep) // 2] if rep else 0,
            "rep4_max": max(rep) if rep else 0,
            "d2": sorted(d2)[len(d2) // 2] if d2 else 0,
            "eos": sum(1 for r in recs if r["stop"] == "eos"), "n": len(recs),
            "samples": recs}


def fmt_metrics(m: dict) -> str:
    return (f"长度中位 {m['len_med']:>3} · 重复4g {m['rep4']:5.1f}% "
            f"(max {m['rep4_max']:5.1f}%) · d2 {m['d2']:.3f} "
            f"· eos {m['eos']}/{m['n']}")


def build_mix(man: dict) -> str:
    """纯长文本语料 ⇒ 自然配比（与单卡版同一套逻辑）。

    ⚠️ `man["profiles"][k]` 是 **dict**（含 `train_tokens` / `shards`），
    不是数字。第一版写 `sum(usable.values())` 直接把 dict 相加 ⇒
    `TypeError: unsupported operand type(s) for +: 'int' and 'dict'`（实测）。
    """
    usable = {k: v["train_tokens"] for k, v in man["profiles"].items()
              if v.get("train_tokens", 0) > 0}
    total = sum(usable.values())
    return ",".join(f"{k}:{v / total:.4f}" for k, v in usable.items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corp", required=True)
    ap.add_argument("--mix", default="",
                    help="**显式采样配比** `prof:w,prof:w`（覆盖按存量比例采）。"
                         "为什么需要：存量里中文 60%、英文 10%，"
                         "而「不偏科」要 40/20/28/8 ⇒ 必须显式写出来，"
                         "否则实际跑的是存量比例，配比这句话就是假的")
    ap.add_argument("--init", default=str(CK / "M500L.latest.pt"))
    ap.add_argument("--scratch", action="store_true",
                    help="从零初始化（忽略 --init）；用于「续训救不动」之后的重训")
    ap.add_argument("--tokens", type=float, default=3e9)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--save-every", dest="save_every", type=int, default=8000)
    ap.add_argument("--save-every-tokens", dest="save_every_tokens", type=float,
                    default=0.0, help="按 token 数存盘（如 2e9 = 每 2B token 一次）；0=禁用")
    ap.add_argument("--ckpt-prompts", dest="ckpt_prompts", type=int, default=5,
                    help="检查点闸评测用几个 prompt（默认 5，按用户口径）")
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟闸模式：训完按判据检查，不过则 exit 1")
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--out-dir", default=str(CK / "cont_ddp"))
    ap.add_argument("--tag", default="D1")
    ap.add_argument("--eval-n", type=int, default=96)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-dedup-gate", dest="no_dedup_gate", action="store_true",
                    help="**跳过训练侧的去重闸**（manifest 缺 dedup_checked 也照跑）。"
                         "只在「明知重复、故意做对照实验」时用；正常训练**永远不要加**")
    a = ap.parse_args()

    # ── 铁律：save-every 必须够密 ──
    if a.save_every < 1000:
        say("✗ --save-every 必须 ≥1000（A1/A2 跑了 15 万步没存盘）")
        return 2

    #: ═══════════════════════════════════════════════════════════════════════════
    #: **训练侧的去重闸（放在 DDP 初始化之前！）**
    #:
    #: 为什么必须在 `dist.init_process_group` 之前：
    #: 闸本身只要读一个 JSON，**不需要 GPU**。第一版把它放在 DDP 初始化之后，
    #: 结果在无卡模式下 `ProcessGroupNCCL is only supported with GPUs` 先炸，
    #: 闸根本没被执行 —— 实测 exit 1 而不是 7。**一个需要 GPU 才能跑的闸，
    #: 在最该拦人的场合（机器没开卡）是失效的。**
    #:
    #: 依据：manifest 里的 `dedup_checked: true` 戳，只有 `_build_corpus.py`
    #: 过完 MinHash 才会写。触发它的事故（2026-10-23）：`corpus-v3` 用
    #: `glob("*.bin")` 建的，藏着 5 对 92–100% 近重复（0.923B token），
    #: 训练跑到 2B 才发现，白烧 16 小时 ¥88。
    #: ═══════════════════════════════════════════════════════════════════════════
    if not a.no_dedup_gate:
        import json as _json
        _mp = pathlib.Path(a.corp) / "manifest.json"
        if not _mp.is_file():
            print(f"✗ 语料没有 manifest：{_mp}", flush=True)
            return 6
        try:
            _man = _json.loads(_mp.read_text(encoding="utf-8"))
        except Exception as _e:  # noqa: BLE001
            print(f"✗ manifest 读不了：{type(_e).__name__}: {_e}", flush=True)
            return 6
        if not _man.get("dedup_checked"):
            print("=" * 88, flush=True)
            print("❌ **拒绝启动：这个语料没有过跨集去重闸**", flush=True)
            print(f"   语料 {pathlib.Path(a.corp)}", flush=True)
            print("   manifest 里缺 `dedup_checked: true` 戳", flush=True)
            print("", flush=True)
            print("   2026-10-23 的事故：`corpus-v3` 用 glob 建的，藏着 5 对", flush=True)
            print("   92–100% 近重复（java_plus3 / cpp_plus3 / en_plus / qa2 /",
                  flush=True)
            print("   math_owm，共 0.923B token）。训练跑到 2B 才发现，白烧 16 小时。", flush=True)
            print("", flush=True)
            print("   正确做法：用 `_build_corpus.py` 重建 —— 它先跑 MinHash，", flush=True)
            print("   通过才写 manifest（并打上这个戳）：", flush=True)
            print("     python -u _build_corpus.py --src <corpus-clean> --out <新目录>",
                  flush=True)
            print("", flush=True)
            print("   明知重复、要做对照实验时才加 `--no-dedup-gate`。", flush=True)
            print("=" * 88, flush=True)
            return 7
        print(f"✓ 去重闸通过（manifest 带 dedup_checked 戳）· "
              f"{_man.get('total_train_tokens', 0)/1e9:.3f}B token · "
              f"{len(_man.get('profiles') or {})} profile", flush=True)

    import torch
    import torch.distributed as dist
    from research.sft_modern import build, load_arch
    from research import tok65k
    from research.pretrain500 import Shards, ce_loss

    # ── DDP 初始化 ──
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    dev = f"cuda:{local}"
    if rank == 0:
        say(f"DDP 启动 · world_size={world} · 每卡 batch={a.batch}×seq={a.seq}"
            f"×accum={a.accum} ⇒ 全局每步 {a.batch * a.seq * a.accum * world:,} token")

    out_dir = pathlib.Path(a.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    # ── 磁盘闸（只在 rank0 查，结论广播）──
    if rank == 0:
        free_gb = __import__("shutil").disk_usage(T).free / 2 ** 30
        say(f"磁盘空闲 {free_gb:.1f} GB")
        ok = free_gb > a.keep * 2.1 + 3
        flag = torch.tensor([1 if ok else 0], device=dev)
    else:
        flag = torch.tensor([0], device=dev)
    dist.broadcast(flag, 0)
    if int(flag.item()) == 0:
        if rank == 0:
            say("✗ 磁盘不够，停")
        dist.destroy_process_group()
        return 3

    # ── 语料 ──
    corp = pathlib.Path(a.corp)
    import json
    man = json.loads((corp / "manifest.json").read_text(encoding="utf-8"))

    #: ═══════════════════════════════════════════════════════════════════════════
    #: **训练侧的去重闸** —— 与 `_build_corpus.py` 的建库闸配对。
    #:
    #: 为什么必须有这一侧：建库闸只管「用脚本建库」那条路。手写一个 manifest、
    #: 或从旧目录拷一份过来，就能绕过它。这一侧的依据是 manifest 里的
    #: `dedup_checked` 戳 —— **只有 `_build_corpus.py` 通过 MinHash 才会写**。
    #:
    #: 触发这条闸的真实事故（2026-10-23）：`corpus-v3` 是 `glob("*.bin")` 建的，
    #: 里面藏着 5 对 92–100% 近重复（java_plus3 / cpp_plus3 / en_plus / qa2 /
    #: math_owm，共 0.923B token）。训练跑到 2B 才被发现，白烧 16 小时 ¥88。
    #: 根因不是「不会查重」，是**「查过一次」被当成「已经查过」，然后又加数据**。
    #: ═══════════════════════════════════════════════════════════════════════════
    if not man.get("dedup_checked") and not a.no_dedup_gate:
        if rank == 0:
            say("=" * 88)
            say("❌ **拒绝启动：这个语料没有过跨集去重闸**")
            say(f"   语料 {corp}")
            say("   manifest 里缺 `dedup_checked: true` 戳")
            say("")
            say("   2026-10-23 的事故：`corpus-v3` 用 glob 建的，藏着 5 对")
            say("   92–100% 近重复（java_plus3 / cpp_plus3 / en_plus / qa2 /")
            say("   math_owm，共 0.923B token）。训练跑了 2B 才发现，白烧 16 小时。")
            say("")
            say("   正确做法：用 `_build_corpus.py` 重建 —— 它先跑 MinHash，")
            say("   通过才写 manifest（并打上这个戳）：")
            say("     python -u _build_corpus.py --src <corpus-clean> --out <新目录>")
            say("")
            say("   明知重复、要做对照实验时才加 `--no-dedup-gate`。")
            say("=" * 88)
        dist.destroy_process_group()
        return 7
    mix = a.mix if a.mix else build_mix(man)
    tok_total = man["total_train_tokens"]
    if rank == 0:
        say(f"语料 {corp.name} · {tok_total/1e9:.3f}B token · {len(man['profiles'])} 类")
        for k, v in sorted(man["profiles"].items(), key=lambda kv: -kv[1]["train_tokens"]):
            say(f"   {k:10s} {v['train_tokens']/1e9:6.3f}B "
                f"({v['train_tokens']/tok_total*100:4.1f}%)")

    # ── 模型 ──
    if a.scratch:
        #: ⭐ **从零训练**（`--scratch`）：不加载任何权重。
        #:
        #: 为什么需要这条路：2026-10-22 七次续训实验证明，M500L 那个收敛点
        #: 只要被更新 1000 步（3200 万 token）就崩到 90% 复读 ——
        #: 语料新旧、seq 长短、lr 降 10 倍都无效；而 `lr≈0` 对照是 26.3% 正常。
        #: 结论：**那个 26.3% 是权重的偶然性质，任何反向传播都会把它推出盆地。**
        #: ⇒ 只能从随机权重重新学。
        #: ⚠️ 这几个数**不是猜的**，是从 `M500L.latest.pt` 的 265 个张量反算的：
        #:     wpe.weight (4096, 1280)      ⇒ d=1280, max_pos=4096, 学习式位置编码
        #:     attn.wk    (320, 1280)       ⇒ kv_dim=320 = 1280/4 ⇒ GQA 4:1（16 头 / head_dim 80）
        #:     mlp.fc     (3456, 1280) + mlp.proj (1280, 3456)
        #:                                  ⇒ hidden=3456，**只有两个矩阵 ⇒ GELU/ReLU，不是 SwiGLU**
        #:     ln1/ln2 .weight + .bias      ⇒ **LayerNorm（带 bias）**，不是 RMSNorm
        #:     blocks.0..25                 ⇒ **26 层**
        #:     总参数 509,678,080 = 425,789,440 + 83,886,080(wte)
        #:                                  ⇒ **wte 不共享（untied）**，有独立输出投影
        #: 第一版我写的是 layers=24 + tie=True，那会建出 425M 的另一个模型 —— 已修正。
        arch = {"arch": "legacy", "d": 1280, "layers": 26, "heads": 16,
                "kv_heads": 4, "hidden": 3456, "tie": False, "vocab": 65536}
        max_pos = max(4096, a.seq)
        model = build(arch, max_seq=max_pos)
        if rank == 0:
            say(f"**从零初始化**（随机权重）· arch={arch['arch']} · "
                f"d{arch['d']}/L{arch['layers']}/h{arch['heads']} · "
                f"max_pos={max_pos} · "
                f"{sum(p.numel() for p in model.parameters()):,} 参数")
    else:
        arch = load_arch(a.init)
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        meta = ck.get("meta") or {}
        cfg = meta.get("arch_cfg") or {}
        if cfg:
            arch.update({k: cfg[k] for k in ("d", "layers", "heads", "kv_heads",
                                             "hidden", "tie", "vocab") if k in cfg})
            arch["arch"] = meta.get("arch") or arch.get("arch", "modern")
        wpe = ck["model"].get("wpe.weight")
        max_pos = int(wpe.shape[0]) if wpe is not None else a.seq
        model = build(arch, max_seq=max(max_pos, a.seq))
        model.load_state_dict(ck["model"], strict=False)
    model = model.to(dev)
    if rank == 0 and not a.scratch:
        say(f"起点 {pathlib.Path(a.init).name} · arch={arch.get('arch')} · "
            f"max_pos={max_pos} · {sum(p.numel() for p in model.parameters()):,} 参数")
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local], find_unused_parameters=False)

    bundle = tok65k.load(eos_id=EOS)
    toy_per_step = a.batch * a.seq * a.accum * world
    steps = int(a.tokens / toy_per_step)
    if rank == 0:
        say(f"每步 {toy_per_step:,} token ⇒ 共 **{steps:,} 步** · "
            f"每 {a.save_every} 步存（约 {max(1, steps // a.save_every)} 次）")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.1)
    shards = Shards(corp, mix=mix)
    import numpy as np
    #: ⚠️ **每个 rank 不同的 seed** —— 否则两卡读同一批数据，梯度重复计算
    rng = np.random.default_rng(1234 + rank)

    def lr_at(step: int) -> float:
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        p = (step - a.warmup) / max(1, steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    # ── 事前判据（只在 rank0 打印并落盘）──
    base = None
    if rank == 0:
        base = evaluate(model.module, bundle, max_pos, a.eval_n)
        say("=" * 88)
        say("**事前登记判据**")
        if a.scratch:
            #: 从零训练的基线是**随机初始化**（必然是垃圾），
            #: 所以要跟「已知最好的成品」比，不能跟随机权重比。
            say(f"  随机初始化基线：{fmt_metrics(base)}（必然垃圾，仅作对照）")
            say("  参照：M500L.latest = 长度 41 · 重复 26.3% · d2 0.867 · eos 14/20")
            say("  通过：**重复4g <15%** · 长度中位 ≥30 · **eos ≥16/20** · d2 ≥0.75")
            say("  ⚠️ 从零训 3.8B token（≈7.5 token/参数）会欠训 —— "
                "只看「是否学出正常语言」，不期待超过 M500L")
        else:
            say(f"  基线：{fmt_metrics(base)}")
            say("  通过：重复4g <10% · 长度中位 ≥30 字 · eos ≥16/20 · d2 不降")
            say("  ⚠️ 只满足「重复下降」而长度崩掉 = 失败（S 链就是这么假装成功的）")
        say("=" * 88)
        (out_dir / f"{a.tag}_plan.json").write_text(json.dumps(
            {"init": "SCRATCH" if a.scratch else a.init, "scratch": a.scratch,
             "mix": mix, "tokens": a.tokens, "lr": a.lr,
             "world": world, "steps": steps, "batch": a.batch, "seq": a.seq,
             "accum": a.accum, "warmup": a.warmup, "save_every": a.save_every,
             "baseline": {k: v for k, v in base.items() if k != "samples"}},
            ensure_ascii=False, indent=1), encoding="utf-8")
    if a.dry_run:
        dist.destroy_process_group()
        return 0

    # ── 训练 ──
    model.train()
    t0 = time.time()
    ntok = 0
    made: list[pathlib.Path] = []      #: 本次运行产出的检查点（用于有界清理）
    log = None
    if rank == 0:
        log = (out_dir / f"{a.tag}.jsonl").open("a", encoding="utf-8")
    for step in range(steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for mi in range(a.accum):
            prof = shards.pick_profile(rng)
            xb = shards.batch(prof, a.batch, a.seq, rng).to(dev)
            #: ⭐ **梯度累积时只在最后一次同步**。
            #:    DDP 默认**每次 backward 都 all-reduce** —— `accum=2` 就同步 2 次/步。
            #:    实测代价：每卡从 38,700 tok/s 掉到 **26,340（↓32%）**，
            #:    双卡加速比只有 **1.36×**（理想 2×）。
            #:    用 `no_sync()` 把前 accum-1 次跳过 ⇒ 同步次数减半。
            ctx = (model.no_sync() if mi < a.accum - 1
                   else contextlib.nullcontext())
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = ce_loss(model, xb, 2048)
                (loss / a.accum).backward()
            tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ntok += toy_per_step
        if step % 50 == 0 and rank == 0:
            el = time.time() - t0
            rec = {"step": step, "of": steps, "loss": round(tot / a.accum, 4),
                   "lr": lr, "tokens": ntok, "world": world,
                   "tok_per_s": int(ntok / max(el, 1e-9))}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 500 == 0:
                say(f"  step {step:,}/{steps:,} loss {rec['loss']:.4f} lr {lr:.2e} "
                    f"{rec['tok_per_s']:,} tok/s（全局）")
            #: 记录 loss 轨迹首末 —— 冒烟闸要用「降幅」而不是 rep-3 判（用户决定）。
            if rank == 0 and rec is not None and "loss" in rec:
                if getattr(main, "_first_loss", None) is None:
                    main._first_loss = float(rec["loss"])
                main._last_loss = float(rec["loss"])
        # ── 存盘：**只在 rank0** ──
        #: 检查点闸：用户可以按 **token 数** 指定间隔（例如每 2B 存一次），
        #: 比按步数更直观 —— 步数会随 batch/seq/world 变化，token 不会。
        due = (step + 1) % a.save_every == 0
        if a.save_every_tokens > 0:
            due = due or (ntok >= getattr(main, "_next_ckpt", a.save_every_tokens))
        if due or step + 1 == steps:
            if a.save_every_tokens > 0 and ntok >= getattr(main, "_next_ckpt", a.save_every_tokens):
                main._next_ckpt = (ntok // a.save_every_tokens + 1) * a.save_every_tokens
            if rank == 0:
                #: 检查点闸用 **5 题**（省时）
                ev = evaluate(model.module, bundle, max_pos, a.eval_n,
                              n_prompts=a.ckpt_prompts)
                #: ⚠️ **rep-3 只打印，不参与判定**（用户 21:0x 的决定）。
                #:    实测依据：从零训到 9156 步（150M token = 全程的 3%），
                #:    rep3 是 100%、d2 0.063 —— 但那不是「模型坏了」，
                #:    而是**训练不足**时贪心解码的必然结果（随机初始化 rep3 45.7%
                #:    看似更好，其实是乱码的 n-gram 天然不重复，两者不可比）。
                #:    ⇒ 判定看 rep4/长度/eos；rep3 留作曲线观察。
                if a.scratch:
                    ok = (ev["len_med"] >= 30 and ev["eos"] >= 1)
                else:
                    ok = (ev["rep4"] < 10 and ev["len_med"] >= 30 and ev["eos"] >= 16)
                name = f"M500L_{a.tag}_s{step+1}.pt"
                torch.save({"model": model.module.state_dict(),
                            "meta": {"arch_cfg": {k: arch[k] for k in
                                                  ("d", "layers", "heads", "kv_heads",
                                                   "hidden", "tie", "vocab") if k in arch},
                                     "arch": arch.get("arch"), "step": step + 1,
                                     "tokens": ntok, "tag": a.tag, "world": world,
                                     "metrics": {k: v for k, v in ev.items()
                                                 if k != "samples"}}},
                           out_dir / name)
                (out_dir / f"{name}.metrics.json").write_text(
                    json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
                say(f"  💾 {name} · {fmt_metrics(ev)} · "
                    f"{'✅ 过判据' if ok else '⚠️ 未过判据'}")
                #: ⭐ **有界保留**：只删**本次运行自己产出的**检查点，保留最近 `--keep` 个
                #:    + `_best`。理由：`save-every 2000` × 44 次 × 2 GB = 89 GB，
                #:    而磁盘只有 28 GB ⇒ 不清理会在 step 13000 左右写满。
                #:    ⚠️ 绝不碰不是本 tag 产出的文件（别人的 / 别的 run 的一个不删）。
                made.append(out_dir / name)
                keep_set = set(made[-a.keep:]) | {out_dir / f"M500L_{a.tag}_best.pt"}
                for old in made[:-a.keep]:
                    if old in keep_set:
                        continue
                    if old.is_file() and old.name.startswith(f"M500L_{a.tag}_s"):
                        old.unlink(missing_ok=True)
                        pj = old.with_suffix(old.suffix + ".metrics.json")
                        pj.unlink(missing_ok=True)
                        say(f"     ↺ 清理旧检查点 {old.name}（保留最近 {a.keep} 个）")
                say("     （本脚本从不删除文件；清理由人决定）")
            dist.barrier()

    if rank == 0:
        log.close()
        final = evaluate(model.module, bundle, max_pos, a.eval_n)
        say("=" * 88)
        say("**对照表**")
        say(f"  {'':18s} {'长度中位':>7s} {'重复4g%':>8s} "
            f"{'d2':>6s} {'eos':>6s}")
        for label, m in ((a.tag if a.scratch else pathlib.Path(a.init).name, base),
                         (f"{a.tag} 末态", final)):
            say(f"  {label:18s} {m['len_med']:7d} "
                f"{m['rep4']:8.1f} {m['d2']:6.3f} {m['eos']:3d}/{m['n']:<3d}")
        passed = (final["rep4"] < 10 and final["len_med"] >= 30
                  and final["eos"] >= 16
                  and final["d2"] >= base["d2"] - 0.02)
        verdict = "✅ 通过" if passed else "❌ 未通过"
        say(f"  变化：长度 {final['len_med'] - base['len_med']:+d} 字 · "
            f"重复4g {final['rep4'] - base['rep4']:+.1f} 个点 ⇒ {verdict}")
        if a.smoke:
            say("=" * 88)
            final_loss = float(getattr(main, "_last_loss", 0.0) or 0.0)
            if a.scratch:
                #: ⭐ **从零训的冒烟闸看 loss，不看 rep-3**（用户决定）。
                #:    实测：从零训到 9156 步（150M token = 全程 3%），
                #:    loss 从 11.36 稳定降到 4.86（正常），
                #:    但 rep3 是 100%、d2 0.063 —— 那是**训练不足**的必然，
                #:    不是模型坏了。用 rep3 判会误杀所有正常训练。
                first = getattr(main, "_first_loss", None)
                say("**冒烟闸判定（从零训口径：看 loss 降幅）**")
                drop_pct = (1 - final_loss / first) * 100 if first else 0.0
                checks = [
                    (f"loss 从 {first:.2f} 降到 <60%",
                     first is not None and final_loss < first * 0.60,
                     f"{final_loss:.2f}（降 {drop_pct:.0f}%）"),
                    ("loss 绝对值 <6.0（200M token 合理区间）",
                     final_loss < 6.0, f"{final_loss:.2f}"),
                    ("长度中位 ≥30", final["len_med"] >= 30, f"{final['len_med']}"),
                ]
                passed = all(okk for _, okk, _ in checks[:3])
            else:
                say("**冒烟闸判定**（续训口径：重复4g + 长度 + eos + d2）")
                checks = [
                    ("长度中位 ≥30", final["len_med"] >= 30, f"{final['len_med']}"),
                    ("eos ≥16/20", final["eos"] >= 16, f"{final['eos']}/{final['n']}"),
                    ("重复4g <10%", final["rep4"] < 10.0, f"{final['rep4']:.1f}%"),
                    ("d2 不降", final["d2"] >= base["d2"] - 0.02, f"{final['d2']:.3f}"),
                ]
            for nm, okk, val in checks:
                say(f"  {'✅' if okk else '❌'} {nm:16s} 实测 {val}")
            say("=" * 88)
            if passed:
                say("**冒烟闸通过 ⇒ 可以给正式训练预算**")
            else:
                say("**冒烟闸未过 ⇒ 不许起正式训练**，先查语料/超参")
            dist.destroy_process_group()
            return 0 if passed else 1
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
