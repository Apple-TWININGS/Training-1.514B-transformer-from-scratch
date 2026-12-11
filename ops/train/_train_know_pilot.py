#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
#: ⚠️ 冻结副本：_train_1b_v2_smoke.py @ 2026-12-03 (md5 59fb8c5d76326bad664bbb86d2d7d2dd)
#: + RELWARM 补丁（只有 warmup 那一段不同，其余逐字相同）。
#: 为什么复制：③ 知识 CPT 要 RELWARM（从 5e-6 抬到 2e-5），但共享训练器在 A' 第一段
#: 训练期间不能被改；pilot 用它来严格复现 ③ 的 lr 曲线。A' 第一段结束后若
#: _train_1b_v2_smoke.py 已带 RELWARM，pilot 优先用共享那份。
"""1B 预训练入口 v2（重写版）：单机双卡 DDP + 按配额流式读本地分片 + 断点续训。

为什么重写
----------
旧的 `_train_1b_stream.py` 结构被多次补丁破坏（`main()` 被截断、`core` 未定义），
已经无法执行；继续打补丁风险大于收益。这里按验证过的骨架重写：

* 模型：`research.pretrain500.GPT500`（与 `_bench_1b_ddp.py` 同一条路径，实测 30,361 tok/s）
* 数据：`/root/autodl-tmp/corpus-v20/<profile>/*.bin`（uint16, EOS=1），
        按 `v21_quota_30B.json` 的桶比例抽，**支持掩码**
        （`/root/v21/masks/<p>/keep.npy` 质量 + `dedup_keep.npy` 去重）
* 断点：每 `--save-every` 步存 `latest.pt`（含模型+优化器+step+已看 token），可续
* 目标：`--tokens`（默认 30e9）

用法
----
    torchrun --nproc_per_node=2 --master_port=29580 ops/train/_train_1b_v2.py \
        --tokens 30000000000 --micro 6 --seq 2048 --out /root/ckpt_1b_30b
"""
from __future__ import annotations

import yaml
import argparse
import contextlib
import json
import os
import pathlib
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO = pathlib.Path("/root/repo")
import sys  # noqa: E402

sys.path.insert(0, str(REPO))

V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
MASKS = pathlib.Path("/root/v21/masks")
QUOTA = pathlib.Path("/root/v21/v21_quota_ACTIVE.json")   #: 2026-11-05 改名：原 v5 文件名与内容版本严重不符，易被并发改写搞乱   #: v5：books_zh 750M（约 2.2 轮），量从 zh_web 富余出
VOCAB = 65536
MODEL_KEYS = ("d", "n_layer", "n_head", "n_kv", "hidden", "max_seq")
#: **结构唯一来源 = config-1_5b.yaml 的 model: 段**。
#: 2026-11-03 之前这里是硬编码常量，和 config 靠人手工保持一致——
#: 评审时发现三处口径并存（1.2207B / 1.38B / 1.1956B），根因就是它。
#: 现在 ARCH 由 `_model_arch()` 在启动时填充；缺字段直接报错，不静默走默认。
ARCH: dict = {}
MODEL_NAME = "Laniakea-1.5B"   #: 2026-11-24 定名（拉尼亚凯亚）


def _model_arch(cfg_path: str) -> dict:
    """把 YAML 的 model: 段读成 GPT500 的构造参数。"""
    import yaml
    p = pathlib.Path(cfg_path)
    if not p.is_file():
        raise SystemExit(f"找不到 config: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    model = raw.get("model") or {}
    miss = [k for k in MODEL_KEYS if k not in model]
    if miss:
        raise SystemExit(f"config 的 model 段缺字段: {miss}（文件 {p}）")
    return {k: model[k] for k in MODEL_KEYS}


#: 桶 → profile 目录名。新切的 8.31B 走 dl_* / books_v5，前缀 dl_ 的名字与磁盘目录同名，
#: books_v5 是 `/root/autodl-tmp/corpus-v21/books_v5`（指向 corpus-clean-v4/books_zh 的软链）。
BUCKETS: dict[str, list[str]] = {
    "zh_web": ["skypile_worker", "skypile_019", "zh_extra", "news", "md_news", "forum",
               "ic2_news"],
    "code": ["code_sc", "code_plus", "md_code", "cpp_plus_dd", "jihu_java", "my_code",
             "dl_code", "code_gold"],
    "math": ["arxiv_ml", "md_math", "megamath"],   #: 2026-11-05 math_numina moved to cot_math (Q&A format belongs there); math keeps only web/paper/formula prose
    "en_other": ["en_dedup", "ml_en", "en_plus3", "camel_astro", "cosmopedia",
                 "guten_phil", "dl_en"],
    "en_edu": ["en_edu"],
    "dl_wiki_zh": ["dl_wiki_zh"],
    "dl_code2": ["dl_code2"],
    "code_add": ["code_add"],
    "guten_books": ["guten_books"],
    "zh_pro": ["law_zh", "law_zh2", "law_extra", "md_law", "md_gov", "md_finance",
               "med", "med2", "my_docs", "ml_zh", "ml_doc_zh", "dl_ref"],
    "zh_misc": ["ic2_lit", "ic2_film", "ic2_tech"],
    "novel": ["novel_clean"], "wiki": ["wiki_zh", "md_wiki", "wiki2"],
    #: ⭐ 2026-11-22 15:2x：换成重建的 dialog_zh3（LCCC 完整版 + Belle 多轮 + dialog_zh + dialog_zh2）。
    #: 旧映射 ["dialogue","dialog_zh2"] 实际只有 13.66M + 4.43M = 18.1M token（dialog_zh2 的
    #: state.json 声称 120M 是**计划值**，构建被打断只落了 3.7%），导致对话被反复过 34 遍。
    #: 收成单 profile 还有个好处：桶内是均匀抽 profile 的，多 profile 会让小池子被隐性放大。
    #: ⚠️ 2026-11-24 记：dialog 桶早先映射过 ["qa", ...] 与 ["qa_v2", ...]（见 5b643e6）。
    #: qa_v2 是 wikiHow 英文 how-to（"How to Dust Hair" 那种），混进对话桶后模型会学成
    #: 说明书腔、答非所问（用户说的"抽风"）。已移除，**不要为了补对话量再加回来**。
    "dialog": ["dialog_zh3"],
    "books_zh": ["books_zh", "md_book", "public_domain"],
    "ind": ["ind"], "stem_text": ["stem_text"], "instr_seed": ["instr_seed", "instr_seed2", "instr_seed3"],
    #: 2026-11-05 patch: these 6 buckets were missing from BUCKETS, so 31.5% of the v14.6 mixture could never be sampled
    "ultrafine_zh": ["ultrafine_zh"],
    "cot_math": ["cot_math", "math_numina"],
    "parallel_zh_en": ["parallel_zh_en"],
    "judgement_zh": ["judgement_zh_clean"],
    "annual_report": ["annual_report"],
    "mnbvc_clean": ["mnbvc_clean"],   #: 2026-11-11 MNBVC 清洗版（bloom 去重后 5.35B token）
    #: 2026-11-24：API 问答精选（knowledge/cot/math/cs408/llm_knowledge 等，去 PII/去印尼制度后 ~41M token）
    "api_qa": ["api_qa"],
    "philosophy_zh": ["philosophy_zh"],

}


from ops.corpus._masked_sampler import MaskedSampler  # noqa: E402


def rank0() -> bool:
    return int(os.environ.get("RANK", 0)) == 0


def say(msg: str) -> None:
    if rank0():
        print(msg, flush=True)


def pick_shard(profile: str, rng: random.Random) -> pathlib.Path | None:
    for root in (NEW, V20):
        d = root / profile
        if d.is_dir():
            bins = sorted(d.glob("*.bin"))
            if bins:
                return bins[rng.randrange(len(bins))]
    return None


def load_mask(profile: str) -> np.ndarray | None:
    """质量掩码 × 去重掩码（若有）。"""
    m = None
    for name in ("keep.npy", "dedup_keep.npy"):
        p = MASKS / profile / name
        if p.is_file():
            a = np.load(p, mmap_mode="r")
            m = np.asarray(a, dtype=bool) if m is None else (m & np.asarray(a, dtype=bool)[: len(m)])
    return m


#: ── 2026-11-22 死代码清理 ─────────────────────────────────────────
#: 这里曾有 EOS_INJECT / _probe_eos / build_eos_inject() / class Sampler，
#: 共 78 行。它们从未被执行：真正的采样器是 BlockSampler（子类覆写了
#: next_tokens），EOS 注入与样板词筛查现已统一到
#: ops/corpus/_masked_sampler.MaskedSampler._eos_fix 与 _shard_ok。
#: 留着只会让下一个人再改错地方（今天已经因此白重启 4 次）。


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config-1_5b.yaml",
                    help="模型结构的唯一来源（config 的 model: 段），不再硬编码 ARCH")
    ap.add_argument("--tokens", type=float, default=0.0,
                    help="0 = 用 config 的 train.tokens（默认，避免与配置失配）")
    ap.add_argument("--micro", type=int, default=6)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--out", default="/root/ckpt_1b_30b")
    ap.add_argument("--steps", type=int, default=0, help="0=按 tokens 自动算")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--ac", type=int, default=0,
                    help="1=开激活检查点（省显存，代价是反向多算一遍；用来换更大的 micro）")
    ap.add_argument("--stages", default="0.75,0.93", help="base->mid->decay 的分界（按步数比例）")
    ap.add_argument("--mix", default="", help='JSON: {"mid":{...},"decay":{...}} 桶乘数')
    a = ap.parse_args()

    local = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local)
    dist.init_process_group(backend="nccl", timeout=__import__("datetime").timedelta(minutes=30))

    quota = json.loads(QUOTA.read_text(encoding="utf-8"))["by_bucket"]
    #: 002 上这些桶的分片已被清理；smoke 先删掉，避免 preflight 直接退出
    for _bad in ("api_qa", "judgement_zh"):
        quota.pop(_bad, None)
        BUCKETS.pop(_bad, None)

    #: 2026-11-05 修：配额↔桶 对齐自检。今天的故障是 BUCKETS 缺 6 桶（31.5% 采不到）
    #: 与配额缺 3 桶（29.32% 的权重空转）。这里把两种失配都变成显式输出/硬失败：
    #:   配额有、桶没有 → sampler 只会空转重试把权重静默浪费 ⇒ 直接退出
    #:   桶有、配额没有  → 该桶永不被采样（死桶是预期的），只告警
    from ops.corpus._masked_sampler import V20 as _V20, NEW as _NEW
    _qk, _bk = set(quota), set(BUCKETS)
    _qsum = sum(quota.values())
    say(f"配额：{len(_qk)} 个桶 · 合计 {_qsum/1e9:.3f}B token")
    say(f"BUCKETS：{len(_bk)} 个桶")
    #: 2026-11-05：配额桶必须有可读分片，否则 sampler 只会在该桶上空转重试，
    #: 权重被静默重归一（今天 BUCKETS 缺 6 桶 / 死桶进配额都是这类故障）。
    _noData = []
    for _b in sorted(_qk):
        _okb = False
        for _p in BUCKETS.get(_b, []):
            for _r in (_V20, _NEW):
                _d = _r / _p
                if _d.is_dir() and any(x.stat().st_size > (1 << 20) for x in _d.glob("*.bin")):
                    _okb = True
                    break
            if _okb:
                break
        if not _okb:
            _noData.append(_b)
    if _noData:
        raise SystemExit(f"❌ 配额桶没有可用分片（权重会空转）：{_noData}")
    #: 2026-11-24：配额 vs 实际数据池。只查「有没有文件」不够 —— books/wiki/dialog
    #: 的池子只有配额的 1/5~1/2，采样器会静默循环重读（实测 books 9.2 遍、dialog 6.2 遍、
    #: wiki 4.6 遍）。这里把「配额超过池子 2 倍」的桶显式打出来。
    def _pool_tokens(bucket: str) -> int:
        seen: set[str] = set()
        tot = 0
        for prof in BUCKETS.get(bucket, []):
            for root in (NEW, V20):
                d = root / prof
                if not d.is_dir():
                    continue
                rp = str(d.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                for f in d.glob("*.bin"):
                    if f.is_file():
                        tot += f.stat().st_size // 2
        return tot

    _over = []
    for _b in sorted(_qk):
        _p = _pool_tokens(_b)
        if _p and quota[_b] / _p > 2.0:
            _over.append((_b, quota[_b] / _p, _p / 1e9))
    if _over:
        say("⚠️ 配额超过数据池 2 倍（采样器会反复重读）：" + " · ".join(
            f"{b} {r:.1f}×（池 {p:.2f}B）" for b, r, p in _over))
    _missing = sorted(_qk - _bk)
    if _missing:
        raise SystemExit(f"❌ 配额里的桶在 BUCKETS 里没有映射（权重会被空转浪费）：{_missing}")
    _noq = [b for b in sorted(_bk - _qk)
            if any((r / p).is_dir() for p in BUCKETS[b] for r in (_V20, _NEW))]
    if _noq:
        say(f"⚠️ 有桶无配额（永不被采样）：{_noq}")
    out = pathlib.Path(a.out)
    if rank0():
        out.mkdir(parents=True, exist_ok=True)

    from research.pretrain500 import GPT500

    ARCH.update(_model_arch(a.config))        #: 结构唯一来源 = config
    assert torch.cuda.is_available(), \
        "无卡开机：训练需要 GPU。数据准备阶段请勿启动训练脚本。"
    say(f"结构来自 {a.config}：{ARCH}（modern=True, tie=True）")
    model = GPT500(vocab=VOCAB, modern=True, tie=True, **ARCH).cuda(local)
    if a.ac:
        model.grad_ckpt = True                 #: 激活检查点：反向重算，省激活显存
        say("激活检查点：开")
    #: 2026-11-04：`torch.compile` 能把 **LM head + cross_entropy 融合**，而那个
    #: 65536 词表 × 8 亿 logit 的头是当前的瓶颈（micro 6→7 只涨 1.2%，说明不是
    #: batch 太小，是这一步的显存带宽/算子开销）。
    #: ⚠️ 编译要在 DDP 之前包，且首次 forward 会花 1–3 分钟编译 —— 冒烟时别被这吓到。
    if os.environ.get("TRAIN_COMPILE", "0") == "1":
        say("torch.compile：开（首次 forward 会编译 1–3 分钟）")
        model = torch.compile(model)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local],
                                                    gradient_as_bucket_view=True)
    opt = torch.optim.AdamW(ddp.parameters(), lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=True)

    step0, seen = 0, 0
    ck = out / "latest.pt"
    if ck.is_file():
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        ddp.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        step0, seen = int(blob.get("step", 0)), int(blob.get("tokens_seen", 0))
        say(f"续训：ckpt step {step0} · 已看 {seen / 1e9:.2f}B token")

    per_step = a.micro * a.seq * world * a.accum
    #: 2026-11-15：step 只有 per_step 不变时才有意义。accum 1→8 后 ckpt 的 step(621,000)
    #: 是旧口径，与新 total_steps(183,105) 不可比 —— 用 tokens_seen 反推。
    if seen > 0:
        _step_from_tokens = int(seen // per_step)
        if _step_from_tokens != step0:
            say(f"  ⚠️ per_step 变了（{per_step:,}）：step0 {step0:,} → {_step_from_tokens:,}"
                f"（按已看 {seen/1e9:.2f}B token 反推）")
        step0 = _step_from_tokens
    #: ── tokens 解析：命令行 > config > 报错 ────────────────────────
    #: 2026-11-05 修：原先 default=30e9 硬编码，config 的 45B 从未生效，
    #: 导致只训 1,220,703 步（30B）而非 1,831,054 步（45B）。
    #: 2026-11-05 修：原先用 `a.tokens and a.steps == 0` 推断来源，但 a.tokens 此刻
    #: 已被 config 覆盖 —— 两种路径都会打错标签（config 入口显示"命令行"，
    #: 命令行入口显示"config"）。改为先记住命令行是否给了值，标签才可信。
    _src = "命令行"
    if not a.tokens:
        _c = yaml.safe_load(open(a.config, encoding="utf-8")) or {}
        a.tokens = float((_c.get("train") or {}).get("tokens") or 0)
        _src = "config"
    if not a.tokens:
        raise SystemExit("❌ 未指定 --tokens，且 config 里没有 train.tokens")
    say(f"预算：{a.tokens/1e9:.1f}B token（来源：{_src}）")
    if abs(_qsum - a.tokens) > 0.01 * a.tokens:
        say(f"⚠️ 配额合计 {_qsum/1e9:.2f}B 与预算 {a.tokens/1e9:.2f}B 偏差 >1%（采样按配比重归一）")
    total_steps = a.steps or int(a.tokens // per_step)
    #: 桶内按 profile 的 kept_tokens 加权，避免"排在列表前面的 profile 通吃"
    pw: dict[str, float] = {}
    prof_file = pathlib.Path("/root/v21/v21_profiles_v3.json")
    if prof_file.is_file():
        try:
            #: profiles_v2 的字段是 masked_tokens（实扫值）；旧文件叫 kept_tokens
            pw = {k: float(v.get("masked_tokens") or v.get("kept_tokens") or 1)
                  for k, v in json.loads(prof_file.read_text(encoding="utf-8")).items()}
            say(f"桶内权重：{len(pw)} 个 profile")
        except Exception as exc:                        #: 权重表坏了不能静默降级成均匀
            raise SystemExit(f"读 {prof_file} 失败：{exc}")
    else:
        say(f"[warn] 没有 {prof_file}，桶内按均匀抽")
    #: 验证集必须从训练里排掉：val 篇和训练同源同掩码，不排就是必然污染
    excl: dict[str, set[int]] = {}
    val_file = pathlib.Path("/root/autodl-tmp/val/v21b/val_index_clean.json")
    if not val_file.is_file():
        val_file = pathlib.Path("/root/autodl-tmp/val/v21b/val_index.json")
    if val_file.is_file():
        for r in json.loads(val_file.read_text(encoding="utf-8")):
            excl.setdefault(str(r["shard"]), set()).add(int(r["off"]))
        say(f"验证集排除：{sum(len(v) for v in excl.values()):,} 篇 / {len(excl)} 片（{val_file.name}）")
    else:
        say(f"[warn] 没有 {val_file}，训练会撞验证集")
    from ops.corpus._block_sampler import BlockSampler, Prefetcher
    if os.environ.get("V2_CORP"):
        from ops.train._v2_sampler import V2Sampler
        sampler = V2Sampler(os.environ["V2_CORP"],
                            seed=1234 + int(os.environ.get("RANK", 0)))
        say(f"V2Sampler: {len(sampler.profiles)} profiles @ {os.environ['V2_CORP']}")
    else:
        sampler = BlockSampler(quota, BUCKETS, seed=1234 + int(os.environ.get("RANK", 0)),
                               profile_weights=pw, exclude=excl)
    #: 2026-11-24：阶段机能在**快进之前**定义。快进必须按原训练的步进重放 stage，
    #: 否则续训是拿 base 配比空转 step0 步，数据流与「不间断运行」不同（注释里的
    #: "精确接上"原来不成立）。
    bounds = [float(x) for x in a.stages.split(",")] if a.stages else []
    mix = json.loads(a.mix) if a.mix else {}
    cur_stage = ""

    def stage_of(frac: float) -> str:
        if len(bounds) >= 2 and frac >= bounds[1]:
            return "decay"
        if len(bounds) >= 1 and frac >= bounds[0]:
            return "mid"
        return "base"

    def apply_stage(frac: float) -> None:
        nonlocal cur_stage
        st = stage_of(frac)
        if st == cur_stage:
            return
        cur_stage = st
        sampler.set_stage(mix.get(st, {}))
        say(f"══ 进入 {st} 阶段（进度 {frac:.0%}）· 配比乘数 {mix.get(st, {})}")
    #: 2026-11-06：**续训时把采样器快进到 step0**，避免整段数据流被重放一遍。
    #: 背景：checkpoint 只存 model/opt/step/tokens_seen，没有采样器状态；seed 固定，
    #: 所以每次续训都会从数据流起点重新开始 —— 已训过的 step0 步会被第二次读到
    #: （31B 的 ~2%）。数据流是确定性的，空转 step0 步即可精确接上，代价约 10 秒。
    #: 空转用的是与主循环**完全相同**的消费方式（next_tokens + 跳零守卫），
    #: 因为 accum=1 时每步正好消耗一个 buffer。要关掉就设 SAMPLER_FF=0。
    if step0 > 0 and os.environ.get("SAMPLER_FF", "1") == "1":
        _need = a.micro * a.seq
        _t = time.time()
        _skips = 0
        for _s in range(1, step0 + 1):
            #: 按步重放阶段切换：75% 之后原训练吃的是 mid 配比，快进也必须用同一配比
            apply_stage(_s / max(1, total_steps))
            for _ in range(a.accum):
                _b = sampler.next_tokens(_need)
                _k = 0
                while (not _b.any()) or ((_b != 0).mean() < 0.5):
                    _k += 1
                    _skips += 1
                    if _k > 2000:
                        raise SystemExit("❌ 快进中连续 2000 个近全零 batch")
                    _b = sampler.next_tokens(_need)
        say(f"采样器快进：空转 {step0 * a.accum:,} 步到 step {step0:,}"
            f"（按阶段重放，跳过 {_skips} 个零 batch）· 用时 {time.time() - _t:.1f}s")
        say(f"  ⇒ 数据流从 step {step0 + 1:,} 继续，不重放已训过的 "
            f"{step0 * a.accum * a.micro * a.seq * world / 1e9:.2f}B token")
    elif step0 > 0:
        say("[warn] SAMPLER_FF=0：续训将从数据流起点重放，已训数据会被再读一遍")
    #: 后台预取：CPU 读下一块时 GPU 在算这一步，把 IO 和计算重叠掉
    #: ⚠️ 2026-11-04：深度从 4 提到 8（每个 batch 只有 4096 token ≈ 32 KB，
    #: 8 个才 256 KB，内存代价可忽略）。**并且循环里必须用 `feed.get()`** ——
    #: 之前创建了却从没调用，IO 是同步的，还多一个线程抢同一个 sampler。
    _depth = int(os.environ.get("PREFETCH_DEPTH", 16))
    feed = Prefetcher(sampler, need=a.micro * a.seq, depth=_depth)
    say(f"I/O：顺序读 {sampler.readahead/1e6:.1f}M token 块 + 后台预取（深度 {_depth}）")
    say(f"{world} 卡 · {ARCH} · micro {a.micro} × seq {a.seq} × accum {a.accum}"
        f" → {per_step:,} token/步 · 总 {total_steps:,} 步 · 目标 {a.tokens / 1e9:.1f}B")

    logf = open(out / "log.jsonl", "a", encoding="utf-8") if rank0() else None
    t0 = time.time()
    base_seen = seen
    #: 2026-11-15 审计 P1-8：--tokens 偏小（或 accum/micro 变了导致总步数变小）时，
    #: 循环为空 → 进程 exit 0 假成功；或 frac>1 → lr 被夹成 0 全程空转。这里直接硬失败。
    if total_steps <= step0:
        raise SystemExit(
            f"❌ total_steps({total_steps:,}) <= 已训步数({step0:,})；"
            f"已看 {seen/1e9:.2f}B / 预算 {a.tokens/1e9:.2f}B，"
            f"per_step {per_step:,}（检查 --tokens 或 accum/micro）")
    if total_steps - step0 < 1000:
        raise SystemExit(
            f"❌ 只剩 {total_steps - step0:,} 步，太少（历史 15.26B 已训，"
            f"确认 --tokens 是否写成比 15.26e9 大）")

    for step in range(step0 + 1, total_steps + 1):
        apply_stage(step / max(1, total_steps))
        warm = min(1.0, step / max(1, a.warmup))
        #: RELWARM（2026-12-11 知识 CPT 专用，本文件是 _train_1b_v2_smoke.py 的冻结副本）：
        #: 从上一段的终值 f0 抬到 1，公式与 lead 定的 ③ 一致：
        #:   warm = WARM_FLOOR + (1-WARM_FLOOR) * (step - WARM_STEP0) / warmup
        #: 要求 ckpt **保留绝对 step**（step0=220,250 → 第一步 step=220,251、warm=0.25 →
        #: lr=5.0e-6，正好接上 A' 第一段的终值）。
        if os.environ.get("RELWARM") == "1":
            _s0 = int(os.environ.get("WARM_STEP0") or 0)
            _f0 = float(os.environ.get("WARM_FLOOR") or 0.25)
            warm = min(1.0, _f0 + (1.0 - _f0) * ((step - _s0) / max(1, a.warmup)))
        if bounds and len(bounds) >= 2 and step / max(1, total_steps) >= bounds[1]:
            tail = (step / max(1, total_steps) - bounds[1]) / max(1e-9, 1 - bounds[1])
            lr_scale = warm * max(0.05, 1.0 - tail)   # 2026-11-21: 末尾不空转      #: decay：线性衰减到 5% 地板（不是 0）
        else:
            lr_scale = warm                              #: base/mid：恒 1.0
        for g in opt.param_groups:
            g["lr"] = a.lr * lr_scale
        #: ⚠️ 用张量累加 loss，**不要每步 `float(loss.detach())`** ——
        #: 那会强制一次 GPU→CPU 同步，每步白等 1–3%。只在打日志时取一次值。
        tot_t = None
        for _mi in range(a.accum):
            #: ⭐ 2026-11-04：原来这里直接调 `sampler.next_tokens()`，而第 249 行
            #: 创建的 `Prefetcher` **从未被调用** —— 结果是
            #:   ① IO 全程同步（日志里"后台预取深度 4"是假的）
            #:   ② 预取线程也在消费同一个 sampler → **两个消费者抢一个数据源**
            #: 现在改成从预取队列取：IO 和计算真正重叠。
            #: 2026-11-07：预取队列现在返回 (batch, (profile, bucket))，
            #: 这样日志里能直接写清「这一步读的是哪个桶」，不必再用离线重放反推。
            _raw, (_prof, _bk) = feed.get()
            buf = _raw.astype(np.int64, copy=False)
            #: 2026-11-05 18:3x：分片里存在**长段全零 token**（实测
            #: corpus-v21/judgement_zh/judgement_zh_0002.bin 有 7.09M 连续全零，
            #: 占该分片 12.18%）。顺序读游标走进去后会连续 ~288 步喂全零 batch：
            #: rank0 的 CE 变成 0.0000、DDP 把梯度和真实 batch 平均 → 静默污染模型。
            #: 这里跳过全零/近全零 batch（只吃 token 不上梯度），并打警告。
            _skip = 0
            while (not buf.any()) or ((buf != 0).mean() < 0.5):
                _skip += 1
                if _skip > 2000:
                    raise SystemExit(
                        "❌ 连续 2000 个 batch 全零/近全零：检查分片（已知 "
                        "judgement_zh_0002.bin 有 7.09M 全零块）")
                _raw, (_prof, _bk) = feed.get()
                buf = _raw.astype(np.int64, copy=False)
            if _skip and rank0():
                say(f"  ⚠️ 跳过 {_skip} 个全零/近全零 batch（分片零区）")
            #: pin_memory 才能让 `non_blocking=True` 真的异步；否则它退化成同步拷贝
            x = torch.from_numpy(buf[:-1].reshape(a.micro, a.seq)).pin_memory().cuda(local, non_blocking=True)
            y = torch.from_numpy(buf[1:].reshape(a.micro, a.seq)).pin_memory().cuda(local, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp(x)
                #: ⭐ logits 是 (micro, seq, 65536) = 8 亿个数。整块算 CE 时
                #: softmax 会生成 ~3.2 GB 的 fp32 中间量 —— 这是 73.5 GB 显存的主因。
                #: 按位置分块算，数学上完全等价，峰值降到 1/N。
                lf = logits.view(-1, logits.shape[-1])
                yf = y.view(-1)
                n_pos = lf.shape[0]
                ce_chunk = 4096
                if n_pos <= ce_chunk:
                    loss = F.cross_entropy(lf, yf)
                else:
                    loss = sum(F.cross_entropy(lf[i:i + ce_chunk], yf[i:i + ce_chunk],
                                               reduction="sum")
                               for i in range(0, n_pos, ce_chunk)) / n_pos
            #: 2026-11-15：accum 内**不**做梯度同步（SYS 互联下每次 allreduce
            #: 要 ~0.9s，等于白养一张卡）。只在最后一个 micro-step 同步。
            _sync_ctx = (ddp.no_sync() if (_mi < a.accum - 1)
                         else contextlib.nullcontext())
            with _sync_ctx:
                (loss / a.accum).backward()
            d = loss.detach()
            tot_t = d if tot_t is None else tot_t + d
            del logits, loss, x, y, d
        tot = float(tot_t) if tot_t is not None else 0.0
        #: 2026-11-07：把裁剪前的梯度范数记下来。原来返回值被直接丢弃，
        #: 于是「lr 对这个 batch 合不合适 / 有没有爆 / 换阶段有没有把梯度顶起来」
        #: 完全没有直接证据。clip 阈值是 1.0，所以 >1.0 即表示裁剪在生效。
        gn = float(torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0))

        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += per_step
        if a.smoke and step - step0 >= a.smoke:
            say(f"smoke 通过：{a.smoke} 步 · loss {tot / a.accum:.4f} · "
                f"{(seen - base_seen) / max(time.time() - t0, 1e-9):,.0f} tok/s")
            if rank0():
                _tmp = ck.parent / (ck.name + ".tmp")
                torch.save({"model": ddp.state_dict(), "opt": opt.state_dict(),
                            "arch": ARCH, "vocab": VOCAB, "model_name": MODEL_NAME,
                            "step": step, "tokens_seen": seen}, _tmp)
                os.replace(_tmp, ck)
                say(f"smoke ckpt → {ck}")
            break
        if step % a.log_every == 0:
            el = time.time() - t0
            say(f"  step {step:6d} · loss {tot / a.accum:.4f} · "
                f"{(seen - base_seen) / max(el, 1e-9):9,.0f} tok/s · "
                f"{torch.cuda.max_memory_allocated() / 1e9:4.1f} GB/卡 · 已看 {seen / 1e9:.2f}B"
                f" · {_bk}/{_prof} · gnorm {gn:.2f}")
            if logf:
                logf.write(json.dumps({"step": step, "loss": round(tot / a.accum, 5),
                                       "tokens": seen, "lr": a.lr * lr_scale,
                                       "bucket": _bk, "profile": _prof,
                                       "gnorm": round(gn, 4)}) + "\n")
                logf.flush()
        if step % a.save_every == 0 and rank0():
            #: 2026-11-05 修：原子写（先 .tmp 再 os.replace）。直接写 latest.pt 时，
            #: 中途崩溃会留下半个 checkpoint；看门狗 cp latest.pt 也可能拷到写了一半的文件。
            _tmp = ck.parent / (ck.name + ".tmp")
            torch.save({"model": ddp.state_dict(), "opt": opt.state_dict(),
                        "arch": ARCH, "vocab": VOCAB, "model_name": MODEL_NAME, "step": step,
                        "tokens_seen": seen}, _tmp)
            os.replace(_tmp, ck)
            say(f"  ckpt → {ck}")
    if logf:
        logf.close()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
