"""``research/scale_budget.py`` —— 往大模型走要花多少，**锚在实测吞吐上**。

为什么不能直接用 `research/scales.py` 的那张表
---------------------------------------------
`scales.py` 的预算表用的 `ASSUMED_TFLOPS`：S（75.2）与 L（132.0）是实测，
**M 是推断、XL / 1B 是纯假设**。拿它当「往大模型走」的决策依据，等于拿一个
没人跑过的数去承诺一次十天量级的 GPU 支出。

本模块换一个锚：`:data:`RESULTS <research/results/pilot-l.jsonl>` 里 18 个已跑完的
L 档 run 的 **wall_s 与 tokens_seen**。由此得到三个实测派生的量 ——

- 每 token 的有效 FLOPs（来自 run 自己记的 ``flops`` 与 ``tokens_seen``）；
- 有效算力 = 每 token FLOPs ÷ 单位 token 的实际耗时（**含评测与探针开销**，
  因为这些 run 真的付了那部分钱）；
- 同一配置跨 seed 的墙钟漂移（用来看「单卡墙钟」这一列该给点值还是区间）。

⚠️ **仍然有一处不可消除的外推**：250M / 500M / 1B 没有实测吞吐，因为没人跑过。
本模块因此给**两个场景**并排：同 FLOPs/s（把 L 的实测有效算力原样搬过去）与
仓库假设值（`scales.ASSUMED_TFLOPS`）。两者之差就是「这条结论对吞吐假设有多敏感」。
判据里必须写出用的是哪一个。

单卡是硬约束
------------
实测 A800 **只有 1 张**（`docs/runbook-pilot.md` §"实际可用算力是 1 张卡"，以及
`[env] CUDA 可用：1 张卡 [NVIDIA A800 80GB PCIe]`）。4×5090 那台已关机，且它的
bf16 相对自己的 fp32 偏 +1.8964%（折 +0.0254 BPB），A800 只偏 +0.1666%
—— 跨机偏差折算 +0.0231 BPB，是最小可争效应（0.0019 BPB）的 12.2 倍。
**所以它不能当算力池**，本模块的墙钟一律按 1 卡算。

用法::

    python -m research.scale_budget --out research/results/scale-budget.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research.budget import _non_embedding  # noqa: E402
from research.flops import cost_cny, gpu_hours, train_flops  # noqa: E402
from research.scales import ASSUMED_TFLOPS  # noqa: E402

PILOT_L = HERE / "results" / "pilot-l.jsonl"
COMPRESSION = HERE / "results" / "compression-330m.json"
L_ROW_NAME = "pilot-l"

#: 搜索空间：head_dim 固定 64，与 S/M/L/XL 一致（仓库自己的 1B 用 96）。
HEAD_DIM = 64
VOCAB_PAD = 32000
BLOCK_SIZE = 1024
TOKENS_PER_PARAM = 20
N_DIMS = list(range(512, 2561, 64))
N_LAYERS = list(range(8, 73, 2))
#: 深宽比约束。不约束的话「最小化 |参数−目标|」会挑出 58 层/d=576 与 8 层/d=2112
#: 这种极端形状 —— 两者的算力画像完全不同，跨档比较就不再是比较规模。
#: 区间取自仓库自己的档：L 是 768/12=64、XL 与 1B 是 1024/24=1536/36=42.7。
RATIO_MIN, RATIO_MAX = 40.0, 88.0
#: wiki-330m 的字符数（`corpus/wiki-330m/manifest.json` 的 stats.per_split）。
WIKI_330M_CHARS = 330_001_322
#: 一个「全量臂」= 6 个分词器 × 3 个 seed（`research/scales.py` 的 TOKENIZERS×SEEDS）。
ARM_RUNS = 18
#: 墙钟随卡数下降（**租用**场景，不是本机现状 —— 本机只有 1 张 A800）。
WALL_CARD_SCENARIOS = (1, 2, 4, 8)

#: 显存锚点。⚠️ 每个数**都取自产物**，不能凭印象 —— 第一版把 batch 记成 16，整张表全偏。
#: `peak_mib` 是 L 档队列 run 的**卡级**峰值（`_dsh_gpu/det_artifacts/monitor.csv`，
#: 外部 nvidia-smi 采样），**不是** torch 的 `max_memory_reserved`：同架构探针自报
#: reserved 24,310 MiB / 卡级 24,828 MiB，与它差 3,110 MiB。这个差**不许抹平**，
#: 它正是下面 A/B 两组的由来。
VRAM_ANCHOR = {"params": 134_994_432, "peak_mib": 27_938, "batch": 32, "seq": 1024,
               "n_layer": 12, "n_embd": 768, "vocab": VOCAB_PAD}
VRAM_ANCHOR_RESERVED_MIB = 24_310
VRAM_TOTAL_MIB = 81_920
VRAM_HEADROOM_MIB = 20_480

#: 外部候选形状（另一路分析的候选表），与 `best_config` 搜出来的档**并列**摆，
#: 因为「250M 到底指哪个形状」这件事两边口径不同：本模块搜出的是 20L/d=960（253.1M），
#: 而候选表里的 24L/d=1024 其实是 **360M** —— 名字对不上不等于数错，但要能并排看。
VRAM_CANDIDATE_SHAPES = [("cand-250M-A", 18, 1024), ("cand-250M-B", 24, 1024),
                         ("cand-250M-C", 20, 1152), ("cand-500M", 24, 1280)]
#: `research/scales.py` 按 **10 B**（bf16 logits 2 + fp32 上采样 4 + fp32 反向梯度 4，
#: 朴素 `F.cross_entropy`）；若只算 bf16 前向则是 **2 B**。两者差 7.8 GiB，而它按
#: `batch×seq×vocab` 走、**不随 `n_layer×n_embd` 缩放** —— 所以把它算进「激活」再按
#: 层宽比放大，会把大档峰值**系统性高估**（500M 上差 26 GiB）。
VRAM_LOGIT_BYTES = {"naive-ce": 10, "bf16-logits-only": 2}


def load_measured(path: pathlib.Path) -> dict:
    """从 ``pilot-l.jsonl`` 取实测吞吐。每个 run 的字段都是它自己记下的。"""
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows:
        raise SystemExit(f"{path} 是空的 —— 预算表不能建立在零个 run 上")
    per_run = []
    for r in rows:
        tokens = r["tokens_seen"]
        fl = r["flops"]
        wall = r["wall_s"]
        per_run.append({
            "run_id": r["run_id"], "variant": r.get("variant") or r["config"]["_variant"],
            "seed": r["seed"], "wall_s": wall, "tokens_seen": tokens,
            "tokens_per_s": r["tokens_per_s"], "flops": fl,
            "flops_per_token": fl / tokens,
            "effective_tflops": fl / wall / 1e12,
            # 账本里的 gpu_hours_est 是「FLOPs ÷ 配置里的 assumed_tflops」，不是墙钟。
            "gpu_hours_est": r["gpu_hours_est"],
            "gpu_hours_from_wall": wall / 3600.0,
            "cost_cny_est": r["cost_cny_est"],
        })
    walls = [x["wall_s"] for x in per_run]
    tps = [x["tokens_per_s"] for x in per_run]
    tfl = [x["effective_tflops"] for x in per_run]
    c = rows[0]["config"]
    return {
        "source": str(path.relative_to(PROJECT)).replace("\\", "/"),
        "n_runs": len(per_run),
        "variants": sorted({x["variant"] for x in per_run}),
        "seeds": sorted({x["seed"] for x in per_run}),
        "config": c,
        "params": rows[0]["params"],
        "assumed_tflops_in_config": c["cost"]["assumed_tflops"],
        "price_per_gpu_hour": c["cost"]["price_per_gpu_hour"],
        "tokens_per_run_all_equal": len({x["tokens_seen"] for x in per_run}) == 1,
        "wall_s": {"min": min(walls), "median": statistics.median(walls),
                   "mean": statistics.fmean(walls), "max": max(walls),
                   "per_variant": {v: sorted(x["wall_s"] for x in per_run
                                             if x["variant"] == v)
                                   for v in {x["variant"] for x in per_run}}},
        "tokens_per_s": {"min": min(tps), "median": statistics.median(tps),
                         "mean": statistics.fmean(tps), "max": max(tps)},
        "effective_tflops": {"min": min(tfl), "median": statistics.median(tfl),
                             "mean": statistics.fmean(tfl), "max": max(tfl)},
        "per_run": per_run,
    }


def non_embedding_formula(n_layer: int, n_embd: int) -> int:
    """非嵌入参数的闭式：``n_layer · (12·d² + 13·d) + 2·d``。

    来历：每层 attention（``4d²+4d``）+ MLP（``8d²+5d``）+ 两个 LayerNorm（``4d``）
    = ``12d²+13d``，末尾再一个 LayerNorm（``2d``）。两个点逐位对上：
    ``(12, 768) → 85,056,000``、``(36, 1536) → 1,019,937,792``。

    ⚠️ 为什么要闭式而不是直接建模型：``research.budget._non_embedding`` 每次要
    实例化一个 GPT（meta 设备，单次约 1 s），网格搜索 1000+ 个组合在共享机上要
    十几分钟。闭式必须**自检**，见 :func:`verify_formula` —— 架构一改它就废了。
    """
    return n_layer * (12 * n_embd * n_embd + 13 * n_embd) + 2 * n_embd


def verify_formula(points: list[tuple[int, int]]) -> list[dict]:
    """把闭式与真实的模型构造器逐点对照 —— 架构改动必须在这里炸出来。"""
    out = []
    for n_layer, n_embd in points:
        try:
            real = _non_embedding(n_layer, n_embd // HEAD_DIM, n_embd, BLOCK_SIZE)
        except Exception as e:
            out.append({"n_layer": n_layer, "n_embd": n_embd,
                        "error": f"{type(e).__name__}: {e}"})
            continue
        want = non_embedding_formula(n_layer, n_embd)
        out.append({"n_layer": n_layer, "n_embd": n_embd, "model_builder": real,
                    "formula": want, "match": real == want})
    return out


def best_config(target_total: int, vocab_pad: int = VOCAB_PAD,
                block_size: int = BLOCK_SIZE) -> dict:
    """在 (n_layer, n_embd) 网格上找总参数最接近 ``target_total`` 的一个配置。

    总参数 = 非嵌入 + 位置嵌入 + 词嵌入（**与分词器有关的那一项**），词表按
    ``vocab_pad`` 补齐 —— 输出投影 ``6·V·d`` 必须计入 FLOPs，漏掉会随词表系统性
    低估算力，也会让不同分词器的等算力前提失效。
    """
    best = None
    for n_layer in N_LAYERS:
        for n_embd in N_DIMS:
            ratio = n_embd / n_layer
            if not RATIO_MIN <= ratio <= RATIO_MAX:
                continue
            ne = non_embedding_formula(n_layer, n_embd)
            total = ne + block_size * n_embd + vocab_pad * n_embd
            err = abs(total - target_total) / target_total
            if best is None or err < best["rel_err"]:
                best = {"n_layer": n_layer, "n_embd": n_embd,
                        "n_head": n_embd // HEAD_DIM, "block_size": block_size,
                        "non_embedding": ne, "positional": block_size * n_embd,
                        "embedding": vocab_pad * n_embd, "total": total,
                        "depth_width_ratio": ratio, "rel_err": err}
    return best


def tier_row(name: str, cfg: dict, measured: dict, scenarios: dict) -> dict:
    """一个规模档的完整预算行：两个吞吐场景 × 卡时 / 费用 / 单卡墙钟。

    ⚠️ 卡时与费用**与卡数无关**，只有墙钟随卡数下降 —— 租 8 张卡跑 1B 全量臂，
    钱一样是那么多（约 ¥2.8 万），只是从 212 天缩到 26.5 天。所以「能不能按时交」
    与「要花多少钱」是两个独立的决定。
    """
    total = cfg["total"]
    tokens = int(total * TOKENS_PER_PARAM)
    fl = train_flops(cfg["non_embedding"], tokens, cfg["n_layer"], cfg["n_embd"],
                     cfg["block_size"], vocab_size=VOCAB_PAD)
    hours = {k: gpu_hours(fl, tf) for k, tf in scenarios.items()}
    arm_hours = {k: h * ARM_RUNS for k, h in hours.items()}
    row = {"tier": name, "config": cfg, "tokens_chinchilla": tokens,
           "tokens_per_param": TOKENS_PER_PARAM, "flops_per_run": fl,
           "flops_per_token": fl / tokens,
           "gpu_hours": hours,
           "wall_days_1card": {k: h / 24 for k, h in hours.items()},
           "cost_cny_1card": {k: cost_cny(h, measured["price_per_gpu_hour"])
                              for k, h in hours.items()},
           "arm_runs": ARM_RUNS,
           "arm_gpu_hours": arm_hours,
           "arm_cost_cny": {k: cost_cny(h, measured["price_per_gpu_hour"])
                            for k, h in arm_hours.items()},
           "arm_wall_days_by_cards": {
               k: {c: h / 24 / c for c in WALL_CARD_SCENARIOS}
               for k, h in arm_hours.items()}}
    return row


def memory_row(cfg: dict, batch: int = 32) -> dict:
    """显存分项（`research.scales.training_memory`）—— 判「单卡 80GB 装不装得下」。"""
    from research.scales import training_memory

    m = training_memory(cfg["total"], VOCAB_PAD, batch, cfg["block_size"],
                        cfg["n_layer"], cfg["n_embd"])
    return {"batch": batch, "ctx": cfg["block_size"], "params_gib": m.params_gib,
            "activations_gib": m.activations_gib, "logits_gib": m.logits_gib,
            "total_gib": m.total_gib, "fits_80gb": m.total_gib < 80.0,
            "dominant": m.dominant}


def char_coverage(compression_path: pathlib.Path, tokens_budget: int) -> dict:
    """同等 token 预算下各粒度**看得到多少文本** —— 「换粒度 vs 加参数」的判据。

    ⚠️ 这里必须区分 **B/token** 与 **字符/token**：``bpe-32000`` 的 4.011 B/token
    是**字节**，除以中文的 2.559 B/字符才等于 1.567 字符/token。把 4 当成
    「4 个字符」会把粗粒度的有效上下文高估 2.55 倍，而这个数字正是选型的依据。
    """
    d = json.loads(compression_path.read_text(encoding="utf-8"))
    out = {}
    for r in d["compression"]:
        cpt = r["tokens_per_char"]
        out[r["name"]] = {
            "vocab_size": r["vocab_size"],
            "tokens_per_char": cpt,
            "bytes_per_token": r["bytes_per_token"],
            "chars_per_token": 1.0 / cpt,
            "chars_covered_at_budget": tokens_budget * (1.0 / cpt),
            "corpus_tokens": r["corpus_tokens"],
            "epochs_at_budget": tokens_budget / r["corpus_tokens"],
        }
    return {"source": str(compression_path.relative_to(PROJECT)).replace("\\", "/"),
            "corpus": d["corpus"], "tokens_budget": tokens_budget, "rows": out}


def repo_tier_rows(measured: dict, scenarios: dict) -> list[dict]:
    """仓库**自己**的 S/M/L/XL/1B 档，用同一个实测锚折算 —— 用来交叉核对。

    存在的理由：本模块搜出来的 250M/500M/1B 是**新形状**，而仓库已有 5 个档的定义
    （`research/scales.SCALES`）。两套并排才能看出「差异来自形状还是来自口径」。
    """
    from research.scales import SCALES, report

    out = []
    for name in ("S", "M", "L", "XL", "1B"):
        r = report(name)
        cfg = {"n_layer": r.n_layer, "n_embd": r.n_embd, "n_head": r.n_head,
               "block_size": r.block_size, "non_embedding": r.non_embedding,
               "positional": r.positional, "embedding": r.embedding(VOCAB_PAD),
               "total": r.total(VOCAB_PAD)}
        fl = train_flops(cfg["non_embedding"], int(cfg["total"] * TOKENS_PER_PARAM),
                         cfg["n_layer"], cfg["n_embd"], cfg["block_size"],
                         vocab_size=VOCAB_PAD)
        hours = {k: gpu_hours(fl, tf) for k, tf in scenarios.items()}
        out.append({"tier": f"repo-{name}", "config": cfg,
                    "tokens_chinchilla": int(cfg["total"] * TOKENS_PER_PARAM),
                    "flops_per_run": fl, "gpu_hours": hours,
                    "wall_days_1card": {k: h / 24 for k, h in hours.items()}})
    return out


def add_data_requirement(tiers: list[dict], compression_path: pathlib.Path) -> None:
    """每个档的 token 预算要**多少字符的文本**才不到 10 个 epoch（场馆惯例）。

    ⚠️ 这一列比卡时更容易被忽略：现有主语料 wiki-330m 只有 3.30e8 字符，
    而 1B 档的 Chinchilla 预算按 char 要 6.0e10 字符 —— 是现有语料的 60 倍以上。
    算力买得到，文本买不到；这一列决定「加规模」之前必须先解决什么。
    """
    d = json.loads(compression_path.read_text(encoding="utf-8"))
    tpc = {r["name"]: r["tokens_per_char"] for r in d["compression"]}
    for row in tiers:
        budget = row["tokens_chinchilla"]
        need = {k: budget * v for k, v in tpc.items()}
        row["data_requirement"] = {
            "chars_needed_by_tokenizer": need,
            "wiki_330m_chars": WIKI_330M_CHARS,
            "x_wiki_330m": {k: v / WIKI_330M_CHARS for k, v in need.items()},
            "max_epochs_allowed": 10,
            "chars_for_10_epochs_vs_wiki": WIKI_330M_CHARS * 10,
        }


def vram_cases(tier_cfgs: list[dict]) -> dict:
    """显存外推：**把口径不确定性摊在明面上**，而不是挑一个数当结论。

    四条换算（别人可以照着重推）：
      ① ``params = 锚点 state_dict × (n_layer×n_embd) / (12×768)`` —— 不是 `num_params()`
      ② 参数态 = params × 16 B（bf16 权重+梯度 + fp32 master + Adam m,v）
      ③ logits = batch × seq × vocab × B/元素（B/元素 是个**口径**，见表头）
      ④ 激活 = 锚点残差 × (n_layer×n_embd) 比；换 batch 时再 × (batch×seq) 比

    自检：三块**必须恰好加回锚点峰值**。⚠️ 第一版把 logits 扣一次又加一次
    （算了两遍），L 档行给出 28.87 GiB 而实测 27.28 —— 那 1.59 GiB 的差就是 bug 在喊。
    """
    gib = 1024**3
    a = VRAM_ANCHOR
    units0 = a["n_layer"] * a["n_embd"]
    state0 = a["params"] * 16 / gib
    peaks = {"card-level": a["peak_mib"] * 1024**2 / gib,
             "reserved": VRAM_ANCHOR_RESERVED_MIB * 1024**2 / gib}

    out: dict = {"anchor": {**a, "anchor_reserved_mib": VRAM_ANCHOR_RESERVED_MIB,
                            "anchor_card_gib": round(peaks["card-level"], 4),
                            "anchor_reserved_gib": round(peaks["reserved"], 4)},
                 "conversions": [
                     "params = anchor_state_dict × (n_layer×n_embd)/(12×768)",
                     "state = params × 16 B",
                     "logits = batch×seq×vocab×B_per_element",
                     "act = anchor_residual × (n_layer×n_embd) ratio × (batch×seq) ratio",
                 ], "cases": {}, "self_check": {}}

    for pk, peak in peaks.items():
        for lk, lpb in VRAM_LOGIT_BYTES.items():
            lg0 = a["batch"] * a["seq"] * a["vocab"] * lpb / gib
            act0 = peak - state0 - lg0
            name = f"{pk}|{lk}"
            summed = state0 + lg0 + act0
            cases: dict = {}
            for cfg in tier_cfgs:
                units = cfg["n_layer"] * cfg["n_embd"]
                ratio = units / units0
                st = cfg["total"] * 16 / gib
                act = act0 * ratio
                lg = lg0
                p32 = st + act + lg
                # 门槛内允许的最大 batch：激活与 logits 都 ∝ batch，参数态不随 batch 变。
                b_max = max(0, int(32 * (VRAM_TOTAL_MIB / 1024 - VRAM_HEADROOM_MIB / 1024 - st)
                                   / max(act + lg, 1e-9)))
                cases[cfg.get("tier", f"{cfg['n_layer']}x{cfg['n_embd']}")] = {
                    "n_layer": cfg["n_layer"], "n_embd": cfg["n_embd"],
                    "params": cfg["total"], "state_gib": round(st, 2),
                    "act_gib": round(act, 2), "logits_gib": round(lg, 2),
                    "peak_gib_batch32": round(p32, 2),
                    "headroom_gib_batch32": round(VRAM_TOTAL_MIB / 1024 - p32, 2),
                    "fits_80gb": p32 < VRAM_TOTAL_MIB / 1024,
                    "meets_20gib_gate": p32 <= VRAM_TOTAL_MIB / 1024 - VRAM_HEADROOM_MIB / 1024,
                    "max_batch_for_gate": b_max,
                }
            out["cases"][name] = {
                "peak_kind": pk, "logit_bytes_per_element": lpb,
                "anchor_state_gib": round(state0, 4), "anchor_logits_gib": round(lg0, 4),
                "anchor_act_residual_gib": round(act0, 4), "tiers": cases,
                "peak_of_batch": "peak(b) = state + (act + logits) × b/32",
                "grad_accum_500m": {
                    "batch": 16, "grad_accum": 2, "effective_batch": 32,
                    "peak_gib": round(cases.get("500M", {}).get("state_gib", 0)
                                      + (cases.get("500M", {}).get("act_gib", 0)
                                         + cases.get("500M", {}).get("logits_gib", 0)) / 2, 2)
                    if "500M" in cases else None,
                },
            }
            out["self_check"][name] = {"components_sum_gib": round(summed, 6),
                                      "anchor_peak_gib": round(peak, 6),
                                      "ok": abs(summed - peak) < 1e-9}

    out["caveats"] = [
        "激活是**锚定外推**，不是实测；参数态与 logits 是解析式。",
        "⚠️ 缩短 seq 不是免费的：mem ∝ B×T，seq 减半而 batch 不变 ⇒ step 数翻倍 ⇒ 时间翻倍；"
        "要保 token 就得 batch 加倍，内存回原点。500M 的正解是梯度累积。",
        "⚠️ 梯度累积不改总 token 数（budget.py: tokens = steps×batch×accum×seq），也不改 "
        "optimizer step 数与 LR 调度 ⇒ 时间预算成立且实验仍可比。",
        "⚠️ 显存外推成立的前提是 SDPA 没回退到 math 后端：回退则 (B,H,T,T) 落地"
        "（fp32 下单层 1.6 GB × 24 层），整张表作废。跑探针时必须同时确认后端。",
        "⚠️ 上表只能当量级判断。真起跑前必须实跑 20 步显存探针，按 reserved 判、留 ≥20 GiB。",
    ]
    return out


def annotate_memory(tiers: list[dict], vram: dict) -> dict:
    """给 `tiers[*].memory` 补上**标定证据**，并把 `fits_80gb` 换成标定后的保守判据。

    为什么要动 `fits_80gb`：它是「装得下/装不下」这个断言的**载体**，而
    ⚠️ **「装不下报成装得上」是这个方向里唯一会真烧钱的错**（跑到一半 OOM，
    几千卡时打水漂，而失败点离决策点很远）。反方向只是浪费一次决策机会。

    `research/scales.training_memory` 是**解析式、未标定**的：它在 L 档（12×768）上给
    **18.53 GiB**，而同配置实测峰值 **27.28 GiB** ⇒ **低估 32%，用它做预算要乘 ≈1.47**。
    """
    from research.scales import training_memory

    analytic_l = training_memory(VRAM_ANCHOR["params"], VOCAB_PAD, VRAM_ANCHOR["batch"],
                                 VRAM_ANCHOR["seq"], VRAM_ANCHOR["n_layer"],
                                 VRAM_ANCHOR["n_embd"]).total_gib
    measured_l = VRAM_ANCHOR["peak_mib"] / 1024
    factor = measured_l / analytic_l
    note = (f"解析式、未标定；在 L 档（12×768）上给 {analytic_l:.2f} GiB，而同配置实测峰值 "
            f"{measured_l:.2f} GiB ⇒ 低估 {100 - analytic_l / measured_l * 100:.0f}%"
            f"（用它做预算要乘 ≈{factor:.2f}）")

    for row in tiers:
        mem = row.get("memory")
        if not mem:
            continue
        cases = {name: c["tiers"].get(row["tier"], {}) for name, c in vram["cases"].items()}
        fits_by_case = {k: v.get("fits_80gb") for k, v in cases.items() if v}
        peaks = {k: v["peak_gib_batch32"] for k, v in cases.items() if v}
        mem["model"] = "research/scales.training_memory（解析式）"
        mem["calibration"] = note
        mem["calibrated_factor_vs_analytic"] = round(factor, 3)
        mem["uncalibrated_total_gib"] = mem["total_gib"]
        mem["uncalibrated_fits_80gb"] = mem["fits_80gb"]
        mem["calibrated_peak_gib_by_case"] = peaks
        # 保守判据：**四种情形里只要有一种装不下，就不许说 fits**
        mem["fits_80gb"] = bool(fits_by_case) and all(fits_by_case.values())
        mem["fits_80gb_by_case"] = fits_by_case
        mem["fits_80gb_basis"] = ("标定后四种口径全票通过；⚠️ 未标定模型那个 "
                                  f"{mem['uncalibrated_total_gib']:.2f} GiB / "
                                  f"fits={mem['uncalibrated_fits_80gb']} 不可用于判定"
                                  if mem["fits_80gb"] else
                                  "标定后四种口径里有装不下的 ⇒ 不许当预算用，必须实跑探针")
    return {"analytic_L_gib": round(analytic_l, 4), "measured_L_gib": round(measured_l, 4),
            "factor": round(factor, 4), "note": note}


def main() -> int:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="按实测吞吐折算 250M/500M/1B 的预算")
    ap.add_argument("--pilot-l", default=str(PILOT_L))
    ap.add_argument("--compression", default=str(COMPRESSION))
    ap.add_argument("--targets", default="250e6,500e6,1e9")
    ap.add_argument("--contended-hours", type=float, default=5.4,
                    help="争抢场景下单 run 墙钟（小时）。默认 5.4 由外部给定，"
                         "仓库内的 18 个 run 里**没有**这条记录 —— 它只作为一个上界场景")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    measured = load_measured(pathlib.Path(args.pilot_l))
    checks = verify_formula([(12, 768), (36, 1536), (24, 1024), (16, 640)])
    bad = [c for c in checks if not c.get("match")]
    print("非嵌入参数闭式自检: " + ("全部逐位对上" if not bad else f"⚠️ {len(bad)} 点不符"))
    if bad:
        raise SystemExit(f"闭式与模型构造器不符，预算表不可用: {bad}")
    anchor = measured["effective_tflops"]["mean"]
    print(f"实测锚（{measured['n_runs']} 个 L 档 run）: "
          f"有效算力 {anchor:.1f} TFLOPS, tokens/s 中位 "
          f"{measured['tokens_per_s']['median']:,.0f}, 墙钟均值 "
          f"{measured['wall_s']['mean'] / 3600:.4f} h")

    scenarios = {L_ROW_NAME: anchor}
    for tier, tf in ASSUMED_TFLOPS.items():
        if tier in ("XL", "1B"):
            scenarios[f"assumed-{tier}"] = tf
    # 同一配置跨 seed 的最坏墙钟比值：实测 3.5904 / 3.4042 = 1.055，比争抢场景小得多
    scenarios["seed-spread"] = anchor * measured["wall_s"]["mean"] / measured["wall_s"]["min"]
    scenarios["contended"] = anchor * measured["wall_s"]["mean"] / (args.contended_hours * 3600)

    tiers = []
    ref = {"tier": L_ROW_NAME, "config": {"n_layer": measured["config"]["model"]["n_layer"],
                                          "n_embd": measured["config"]["model"]["n_embd"],
                                          "block_size": measured["config"]["model"]["block_size"],
                                          "non_embedding": measured["params"]["non_embedding"],
                                          "embedding": measured["params"]["embedding"],
                                          "positional": measured["params"]["positional"],
                                          "total": measured["params"]["total"]},
            "tokens_measured": measured["per_run"][0]["tokens_seen"],
            "flops_per_run": measured["per_run"][0]["flops"],
            "wall_hours_measured_mean": measured["wall_s"]["mean"] / 3600,
            "wall_hours_measured_median": measured["wall_s"]["median"] / 3600,
            "gpu_hours_from_wall_mean": measured["wall_s"]["mean"] / 3600,
            "cost_cny_measured_mean": cost_cny(measured["wall_s"]["mean"] / 3600,
                                               measured["price_per_gpu_hour"])}
    print(f"\n参考档 {L_ROW_NAME}: 实测 {ref['wall_hours_measured_mean']:.4f} h/run, "
          f"¥{ref['cost_cny_measured_mean']:.2f}/run")

    for spec in args.targets.split(","):
        target = int(float(spec))
        cfg = best_config(target)
        rel = cfg["rel_err"] * 100
        label = "1B" if target >= 1_000_000_000 else f"{round(target / 1e6)}M"
        row = tier_row(label, cfg, measured, scenarios)
        row["memory"] = memory_row(cfg)
        tiers.append(row)
        print(f"\n{row['tier']}: {cfg['n_layer']}L / d={cfg['n_embd']} / "
              f"{cfg['total'] / 1e6:.1f}M 总参数（目标 {target / 1e6:.0f}M，差 {rel:.2f}%）"
              f"  Chinchilla token {row['tokens_chinchilla'] / 1e9:.3f}B")
        for k, h in row["gpu_hours"].items():
            print(f"    {k:<16} {h:>9.2f} 卡时/run  {h / 24:>7.2f} 天/run(1卡)"
                  f"  ¥{row['cost_cny_1card'][k]:>10,.0f}/run"
                  f"  │全量臂 {row['arm_runs']} run: "
                  f"{row['arm_gpu_hours'][k]:>8.1f} 卡时 ¥{row['arm_cost_cny'][k]:>10,.0f}"
                  f"  {row['arm_wall_days_by_cards'][k][1]:>7.2f} 天(1卡)")
        m = row["memory"]
        print(f"    显存 batch={m['batch']} ctx={m['ctx']}: {m['total_gib']:.1f} GiB "
              f"({'装得下' if m['fits_80gb'] else '⚠️ 装不下'})，主项={m['dominant']}")

    coverage = char_coverage(pathlib.Path(args.compression), tiers[-1]["tokens_chinchilla"])
    add_data_requirement(tiers, pathlib.Path(args.compression))
    repo_rows = repo_tier_rows(measured, scenarios)
    print("\n同等 token 预算下各粒度看得到多少字符（compression-330m 实测）:")
    for k, v in coverage["rows"].items():
        print(f"  {k:<10} {v['chars_per_token']:.3f} 字符/token  "
              f"→ 1B 档预算下 {v['chars_covered_at_budget'] / 1e9:.3f}B 字符  "
              f"({v['epochs_at_budget']:.2f} epoch)")
    print("\n文本需求（Chinchilla 预算 ÷ 各粒度的 token/字符；现有主语料 3.300e8 字符）:")
    for row in tiers:
        dr = row["data_requirement"]
        msg = "  ".join(f"{k}={dr['chars_needed_by_tokenizer'][k] / 1e9:.2f}B字符"
                        f"(×{dr['x_wiki_330m'][k]:.1f})" for k in ("char", "bpe-32000"))
        print(f"  {row['tier']:<7} {msg}")
    print("\n仓库自己的档（同一实测锚）:")
    for row in repo_rows:
        c = row["config"]
        print(f"  {row['tier']:<9} {c['n_layer']}L/d={c['n_embd']}  "
              f"总参数 {c['total'] / 1e6:.1f}M  token {row['tokens_chinchilla'] / 1e9:.2f}B  "
              f"实测锚 {row['gpu_hours'][L_ROW_NAME]:.2f} 卡时/run  "
              f"{row['wall_days_1card'][L_ROW_NAME]:.2f} 天/run")

    units0 = VRAM_ANCHOR["n_layer"] * VRAM_ANCHOR["n_embd"]
    cand_cfgs = [{"tier": name, "n_layer": nl, "n_embd": ne,
                  "total": int(round(VRAM_ANCHOR["params"] * (nl * ne) / units0))}
                 for name, nl, ne in VRAM_CANDIDATE_SHAPES]
    vram = vram_cases([{**t["config"], "tier": t["tier"]} for t in tiers] + cand_cfgs)
    memory_calibration = annotate_memory(tiers, vram)
    print("\n=== 显存模型标定 ===")
    print(f"  {memory_calibration['note']}")
    for t in tiers:
        m = t.get("memory", {})
        print(f"  {t['tier']:<7} 未标定 {m.get('uncalibrated_total_gib', 0):>6.2f} GiB"
              f"（fits={m.get('uncalibrated_fits_80gb')}） → 标定后四种口径 "
              f"{m.get('calibrated_peak_gib_by_case')}  ⇒ fits_80gb="
              f"{m.get('fits_80gb')}")
    print("\n=== 显存外推（锚定 L 档实测；⚠️ 口径不确定性摊开写，不挑一个数当结论）===")
    for cname, c in vram["cases"].items():
        sc = vram["self_check"][cname]
        print(f"\n[{cname}]  参数态 {c['anchor_state_gib']:.2f} + logits "
              f"{c['anchor_logits_gib']:.2f} + 激活残差 {c['anchor_act_residual_gib']:.2f} "
              f"= 锚点（自检 {'✅' if sc['ok'] else '❌'}）")
        for tname, t in c["tiers"].items():
            gate = "✅" if t["meets_20gib_gate"] else ("⚠️ 装得下但余量<20GiB"
                                                      if t["fits_80gb"] else "❌ 装不下")
            print(f"   {tname:<7}{t['n_layer']}×{t['n_embd']:<5} 峰值 "
                  f"{t['peak_gib_batch32']:>6.2f} GiB  余量 {t['headroom_gib_batch32']:>6.2f}"
                  f"  门槛内最大 batch {t['max_batch_for_gate']:>3}  {gate}")
        ga = c["grad_accum_500m"]
        if ga:
            print(f"   500M 正解：batch {ga['batch']} × grad_accum {ga['grad_accum']}"
                  f"（等效 {ga['effective_batch']}）⇒ 峰值 {ga['peak_gib']} GiB")
    for s in vram["caveats"]:
        print(f"   ⚠️ {s}")

    result = {"measured": measured, "scenarios": scenarios, "reference": ref,
              "tiers": tiers, "char_coverage": coverage,
              "repo_tiers": repo_rows,
              "non_embedding_formula_check": checks,
              "vram_extrapolation": vram,
              "memory_calibration": memory_calibration,
              "constraints": {
                  "available_cards": 1,
                  "card": "NVIDIA A800 80GB PCIe",
                  "second_machine_usable": False,
                  "second_machine_reason": "4×5090 已关机；bf16 跨机偏差折算 +0.0231 BPB，"
                                           "是最小可争效应 0.0019 BPB 的 12.2 倍",
                  "price_per_gpu_hour": measured["price_per_gpu_hour"]},
              "contended_hours_flag": {
                  "value_h": args.contended_hours,
                  "in_repo_artifact": False,
                  "note": "18 个 run 的 wall_s 里没有 5.4 h 这一条；它只作上界场景，"
                          "不作为点估计"}}
    if args.out:
        out = PROJECT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
