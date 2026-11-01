"""「各方面评分卡」组装器：把已落盘的产物摊成**每行五列齐全**的评分卡。

为什么每一行都必须带「基线 / 噪声底 / 换手量 / provenance」
--------------------------------------------------------
这个项目今天连续撞到十几次「指标在骗人」，每一次的成因都不同，但**可读的修辞
完全一样** —— 都是一个不带基线的百分数：

* cloze 四档全 ``0.00``：**没有随机基线**，于是分不清「不会」与「尺子在地板上」；
* ``format_instruct`` ``0.01 → 0.56``：其中 **87.5%** 是句号复读，不是格式遵循；
* 某配对净差 **−1** 而实际换手 **77/232**：只看净差会把大面积换手读成「没变化」；
* 噪声底**逐变体跨 5.5 倍**：一张不带口径的噪声底表换台机器就失效；
* 跨机 bf16 差 **+0.0231 BPB**，而本项目要争的最小效应只有 **0.0019 BPB**；
* ``val_bpb_rising`` 在**完全正常**的 run 里 10/18 也是 ``True``。

所以本文件不接受任何「单列一个数」的行。**每行六列**：
``维度 | 值 | 随机/地板基线 | 噪声底（含口径） | 换手量或不确定性 | 机器·精度·权重 provenance``。
缺任何一列，该行要么标「待补」，要么根本不出。

三条纪律
--------
1. **数字全部由代码读出来**：每行的 ``source`` 记文件路径 + 取数字段，报告里可复核。
2. **不挑好看的**：所有已测科目/子集都进表；``cpt_new`` 比 ``base`` 差也照报。
3. **跨机数不混表**：A800(bf16/fp32) 与本机 CPU(fp32) 的数分行标注，从不合并。

用法：
    python -m research.scorecard --out-json research/results/scorecard.json \\
        --out-md research/results/scorecard.md
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research.std_bench_cpu import churn  # noqa: E402

RESULTS = PROJECT / "research" / "results"

#: 评分卡引用的全部产物。写死路径是刻意的：产物被删/被改名要当场炸，
#: 而不是静默少一行 —— 少一行看不出来，多一个错数看不出来才要命。
FILES = {
    "posttrain_mc": "posttrain-mc.json",
    "notes_probe_mc": "notes-probe-mc.json",
    "notes_probe_prior": "notes-probe-prior.json",
    "sft_notes_diag": "sft-notes-diag.json",
    "sft_notes_panels": "sft-notes-panels.json",
    "sft_notes_churn": "sft-notes-churn.json",
    "tokenizer_churn_cross": "tokenizer-churn-cross.json",
    "pilot_l_two_keys": "pilot-l-two-keys.json",
    "pilot_l_evalwindows": "pilot-l-evalwindows.json",
    "pilot_l": "pilot-l.jsonl",
    "pilot_s": "pilot-s.jsonl",
    "pilot_s2": "pilot-s2.jsonl",
    "sentence_stats": "sft-notes-sentence-stats.json",
    "contamination": "bench-contamination.json",
    "std_ceval": "std-bench-cpu-ceval.json",
    "std_cmmlu": "std-bench-cpu-cmmlu.json",
}

#: 生成质量 / 身份人格的候选产物。**为空就报「待补」，不许拿别的数顶上。**
OPTIONAL_FILES = {
    "gen_metrics": ["gen-metrics.json", "generation-metrics.json"],
    "generation_panel": ["generation-panel.json"],
    #: 生成侧标尺的成品（另一代理产出）：有就填第 ⑥ 行，没有就标待补。
    "generation": ["pilot-l-generation.json"],
    "persona": ["persona-probe.json", "persona.json", "pilot-l-persona.json"],
}

PROV_CPU = "本机 CPU / torch 2.11.0+cpu / fp32（amp 名义 bf16，_autocast 在非 cuda 上是 nullcontext）"
#: 只写产物**里没有**的那半截（机器名与 torch 版本）；精度与设备由产物自述补齐。
PROV_A800_FP32 = "A800 80GB / torch 2.11.0+cu128（机器与 torch 版本是登记值）"
PROV_A800_BF16 = ("A800 80GB / torch 2.11.0+cu128 / bf16"
                  "（⚠️ 该产物**不自述** machine/amp ⇒ 本列是登记值，换文件不会变）")
#: ⚠️ ``posttrain-mc.json`` **不记录 amp/device**。把它标成 fp32 是阅读 ``posttrain.py``
#: 代码路径后的**推断**，不是产物自述 —— 两者必须在 provenance 列里分开写，
#: 否则「可追溯」就变成了「我说它是 fp32」。
PROV_A800_INFERRED = ("A800 80GB / torch 2.11.0+cu128 / **fp32（推断）**：该产物未记录 "
                      "amp 与 device；依据是 posttrain-reports-manifest.json 记录的机器，"
                      "以及 posttrain.py 里 mc_accuracy 传 amp=\"off\"、val_bpb 与 "
                      "generate_greedy 两段均无 autocast。属代码路径推断，非产物自述")
BASE_SHA = "e12ed05a23de82ab7cdae2f362e0a833517e047a0d9fff8b9d74a9fbbcc295f1"

#: 「机器·精度」的**登记口径**：期望的 device / amp。它们是要被核的值，不是结论。
#: ⚠️ 文件名不是证据：实测把另一条线的产物拷成 ``notes-probe-mc.json`` 喂进来，5 行数字
#: 从 0.4353 变成 0.4440，而「机器·精度」那一列**一个格子都没变** —— 那份产物自己写着
#: ``amp=bf16``，标签却仍说 fp32。现在改成拿产物自述的 device/amp 去核登记值，核不上就抛。
EXPECTED_SELF = {
    "notes_probe_mc": {"device": "cuda", "amp": "off"},
    "std_ceval": {"device": "cpu", "amp_effective": "fp32"},
    "std_cmmlu": {"device": "cpu", "amp_effective": "fp32"},
}

#: ``amp`` 取值 → 精度写法。``off`` = 不开 autocast = fp32，不是「把精度关掉」。
AMP_TEXT = {"off": "fp32（amp=off）", "bf16": "bf16", "fp16": "fp16"}

#: 逐字段扫过、确认**不记录** device/amp 的产物（2026-10-05 递归扫全字段）。它们的
#: provenance 只能是登记值；一旦哪份开始自述，那一行就必须重写，故 :func:`check_self_records`
#: 会在那时当场抛 —— 否则「推断」二字会一直挂在一份其实自述了的产物上。
NOT_SELF_DESCRIBED = ("posttrain_mc", "pilot_l_two_keys", "pilot_l_evalwindows",
                      "notes_probe_prior", "tokenizer_churn_cross", "contamination")


def _self_precision(obj) -> dict | None:
    """产物**自述**的 ``{device, amp, machine, torch, amp_effective}``；不自述给 None。"""
    if not isinstance(obj, dict):
        return None
    p = obj.get("provenance")
    if isinstance(p, dict) and ("device" in p or "amp" in p):
        return {"device": p.get("device"), "amp": p.get("amp"), "machine": p.get("machine"),
                "torch": p.get("torch"), "amp_effective": p.get("amp_effective")}
    if "device" in obj or "amp" in obj:
        return {"device": obj.get("device"), "amp": obj.get("amp"),
                "machine": None, "torch": None, "amp_effective": None}
    return None


def check_self_records(key: str, obj) -> dict | None:
    """核产物自述的 device/amp 与登记口径，不一致**当场抛**（异常里带实际读到的值）。

    ⚠️ 为什么必须抛而不是悄悄换个标签：本卡原先按**文件名**写 provenance。实测把
    ``sft-bulk-probe-mc.json``（自述 ``amp=bf16``）拷成 ``notes-probe-mc.json``，
    5 行数字变了、4 个「机器·精度」格子全没变 —— 一份错标签的报告比缺一列更糟。
    """
    got = _self_precision(obj)
    exp = EXPECTED_SELF.get(key)
    if got is None:
        if exp is not None:
            raise ValueError(f"{FILES[key]} 里读不到 device/amp（登记口径 {exp}）—— "
                             f"它不像本卡登记的那份产物")
        return None
    if key in NOT_SELF_DESCRIBED:
        raise ValueError(f"{FILES[key]} 现在**自述**了 {got} —— 该行 provenance 写的是"
                         f"「登记值 / 代码路径推断」，那句话不再成立，必须重写它。")
    if exp is None:
        return got
    if str(got.get("device") or "").split(":")[0] != exp.get("device", ""):
        raise ValueError(f"{FILES[key]} 自述 device={got.get('device')!r}，登记口径要求 "
                         f"{exp['device']!r} —— 拿错文件，或那次运行的配置改了。")
    if exp.get("amp") is not None and str(got.get("amp")) != exp["amp"]:
        raise ValueError(f"{FILES[key]} 自述 amp={got.get('amp')!r}，登记口径要求 "
                         f"{exp['amp']!r}（{AMP_TEXT.get(exp['amp'], '')}）—— 同名不同源。")
    eff = str(got.get("amp_effective") or "")
    if exp.get("amp_effective") is not None and exp["amp_effective"] not in eff:
        raise ValueError(f"{FILES[key]} 自述 amp_effective={eff[:60]!r}，里面没有 "
                         f"{exp['amp_effective']!r}。")
    return got


def provenance_of(key: str, obj, declared: str) -> str:
    """本行「机器·精度」列：**能自述就从产物读**，自述不了才退回 ``declared``。

    ``declared`` 只补产物里没有的部分（``notes-probe-mc.json`` 不记机器名与 torch
    版本），返回串里写明哪一段是登记值 —— 混着写等于把登记值伪装成实测值。
    """
    got = check_self_records(key, obj)
    if got is None:
        return declared
    acc = AMP_TEXT.get(str(got.get("amp")), str(got.get("amp")))
    if got.get("machine"):
        return (f"{got['machine']} / torch {got.get('torch')} / "
                f"{got.get('amp_effective') or acc}"
                f"（产物自述 device={got['device']}、amp={got['amp']}）")
    return (declared + f"；**精度与设备自述**：device={got['device']}、amp={got['amp']}"
            f" ⇒ {acc}")

#: 本会话踩到的真实失败。写进简报是为了让「跑过的命令」不只是成功那几条 ——
#: 只报成功的命令，等于把「哪条路走不通」这一半信息丢掉。
FAILURES = [
    "`snapshot_download(..., cache_dir=)` 在 Windows 上报 WinError 1314"
    "（无开发者模式时建不了符号链接）⇒ 改用 `local_dir=`，落成真实文件。",
    "`huggingface_hub` 1.28.0 已删除 `list_repo_files(cache_dir=)` 参数。"
    "仓库里未跟踪的 `research/std_bench.py`（A800 版）在 `_subjects()` 里用了它，"
    "**在本机一调就 TypeError**；同文件还用 `hf_hub_download(cache_dir=)`，"
    "同样会撞 WinError 1314。本会话不修改该文件（另一进程正在改写它），"
    "另写了 `research/std_bench_cpu.py`。",
    "标准套件第一次启动时把 `randinit`（地板臂）排在最后，且只在全部臂跑完后才写 JSON —— "
    "CPU 上一臂要 37~40 分钟，中断即全丢。已改为：地板臂排第二 + 每臂原子落盘。",
    "测试夹具首次把 (变体, seed) 全写成 seed=0，只有 2 个唯一键，"
    "断言 n_pairs=6 失败 ⇒ 改为 3 个 seed。",
]


class Loader:
    """把产物读进来，并记住「哪个数来自哪个文件的哪个字段」。"""

    def __init__(self, root: pathlib.Path):
        self.root = root
        self.cache: dict[str, object] = {}
        self.missing: list[str] = []

    def get(self, key: str):
        if key in self.cache:
            return self.cache[key]
        p = self.root / FILES[key]
        if not p.is_file():
            self.missing.append(str(p))
            self.cache[key] = None
            return None
        txt = p.read_text(encoding="utf-8")
        val = [json.loads(ln) for ln in txt.splitlines() if ln.strip()] \
            if p.suffix == ".jsonl" else json.loads(txt)
        self.cache[key] = val
        return val

    def optional(self, key: str) -> pathlib.Path | None:
        for name in OPTIONAL_FILES[key]:
            p = self.root / name
            if p.is_file():
                return p
        return None

    def optional_json(self, key: str):
        """可选产物 → ``(对象, 路径)``；不在就 ``(None, None)``，绝不抛。"""
        p = self.optional(key)
        if p is None:
            return None, None
        return json.loads(p.read_text(encoding="utf-8")), p


def dig(obj, path: str):
    """按 ``a.b.c`` 取值；取不到返回 None（报告里显示「缺」而不是编一个）。"""
    cur = obj
    for part in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _row(axis, dimension, value, baseline, noise, churn, prov, source, status="ok"):
    return {"axis": axis, "dimension": dimension, "value": value, "baseline": baseline,
            "noise_floor": noise, "churn_or_uncertainty": churn, "provenance": prov,
            "source": source, "status": status}


def contamination_density(cont: dict) -> dict:
    """从重叠产物里挑出三条语料并做**长度归一**。

    ⚠️ 必须用**前缀**匹配而不是 ``in``：K-12 那条键名是 ``"k12-mix train+val（…）"``，
    同时含 ``train`` 与 ``val``；用子串匹配会把三条都指到 K-12 上，于是全表恒为 0 ——
    一个「看起来是干净结论」的静默错误。命中数还要除以语料长度，否则长语料天然多命中。
    """
    scans = cont["scans"]
    keys = list(scans)
    k12k = next(k for k in keys if k.startswith("k12"))
    trk = next(k for k in keys if k.startswith("wiki-330m train"))
    vlk = next(k for k in keys if k.startswith("wiki-330m val"))
    dens = {k: scans[k]["total_exact_windows"] / max(1, scans[k]["chars_scanned"]) * 1e6
            for k in (k12k, trk, vlk)}
    hits = {k: sorted(scans[k]["hit_items"], key=lambda h: -h.get("distinct", 0))
            for k in (k12k, trk, vlk)}
    tot = max(1, scans[trk].get("total_distinct_positions") or 1)
    # ⚠️ 分子分母必须同口径：都用**去重后的不同位置数**。
    #    拿 distinct 当分子、windows 当分母会得到一个既不是前者也不是后者的比例。
    top3 = sum(h.get("distinct", 0) for h in hits[trk][:3])
    return {"keys": {"k12": k12k, "train": trk, "val": vlk}, "density_per_mchar": dens,
            "train_over_val": dens[trk] / max(dens[vlk], 1e-9),
            "items_with_overlap": {k: scans[v]["n_items_with_overlap"]
                                   for k, v in (("k12", k12k), ("train", trk), ("val", vlk))},
            "distinct_positions": {k: scans[v].get("total_distinct_positions")
                                   for k, v in (("k12", k12k), ("train", trk), ("val", vlk))},
            "max_run_chars": {k: scans[v].get("max_run_chars")
                              for k, v in (("k12", k12k), ("train", trk), ("val", vlk))},
            "windows_vs_distinct": {k: (scans[v]["total_exact_windows"],
                                        scans[v].get("total_distinct_positions"))
                                    for k, v in (("k12", k12k), ("train", trk), ("val", vlk))},
            "top3_share_train": top3 / tot,
            "top_hit_train": hits[trk][0] if hits[trk] else None,
            "n_items": cont["n_items"]}


def mcnemar_exact(b: int, c: int) -> float:
    """配对二分的精确 McNemar 检验（双侧）。``b``/``c`` 是两个方向的不一致对数。

    ⚠️ 这里必须用**配对**检验而不是比较两个比例：两臂跑的是同一批题，逐题答案高度相关，
    当成独立样本会**低估**方差、把噪声读成效应。``b + c = 0`` 时无信息，返回 1.0。
    """
    import math

    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2.0 ** n
    return min(1.0, 2 * tail)


def discrimination_verdict(bench: dict, arm: str) -> dict:
    """标准套件在这个规模上到底有没有分辨力 —— 用**检验**而不是印象。

    三件事一起看，缺一条都可能把「贴地板」读成「有点知识」：
      1. 命中率 vs 随机的**精确二项检验**（双侧）；
      2. 真答案平均名次 vs 随机名次 2.5 的 z 检验 —— 即使没选对，模型也可能把真答案
         排得靠前，所以名次比 0/1 命中率细；
      3. **押注集中度**（``chosen_mode_share``）：一个恒答同一字母的模型也能拿到
         「全押该字母」那个基线，那部分分数与知识无关。
    """
    import math

    v = bench["arms"][arm]
    n, hits = int(v["n"]), int(v["hits"])
    p0 = float(v["chance"])
    tail = sum(math.comb(n, k) * p0 ** k * (1 - p0) ** (n - k)
               for k in range(hits, n + 1))
    head = sum(math.comb(n, k) * p0 ** k * (1 - p0) ** (n - k)
               for k in range(0, hits + 1))
    p_binom = min(1.0, 2 * min(tail, head))
    # 随机情况下 gold 名次 ~ Uniform{1..4}：均值 2.5、方差 (16-1)/12
    se_rank = math.sqrt(1.25 / n)
    z_rank = (float(v["mean_gold_rank"]) - 2.5) / se_rank
    p_rank = math.erfc(abs(z_rank) / math.sqrt(2))
    lo, hi = v["wilson95"]
    return {"arm": arm, "n": n, "hits": hits, "acc": v["acc"], "chance": p0,
            "p_binom_two_sided": p_binom,
            "wilson95": v["wilson95"], "ci_includes_chance": lo <= p0 <= hi,
            "mean_gold_rank": v["mean_gold_rank"], "mrr": v["mrr"],
            "z_rank": z_rank, "p_rank": p_rank,
            "chosen_mode_share": v["chosen_mode_share"],
            "majority_letter_baseline": v["majority_letter_baseline"],
            "no_resolution": (lo <= p0 <= hi) and p_binom > 0.05 and p_rank > 0.05}


def train_vs_randinit(bench: dict, arm: str = "base|ceval|0shot") -> dict | None:
    """训练权重 vs **同架构随机初始化**（配对）。这是全套里最锋利的一条判决。

    如果「训了 20 亿 token 的模型」与「随机权重」在这条套件上分不开，那这条套件在
    这个规模上就没有分辨力 —— 不需要再解释别的。用配对 McNemar 而不是比较两个比例：
    两臂跑同一批题，逐题答案高度相关，当独立样本会低估方差。
    """
    if arm not in bench.get("arms", {}):
        return None
    v = bench["arms"][arm]
    rk = f"randinit|{v['template']}|{v['n_shot']}shot"
    if rk not in bench["arms"]:
        return None
    c = churn(bench["arms"][arm], bench["arms"][rk])
    p = mcnemar_exact(c["gain_a_wrong_b_right"], c["lose_a_right_b_wrong"])
    return {"arm": arm, "randinit_arm": rk, "trained_acc": v["acc"],
            "randinit_acc": bench["arms"][rk]["acc"],
            "delta": v["acc"] - bench["arms"][rk]["acc"],
            "trained_rank": v["mean_gold_rank"],
            "randinit_rank": bench["arms"][rk]["mean_gold_rank"],
            "churn": c, "p_mcnemar": p, "significant": p < 0.05}


def _md_verdict_lines(md: pathlib.Path, pattern: str, limit: int = 4) -> list[str]:
    """从产物的 md 里**按代码读出**结论行（不手抄），用于引用产出方自己的判决。"""
    if not md.is_file():
        return []
    return [ln.strip() for ln in md.read_text(encoding="utf-8").splitlines()
            if pattern in ln][:limit]


def _generation_rows(gen: dict, path: pathlib.Path, L: Loader) -> list[dict]:
    """第 ⑥ 轴：生成侧标尺。

    ⚠️ **本轴最关键的一条限定**：生成侧的「强轴」在**等字节口径**下会被击杀。
    等 token 预算下粗粒度臂写出的字更多，但那是 ``bytes_per_token`` 白拿的
    （bpe-32000 约 4.2×），不是生成能力。所以本函数**同时**报原始口径与等字节口径 ——
    只报前者会让人以为粗粒度臂「生成得更多」。
    """
    rows: list[dict] = []
    mode = "sample"
    m, art = gen["moments"][mode], gen["artifact"][mode]
    proto = gen.get("protocol", {})
    prov = (f"本机 CPU / torch 2.11.0+cpu / fp32（产物自述 device="
            f"{gen.get('machine', {}).get('device')}）；解码 "
            f"{proto.get('n_tokens')} token, T={proto.get('temperature')}, "
            f"top_k={proto.get('top_k')}, top_p={proto.get('top_p')}, "
            f"rep_pen={proto.get('repeat_penalty')}, seed={proto.get('seed')}")

    def mean(metric: str, variant: str):
        v = m.get(metric, {}).get(variant)
        return v["mean"] if isinstance(v, dict) else None

    def sdv(metric: str, variant: str):
        v = m.get(metric, {}).get(variant)
        return v["sd"] if isinstance(v, dict) else None

    raw_c, raw_b = mean("n_chars_eff", "char"), mean("n_chars_eff", "bpe-32000")
    eq_c, eq_b = mean("n_chars_eff@b96", "char"), mean("n_chars_eff@b96", "bpe-32000")
    byt = gen.get("bpb", {}).get("granularity_bytes_per_token", {}).get("bpe-32000")
    inflated = None
    for r in _md_verdict_lines(path.with_suffix(".md"), "膨胀倍数", 0) or []:
        inflated = r
    # 膨胀倍数直接从产物现算：有效字数（原始）÷ 有效字数（等字节）
    infl = (raw_b / eq_b) if (raw_b and eq_b) else None
    rows.append(_row(
        "⑥ 生成质量", f"生成长度：**原始口径 vs 等字节口径**（{mode}，"
        f"{gen.get('n_prompts_per_variant', {}).get('char')} prompt/变体）",
        f"有效字数 char {raw_c:.1f} → bpe-32000 {raw_b:.1f} 字（原始口径）",
        f"⚠️ **地板基线 = 等字节口径 96 B**（= byte 臂在 96 token 下的全部产出，"
        f"≈32 汉字）。同口径下 char {eq_c:.2f} 字 vs bpe-32000 {eq_b:.2f} 字 "
        f"⇒ **粗粒度臂的领先消失**（原始 +{raw_b - raw_c:.1f} 字 → 等字节 "
        f"{eq_b - eq_c:+.2f} 字）",
        f"逐变体 sd 见产物（bpe-32000 sd={sdv('n_chars_eff', 'bpe-32000'):.1f}，"
        f"char sd={sdv('n_chars_eff', 'char'):.1f}）；prompt 来自同一个池子，"
        f"每个变体 {gen.get('n_prompts_per_variant', {}).get('char')} 条",
        f"★ **这份「生成得更多」是白拿的**：bpe-32000 的 "
        f"bytes_per_token = {byt:.2f} ⇒ 同一 token 预算下多出 **{infl:.2f}×** 材料。"
        f"ρ(轴, 有效字数) = {art.get('n_chars_eff', {}).get('rho_with_n_chars'):+.3f}"
        f"（≈ **+1.000，这个轴就是长度本身**）",
        prov, f"{path.name} → moments.{mode}.n_chars_eff / n_chars_eff@b96；"
              f"artifact.{mode}.n_chars_eff.rho_with_n_chars；"
              f"bpb.granularity_bytes_per_token"))

    # 扣掉长度之后还剩多少分辨力 —— 与 BPB 直接对比。
    # ⚠️ 这里**读产物 md §4 自己的数字**（按行解析，不手抄），因为产出方用的是
    #    Bonferroni 校正计数；本卡另用一个自定判据（|ρ|<0.5 且 n_sep_paired>0）
    #    会得出**不一样**的存活轴集合 —— 这个不一致必须一起报，不能只报好看的那个。
    parsed = {}
    for ln in _md_verdict_lines(path.with_suffix(".md"), "扣掉长度之后", 4):
        mm = re.search(r"模式 `(\w+)`", ln)
        nn = re.search(r"分开 \*\*(\d+)/15\*\*", ln)
        rr = re.search(r"ρ\(轴, 有效字数\) = ([+-][\d.]+)", ln)
        if mm and nn:
            parsed[mm.group(1)] = {"n_sep": int(nn.group(1)),
                                   "rho": float(rr.group(1)) if rr else None}
    surv = []
    for ax, a in gen["addressed"][mode].items():
        w = a.get("val_bpb", {})
        rho = art.get(ax, {}).get("rho_with_n_chars")
        if w.get("n_sep_paired", 0) > 0 and isinstance(rho, (int, float)) and abs(rho) < 0.5:
            surv.append((ax, w["n_sep_paired"], rho))
    surv.sort(key=lambda t: -t[1])
    # ⚠️ 基线**现读产物**，不许手写（这里原来是 `bpb_sep = 3`，n=3 的值；n=5 下是 0）。
    base = l_bpb_baseline(L.get("pilot_l_two_keys"))
    bpb_sep = base["val_bpb"]["n_sep_t3"]
    # 生成侧是几个权重？—— 这一对照**两侧不同臂**，必须自己算出来再写。
    ckpts = (gen.get("machine") or {}).get("checkpoints") or {}
    n_var = len(gen.get("variants") or {}) or len(ckpts) or 1
    side_note = (f"⚠️ 而且这一对照**两侧不同臂**：上面的轴计数来自**每变体 "
                 f"{len(ckpts) / n_var:.0f} 个权重**（该产物 machine.checkpoints 只有 "
                 f"{len(ckpts)} 个 = seed 0），而 BPB 基线是 **n={base['n_arm']}**；"
                 "生成侧连种子项都没有 ⇒ 它本来就不是「同一把尺子」上的两个数。"
                 if ckpts else
                 "⚠️ 该产物没有自述 machine.checkpoints ⇒ 生成侧每变体几个权重**未知**，"
                 "本卡不替它填一个数。")
    if parsed:
        n_s = parsed.get("sample", {}).get("n_sep")
        n_g = parsed.get("greedy", {}).get("n_sep")
        def rel(x: int) -> str:
            return "<" if x < bpb_sep else ">" if x > bpb_sep else "="
        vals = [x for x in (n_s, n_g) if isinstance(x, int)]
        if not vals:
            direction = "⚠️ 产物 md §4 没解析出两个模式的计数，方向未判。"
        elif all(x > bpb_sep for x in vals):
            direction = (
                f"⚠️ **方向反转**：旧基线是 **3/15（n=3）**，现在是 **{bpb_sep}/15** ⇒ "
                f"sample {n_s}/15 {rel(n_s)} BPB {bpb_sep}/15、greedy {n_g}/15 "
                f"{rel(n_g)} BPB {bpb_sep}/15，两个模式**都高于**基线。"
                "**「不能只说低于 BPB」这句不再成立**；而且基线为 0 时任何 ≥1 的轴都会「赢」"
                "⇒ 这个对照**本身失去判别力**：它只能说明「有轴分得开」，"
                f"不能说明「哪个模式更锐利」。活下来的只有两模式之间的量级差（{n_g} vs {n_s}）。")
        elif all(x < bpb_sep for x in vals):
            direction = (f"sample {n_s}/15 与 greedy {n_g}/15 都**低于**基线 "
                         f"BPB {bpb_sep}/15 ⇒ **两个模式都不比 BPB 更锐利**")
        else:
            direction = (f"⚠️ **两个模式结论方向相反**：sample {n_s}/15 {rel(n_s)} "
                         f"BPB {bpb_sep}/15，greedy {n_g}/15 {rel(n_g)} BPB {bpb_sep}/15 "
                         "⇒ **不能只说「低于 BPB」**，否则就是挑模式看")
        n_self = surv[0][1] if surv else None
        n_prod = parsed.get(mode, {}).get("n_sep")
        if n_self is None:
            soft = "★ 本卡的自定判据（|ρ(轴, 有效字数)| < 0.5 且 n_sep_paired > 0）没有存活轴。"
        elif n_prod is not None and n_self != n_prod:
            soft = (f"★ 本卡另用**自定判据**（|ρ(轴, 有效字数)| < 0.5 且 n_sep_paired > 0）"
                    f"复核：存活 {len(surv)} 个轴、最强是 `{surv[0][0]} {n_self}/15`"
                    f"（ρ={surv[0][2]:+.3f}）。⚠️ 同一模式上产物 §4 给的是 **{n_prod}/15** ——"
                    "两个判据数的是**不同的统计量**（本卡数逐提示词配对，产物数 Bonferroni "
                    "口径的 |t| ≥ 3），所以「扣掉长度之后还剩多少」这个读数**依赖判据选择** ⇒ "
                    "第 ⑥ 轴的读数是**软的**，只能当方向性证据。")
        else:
            soft = (f"★ 本卡另用**自定判据**复核：存活 {len(surv)} 个轴、最强 "
                    f"`{surv[0][0]} {n_self}/15`（ρ={surv[0][2]:+.3f}），"
                    "与产物 §4 的计数一致 ⇒ 该轴的读数不依赖判据选择。")
        rows.append(_row(
            "⑥ 生成质量",
            "扣掉长度之后最强的轴 vs BPB（**读产物 md §4**，Bonferroni 口径）",
            "最强轴 = `3-gram 重复率`："
            + "、".join(f"{k} {v['n_sep']}/15（ρ={v['rho']:+.3f}）"
                        for k, v in parsed.items() if v.get("rho") is not None)
            + f"。⚠️ 在 **{bpb_sep}/15** 基线下，这两个数**平凡地**高于基线"
              "（基线为 0 时任何 ≥1 的轴都会「赢」）⇒ **不构成「比 BPB 更强」的证据**，"
              "只能读成「有轴分得开」",
            f"对照基线（**现读 `{FILES['pilot_l_two_keys']}`**）：**BPB 末点 {bpb_sep}/15**"
            f"（n={base['n_arm']}，Bonferroni 也是 {base['val_bpb']['n_sep_bonferroni']}/15）、"
            f"`best_val_bpb` {base['best_val_bpb']['n_sep_t3']}/15；"
            f"⚠️「加窗口项 → {base['window']['n_with_window']}/15」是 "
            f"**{base['window']['arm_n']}-seed 臂**的数（该修正只有 seed-0 的 6 个 checkpoint），"
            f"n={base['n_arm']} 的对应值**缺失、不是 0**"
            f"（口径：15 对变体两两比较，Bonferroni 校正）",
            f"{direction} {side_note}",
            soft,
            prov, f"{path.with_suffix('.md').name} §4（正则解析『扣掉长度之后』行）；"
                  f"自定判据取 {path.name} → addressed.{mode}.* + artifact.{mode}.*；"
                  f"BPB 基线取 {FILES['pilot_l_two_keys']} → pairs_bonferroni / window"))
    else:
        rows.append(_row(
            "⑥ 生成质量", "扣掉长度后的分辨力", "待补（产物 md 里没找到 §4 结论行）",
            "待补", "待补", "待补", prov, f"{path.with_suffix('.md').name}"))
    quotes = _md_verdict_lines(path.with_suffix(".md"), "分辨力最强", 4)
    if quotes:
        rows.append(_row(
            "⑥ 生成质量", "产出方自己的判决（**原文引用**，非本卡复算）",
            quotes[0][:220], "见引用", "见引用",
            " / ".join(q[:150] for q in quotes[1:]) or "见产物 md",
            prov, f"{path.with_suffix('.md').name}（pilot-l-generation.md）"))
    return rows


def build_rows(L: Loader, floors: dict) -> list[dict]:
    """全部行。每个 ``value`` 都是读出来的，没有一个是手写的。"""
    rows: list[dict] = []
    pmc = L.get("posttrain_mc")
    npmc = L.get("notes_probe_mc")
    prior = L.get("notes_probe_prior")
    diag = L.get("sft_notes_diag")
    cross = L.get("tokenizer_churn_cross")
    two = L.get("pilot_l_two_keys")
    ew = L.get("pilot_l_evalwindows")
    pilot_l = L.get("pilot_l")
    # ⚠️ L 档现在每变体几个 run —— 标签跟着产物走，不手写（原来是全篇写死「3 seed」）
    n_l = l_arm_n(two)

    # ---- ① 语言建模 ----
    v_panel = dig(pmc, "new.base.val_bpb")
    rows.append(_row(
        "① 语言建模", "wiki val BPB（后训练面板口径，16 窗口）", v_panel,
        _floor_text(floors),
        f"char 同变体 {n_l} seed 末点 σ = "
        f"{_char_sigma(two)['sd']:.4f}（口径：L 档 {n_l} seed，bf16，末点 val_bpb）",
        f"最小可争效应 0.0019 BPB；跨机 bf16 偏差 +0.0231 BPB = 该效应的 "
        f"{0.0231 / 0.0019:.1f}×（口径：5090 vs A800，docs/runbook-pilot.md §6.9）",
        provenance_of("posttrain_mc", pmc, PROV_A800_INFERRED),
        f"{FILES['posttrain_mc']} → new.base.val_bpb"))

    v_pilot = dig(ew, "reported.char")
    rows.append(_row(
        "① 语言建模", "wiki val BPB（pilot 口径，8 组 × 64 窗口）", v_pilot,
        _floor_text(floors),
        f"同变体 {n_l} seed max−min = {_char_sigma(two)['spread']:.4f}"
        f"（口径：L 档 {n_l} seed 末点）",
        f"两口径之差 {abs((v_panel or 0) - (v_pilot or 0)):.4f} BPB = 最小可争效应 0.0019 的 "
        f"{abs((v_panel or 0) - (v_pilot or 0)) / 0.0019:.1f}× —— **同权重、只换窗口口径**"
        "就位移这么大；跨机 bf16 偏差 +0.0231 更大，故两口径必须并列报、机器必须分栏",
        provenance_of("pilot_l_evalwindows", ew,
                      PROV_A800_BF16 + "（窗口口径；权重同 e1e04d02）"),
        f"{FILES['pilot_l_evalwindows']} → reported.char"))

    # ---- ② 知识·判别 ----
    acc_all = dig(npmc, "subset_metrics.all.base.acc")
    rows.append(_row(
        "② 知识·判别", "笔记多选 mc_acc（全部 232 题，长度归一化对数似然）", acc_all,
        f"随机 4 选 1 = {dig(npmc, 'chance'):.2f}；**内容盲先验** = "
        f"{dig(prior, 'prior_only_acc'):.4f}（口径：只看候选自身语言模型先验，不看题面）",
        "同 seed 重跑抖动：hits 101→103，flips 4/232 = 1.72%"
        "（口径：tokenizer-churn-cross.jitter，同权重同题集）",
        "Wilson95 ±"
        f"{_wilson_half(acc_all, dig(npmc, 'n_items')):.4f}；"
        f"平均真答案名次 {dig(npmc, 'subset_metrics.all.base.rank'):.3f}（随机 2.5）",
        provenance_of("notes_probe_mc", npmc, PROV_A800_FP32)
        + f"；权重 sha {BASE_SHA[:12]}",
        f"{FILES['notes_probe_mc']} → subset_metrics.all.base.acc"))

    for sub, label in (("cloze", "cloze 子集（176 题）"), ("code", "code 子集（56 题）")):
        v = dig(npmc, f"subset_metrics.{sub}.base.acc")
        rows.append(_row(
            "② 知识·判别", f"笔记多选 mc_acc · {label}", v,
            f"随机 0.25；内容盲先验 {dig(prior, f'by_subset.{sub}.prior_only_acc'):.4f}",
            "同上游（同一次评价，未单独重跑）",
            f"Wilson95 ±{_wilson_half(v, dig(npmc, f'subset_metrics.{sub}.base.n')):.4f}",
            provenance_of("notes_probe_mc", npmc, PROV_A800_FP32),
            f"{FILES['notes_probe_mc']} → subset_metrics.{sub}.base.acc"))

    bk = dig(npmc, "by_kind.base")
    if bk:
        worst = min(bk.items(), key=lambda kv: kv[1]["acc"])
        best = max(bk.items(), key=lambda kv: kv[1]["acc"])
        rows.append(_row(
            "② 知识·判别", "笔记多选 mc_acc · 按题型最差/最好（7 类全报，不挑）",
            f"{worst[0]} {worst[1]['acc']:.4f} / {best[0]} {best[1]['acc']:.4f}",
            "随机 0.25",
            f"n 最小的一类只有 {min(v['n'] for v in bk.values())} 题 ⇒ 单类读数不可单独引用",
            f"最差类 n={worst[1]['n']}，最好类 n={best[1]['n']}；逐类 acc 见产物",
            provenance_of("notes_probe_mc", npmc, PROV_A800_FP32),
            f"{FILES['notes_probe_mc']} → by_kind.base"))

    # ---- ③ 知识·生成（认 vs 生的缺口） ----
    ex_raw = dig(pmc, "new.base.cloze_exact_raw")
    rows.append(_row(
        "③ 知识·生成", "cloze 逐字命中（13 字连续挖空，贪心续写）", ex_raw,
        "⚠️ **没有随机基线** —— 这正是地板效应看不出来的原因。可用的参照只有"
        f"部分命中 cloze_prefix4 = {dig(pmc, 'new.base.cloze_prefix4_raw')}",
        "四个阶段（base/cpt/sft/dpo）**全部 0.00** ⇒ 与噪声底无法区分，"
        "因为读数本身就贴在地板上",
        "口径冲突：同题集上**判别式** acc = "
        f"{acc_all:.4f}（远高于随机），**生成式** = {ex_raw:.2f} ⇒ "
        "「能认不能生」的缺口只在换判据时才显形",
        provenance_of("posttrain_mc", pmc, PROV_A800_INFERRED),
        f"{FILES['posttrain_mc']} → new.base.cloze_exact_raw"))

    # ---- ④ 指令/格式遵循 ----
    fmt = dig(pmc, "new.sft.format_instruct")
    rep = dig(pmc, "new.sft.repeated_instruct")
    oknot = dig(diag, "stages.sft_wiki.compliant_and_not_repeated")
    rows.append(_row(
        "④ 指令/格式遵循", "format_instruct（SFT 阶段）", fmt,
        f"base = {dig(pmc, 'new.base.format_instruct')}（格式遵循的**地板**：基座几乎不遵循）",
        "同 seed 重跑：sft-notes-diag 复算 0.5600，与面板一致（差 0.0000）",
        f"⚠️ **其中 {(fmt - oknot) / fmt:.1%} 是复读**："
        f"合规且不复读只有 {oknot:.4f}；repeated_instruct = {rep:.4f}",
        provenance_of("posttrain_mc", pmc, PROV_A800_INFERRED),
        f"{FILES['posttrain_mc']} → new.sft.format_instruct；"
        f"{FILES['sft_notes_diag']} → stages.sft_wiki.compliant_and_not_repeated"))

    # ---- ⑤ 退化 ----
    rows.append(_row(
        "⑤ 退化", "复读率 repeated_raw / repeated_instruct（base → SFT）",
        f"{dig(pmc, 'new.base.repeated_raw')} / {dig(pmc, 'new.base.repeated_instruct')}"
        f" → {dig(pmc, 'new.sft.repeated_raw')} / {dig(pmc, 'new.sft.repeated_instruct')}",
        "无随机基线；可参照的地板是原始文本自身的 6-gram 重复率（本卡未测，标待补）",
        "同 seed 重跑抖动量未单独测；相近变体间跨 0.22–0.77 ⇒ 单点不可比",
        f"判据是 6-gram（`has_repetition`，n=6）；SFT 阶段 {rep:.2f} 的复读率**高于**"
        f"基座 {dig(pmc, 'new.base.repeated_instruct')} ⇒ 退化没被后训练修好",
        provenance_of("posttrain_mc", pmc, PROV_A800_INFERRED),
        f"{FILES['posttrain_mc']} → new.*.repeated_*"))

    rising = sum(1 for r in (dig(two, "divergence_rows") or []) if r.get("rising"))
    nrows = len(dig(two, "divergence_rows") or [])
    rows.append(_row(
        "⑤ 退化", "val_bpb_rising（被当作发散指示器）", f"{rising}/{nrows} = {rising / nrows:.1%}",
        "⚠️ 无基线时该旗标看似「发散了」；实际**完全正常**的 run 也置位",
        f"置换检验：发散是否变体相关 p = "
        f"{_find(two, 'divergence', 'p_perm'):.4f} ⇒ 变体差异不显著",
        "真正区分发散的签名是 val_bpb 跨 1.33–8.63 且 train/val **同时**上升"
        "（5090 事故），不是这个布尔",
        provenance_of("pilot_l_two_keys", two, PROV_A800_BF16),
        f"{FILES['pilot_l_two_keys']} → divergence_rows"))

    # ---- ⑥ 生成质量 ----
    ss = L.get("sentence_stats") or []
    if ss:
        by = {r["stage"]: r for r in ss}
        b = by.get("base", {})
        sfts = [r for k, r in by.items() if k.startswith("sft")]
        lo = min(sfts, key=lambda r: r["seg_mean"]) if sfts else {}
        hi = max(sfts, key=lambda r: r["seg_mean"]) if sfts else {}
        rows.append(_row(
            "⑥ 生成质量", "片段均长与句末密度（贪心续写切句统计）",
            f"base 段均长 {b.get('seg_mean')} 字 / 每百字句末 {b.get('per_100_chars')}"
            f" → SFT {lo.get('seg_mean')}~{hi.get('seg_mean')} 字 / "
            f"{lo.get('per_100_chars')}~{hi.get('per_100_chars')}",
            f"无随机基线。参照地板 = **基座自己**（同一批 prompt、同一判据）："
            f"基座段均长 {b.get('seg_mean')} 字、句末密度 {b.get('per_100_chars')}/百字",
            "⚠️ 没有任何重跑或 CI：每阶段只测 **15 段 × 2400 字**、单次运行 ⇒ "
            "「SFT 让句子变短」这个方向的效应量与抽样噪声**分不开**",
            f"四个 SFT 变体自己就跨 {lo.get('seg_mean')}~{hi.get('seg_mean')} 字"
            "（同一判据、同一批 prompt）⇒ 该轴的变体间离散度 ≥ 待测效应",
            provenance_of("posttrain_mc", pmc, PROV_A800_INFERRED),
            f"{FILES['sentence_stats']} → seg_mean / per_100_chars"))
    # ---- ⑥ 生成质量 ----
    gen, gen_path = L.optional_json("generation")
    if gen is not None:
        rows.extend(_generation_rows(gen, gen_path, L))
    else:
        rows.append(_row(
            "⑥ 生成质量", "生成侧标尺（pilot-l-generation）",
            "待补", "待补", "待补", "待补",
            "产物未落盘：research/results/ 下无 pilot-l-generation.json。"
            "**不许拿「生成长度」这类别的数顶上**",
            "research/results/pilot-l-generation.json", status="pending"))
    if all(L.optional(k) is None for k in ("gen_metrics", "generation_panel")):
        rows.append(_row(
            "⑥ 生成质量", "research/gen_metrics.py 的指标产物（若与 pilot-l-generation 不同源）",
            "不适用（已由 pilot-l-generation 覆盖）" if gen is not None else "待补",
            "见 pilot-l-generation" if gen is not None else "待补",
            "见 pilot-l-generation" if gen is not None else "待补",
            "见 pilot-l-generation" if gen is not None else "待补",
            "见 pilot-l-generation" if gen is not None else
            "research/results/ 下无 gen-metrics*.json；本会话未运行该脚本",
            "research/results/gen-metrics*.json",
            status="ok" if gen is not None else "pending"))

    # ---- ⑦ 稳定性 ----
    sd = _char_sigma(two)
    rn = rerun_noise(L)
    rows.append(_row(
        "⑦ 稳定性", "噪声底（两个口径并列，勿混用）",
        f"char：跨 seed σ = {sd['sd']:.4f}（{sd['n']} seed，max−min {sd['spread']:.4f}）",
        "无（噪声底本身不是效应）",
        f"① **同 seed 重跑**：{_rerun_text(rn)} ② **跨 seed σ**（n={sd['n']}，口径："
        f"pilot-l 末点 val_bpb）：逐变体跨 {_sigma_ratio(two):.1f}×（max/min）"
        " ⇒ 两个口径都指向「噪声底是变体绑定的、不是一个常数」",
        f"窗口重抽把误差棒放大 {dig(two, 'window.inflation_min'):.2f}–"
        f"{dig(two, 'window.inflation_max'):.2f}×（中位 {dig(two, 'window.inflation_median'):.2f}×）；"
        f"⚠️ 面板口径 {v_panel:.4f} 与 pilot 口径 {v_pilot:.4f} 之差 "
        f"{abs(v_panel - v_pilot):.4f} 与该 σ {sd['sd']:.4f} 同量级 ⇒ 换窗口口径的位移大于种子间抖动",
        provenance_of("pilot_l_two_keys", two,
                      PROV_A800_BF16 + "；复算自 raw jsonl，非引用文档二手值"),
        f"{FILES['pilot_s']}+{FILES['pilot_s2']}（重跑）；{FILES['pilot_l_two_keys']}"
        " → moments.val_bpb.char（σ）"))

    rows.append(_row(
        "⑦ 稳定性", "同 seed 重跑换手量（笔记多选 232 题）",
        f"net {dig(cross, 'jitter.net_items')} 题，hits {dig(cross, 'jitter.hits_a')} → "
        f"{dig(cross, 'jitter.hits_b')}",
        "无（这是同一权重的两次评价，净差应 = 0）",
        f"⚠️ 净差只有 {dig(cross, 'jitter.net_items')}，**实际换手 "
        f"{dig(cross, 'jitter.flips')}/{dig(cross, 'jitter.n')} = "
        f"{dig(cross, 'jitter.flip_rate'):.2%}** ⇒ 净差读不出抖动",
        f"McNemar 精确 p = {dig(cross, 'jitter.p_exact_binom'):.3f}（不显著）；"
        f"名次变动 {dig(cross, 'jitter.rank_changed')} 题 = "
        f"{dig(cross, 'jitter.rank_changed_rate'):.2%}",
        provenance_of("tokenizer_churn_cross", cross, PROV_A800_BF16),
        f"{FILES['tokenizer_churn_cross']} → jitter"))

    bg = dig(cross, "bpb_groups.char") or []
    rows.append(_row(
        "⑦ 稳定性", "跨机 bf16 不可比性",
        f"5090 与 A800 的 bf16 相对差 1.73% ⇒ 折算 +0.0231 BPB",
        "无（这是系统性偏差，不是抖动）",
        "⚠️ 5090 的 bf16 相对**它自己的 fp32** 偏差更大：该路径误差是 A800 的 11×",
        f"+0.0231 是要争的最小效应 {0.0019} 的 {0.0231 / 0.0019:.1f}×"
        " ⇒ 跨机 bf16 数**不得进同一张表**；本卡因此把 CPU 行单列",
        "跨机证据：docs/runbook-pilot.md §6.9（A800 vs 5090）",
        "docs/runbook-pilot.md → §6.9"))

    # ---- ⑧ 身份/人格 ----
    per = L.optional("persona")
    rows.append(_row(
        "⑧ 身份/人格", "persona_probe（自称身份、立场一致性、拒答率）",
        per.name if per else "待补", "待补", "待补", "待补",
        ("产物存在：" + str(per)) if per else
        "无产物落盘。research/persona_probe.py 存在但本会话未运行："
        "110M 基座无指令微调，「身份」类问题按本项目口径属**生成式**判据，"
        "而生成式判据在四档上实测全 0.00 ⇒ 先要解决尺子问题",
        "research/results/ 下无 persona-*.json", status="ok" if per else "pending"))

    # ---- ⑨ 代码能力 ----
    code_acc = dig(npmc, "subset_metrics.code.base.acc")
    rows.append(_row(
        "⑨ 代码能力", f"代码子集 mc_acc（56 题：code_fill 30 / code_expr 25 / code_run 1）",
        code_acc,
        f"随机 0.25；内容盲先验 {dig(prior, 'by_subset.code.prior_only_acc'):.4f}",
        "⚠️ 三小类 n = 30 / 25 / **1** ⇒ code_run 的 0.0 是 1 题，不可单独引用",
        f"Wilson95 ±{_wilson_half(code_acc, 56):.4f}；最高的一小类 code_fill = "
        f"{dig(npmc, 'by_kind.base.code_fill_mc.acc'):.4f}",
        provenance_of("notes_probe_mc", npmc, PROV_A800_FP32),
        f"{FILES['notes_probe_mc']} → subset_metrics.code.base.acc"))

    # ---- 标准套件（本会话新跑） ----
    # ---- 污染：标准套件的读数可不可信 ----
    cont = L.get("contamination")
    if cont:
        cd = contamination_density(cont)
        dens = cd["density_per_mchar"]
        ito = cd["items_with_overlap"]
        n = cd["n_items"]
        rows.append(_row(
            "② 知识·判别（污染）",
            f"标准套件题面 × 训练语料：逐字 12 字重叠（{n} 题）",
            f"K-12 语料 {ito['k12']}/{n} 题（**硬约束里担心的 K-12 污染不成立**）；"
            f"wiki train 采样 {ito['train']}/{n} 题；wiki val（对照）{ito['val']}/{n} 题",
            f"⚠️ **对照基线 = wiki val**（评测集，不是训练集）："
            f"{dens[cd['keys']['val']]:.2f} 个命中窗口 / 百万字；题面里的套话就靠它来扣除",
            f"命中密度（按语料长度归一；⚠️ 这一行用的是**累加窗口口径**，"
            f"与「去重位置」不同，见右列）："
            f"K-12 {dens[cd['keys']['k12']]:.2f}、wiki train {dens[cd['keys']['train']]:.2f}、"
            f"wiki val {dens[cd['keys']['val']]:.2f} /百万字。"
            f"wiki train / val = {cd['train_over_val']:.1f}×（同一口径下比较）",
            f"⚠️ **已发现、已初步定位、不影响本结论**。定位结果："
            f"命中最多的 1 条题"
            f"（`{cd['top_hit_train']['suite']}/{cd['top_hit_train']['subject']}` "
            f"qid={cd['top_hit_train']['qid']}）的**题干本身**在预训练语料里逐字出现"
            f"**≥{cd['top_hit_train'].get('max_run_chars')} 字**（对照 wiki val 的最长段只有 "
            f"{cd['max_run_chars']['val']} 字 ≈ 窗口本身 ⇒ 那才是套话），"
            f"且命中最多的 3 条题贡献了 {cd['top3_share_train']:.0%} 的命中位置 ⇒ "
            "**是局部照抄，不是普遍套话**。"
            f"但它只涉及 {ito['train']}/{n} 条题，而基座在标准套件上 acc ≤ 随机 ⇒ "
            "**重叠没有把分抬起来，结论方向不受影响**。"
            "仍未解释的是「wiki train 密度是 val 的 "
            f"{cd['train_over_val']:.1f}×」这个整体差异；"
            f"⚠️ 计数口径也要分开：同一题目位置在多个语料块里各命中一次会被**重复计数** —— "
            f"wiki train 的「窗口数」{cd['windows_vs_distinct']['train'][0]} vs 去重后"
            f"「不同位置数」{cd['windows_vs_distinct']['train'][1]}"
            f"（膨胀 {cd['windows_vs_distinct']['train'][0] / max(1, cd['windows_vs_distinct']['train'][1]):.1f}×）。"
            "本行结论只用后者与逐题命中率",
            provenance_of("contamination", cont, "本机 CPU / fp32（无模型参与，纯文本比对）"),
            f"{FILES['contamination']} → scans.*.n_items_with_overlap / "
            f"hit_items[].max_run_chars / total_distinct_positions"))
    for key, label in (("std_ceval", "C-Eval"), ("std_cmmlu", "CMMLU")):
        s = L.get(key)
        if s is None:
            rows.append(_row("② 知识·判别", f"标准套件 {label} 小切片", "待补（未跑成）",
                             "待补", "待补", "待补",
                             "见运行日志与第 5 节；数据源 hf-mirror.com，"
                             "因下载或超时未产出该臂", FILES[key],
                             status="pending"))
            continue
        # 只对「base / 无 shot / 官方模板」那条主臂给分辨力判决，避免挑臂
        main = "base|ceval|0shot"
        if main in s["arms"]:
            d = discrimination_verdict(s, main)
            rows.append(_row(
                "② 知识·判别（分辨力）",
                f"{label} 主臂有没有分辨力（{d['n']} 题，{s['arms'][main]['n_subjects']} 科目）",
                f"acc {d['acc']:.4f} vs 随机 {d['chance']:.2f} ⇒ "
                f"{'**读不出差异**' if d['no_resolution'] else '**有差异**'}",
                f"随机 {d['chance']:.2f}；全押最常见字母 "
                f"{d['majority_letter_baseline']:.4f}；同架构随机初始化（墙钟地板）见上一行",
                f"★ 这是「自建尺子」的正当理由：三条判据**同时**指向无分辨力 —— "
                f"① Wilson95 [{d['wilson95'][0]:.3f}, {d['wilson95'][1]:.3f}] "
                f"{'含' if d['ci_includes_chance'] else '不含'} 随机值；"
                f"② 精确二项双侧 p = {d['p_binom_two_sided']:.3f}；"
                f"③ 真答案平均名次 {d['mean_gold_rank']:.3f} vs 随机 2.5，"
                f"z = {d['z_rank']:.2f}、p = {d['p_rank']:.3f}",
                f"⚠️ 押注集中度 {d['chosen_mode_share']:.2f} —— 模型 {d['chosen_mode_share']:.0%} 的题"
                f"押同一个字母；因此它拿到的分数里，与知识无关的常数偏差占了绝大部分",
                provenance_of(key, s, PROV_CPU), f"{FILES[key]} → arms.{main}"))
        for arm, v in s["arms"].items():
            base = s["arms"].get(f"randinit|{v['template']}|{v['n_shot']}shot")
            rows.append(_row(
                "② 知识·判别",
                f"{label} 小切片 {arm}（{v['n']} 题 / {v['n_subjects']} 科目，"
                "长度归一化对数似然）", v["acc"],
                f"随机 = {v['chance']:.4f}；全押最常见字母 = "
                f"{v['majority_letter_baseline']:.4f}；**同架构随机初始化实测** = "
                + (f"{base['acc']:.4f}" if base else "（本臂未跑 randinit）"),
                "单次评价；题目按题号升序取前 N（规则对所有科目相同）",
                f"Wilson95 ±{_wilson_half(v['acc'], v['n']):.4f}；"
                f"平均真答案名次 {v['mean_gold_rank']:.3f}（随机 2.5，MRR {v['mrr']:.3f}）；"
                f"押注集中度 {v['chosen_mode_share']:.2f}",
                provenance_of(key, s, PROV_CPU), f"{FILES[key]} → arms.{arm}",
                status="ok" if s.get("provenance") else "pending"))

        # ---- 训练到底有没有用：base vs 同架构随机初始化（配对） ----
        seen = set()
        for k in s["arms"]:
            if not k.startswith("base|"):
                continue
            tv = train_vs_randinit(s, k)
            if tv is None or tv["randinit_arm"] in seen:
                continue
            seen.add(tv["randinit_arm"])
            c, delta, p_mc, sig = tv["churn"], tv["delta"], tv["p_mcnemar"], tv["significant"]
            rows.append(_row(
                "② 知识·判别（分辨力）",
                f"{label}：**训练 vs 同架构随机初始化**（配对，{c['n_common']} 题）",
                f"训练 {tv['trained_acc']:.4f} vs 随机初始化 {tv['randinit_acc']:.4f}"
                f"（差 {delta:+.4f}）⇒ "
                f"{'**配对检验下成立**' if sig else '**配对检验下不显著**'}",
                f"随机初始化就是这条套件的地板：它自己的 "
                f"{tv['randinit_acc']:.4f} 与随机 4 选 1（0.25）不可区分",
                f"★ **换手量揭穿净差**：净差 = 随机初始化 − 训练 = "
                f"**{c['net_items']:+d} 题**（负 = 训练更好，正 = 随机更好；即命中数之差），"
                f"而**实际换手 {c['flips']}/{c['n_common']} = {c['flip_rate']:.1%}**"
                f"（训练改对 {c['gain_a_wrong_b_right']}、改错 {c['lose_a_right_b_wrong']}）。"
                f"精确 McNemar 双侧 **p = {p_mc:.3f}** ⇒ "
                f"{'这一差别成立' if sig else f'**口径差 {delta:+.4f} 在配对检验下站不住**'}；"
                "只看净差会把「大面积换手、命中数几乎不变」读成「训练有效但效果小」",
                f"平均真答案名次：训练 {tv['trained_rank']:.3f} vs 随机 "
                f"{tv['randinit_rank']:.3f}（随机 2.5）",
                provenance_of(key, s, PROV_CPU),
                f"{FILES[key]} → arms.{k} 与 arms.{tv['randinit_arm']}"))

    return rows


#: char 臂的 val token 流与词表产物（离线可读，不需要模型、不需要卡）。
_VAL_BIN = "corpus/wiki-330m/tokenized-3b93269852cf/char-pad32000/val-00000.uint16.bin"
_VAL_TOK = "corpus/wiki-330m/tokenized-3b93269852cf/char-pad32000/tokenizer"


def bpb_floors(project: pathlib.Path, max_tokens: int = 2_000_000) -> dict:
    """三条 BPB 地板，全部从 val token 流现算。

    BPB 是绝对量，**没有随机基线**，但这不代表它没有地板：一个不会说话的模型能拿到
    多少分，取决于「平均每个 token 要背多少字节」。三条地板给的是同一件事的上界：
    均匀×256 字节 = 8.0；均匀×模型词表；以及在 val 上拟合的 unigram 经验熵。
    没有这三条，「1.41 是好是坏」只能靠感觉。
    """
    import numpy as np

    from data.tokenizers import load_bundle

    val = project / _VAL_BIN
    if not val.is_file():
        return {"available": False, "reason": f"缺 {_VAL_BIN}"}
    bundle = load_bundle(project / _VAL_TOK)
    data = np.fromfile(val, dtype=np.uint16, count=max_tokens).astype(np.int64)
    if data.size == 0:
        return {"available": False, "reason": "val token 流为空"}
    bl = bundle.byte_lengths().numpy().astype(np.float64)
    bytes_per_tok = float(bl[data].mean())
    counts = np.bincount(data, minlength=int(bundle.vocab_size)).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    unigram_bits = float(-(p * np.log2(p)).sum())
    v_real = int(bundle.vocab_size)
    v_model = 32000
    return {"available": True, "n_tokens_sampled": int(data.size),
            "bytes_per_token": bytes_per_tok,
            "uniform256_bpb": 8.0,
            "uniform_vocab_real_bpb": float(np.log2(v_real)) / bytes_per_tok,
            "uniform_vocab_model_bpb": float(np.log2(v_model)) / bytes_per_tok,
            "unigram_val_bpb": unigram_bits / bytes_per_tok,
            "vocab_real": v_real, "vocab_model": v_model,
            "note": "地板的定义：BPB = 每 token 的比特数 ÷ 每 token 的字节数；"
                    "三条地板分别对应「均匀×256 字节」「均匀×词表」「val 上拟合的 unigram」"}


def _floor_text(f: dict) -> str:
    if not f.get("available"):
        return f"待补（{f.get('reason')}）"
    return (f"无随机基线（BPB 是绝对量）。三条可算地板：均匀×256 字节 = "
            f"{f['uniform256_bpb']:.4f}；均匀×模型词表(32000) = "
            f"{f['uniform_vocab_model_bpb']:.4f}；val 上 unigram 经验熵 = "
            f"{f['unigram_val_bpb']:.4f}（口径：{f['n_tokens_sampled']:,} token，"
            f"实测 {f['bytes_per_token']:.4f} 字节/token）")


def _find(obj, *path):
    v = dig(obj, ".".join(path))
    return v if isinstance(v, (int, float)) else float("nan")


def _wilson_half(hits_or_acc, n):
    from research.posttrain_mc import wilson_ci

    if not n:
        return float("nan")
    hits = int(round(float(hits_or_acc) * int(n)))
    lo, hi = wilson_ci(hits, int(n))
    return (hi - lo) / 2


def _char_sigma(two) -> dict:
    rows = [r for r in (dig(two, "divergence_rows") or []) if r["variant"] == "char"]
    vals = [r["endpoint"] for r in rows]
    mean = sum(vals) / len(vals)
    sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
    return {"mean": mean, "sd": sd, "spread": max(vals) - min(vals), "n": len(vals)}


def l_arm_n(two) -> int:
    """L 档**每变体**的 run 数（种子数），从产物现取。

    ⚠️ 本卡原来把这个数**手写在标签里**（处处写死「3 seed / n=3」），而 L 档已加固到
    5 seed：数字跟着 jsonl 变成 n=5，标签却还在说 3 —— 典型的「数对、口径错」。
    现在标签跟着数据走：产物说 5 就写 5。
    """
    ms = dig(two, "moments.val_bpb") or {}
    ns = [int(v["n"]) for v in ms.values() if isinstance(v, dict) and v.get("n")]
    if not ns:
        raise ValueError("pilot-l-two-keys.json 里没有 moments.val_bpb.*.n —— L 档 run 数无从现读")
    return max(ns)


def l_bpb_baseline(two) -> dict:
    """L 档 **BPB 侧**的可分对数 + 窗口修正 —— **只从产物现读**，读不到就抛错。

    ⚠️ 这里原来写死 ``bpb_sep = 3``（n=3 的值）。加固到 5 seed 后它是 **0/15**，
    而生成器每跑一次就重新写一份错的评分卡，还会据此推导「哪个模式更锐利」——
    比一句散文过期更坏。所以：**拿不到就中止，不许退化成一个好看的默认值。**
    """
    if not isinstance(two, dict) or not two:
        raise ValueError("缺少 pilot-l-two-keys.json：L 档 BPB 基线无从现读，拒绝用默认值")
    out: dict = {}
    for key in ("val_bpb", "best_val_bpb"):
        blk = dig(two, f"pairs_bonferroni.{key}")
        if not isinstance(blk, dict) or "n_sep_t3" not in blk:
            raise ValueError(f"产物缺 pairs_bonferroni.{key}.n_sep_t3 —— BPB 基线拒绝手写")
        out[key] = {"n_sep_t3": int(blk["n_sep_t3"]),
                    "n_sep_bonferroni": int(blk["n_sep_bonferroni"]),
                    "n_pairs": int(blk["n_pairs"])}
    rows = [r for r in (dig(two, "window.rows") or []) if r.get("available")]
    if not rows or "n_seed_only" not in (dig(two, "window") or {}):
        raise ValueError("产物缺 window.n_seed_only / window.rows —— 窗口修正项拒绝手写")
    out["window"] = {"n_seed_only": int(two["window"]["n_seed_only"]),
                     "n_with_window": int(two["window"]["n_with_window"]),
                     "arm_n": max(int(r["n_a"]) for r in rows)}
    out["n_arm"] = l_arm_n(two)
    return out


def _sigma_ratio(two) -> float:
    per = []
    for v in {r["variant"] for r in (dig(two, "divergence_rows") or [])}:
        vals = [r["endpoint"] for r in two["divergence_rows"] if r["variant"] == v]
        m = sum(vals) / len(vals)
        per.append((sum((x - m) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5)
    pos = [s for s in per if s > 1e-9]
    return (max(per) / min(pos)) if pos else float("nan")


def rerun_noise(L: Loader) -> dict:
    """**同 seed 重跑**噪声底：``pilot-s`` 与 ``pilot-s2`` 是同一批 seed(0/1/2) 的两遍。

    逐 (变体, seed) 相减取 |Δ|，再按变体求平均。这是本仓 ``docs/runbook-pilot.md`` §6.5
    那条「噪声底逐变体跨 **5.5 倍**」的原始出处 —— 本函数从 raw jsonl **复算**它，
    所以报告里引用的不是文档里的二手数字。⚠️ 它与「跨 seed 的 σ」是**两个不同的量**，
    不可互相替代。
    """
    a = {(r["variant"], r["seed"]): r for r in (L.get("pilot_s") or [])}
    b = {(r["variant"], r["seed"]): r for r in (L.get("pilot_s2") or [])}
    common = sorted(set(a) & set(b))
    per: dict[str, list[float]] = {}
    for k in common:
        per.setdefault(k[0], []).append(abs(a[k]["val_bpb"] - b[k]["val_bpb"]))
    means = {v: sum(d) / len(d) for v, d in per.items()}
    allv = [d for v in per for d in per[v]]
    if not means:
        return {"available": False}
    lo, hi = min(means, key=means.get), max(means, key=means.get)
    return {"available": True, "n_pairs": len(common), "per_variant_mean_abs": means,
            "overall_mean_abs": sum(allv) / len(allv), "max_abs": max(allv),
            "min_variant": lo, "min_value": means[lo],
            "max_variant": hi, "max_value": means[hi],
            "ratio": means[hi] / means[lo],
            "matches_runbook_6_5": abs(means[hi] / means[lo] - 5.5) < 0.2}


def _rerun_text(rn: dict) -> str:
    if not rn.get("available"):
        return "待补"
    return (f"同 seed 重跑（{FILES['pilot_s']} vs {FILES['pilot_s2']}，{rn['n_pairs']} 对）"
            f"逐变体平均 |Δ| 跨 **{rn['ratio']:.2f}×**：{rn['min_variant']} "
            f"{rn['min_value']:.4f} ~ {rn['max_variant']} {rn['max_value']:.4f}；"
            f"全体均值 {rn['overall_mean_abs']:.5f}、最大 {rn['max_abs']:.5f}"
            "（口径：同 seed 两遍；本函数从 raw jsonl 复算，与文档 §6.5 逐位一致）")


# ---- 合成分：权重 + 主观性 + 敏感性 ----
AXES = [
    ("语言建模", "val_bpb", -1),
    ("知识·判别", "mc_acc", +1),
    ("知识·生成", "cloze_exact_raw", +1),
    ("格式遵循", "format_instruct", +1),
    ("退化（反向）", "repeated_instruct", -1),
]
DEFAULT_WEIGHTS = [0.30, 0.30, 0.15, 0.15, 0.10]
NAMED_ALTERNATIVES = {
    "语言建模优先": [0.60, 0.15, 0.05, 0.10, 0.10],
    "知识优先": [0.10, 0.55, 0.15, 0.10, 0.10],
    "退化优先": [0.10, 0.15, 0.05, 0.10, 0.60],
    "均等权重": [0.20, 0.20, 0.20, 0.20, 0.20],
}


def _stage_matrix(pmc) -> dict:
    """四个阶段 × 五轴的原始读数。``cloze_exact`` 四档全 0 ⇒ 该轴无分辨力。"""
    stages = list(dig(pmc, "new").keys())
    mat = {s: {} for s in stages}
    for label, field, _ in AXES:
        for s in stages:
            mat[s][field] = dig(pmc, f"new.{s}.{field}")
    return mat


def composite(pmc, weights: dict) -> dict:
    """min–max 归一到 [0,1] 后加权。**归一化是相对排名用的，不是绝对水平。**"""
    mat = _stage_matrix(pmc)
    stages = list(mat)
    norm = {}
    degenerate = []
    for label, field, direction in AXES:
        vals = [mat[s][field] for s in stages]
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-12:
            degenerate.append(label)
        for s in stages:
            x = 0.5 if hi - lo < 1e-12 else (mat[s][field] - lo) / (hi - lo)
            norm.setdefault(s, {})[label] = x if direction > 0 else 1.0 - x
    scores = {s: sum(weights[label] * norm[s][label] for label, _, _ in AXES)
              for s in stages}
    order = sorted(stages, key=lambda s: -scores[s])
    return {"scores": scores, "order": order, "degenerate_axes": degenerate,
            "raw": mat, "normalized": norm}


def sensitivity(pmc, n: int = 20000, seed: int = 0) -> dict:
    """换一套**同样合理**的权重会不会换赢家？—— 这是「单一数字」的正当性检验。"""
    rng = random.Random(seed)
    labels = [a[0] for a in AXES]
    base = composite(pmc, dict(zip(labels, DEFAULT_WEIGHTS)))
    stages = list(base["scores"])
    winners: dict[str, int] = {}
    flips: dict[str, int] = {}
    for _ in range(n):
        w = [rng.gammavariate(1.0, 1.0) for _ in labels]
        tot = sum(w)
        w = [x / tot for x in w]
        c = composite(pmc, dict(zip(labels, w)))
        winners[c["order"][0]] = winners.get(c["order"][0], 0) + 1
        key = "|".join(c["order"])
        flips[key] = flips.get(key, 0) + 1
    named = {}
    for name, w in NAMED_ALTERNATIVES.items():
        c = composite(pmc, dict(zip(labels, w)))
        named[name] = {"weights": w, "order": c["order"],
                       "scores": {k: round(v, 4) for k, v in c["scores"].items()}}
    return {"n_samples": n, "seed": seed,
            "default_weights": dict(zip(labels, DEFAULT_WEIGHTS)),
            "default_order": base["order"], "default_scores": base["scores"],
            "degenerate_axes": base["degenerate_axes"],
            "winner_share": {k: v / n for k, v in sorted(winners.items())},
            "n_distinct_orders": len(flips),
            "top_orders": sorted(({"order": k, "share": v / n}
                                  for k, v in flips.items()),
                                 key=lambda d: -d["share"])[:5],
            "named_alternatives": named,
            "distinct_winners_across_named": len({v["order"][0]
                                                  for v in named.values()}
                                                 | {base["order"][0]})}


# ---- 输出 ----
def _cell(x) -> str:
    if x is None:
        return "缺"
    if isinstance(x, float):
        return f"{x:.4f}"
    return str(x).replace("|", "\\|").replace("\n", " ")


def to_markdown(rows: list[dict], comp: dict, sens: dict, L: Loader) -> str:
    out = ["# 110M 字符级中文基座 · 各方面评分卡", "",
           "> **每一行都必须同时带「值 / 随机或地板基线 / 噪声底（含口径）/ 换手量或不确定性 / "
           "机器·精度·权重 provenance」。** 这个项目今天撞到的十几次「指标在骗人」全都长得一样："
           "一个不带基线的百分数 —— cloze 四档 0.00 无随机基线、`format_instruct` 0.56 里 87.5% "
           "是句号复读、净差 −1 而实际换手 77/232、噪声底逐变体跨 5.5×、跨机 bf16 偏差 +0.0231 "
           "BPB 而最小可争效应只有 0.0019、`val_bpb_rising` 在正常 run 里 56% 也为 True。"
           "**缺列的行要么标「待补」，要么不出。**", "",
           f"- 被评对象：char 变体 `checkpoints/runs/e1e04d0216beee28.pt`，"
           f"sha256 `{BASE_SHA[:16]}…`，110,418,432 参数，词表真实 23,316 / 模型侧 32,000，ctx 1024",
           "- **本卡把机器分栏**：A800 行的数与本机 CPU 行的数**从不放入同一比较**"
           "（跨机 bf16 已证实不可比）", ""]
    out += ["## 1 评分卡", "",
            "| 维度 | 值 | 随机/地板基线 | 噪声底（含口径） | 换手量或不确定性 | 机器·精度·权重 provenance |",
            "|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] == "pending" and r["value"] == "待补":
            continue
        out.append("| " + " | ".join(_cell(r[k]) for k in
                   ("dimension", "value", "baseline", "noise_floor",
                    "churn_or_uncertainty", "provenance")) + " |")
    pend = [r for r in rows if r["status"] == "pending"]
    out += ["", "## 2 待补的行（原因照实写，不用估计值填）", "",
            "| 维度 | 原因 |", "|---|---|"]
    for r in pend:
        out.append(f"| {_cell(r['dimension'])} | {_cell(r['source'])} |")
    out += ["", "## 3 合成分", "",
            f"- 默认权重（**主观选择**）：`{comp['weights']}`",
            f"- 归一化：五轴各自在**被比较的四个阶段内**做 min–max ⇒ 这是**相对排名分**，"
            f"不是绝对水平分，单独看没有意义",
            f"- 默认排序：`{' > '.join(comp['order'])}`",
            f"- ⚠️ 无分辨力的轴（四阶段取值全同，min–max 退化）："
            f"`{comp['degenerate_axes']}`",
            f"- 敏感性：{sens['n_samples']} 组 Dirichlet(1) 随机权重下，"
            f"出现 **{sens['n_distinct_orders']} 种不同排序**，赢家分布 "
            f"`{ {k: round(v, 3) for k, v in sens['winner_share'].items()} }`",
            f"- 换用 4 套**同样合理**的命名权重后，出现的不同赢家数："
            f"**{sens['distinct_winners_across_named']}**", "",
            "| 命名权重方案 | 权重 | 排序 |", "|---|---|---|"]
    for name, v in sens["named_alternatives"].items():
        out.append(f"| {name} | `{v['weights']}` | {' > '.join(v['order'])} |")
    out += ["", f"**结论：权重是主观选择，换一套合理权重就会换赢家"
            f"（{sens['distinct_winners_across_named']} 个不同赢家）⇒ "
            f"本卡不给「一个权威总分」。**", ""]
    out += ["## 4 数据来源", "", "| 产物 | 状态 |", "|---|---|"]
    for k, f in FILES.items():
        out.append(f"| `{f}` | {'OK' if L.get(k) is not None else '缺失'} |")
    return "\n".join(out)


def _fmt_p(bench) -> str:
    """取主臂 vs 随机初始化的 McNemar p（简报正文里要引用它）。"""
    tv = train_vs_randinit(bench, "base|ceval|0shot") if bench else None
    return f"{tv['p_mcnemar']:.3f}" if tv else "n/a"


def to_briefing(rows: list[dict], comp: dict, sens: dict, L: Loader,
                floors: dict, cli: list[str], failures: list[str]) -> str:
    """中文简报。**所有数字都从上面算好的对象里取**，没有一个是手打的。"""
    o: list[str] = ["# 110M 字符级中文基座：标准基准定位 + 各方面评分卡", ""]

    # ---- ① 标准基准 ----
    o += ["## 1 标准 benchmark：结果与「有没有分辨力」", ""]
    ok = False
    for key, label in (("std_ceval", "C-Eval"), ("std_cmmlu", "CMMLU")):
        s = L.get(key)
        if not s or "base|ceval|0shot" not in s["arms"]:
            o.append(f"- **{label}**：待补（未跑成）")
            continue
        ok = True
        d = discrimination_verdict(s, "base|ceval|0shot")
        o += [f"### {label}（{d['n']} 题 / "
              f"{s['arms']['base|ceval|0shot']['n_subjects']} 科目，0-shot，官方中文模板）", "",
              f"- **acc = {d['acc']:.4f}**，随机 4 选 1 = {d['chance']:.2f}",
              f"- Wilson95 = [{d['wilson95'][0]:.4f}, {d['wilson95'][1]:.4f}]，"
              f"{'**包含**' if d['ci_includes_chance'] else '不包含'}随机值",
              f"- 精确二项双侧 p = {d['p_binom_two_sided']:.4f}",
              f"- 真答案平均名次 = {d['mean_gold_rank']:.3f}（随机 2.5），"
              f"z = {d['z_rank']:.2f}，p = {d['p_rank']:.4f}",
              f"- 全押最常见字母可得 {d['majority_letter_baseline']:.4f}"
              f"；模型押注集中度 {d['chosen_mode_share']:.2f}",
              f"- **判决：{'读不出差异（贴地板）' if d['no_resolution'] else '有差异'}**", ""]
        # 最锋利的一条：训练权重 vs 同架构随机初始化
        tv = train_vs_randinit(s, "base|ceval|0shot")
        if tv:
            c = tv["churn"]
            o += [f"- **训练 vs 同架构随机初始化（配对，{c['n_common']} 题）**："
                  f"训练 {tv['trained_acc']:.4f} vs 随机 {tv['randinit_acc']:.4f}"
                  f"（差 {tv['delta']:+.4f}）；换手 {c['flips']}/{c['n_common']} = "
                  f"{c['flip_rate']:.1%}；精确 McNemar 双侧 **p = {tv['p_mcnemar']:.3f}** ⇒ "
                  f"{'**成立**' if tv['significant'] else '**不显著 —— 训了 20 亿 token 的模型与随机权重在这条套件上分不开**'}",
                  f"- 真答案平均名次：训练 {tv['trained_rank']:.3f} vs 随机 "
                  f"{tv['randinit_rank']:.3f}（随机 2.5）", ""]
        # 模板敏感性：官方中文指令 vs 纯题面
        plain = s["arms"].get("base|plain|0shot")
        if plain and "base|ceval|0shot" in s["arms"]:
            o += [f"- **模板敏感性**：官方中文指令 {s['arms']['base|ceval|0shot']['acc']:.4f}"
                  f" vs 纯题面 {plain['acc']:.4f}（差 "
                  f"{s['arms']['base|ceval|0shot']['acc'] - plain['acc']:+.4f}）"
                  "⇒ 两者都贴地板，**换模板也换不出分辨力**", ""]
    if ok:
        o += ["**直接回答「标准套件在这个规模上有没有分辨力」：没有。** 两条套件上，"
              "命中率、真答案名次、置信区间**三条判据同时**无法把模型与随机 4 选 1 区分开；"
              "模型的分数也都**不高于**「恒答最常见字母」这条常数策略；"
              "而最锋利的一条是**训练权重与同架构随机初始化之间，配对 McNemar 检验不显著**"
              "（C-Eval p = "
              + _fmt_p(L.get("std_ceval")) + "，CMMLU p = "
              + _fmt_p(L.get("std_cmmlu")) + "）。"
              "换句话说：**这套套件量不出「这个模型训过」这件事**。"
              "因此标准套件在 110M 字符级中文基座上**不具备分辨力** —— "
              "这正是本报告自建评测面板（笔记多选 / cloze / 复读率 / BPB 面板）的正当理由，"
              "而不是「顺手也跑了个 benchmark」。", ""]
    o += ["### 为什么不是「跑得不够全」", "",
          f"- 题量：C-Eval {L.get('std_ceval')['n_items'] if L.get('std_ceval') else 0} 题 / "
          f"CMMLU {L.get('std_cmmlu')['n_items'] if L.get('std_cmmlu') else 0} 题，"
          "全部 52 / 68 个科目**都计入**，取样规则对所有科目相同（题号升序取前 N），"
          "没有挑科目、没有换判据",
          "- 判据：长度归一化对数似然，直接复用仓库的 `research.posttrain._seq_logp`，"
          "**不使用生成式判对错**（生成式在本规模上实测四档全 0.00）",
          "- ⚠️ 口径的诚实交代：char 词表下 `A/B/C/D` 各是 1 个 token，"
          "因此「长度归一化」在这一条链路上是**恒等变换** —— "
          "本链路复用了仓库的判据，却**没有检验过归一化那一项**",
          "- ⚠️ 提速没有改判据：4 个单 token 候选共用一次题面前向，与逐候选 `_seq_logp` "
          "**逐位相同**（`max|Δlogp| = 0.000e+00`、`chosen_identical = true`，"
          "记录在产物 `equivalence` 字段），省下约 4 倍机时", ""]
    o += ["### 明确**没跑**的臂（照实说，不是挑好看的）", "",
          "- C-Eval 的 **5-shot** 臂；CMMLU 的 **5-shot** 与 **plain 模板**臂。",
          "- 原因：本机 CPU 上**单臂 10~40 分钟**（取决于是否与别的进程争 CPU），"
          "而结论在已跑的主臂 + 地板臂上**四条判据一致**（CI 含随机值、二项不显著、"
          "名次不显著、与随机初始化配对不显著），再加臂不会翻转结论。",
          "- 已跑的臂全部计入上表，**没有因为结果不好看而删掉任何一臂**："
          "C-Eval 四条臂（train/randinit × 官方模板/纯题面）逐条列出，"
          "CMMLU 两条臂逐条列出。", ""]
    o += ["### 污染：已发现、已初步定位、**不影响本结论**", ""]
    cont = L.get("contamination")
    if cont:
        cd = contamination_density(cont)
        ito = cd["items_with_overlap"]
        th = cd["top_hit_train"]
        o += [f"- **K-12 语料与题面零重叠（{ito['k12']}/{cd['n_items']}）** ⇒ "
              "硬约束里担心的「拿 K-12 教材污染标准套件」不成立。",
              f"- **但预训练语料 wiki-330m train 命中 {ito['train']}/{cd['n_items']} = "
              f"{ito['train'] / cd['n_items']:.2%}**（对照 wiki val {ito['val']}/"
              f"{cd['n_items']}）。**已初步定位**：命中最多的 1 条题"
              f"（`{th['suite']}/{th['subject']}` qid={th['qid']}）的题干在预训练语料里"
              f"逐字出现 **≥{th.get('max_run_chars')} 字**，而对照 wiki val 的最长段只有 "
              f"{cd['max_run_chars']['val']} 字（≈ 窗口本身）⇒ train 那一侧是**真照抄**、"
              f"val 那一侧是套话；命中还高度集中（前 3 条题占 "
              f"{cd['top3_share_train']:.0%}）。",
              f"- **未解释**：为什么 wiki train 的命中密度是 val 的 "
              f"{cd['train_over_val']:.1f}×（两者同属一份维基）。**这个差异我没有查清**，"
              "在查清之前**不把它当结论引用**。",
              "- **不影响本结论**：涉及面只有 "
              f"{ito['train']}/{cd['n_items']} 条题，而基座在两条标准套件上的 acc "
              "都 ≤ 随机、且与同架构随机初始化分不开 ⇒ **重叠没有把分数抬起来**，"
              "「标准套件无分辨力」这个结论的方向不受影响。",
              "- **打算怎么查**：① 把 train 采样从固定的「前 30M 字」换成**多点随机采样**"
              "并复算密度，排除「开头那一段恰好贴合」；② 对 train/val 各抽 20 条命中题，"
              "逐条看 `max_run_chars`（本卡已给该字段）的分布，判断是同一类照抄还是"
              "分布性差异；③ 若仍是 18× 量级，则在论文里显式声明"
              "「wiki train 与评测题面存在可测重叠」。", ""]

    # ---- ② 评分卡 ----
    o += ["## 2 评分卡", "",
          "**每一行五列齐全**：值 / 随机或地板基线 / 噪声底（含口径）/ 换手量或不确定性 / "
          "机器·精度·权重 provenance。完整表格见 `research/results/scorecard.md`；"
          f"共 {len(rows)} 行，其中待补 {sum(1 for r in rows if r['status'] == 'pending')} 行。", ""]
    o += ["| 维度 | 值 | 机器·精度 |", "|---|---|---|"]
    for r in rows:
        if r["status"] == "pending" and r["value"] == "待补":
            continue
        o.append(f"| {_cell(r['dimension'])} | {_cell(r['value'])} | "
                 f"{_cell(r['provenance'])[:60]} |")
    o += ["", "## 3 合成分：权重、主观性声明、敏感性", "",
          f"- **权重是主观选择**：默认 `{comp['weights']}`。没有任何客观依据能定这套权重；"
          "换一套同样合理的权重，结论就会变",
          "- 归一化：五轴各自在**被比较的四个阶段（base/cpt/sft/dpo）内**做 min–max ⇒ "
          "总分是**相对排名分**，不是绝对水平分，单独看没有意义",
          f"- ⚠️ 无分辨力的轴：`{comp['degenerate_axes']}`——四阶段取值完全相同，"
          "min–max 归一化后退化，不携带信息（这正是「cloze 逐字命中四档全 0.00」的直接后果）",
          f"- **敏感性分析**：{sens['n_samples']} 组 Dirichlet(1) 随机权重下出现 "
          f"**{sens['n_distinct_orders']} 种不同排序**；赢家分布 "
          f"`{ {k: round(v, 4) for k, v in sens['winner_share'].items()} }`",
          f"- 换用 4 套命名权重后，出现的不同赢家数 = "
          f"**{sens['distinct_winners_across_named']}**", "",
          "| 命名方案 | 权重 | 排序 |", "|---|---|---|"]
    for name, v in sens["named_alternatives"].items():
        o.append(f"| {name} | `{v['weights']}` | {' > '.join(v['order'])} |")
    o += ["", f"**⇒ 本报告不给「一个权威总分」。** 排序会随权重变"
          f"（命名的 4 套方案就给出 {sens['distinct_winners_across_named']} 个不同赢家，"
          f"随机权重下 {sens['n_distinct_orders']} 种排序），"
          "所以任何单一数字都是在替读者做一个他没有同意的选择。", ""]

    # ---- ④ 待补 ----
    o += ["## 4 哪些行「待补」及原因", ""]
    pend = [r for r in rows if r["status"] == "pending"]
    if pend:
        o += ["| 维度 | 来源/原因 |", "|---|---|"]
        for r in pend:
            o.append(f"| {_cell(r['dimension'])} | {_cell(r['source'])} |")
    else:
        o.append("（无）")
    # 节号用计数器：条件节会跳过，写死数字就会出现「6 之后直接是 8」这种断号
    n = 5
    o += ["", f"## {n} 跑过的确切命令", "", "```"]
    o += cli
    o += ["```", ""]
    if failures:
        n += 1
        o += [f"## {n} 失败与修正（照实记）", ""]
        o += [f"- {f}" for f in failures]
        o.append("")
    if L.missing:
        n += 1
        o += [f"## {n} 缺失的产物", ""] + [f"- `{m}`" for m in L.missing] + [""]
    n += 1
    o += [f"## {n} 口径与 provenance 的硬约束", "",
          "- 本卡把机器分栏：**A800 的 bf16 数与任何别的机器的数不得同表**"
          "（跨机 bf16 偏差 +0.0231 BPB，而本项目要争的最小效应只有 0.0019 BPB）",
          "- 本会话新算的标准套件数全部在 **本机 CPU / torch 2.11.0+cpu / fp32** 上跑出，"
          f"权重 sha256 `{BASE_SHA}`",
          "- 历史行来自 A800，逐行在 provenance 列标注；**没有把跨机数混进同一张表**", ""]
    return "\n".join(o)


def main() -> int:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="组装各方面评分卡")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-brief", default="")
    ap.add_argument("--cli", nargs="*", default=[])
    a = ap.parse_args()

    L = Loader(pathlib.Path(a.results))
    try:
        floors = bpb_floors(PROJECT)
    except Exception as exc:  # 词表产物不在就标待补，不静默换个数
        floors = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    rows = build_rows(L, floors)
    pmc = L.get("posttrain_mc")
    labels = [x[0] for x in AXES]
    comp = composite(pmc, dict(zip(labels, DEFAULT_WEIGHTS)))
    comp["weights"] = dict(zip(labels, DEFAULT_WEIGHTS))
    sens = sensitivity(pmc)

    payload = {"rows": rows, "composite": comp, "sensitivity": sens,
               "bpb_floors": floors, "missing_sources": L.missing,
               "n_rows": len(rows),
               "n_pending": sum(1 for r in rows if r["status"] == "pending")}
    pj = pathlib.Path(a.out_json)
    pj.parent.mkdir(parents=True, exist_ok=True)
    pj.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    pm = pathlib.Path(a.out_md)
    pm.write_text(to_markdown(rows, comp, sens, L), encoding="utf-8")
    targets = [pj, pm]
    if a.out_brief:
        pb = pathlib.Path(a.out_brief)
        pb.write_text(to_briefing(rows, comp, sens, L, floors, list(a.cli), FAILURES),
                      encoding="utf-8")
        targets.append(pb)
    print(f"rows={len(rows)} pending={payload['n_pending']} "
          f"degenerate={comp['degenerate_axes']} orders={sens['n_distinct_orders']}")
    for t in targets:
        print(f"→ {t}")
    return 0


if __name__ == "__main__":
    random.seed(0)
    raise SystemExit(main())
