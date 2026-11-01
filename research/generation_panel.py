"""L 档生成侧面板 —— 把「生成质量」做成一根能进论文的标尺。

为什么需要它
------------
论文的判决指标是 BPB，而 L 档的 BPB 在 5 seed 下 **15 对一对都分不开**（末点 0/15）。
如果生成侧也只是"再测几个数"，那它不构成第二根轴。
本模块要回答的是一个**可反驳**的问题：

    **BPB 分不开的那几对，生成侧能不能分开？而生成侧的排序和 BPB 一致吗？**

⚠️ 三条纪律，缺一条结论就不成立
-------------------------------
1. **等 token 预算**（``N_TOKENS``），与 `research/qualitative.py` 的等算力协议一致。
   但等 token ≠ 等文本：``byte`` 1 token = 1 字节，``bpe-32000`` 1 token ≈ 4 字节。
   所以每个长度敏感的量都同时给**原始口径**与**等字节口径**（``@b192``，
   192 B = ``byte`` 臂在 192 token 下写出的字节数）。
2. **防「指标涨了其实只是变长了」**：报每个指标与 ``n_chars`` 的秩相关，
   并给出它在等字节口径下的排序；排序翻了多少位由代码算出来。
   项目已经栽过九次"指标在骗人"，其中一次就是长度天然对粗粒度有利。
3. **两种解码模式都跑**：采样（主力）与贪心。贪心是暴露**退化循环**的探针 ——
   实测 ``bpe-32000`` 贪心会掉进 ``《》、`` 的纯标点循环。
   循环轴**单列**，并且同时给 token 空间读数（``tok_cycle_tokens``）——
   字符空间里「粗粒度臂循环更长」天然被 ``bytes_per_token`` 放缩，不能直接当证据。

提示词
------
与 `research/qualitative.py` 同源：取自探针套件的**验证集真实片段**
（``build_probe_sets``，6 组 × 20 段 × 96 字，与 §6 判决依据是同一批构造）。
⚠️ 它不是手写的句子，也不含任何模型可能"背下来"的常识问答 —— 那类提示词单独放在
``KEY_PROMPTS`` 里，**只作展示、不进任何统计**。

用法::

    python -m research.generation_panel prompts                  # 构造并缓存 120 条提示词（约 6 分钟）
    python -m research.generation_panel run --workers 12 --threads 1
    python -m research.generation_panel report                   # 汇总 + 渲染报告
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import torch  # noqa: E402

from console_utf8 import enable_utf8_output  # noqa: E402
from research.aggregate import spearman  # noqa: E402
from research.gen_metrics import (  # noqa: E402
    EQ_KEYS,
    REPLACEMENT,
    equal_bytes_metrics,
    jaccard3,
    payload_metrics_at,
    pooled_summary,
)
from research.jsonl import append_jsonl, describe_bad, dumps_json, read_jsonl  # noqa: E402
from research.pilot_analysis import (  # noqa: E402
    _t_crit,
    granularity,
    load_groups,
    pairwise_significance,
    welch,
)
from research.qualitative import (  # noqa: E402
    PROMPT_GROUPS,
    _checkpoint_meta,
    resolve_checkpoint,
)
from research.sample import decode_loop, load_checkpoint, resolve_tokenizer  # noqa: E402

RESULTS = HERE / "results"
PROMPTS_FILE = RESULTS / "pilot-l-gen-prompts.json"
SAMPLES_FILE = RESULTS / "pilot-l-generation.jsonl"
AGG_FILE = RESULTS / "pilot-l-generation.json"
MD_FILE = RESULTS / "pilot-l-generation.md"
RESULTS_L = RESULTS / "pilot-l.jsonl"
#: ⚠️ L 档种子加固后的两个臂，合起来才是论文正文口径（n=5）。只读 `pilot-l` 是加固前的 3 seed。
L_ARMS = ("pilot-l", "pilot-l-s2")

#: 生成协议。⚠️ 与 `research/qualitative.py` 的口径**不同**：预算固定 96 token，
#: 且 top-p / 重复惩罚都打开 —— 那两项是治退化循环的，缺了会把 bpe 的循环读成"长"。
#: 96 是**实测后定的**：本地 CPU 单进程 1 线程约 171 ms/token，但解码循环是
#: 内存带宽受限的（12 进程并发时退化到 ~790 ms/token），16 进程 × 1 线程聚合吞吐
#: 实测只有 ~11–15 token/s；128 token × 72 条要约 3 小时，故砍到 96 × 48。
N_TOKENS = 96
TEMPERATURE = 0.8
TOP_K = 200
TOP_P = 0.95
REPEAT_PENALTY = 1.15
SEED = 0
MODES = ("sample", "greedy")

#: 等字节口径的预算 = ``N_TOKENS`` 字节。理由：``byte`` 臂 1 token = 1 字节，
#: 所以「和它一样多的材料」就是 N_TOKENS 个字节。这一口径把粗粒度臂在**等 token
#: 预算**下多拿到的文本收走 —— 生成侧对「扣掉字节密度假象」的直接对应物。
#: ⚠️ `gen_metrics` 里那个同名常量只有 192 这个通用默认值，这里**必须**跟着
#: N_TOKENS 走：否则 ``byte`` 臂写 128 字节时截断不动、其它臂被砍，校正的不是同一件事。
EQ_BYTES = N_TOKENS

#: 提示词几何：与 qualitative.py 的 PROMPT_CHARS 一致；段数放大到 20/组，n=120。
PROMPT_CHARS = 96
PER_GROUP = 20

#: ⚠️ 记忆敏感提示词 —— **只作展示，不进任何统计**。它们可能来自预训练记忆，
#: 因此不能用来说明"模型质量"；列在这里是为了复现那条 `中国的首都是 → 北京。` 的观察。
KEY_PROMPTS = ("中国的首都是", "清华大学计算机系", "水的化学式是",
               "第二次世界大战结束于", "李白是唐代著名的", "爱因斯坦")

#: 主排序轴。长度类与等字节类成对出现 —— 这是"防指标涨了其实只是变长了"的形式化。
#: 三元组 = (指标键, 是否越低越好, 中文说明)。等字节轴的键名随 EQ_BYTES 变。
RANK_AXES = (
    ("n_chars", False, "有效字数（去 U+FFFD）"),
    ("n_cjk", False, "汉字数"),
    (f"n_cjk@b{EQ_BYTES}", False, "等字节口径汉字数"),
    ("n_chars_eff", False, "再去掉末尾重复块后的字数"),
    ("rep3", True, "3-gram 重复率"),
    ("punct_cycle_frac", True, "标点循环占输出比例（尺度无关）"),
    (f"punct_cycle_chars@b{EQ_BYTES}", True, "等字节口径标点循环字符数"),
    ("tok_cycle_tokens", True, "token 空间最长循环（粒度无关）"),
    (f"end_density@b{EQ_BYTES}", False, "句末标点密度（等字节）"),
    ("punct_per_cjk", True, "标点/汉字比"),
    ("jaccard3_mean", True, "跨提示词雷同度"),
)


# ---------------------------------------------------------------------------
# 1. 提示词：从探针套件取验证集真实片段
# ---------------------------------------------------------------------------
def build_prompts(corpus: pathlib.Path, *, per_group: int = PER_GROUP,
                  cache: pathlib.Path = PROMPTS_FILE) -> dict:
    """构造 ``{组名: [片段, ...]}`` 并落盘缓存。缓存命中时直接返回。

    ⚠️ 与 `qualitative._prompts_from_probe_suite` 用的是**同一个** ``build_probe_sets``
    调用（window=512、n_per_group=32），只是每组多切几段：那边每变体只出 2 段用于
    展示，这边要 20 段才够做 n=120 的检验。代价是一趟完整 bigram PMI（330M 字上约 6 分钟），
    所以结果必须缓存 —— 缓存键含语料版本与探针参数，换语料会自动失效。
    """
    if cache.is_file():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass      # 缓存坏了就当没有，重新构造

    from research.compositional import build_probe_sets
    from research.runner import _read_split_text

    val_text = _read_split_text(corpus, "val")
    train_text = _read_split_text(corpus, "train")
    suite = build_probe_sets(val_text, train_text, window=512, n_per_group=32)
    prompts: dict[str, list[str]] = {}
    for g in PROMPT_GROUPS:
        s = suite.sets.get(g)
        if s is None:
            continue
        picked = []
        for k in range(per_group):
            start = (k * len(s.text)) // per_group
            chunk = s.text[start:start + PROMPT_CHARS]
            if len(chunk) >= PROMPT_CHARS // 2:
                picked.append(chunk)
        if len(picked) >= per_group // 2:
            prompts[g] = picked
    out = {
        "corpus": str(corpus),
        "groups": list(prompts),
        "per_group": per_group,
        "prompt_chars": PROMPT_CHARS,
        "window": 512,
        "n_per_group_probe": 32,
        "prompts": prompts,
        "generator": "research.compositional.build_probe_sets（与 qualitative.py 同源）",
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(dumps_json(out, indent=1), encoding="utf-8")
    return out


def prompt_list(doc: dict, per_group: int | None = None) -> list[dict]:
    """把提示词文档展平成 ``[{"prompt_id", "group", "text"}, ...]``，顺序固定。

    ⚠️ ``per_group`` 是**每组取几条**，不是总数。按总数截断会让组失衡
    （``prompts[:72]`` 会取满前三组、第四组取一半），而组间对比正是这批提示词的用途。
    按每组截断还让分批跑是**可加**的：先 ``--limit 12`` 再 ``--limit 20``
    只会补上每组的第 12–19 条，已跑过的 prompt_id 幂等跳过。
    """
    out = []
    for g in doc["groups"]:
        items = doc["prompts"][g]
        if per_group is not None:
            items = items[:per_group]
        for i, t in enumerate(items):
            out.append({"prompt_id": f"{g}#{i}", "group": g, "text": t})
    return out


# ---------------------------------------------------------------------------
# 2. 生成（可在多进程里跑）
# ---------------------------------------------------------------------------
def _decode_new(bundle, new_ids: list[int]) -> tuple[str, bool]:
    """token id → 文本。

    ⚠️ 这几行**镜像** `research.sample.generate_text` 的解码分支。之所以不复用它：
    那边返回的 dict 不含 token id，而 ``tok_cycle_tokens``（粒度无关的循环读数）
    必须看 id 序列。改 `sample.py` 去加一个返回值会与正在收口的另一个改动撞车，
    所以在这里复制 6 行，并用 `verify_decode_matches()` 逐变体比对过两者一致。
    """
    if getattr(bundle, "family", "") == "byte":
        text = bytes((t - 1) for t in new_ids).decode("utf-8", errors="replace")
        return text, REPLACEMENT in text
    return bundle.decode(new_ids), False


def verify_decode_matches(ckpt: pathlib.Path, prompt: str, n: int = 8) -> bool:
    """自检：本模块的解码与 `sample.generate_text` 在同一个 checkpoint 上逐位相同。"""
    from research.sample import generate_text
    model, meta = load_checkpoint(ckpt, "cpu")
    bundle = resolve_tokenizer(meta)
    ids = bundle.encode(prompt)
    # ⚠️ `decode_loop` 本身**不设种子**（`generate_text` 在调它之前做 manual_seed）。
    #    漏掉这一行，每条样本的随机流就取决于进程内此前的调用历史 —— 复现不了，
    #    而且失败方式是"数字略有不同"，不会报错。
    torch.manual_seed(SEED)
    with torch.no_grad():
        new = decode_loop(model, ids, n, temperature=TEMPERATURE, top_k=TOP_K,
                          top_p=TOP_P, repeat_penalty=REPEAT_PENALTY, greedy=False,
                          device="cpu")
    mine, _ = _decode_new(bundle, new)
    theirs = generate_text(model, bundle, prompt, n, temperature=TEMPERATURE,
                           top_k=TOP_K, top_p=TOP_P, repeat_penalty=REPEAT_PENALTY,
                           greedy=False, seed=SEED)["text"]
    return mine == theirs


def _run_chunk(task: dict) -> list[dict]:
    """一个 ``(变体, 模式, 提示词区间, 面板)`` 的全部生成。**必须是模块级函数**（要 pickle）。"""
    torch.set_num_threads(int(task["threads"]))
    model, meta = load_checkpoint(pathlib.Path(task["ckpt"]))
    bundle = resolve_tokenizer(meta)
    block = int(model.config.block_size)
    greedy = task["mode"] == "greedy"
    max_new = int(task["n_tokens"])
    rows = []
    for item in task["prompts"]:
        ids = bundle.encode(item["text"])
        cap = min(max_new, max(1, block - len(ids)))
        t0 = time.time()
        # ⚠️ 每条样本前都显式设种子：漏掉的话随机流取决于进程内先前调用的历史，
        #    复现不了，而失败方式是"数字略有不同"—— 不会报错。
        torch.manual_seed(SEED)
        with torch.no_grad():
            new = decode_loop(model, ids, cap, temperature=TEMPERATURE, top_k=TOP_K,
                              top_p=TOP_P, repeat_penalty=REPEAT_PENALTY,
                              greedy=greedy, device="cpu")
        text, truncated = _decode_new(bundle, new)
        if not new or not text:
            raise RuntimeError(f"生成结果为空（{task['variant']}/{item['prompt_id']}）—— "
                               f"空输出必须当错误处理，不能静默写进报告")
        rows.append({
            "panel": task["panel"],
            "variant": task["variant"], "mode": task["mode"],
            "prompt_id": item["prompt_id"], "group": item["group"],
            "prompt": item["text"], "prompt_tokens": len(ids), "cap": cap,
            "sample_seed": SEED, "text": text, "gen_tokens": len(new),
            "truncated": truncated, "gen_s": round(time.time() - t0, 2),
            "family": bundle.family,
            "metrics": payload_metrics_at(text, new, n_tokens=len(new), greedy=greedy),
            "eq": equal_bytes_metrics(text, eq_bytes=int(task.get("eq_bytes", EQ_BYTES))),
        })
    return rows


def _tasks(variants: list[str], ckpts: dict, prompts: list[dict], *, panel: str,
           n_tokens: int, threads: int, parts: int) -> list[dict]:
    """切成 ``变体数 × 模式数 × parts`` 个任务 —— parts>1 只为让多进程负载更平。"""
    size = max(1, math.ceil(len(prompts) / parts))
    out = []
    for v in variants:
        for mode in MODES:
            for p in range(parts):
                chunk = prompts[p * size:(p + 1) * size]
                if not chunk:
                    continue
                out.append({"variant": v, "mode": mode, "ckpt": str(ckpts[v]),
                            "prompts": chunk, "n_tokens": n_tokens,
                            "eq_bytes": EQ_BYTES, "threads": threads, "panel": panel})
    return out


def run_panel(corpus: pathlib.Path, *, workers: int = 12, threads: int = 1,
              parts: int = 2, limit: int | None = None,
              prompts_doc: dict | None = None) -> dict:
    """跑完整个面板并把逐条结果追加到 ``SAMPLES_FILE``（幂等：已有的跳过）。"""
    doc = prompts_doc or build_prompts(corpus)
    prompts = prompt_list(doc, per_group=limit)

    rows, report = read_jsonl(RESULTS_L, require=("variant", "val_bpb"))
    describe_bad(report)
    meta_by_variant = _checkpoint_meta(rows)
    ckpts = {}
    for v, row in sorted(meta_by_variant.items()):
        p = resolve_checkpoint(row["checkpoint"])
        if p is None:
            raise FileNotFoundError(f"{v} 的 checkpoint 找不到：{row['checkpoint']}")
        ckpts[v] = p
    variants = sorted(ckpts)

    done = set()
    old, _ = read_jsonl(SAMPLES_FILE, require=("variant", "mode", "prompt_id"))
    for r in old:
        done.add((r.get("panel", "val"), r["variant"], r["mode"], r["prompt_id"]))
    if done:
        print(f"已有 {len(done)} 条，跳过已完成的")

    key_items = [{"prompt_id": f"key#{i}", "group": "key", "text": t}
                 for i, t in enumerate(KEY_PROMPTS)]
    plan = [("val", prompts, N_TOKENS, parts), ("key", key_items, 64, 1)]
    tasks = []
    for panel, items, n_tok, nparts in plan:
        for t in _tasks(variants, ckpts, items, panel=panel, n_tokens=n_tok,
                        threads=threads, parts=nparts):
            rest = [p for p in t["prompts"]
                    if (panel, t["variant"], t["mode"], p["prompt_id"]) not in done]
            if rest:
                t["prompts"] = rest
                tasks.append(t)
    print(f"变体 {len(variants)}：{', '.join(variants)}")
    print(f"提示词 {len(prompts)} 条（val 面板）+ {len(key_items)} 条（key 面板）"
          f"× {len(MODES)} 模式 × {len(variants)} 变体；"
          f"{len(tasks)} 任务，{workers} 进程 × {threads} 线程，"
          f"{N_TOKENS} token/条")

    t0 = time.time()
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for rows_done in ex.map(_run_chunk, tasks):
            for r in rows_done:
                append_jsonl(SAMPLES_FILE, r)
                n += 1
            print(f"  +{len(rows_done)}（本次累计 {n}），{time.time() - t0:.0f}s", flush=True)
    return {"n_new": n, "seconds": round(time.time() - t0, 1),
            "checkpoints": {v: str(p) for v, p in ckpts.items()}}


# ---------------------------------------------------------------------------
# 3. 统计：t 分布尾概率（不引 scipy）+ 仓库既有的三态判据
# ---------------------------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """正则化不完全 Beta 的连分式（Lentz 法）。数值手册的标准实现。"""
    tiny, eps, maxit = 1e-300, 3e-16, 300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """正则化不完全 Beta ``I_x(a, b)``。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """Student-t 双侧 p 值。``t`` 为绝对值，``df`` ≤ 0 或非有限时返回 ``nan``。"""
    if not (df > 0) or t != t:
        return float("nan")
    if math.isinf(t):
        return 0.0
    return _betai(0.5 * df, 0.5, df / (df + t * t))


def _welch_df(a: list[float], b: list[float]) -> float:
    """Welch–Satterthwaite 自由度（t 由仓库的 ``welch`` 给，这里只补 df 算 p 值）。"""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    den = va * va / (len(a) - 1) + vb * vb / (len(b) - 1)
    return (va + vb) ** 2 / den if den > 0 else float("inf")


def _const(xs: list[float]) -> bool:
    """该组是否为常量（不可估方差）。样本 <2 也算 —— 都无从估计。"""
    return len(xs) < 2 or st.variance(xs) == 0.0


def tri_state_pairs(vals: dict[str, list[float]]) -> dict:
    """按仓库既有口径做全部两两比较：``|t| ≥ 3.0`` 三态，另附 Bonferroni 判据。

    ⚠️ 复用 `research.pilot_analysis.pairwise_significance` —— 阈值与三态语义都**不自造**。
    这里只额外做三件事：(1) 逐键剔除 ``nan``（未定义的样本，如 ``n_end=0`` 时的平均句长），
    把实际进入检验的样本数报出来；(2) 用 Welch–Satterthwaite df 算 p 值，
    以便按 `notes_probe_eval` 的做法报 Bonferroni（α = 0.05 / 对数）；
    (3) **拦住退化对比** —— 见 ``degenerate``。

    ⚠️ 第 (3) 条是必须的。``welch`` 在 ``se == 0`` 时直接返回 ``t = inf``，
    于是「两组全是同一个常量」会被判成**可分**（``inf >= 3.0``）。
    实测踩到：``punct_cycle_frac`` 在验证集片段上**恒为 0**，那一轴会报 15/15 可分 ——
    而它其实一个字节的信息都没有。这与 `pairwise_significance` 里那条
    「NaN ≥ 3.0 为假 ⇒ 把无法判定伪装成已判定」的注释要防的是同一类错误，
    所以在这里显式降级为「无法判定」，并单独计数。
    """
    groups = {v: [x for x in xs if x == x] for v, xs in vals.items()}
    groups = {v: xs for v, xs in groups.items() if xs}
    n_pairs = max(1, len(groups) * (len(groups) - 1) // 2)
    alpha = 0.05 / n_pairs
    # pairwise_significance 收的是「行字典 + 键名」，所以把标量包一层 —— 口径不变。
    rows = pairwise_significance({v: [{"v": x} for x in xs] for v, xs in groups.items()},
                                 key="v")
    out_rows = []
    n_degen = n_zerovar = 0
    for r in rows:
        a, b = groups[r["a"]], groups[r["b"]]
        df = _welch_df(a, b)
        degen = (r["delta"] == 0.0 and _const(a) and _const(b))
        zerovar = _const(a) or _const(b)
        n_degen += int(degen)
        n_zerovar += int(zerovar and not degen)
        decidable = False if degen else r["decidable"]
        p = t_two_sided_p(r["t"], df) if decidable else float("nan")
        out_rows.append({**{k: r[k] for k in ("a", "b", "t", "delta", "n_a", "n_b")},
                         "df": df, "p": p, "degenerate": degen, "zero_var": zerovar,
                         "decidable": decidable,
                         "significant": None if degen else r["significant"],
                         "bonferroni": (p < alpha) if p == p else None})
    sep3 = sum(1 for r in out_rows if r["significant"] is True)
    sepb = sum(1 for r in out_rows if r["bonferroni"] is True)
    return {"n_pairs": n_pairs, "alpha_bonferroni": alpha, "t_crit": 3.0,
            "n_sep_t3": sep3, "n_sep_bonferroni": sepb,
            "n_degenerate": n_degen, "n_zero_var": n_zerovar,
            "n_undecidable": sum(1 for r in out_rows if not r["decidable"]),
            "n_used": {v: len(xs) for v, xs in groups.items()},
            "rows": out_rows}


def paired_by_prompt(a: list[float], b: list[float]) -> dict:
    """**逐提示词配对**的 t 检验（同一提示词、两个变体）。

    ⚠️ 配对的是**提示词难度**，不是解码随机流：两个变体各自用自己的分布采样，
    随机性并不共享。所以这个检验比 Welch 更省方差，但它度量的是
    「同一上下文下两个变体的条件均值差」，不能读成「同一次抽样的差」。

    ⚠️ 差值的标准差为 0 时（两组在每条提示词上都完全相同）``t`` 是 ``inf``，
    会把「逐条一模一样」判成**可分**。与 `tri_state_pairs` 的退化分支同源，
    所以同样降级为「无法判定」，并回报 ``degenerate``。
    """
    d = [x - y for x, y in zip(a, b) if x == x and y == y]
    n = len(d)
    crit = _t_crit(max(1, n - 1))
    if n < 2:
        return {"n": n, "mean": float("nan"), "t": float("nan"), "p": float("nan"),
                "t_crit": crit, "separated": None, "degenerate": True}
    m, sd = st.fmean(d), st.stdev(d)
    if sd == 0.0:
        return {"n": n, "mean": m, "sd": 0.0, "t": float("nan"), "p": float("nan"),
                "t_crit": crit, "separated": None, "degenerate": True}
    sem = sd / math.sqrt(n)
    t = abs(m) / sem
    return {"n": n, "mean": m, "sd": sd, "t": t, "t_crit": crit,
            "p": t_two_sided_p(t, n - 1), "separated": t >= crit, "degenerate": False}


def _rank(values: dict[str, float], lower_better: bool) -> list[str]:
    return sorted(values, key=lambda v: (values[v], v), reverse=not lower_better)


def _vs(values: dict[str, float], order: list[str]) -> list[float]:
    return [values[v] for v in order]


def compare_rankings(gen: dict[str, float], bpb: dict[str, float]) -> dict:
    """生成侧排序 vs BPB 排序：秩相关 + **具体翻了哪些对、差多少**。"""
    names = sorted(gen)
    rho = spearman(_vs(gen, names), _vs(bpb, names))
    flips = []
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            dg, db = gen[x] - gen[y], bpb[x] - bpb[y]
            if dg * db < 0:
                flips.append({"a": x, "b": y, "gen_delta": dg, "bpb_delta": db})
    order_g = _rank(gen, lower_better=False)
    order_b = _rank(bpb, lower_better=False)
    return {"rho": rho, "n_pair_flips": len(flips), "flips": flips,
            "order_gen": order_g, "order_bpb": order_b,
            "exact_order_match": order_g == order_b,
            "top1_gen": order_g[0], "top1_bpb": order_b[0]}


# ---------------------------------------------------------------------------
# 4. 汇总
# ---------------------------------------------------------------------------
def flat(row: dict) -> dict:
    """一条样本 → 扁平度量字典（字符轴 + 等字节轴 + 多样性）。"""
    return {**row["metrics"], **row["eq"],
            "jaccard3_mean": row.get("jaccard3_mean", float("nan"))}


def bpb_reference() -> dict:
    """BPB 侧的四种口径 —— ⚠️ **必须写清比的哪一个**。

    末点 ``val_bpb`` 与 ``best_val_bpb`` 在 L 档差异极大：5 seed 下 σ 最多差 **4.94 倍**、
    可分对数 **0/15 vs 1/15**（n=3 时的 12.4 倍 / 3 vs 5 都作废，见论文 §7.4）。
    四种全部列出：三种按**论文正文口径**（`pilot-l` + `pilot-l-s2`，n=5）的均值，
    一种只取 **seed 0**（生成侧只有 seed 0 的权重，这一种才是与生成侧**同一批模型**的对照）。

    ⚠️ **加固前的 3-seed 均值仍一并算出**（`mean_3seed`），但只用于「换臂之后排序哪一位
    变了」的逐位对照 —— 同一份产物里不许拿它当正文口径（那正是本仓库反复栽的那类错）。
    """
    rows, report = read_jsonl(RESULTS_L, require=("variant", "val_bpb"))
    describe_bad(report)
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(r["variant"]), []).append(r)
    merged: dict[str, list[dict]] = {}
    for name in L_ARMS:
        for v, rs in load_groups(RESULTS / f"{name}.jsonl").items():
            merged.setdefault(v, []).extend(rs)
    out = {"n_seeds": {v: len(rs) for v, rs in merged.items()},
           "n_seeds_3seed": {v: len(rs) for v, rs in groups.items()}, "keys": {}}
    out["arm_tag"] = f"{max(out['n_seeds'].values())}seed"
    for key in ("val_bpb", "best_val_bpb"):
        seed0, allseed, three = {}, {}, {}
        for v, rs in groups.items():
            s0 = [float(r[key]) for r in rs if r.get("checkpoint")]
            seed0[v] = st.fmean(s0) if s0 else float("nan")
            three[v] = st.fmean(float(r[key]) for r in rs)
        for v, rs in merged.items():
            allseed[v] = st.fmean(float(r[key]) for r in rs)
        out["keys"][key] = {
            "mean_all_seeds": allseed,
            "mean_seed0": seed0,
            "mean_3seed": three,
            "order_all_seeds": _order_of(allseed),
            "order_seed0": _order_of(seed0),
            "order_3seed": _order_of(three),
            "order_diff": _order_diff(_order_of(three), _order_of(allseed)),
        }
    out["granularity_bytes_per_token"] = granularity(merged)
    two_keys = RESULTS / "pilot-l-two-keys.json"
    if two_keys.is_file():
        d = json.loads(two_keys.read_text(encoding="utf-8"))
        out["tied_pairs"] = {
            k: [f"{p['a']}|{p['b']}" for p in v["pairs"] if not p["significant"]]
            for k, v in d["pairs"].items()
        }
        out["separable_pairs"] = {
            k: [f"{p['a']}|{p['b']}" for p in v["pairs"] if p["significant"]]
            for k, v in d["pairs"].items()
        }
    return out


#: 逐轴表里额外展示（但不作为排序轴）的度量。
EXTRA_KEYS = ("n_bytes", "bytes_per_token", "chars_per_token", "n_cjk", "n_repl",
              "n_chars_raw", "tail_removed", "lrs_chars", "rep2", "rep4",
              "tok_rep_rate", "punct_cycle_reps", "punct_run_chars", "space_run_chars",
              "mean_sent_chars", "cjk_ratio", "cycle_chars", "n_end")


def l_bpb_baseline() -> dict:
    """L 档 BPB 侧的对照基线 —— 现读 `pilot-l-two-keys.json`，读不到就抛错。

    ⚠️ 这里原来手写着「末点 3/15、加窗口项 2/15、`best_val_bpb` 5/15」（都是 n=3 的值）。
    加固到 5 seed 后末点是 **0/15**、best 是 **1/15**，而本模块每渲染一次就把旧数再印一遍 ——
    下游（`research.scorecard`）还会**逐字引用**它。所以改成现读、连臂一起写；
    **拿不到就中止，不许退化成默认值。**
    """
    p = RESULTS / "pilot-l-two-keys.json"
    if not p.is_file():
        raise ValueError(f"缺少 {p.name}：BPB 对照基线无从现读，拒绝用默认值")
    d = json.loads(p.read_text(encoding="utf-8"))
    out: dict = {}
    for key in ("val_bpb", "best_val_bpb"):
        blk = (d.get("pairs_bonferroni") or {}).get(key) or {}
        if "n_sep_t3" not in blk:
            raise ValueError(f"{p.name} 缺 pairs_bonferroni.{key}.n_sep_t3")
        out[key] = {"n_sep_t3": int(blk["n_sep_t3"]),
                    "n_sep_bonferroni": int(blk["n_sep_bonferroni"]),
                    "n_pairs": int(blk["n_pairs"])}
    w = d.get("window") or {}
    wins = [r for r in (w.get("rows") or []) if r.get("available")]
    if "n_seed_only" not in w or not wins:
        raise ValueError(f"{p.name} 缺 window.n_seed_only / window.rows —— 拒绝手写窗口项")
    out["window"] = {"n_with_window": int(w["n_with_window"]),
                     "arm_n": max(int(r["n_a"]) for r in wins)}
    out["n_arm"] = max(int(v["n"]) for v in (d.get("moments", {}).get("val_bpb") or {}).values())
    return out


def _order_of(means: dict) -> list[str]:
    """按均值升序（BPB 越小越好）—— 排序只在这一处定义，免得两处口径漂移。"""
    return sorted(means, key=lambda v: means[v])


def _order_diff(order_a: list[str], order_b: list[str]) -> list[dict]:
    """两个排序**逐位**比较：哪位换了、换成谁。换臂（n=3 → n=5）时用它把差异说出来。"""
    return [{"pos": i + 1, "a": a, "b": b, "changed": a != b}
            for i, (a, b) in enumerate(zip(order_a, order_b))]


def baseline_sentence() -> str:
    """「对照：…」那一句 —— 两处渲染共用，免得同一句话有两个副本各自漂移。"""
    b = l_bpb_baseline()
    v, bb = b["val_bpb"], b["best_val_bpb"]
    return (f"对照（现读 `pilot-l-two-keys.json`）：同一批权重上 **BPB 末点 "
            f"{v['n_sep_t3']}/{v['n_pairs']}**（n={b['n_arm']}，Bonferroni "
            f"{v['n_sep_bonferroni']}/{v['n_pairs']}）、`best_val_bpb` "
            f"{bb['n_sep_t3']}/{bb['n_pairs']}；⚠️「加窗口项 → "
            f"{b['window']['n_with_window']}/{v['n_pairs']}」只在 **"
            f"{b['window']['arm_n']}-seed 臂**上成立（该修正只有 seed-0 的 6 个 checkpoint），"
            f"n={b['n_arm']} 的对应值**缺失、不是 0**。")


def analyse(*, machine: dict, protocol: dict | None = None) -> dict:
    """读逐条样本 → 全部汇总量（矩、三态配对检验、逐提示词配对、排序对照、假象检查）。"""
    rows, report = read_jsonl(SAMPLES_FILE, require=("variant", "mode", "prompt_id", "panel"))
    describe_bad(report)
    val = [r for r in rows if r.get("panel") == "val"]
    key_rows = [r for r in rows if r.get("panel") == "key"]
    if not val:
        raise RuntimeError(f"{SAMPLES_FILE} 里没有 val 面板的样本，先跑 `run`")

    # 多样性：逐条给出「与同变体同模式其余输出的平均 Jaccard」，于是它也有 n=样本数 的分布
    div_pooled = {}
    for v in sorted({r["variant"] for r in val}):
        for mode in MODES:
            grp = sorted([r for r in val if r["variant"] == v and r["mode"] == mode],
                         key=lambda r: r["prompt_id"])
            if not grp:
                continue
            for r, j in zip(grp, jaccard3([r["text"] for r in grp])):
                r["jaccard3_mean"] = j
            div_pooled[f"{v}|{mode}"] = pooled_summary([r["text"] for r in grp])

    flatted = {id(r): flat(r) for r in val}
    modes = [m for m in MODES if any(r["mode"] == m for r in val)]
    variants = sorted({r["variant"] for r in val})

    def values(mode: str, key: str) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {v: [] for v in variants}
        for r in val:
            if r["mode"] == mode:
                out[r["variant"]].append(float(flatted[id(r)].get(key, float("nan"))))
        return out

    # 等字节口径的键名随 EQ_BYTES 变，所以矩表要把它们一起算出来（否则下游查不到）
    eq_keys = [f"{k}@b{EQ_BYTES}" for k in EQ_KEYS]
    keys = list(dict.fromkeys([k for k, _, _ in RANK_AXES] + list(EXTRA_KEYS) + eq_keys))
    moments, pairs, paired, rankings = {}, {}, {}, {}
    for mode in modes:
        moments[mode], pairs[mode], paired[mode], rankings[mode] = {}, {}, {}, {}
        for key in keys:
            vals = values(mode, key)
            moments[mode][key] = {}
            for v in variants:
                xs = [x for x in vals[v] if x == x]
                moments[mode][key][v] = {
                    "n": len(xs),
                    "mean": st.fmean(xs) if xs else float("nan"),
                    "sd": st.stdev(xs) if len(xs) > 1 else float("nan"),
                }
            pairs[mode][key] = tri_state_pairs(vals)
            # 逐提示词配对：按 prompt_id 对齐
            by_prompt: dict[str, dict[str, float]] = {}
            for r in val:
                if r["mode"] == mode:
                    by_prompt.setdefault(r["prompt_id"], {})[r["variant"]] = \
                        float(flatted[id(r)].get(key, float("nan")))
            pr = {}
            for i, a in enumerate(variants):
                for b in variants[i + 1:]:
                    xa = [d[a] for d in by_prompt.values() if a in d and b in d]
                    xb = [d[b] for d in by_prompt.values() if a in d and b in d]
                    pr[f"{a}|{b}"] = paired_by_prompt(xa, xb)
            paired[mode][key] = pr
        rankings[mode] = {
            k: {"lower_better": lb, "label": label,
                "means": {v: moments[mode][k][v]["mean"] for v in variants},
                "order": _rank({v: moments[mode][k][v]["mean"] for v in variants}, lb)}
            for k, lb, label in RANK_AXES}

    bpb = bpb_reference()
    arm = bpb["arm_tag"]
    bpb_axes = {}
    for key in ("val_bpb", "best_val_bpb"):
        for which in ("mean_all_seeds", "mean_seed0"):
            if any(bpb["keys"][key][which].get(v) == bpb["keys"][key][which].get(v)
                   for v in variants):
                tag = f"{key}·{arm if which == 'mean_all_seeds' else 'seed0'}"
                bpb_axes[tag] = {v: bpb["keys"][key][which][v] for v in variants}

    # 排序对照：把每个轴换成「质量分」（越大越好），BPB 取负
    rank_vs_bpb = {}
    for mode in modes:
        rank_vs_bpb[mode] = {}
        for k, lb, _ in RANK_AXES:
            gen_q = {v: rankings[mode][k]["means"][v] * (-1.0 if lb else 1.0)
                     for v in variants}
            rank_vs_bpb[mode][k] = {
                tag: compare_rankings(gen_q, {v: -vals[v] for v in vals})
                for tag, vals in bpb_axes.items()}

    # 防假象：每个轴的逐样本值与 n_chars 的秩相关；以及等字节口径下的排序翻转数
    agg_keys = set(keys)
    artifact = {}
    for mode in modes:
        artifact[mode] = {}
        lens = [float(flatted[id(r)]["n_chars"]) for r in val if r["mode"] == mode]
        for k, lb, _ in RANK_AXES:
            xs = [float(flatted[id(r)].get(k, float("nan")))
                  for r in val if r["mode"] == mode]
            ok = [(x, y) for x, y in zip(xs, lens) if x == x and y == y]
            rho = spearman([x for x, _ in ok], [y for _, y in ok]) if len(ok) > 2 else float("nan")
            eq_key = f"{k}@b{EQ_BYTES}"
            flip = None
            if eq_key in agg_keys:
                fl = compare_rankings(
                    {v: rankings[mode][k]["means"][v] * (-1.0 if lb else 1.0) for v in variants},
                    {v: moments[mode][eq_key][v]["mean"] * (-1.0 if lb else 1.0)
                     for v in variants})
                flip = {"n_pair_flips": fl["n_pair_flips"], "rho": fl["rho"],
                        "order_raw": fl["order_gen"], "order_eq": fl["order_bpb"]}
            artifact[mode][k] = {"rho_with_n_chars": rho, "equal_bytes": flip}

    # 生成侧能不能把 BPB 判为「并列」的那些对分开
    addressed = {}
    tied = bpb.get("tied_pairs", {})
    for mode in modes:
        addressed[mode] = {}
        for k, _, _ in RANK_AXES:
            row = pairs[mode][k]
            sep = {f"{r['a']}|{r['b']}" for r in row["rows"] if r["significant"] is True} | \
                  {f"{r['b']}|{r['a']}" for r in row["rows"] if r["significant"] is True}
            pr = paired[mode][k]
            sep_pr = {k2 for k2, v in pr.items() if v.get("separated") is True}
            sep_pr |= {f"{k2.split('|')[1]}|{k2.split('|')[0]}" for k2 in list(sep_pr)}
            for tag, lst in tied.items():
                addressed[mode].setdefault(k, {})[tag] = {
                    "n_tied": len(lst), "n_sep_welch": len(set(lst) & sep),
                    "n_sep_paired": len(set(lst) & sep_pr),
                    "which_welch": sorted(set(lst) & sep),
                }

    code = {}
    for r in key_rows:
        code.setdefault(f"{r['variant']}|{r['mode']}", []).append(
            {"prompt": r["prompt"], "text": r["text"], "gen_tokens": r["gen_tokens"],
             **{k: r["metrics"][k] for k in ("n_chars", "n_cjk", "punct_cycle_reps",
                                             "cycle_reps", "tok_cycle_reps",
                                             "cjk_ratio", "end_density")}})

    return {
        "machine": machine,
        "protocol": protocol or {},
        "n_samples": {"val": len(val), "key": len(key_rows), "total": len(rows)},
        "bad_lines": [str(b) for b in report.bad],
        "variants": variants,
        "modes": modes,
        "n_prompts_per_variant": {v: sum(1 for r in val if r["variant"] == v and r["mode"] == modes[0])
                                  for v in variants},
        "moments": moments, "pairs": pairs, "paired": paired,
        "rankings": rankings, "rank_vs_bpb": rank_vs_bpb,
        "artifact": artifact, "addressed": addressed,
        "diversity_pooled": div_pooled,
        "bpb": bpb, "key_panel": code,
    }


# ---------------------------------------------------------------------------
# 5. 渲染
# ---------------------------------------------------------------------------
def _f(x, nd=4) -> str:
    return "—" if x is None or x != x else f"{float(x):.{nd}f}"


def _bpb_tags(agg: dict) -> list[str]:
    """BPB 口径标签（顺序固定），供表头与正文共用。"""
    return list(agg["rank_vs_bpb"][agg["modes"][0]][RANK_AXES[0][0]])


def _signed(x, nd=4) -> str:
    return "—" if x is None or x != x else f"{float(x):+.{nd}f}"


def render(agg: dict) -> str:
    """汇总 dict → Markdown。所有数字都由代码算，正文只引用本函数的输出。"""
    modes = agg["modes"]
    variants = agg["variants"]
    L = ["# L 档生成侧面板 —— 生成质量作为**第二根轴**", "",
         "判据全部复用仓库既有口径：`research.pilot_analysis.pairwise_significance`"
         "（三态，`|t| ≥ 3.0`），多重比较按 `notes_probe_eval` 的 Bonferroni"
         f"（α = 0.05 / 对数）。", ""]

    m = agg["machine"]
    p = agg["protocol"]
    L += ["## 0 协议（同一批提示词、同一采样参数、同 seed、单机 CPU）", "",
          f"- 样本：{agg['n_samples']['val']} 条 val 面板 + {agg['n_samples']['key']} 条 key 面板"
          f"（key 面板记忆敏感，**不进任何统计**）",
          f"- 每变体 {agg['n_prompts_per_variant']} 条 × {len(modes)} 种解码模式",
          f"- token 预算 {p.get('n_tokens')}、temperature {p.get('temperature')}、"
          f"top-k {p.get('top_k')}、top-p {p.get('top_p')}、重复惩罚 {p.get('repeat_penalty')}、"
          f"seed {p.get('seed')}",
          f"- 等字节口径：{EQ_BYTES} B（= `byte` 臂在 {p.get('n_tokens')} token 下的字节数）",
          f"- 机器：{m.get('device')}，torch {m.get('torch')}，"
          f"{m.get('cores')} 逻辑核 / 进程 {m.get('workers')} × 线程 {m.get('threads')}",
          f"- 权重：L 档每个变体**只有 seed 0** 有 checkpoint（`{m.get('checkpoints_note')}`）",
          f"- 提示词来源：{p.get('prompt_source')}", ""]

    L += ["## 1 各变体在各轴上的数值（原始口径 / 等字节口径）", "",
          "⚠️ 长度敏感的量**成对**给出：原始口径下粗粒度臂写出的文本更多，"
          "等字节口径把这份「免费材料」收走。", ""]
    for mode in modes:
        L += [f"### 1.{modes.index(mode) + 1} 模式 `{mode}`", "",
              "| 轴 | " + " | ".join(f"`{v}`" for v in variants) + " |",
              "|---|" + "---:|" * len(variants)]
        for k, lb, label in RANK_AXES:
            row = agg["moments"][mode][k]
            cells = " | ".join(f"{_f(row[v]['mean'], 3)} ± {_f(row[v]['sd'], 3)}"
                               for v in variants)
            L.append(f"| {label}`（{'低' if lb else '高'}更好）` | {cells} |")
        L.append("")
        L += ["**其余读数（描述用）**", "",
              "| 量 | " + " | ".join(f"`{v}`" for v in variants) + " |",
              "|---|" + "---:|" * len(variants)]
        for k in EXTRA_KEYS:
            if k not in agg["moments"][mode]:
                continue
            row = agg["moments"][mode][k]
            L.append(f"| `{k}` | " + " | ".join(_f(row[v]["mean"], 3) for v in variants) + " |")
        L.append("")

    L += ["## 2 生成侧排序 vs BPB 排序（**四个 BPB 口径全列**）", "",
          "正相关 = 与 BPB 同向；括号里是 15 对里相对次序反转的对数。", "",
          "| 模式 | 生成轴（好 → 差） | " +
          " | ".join(f"ρ（{t}）" for t in _bpb_tags(agg)) + " |",
          "|---|" + "---|" * (len(_bpb_tags(agg)) + 1)]
    for mode in modes:
        for k, lb, label in RANK_AXES:
            cells = []
            for tag in _bpb_tags(agg):
                r = agg["rank_vs_bpb"][mode][k][tag]
                cells.append(f"{_f(r['rho'], 3)}（翻 {r['n_pair_flips']}/15）")
            order = agg["rankings"][mode][k]["order"]
            L.append(f"| `{mode}` | {label}：{ ' > '.join(order) } | " + " | ".join(cells) + " |")
    L.append("")
    n_arm = max(agg["bpb"]["n_seeds"].values())
    for tag in _bpb_tags(agg):
        kk, which_tag = tag.split("·")
        field = "mean_seed0" if which_tag == "seed0" else "mean_all_seeds"
        order = sorted(variants, key=lambda v: agg["bpb"]["keys"][kk][field][v])
        note = ("（只取 seed 0，与生成侧同一批权重）" if which_tag == "seed0"
                else f"（n={n_arm} 均值，论文正文口径）")
        L.append(f"- BPB 口径 `{tag}`{note}（好 → 差）：{ ' > '.join(order) }")
    L.append("")
    # ⚠️ 换臂对照：3-seed 与正文口径（5 seed）的排序逐位比 —— 「哪位变了」必须自己说出来，
    #    否则读者只会看到新排序，看不出换臂带来的差异（也就看不出 bpe-8000 那一处反转）。
    L += ["**换臂对照：加固前的 3-seed 排序 vs 正文口径（n=%d）—— 逐位**" % n_arm, "",
          "| BPB 口径 | 位 | 3 seed（`pilot-l.jsonl`） | n=%d（正文口径） | 变了? |" % n_arm,
          "|---|---:|---|---|:--:|"]
    for key in ("val_bpb", "best_val_bpb"):
        diff = agg["bpb"]["keys"][key]["order_diff"]
        for i, row in enumerate(diff):
            L.append(f"| `{key}` | {row['pos']} | `{row['a']}` | `{row['b']}` | "
                     + ("**⚠️ 换人**" if row["changed"] else "—") + " |")
        n_ch = sum(1 for r in diff if r["changed"])
        L.append(f"| `{key}` | 合计 | — | — | **{n_ch}/{len(diff)} 位变了** |")
    L.append("")

    L += ["## 3 配对检验：三态 `|t| ≥ 3.0` 与 Bonferroni", "",
          "| 模式 | 轴 | 可分（\\|t\\|≥3.0） | 可分（Bonferroni） | 无法判定 | 其中退化对比 |",
          "|---|---|---:|---:|---:|---:|"]
    for mode in modes:
        for k, _, label in RANK_AXES:
            r = agg["pairs"][mode][k]
            npair = r["n_pairs"]
            L.append(f"| `{mode}` | {label} | **{r['n_sep_t3']}/{npair}** | "
                     f"{r['n_sep_bonferroni']}/{npair}（α={r['alpha_bonferroni']:.5f}） | "
                     f"{r['n_undecidable']} | {r['n_degenerate']} |")
    L += ["", "> ⚠️ **退化对比** = 两组都是同一个常量且相等（``se = 0`` 且 ``Δ = 0``）。"
          "仓库的 `welch` 在那个分支返回 ``t = inf``，会被 ``|t| ≥ 3.0`` 判成**可分** —— "
          "即「一个字节的信息都没有」被读成「差异显著」。这里把它显式降级为**无法判定**，"
          "并单列计数。实测命中的是 ``punct_cycle_frac``（验证集片段上恒为 0）。", "",
          baseline_sentence(), ""]

    L += ["## 4 生成侧能否分开 BPB 判为「并列」的对", "",
          "`val_bpb` 与 `best_val_bpb` 是两套「并列」集合，**分别列出**：", "",
          "| 模式 | 轴 | BPB 口径 | 分开的并列对（Welch） | 分开的（逐提示词配对） |",
          "|---|---|---|---:|---:|"]
    for mode in modes:
        for k, _, label in RANK_AXES:
            for tag, d in agg["addressed"][mode][k].items():
                L.append(f"| `{mode}` | {label} | `{tag}` | "
                         f"{d['n_sep_welch']}/{d['n_tied']} | "
                         f"{d['n_sep_paired']}/{d['n_tied']} |")
    L += ["", "> ⚠️ 逐提示词配对在差值为**逐条恒零**时也返回「无法判定」"
          "（标准差为 0 ⇒ t = inf 会把「一模一样」读成「可分」），"
          "所以恒零轴的 0/N 是**测不出**，不是「无差异」。", ""]

    L += ["## 5 防假象：与长度的秩相关 + 等字节口径下的排序翻转", "",
          "`ρ(n_chars)` 接近 ±1 说明这个轴**基本就是长度**。", "",
          "| 模式 | 轴 | ρ(轴, 有效字数) | 等字节口径翻了几对 | 等字节排序 | 原始排序 |",
          "|---|---|---:|---:|---|---|"]
    for mode in modes:
        for k, _, label in RANK_AXES:
            a = agg["artifact"][mode][k]
            eb = a["equal_bytes"]
            L.append(f"| `{mode}` | {label} | {_signed(a['rho_with_n_chars'], 3)} | "
                     f"{(str(eb['n_pair_flips']) + '/15') if eb else '—'} | "
                     f"{' > '.join(eb['order_eq']) if eb else '—'} | "
                     f"{' > '.join(eb['order_raw']) if eb else '—'} |")
    L.append("")

    L += ["## 6 防假象的幅度：等 token 预算给粗粒度臂的「免费材料」有多少", "",
          f"等字节口径是 {EQ_BYTES} B（≈ {EQ_BYTES // 3} 个汉字）—— 这是**同一份材料**的"
          f"上限，也就是 `byte` 臂在 {p.get('n_tokens')} token 下能写出的全部内容。"
          "膨胀倍数 ≈ `bytes_per_token`：它就是粗粒度臂在等 token 预算下白拿的那部分。", "",
          "| 模式 | 变体 | bytes/token | 有效字数（原始） | 有效字数（等字节） | 膨胀倍数 |",
          "|---|---|---:|---:|---:|---:|"]
    eqk = f"n_chars@b{EQ_BYTES}"
    for mode in modes:
        for v in variants:
            bpt = agg["moments"][mode]["bytes_per_token"][v]["mean"]
            raw = agg["moments"][mode]["n_chars"][v]["mean"]
            eqv = agg["moments"][mode][eqk][v]["mean"]
            L.append(f"| `{mode}` | `{v}` | {_f(bpt, 3)} | {_f(raw, 1)} | {_f(eqv, 1)} | "
                     f"{_f(raw / eqv if eqv else float('nan'), 2)}× |")
    L += ["", f"> ⚠️ **等字节口径只有 {EQ_BYTES} B ≈ {EQ_BYTES // 3} 汉字**，"
          "重复与循环类指标在那个窗口上按构造就短到测不出长循环。所以循环这一轴的主力读数是 "
          "`tok_cycle_tokens`（token 空间，粒度无关）与 `punct_cycle_frac`"
          "（占输出比例，与长度尺度无关），等字节口径只作旁证。", ""]

    L += ["## 7 多样性（跨提示词）", "",
          "| 变体 | 模式 | 池化 3-gram 重复率 | 唯一输出比例 | 首 16 字众数占比 |",
          "|---|---|---:|---:|---:|"]
    for key in sorted(agg["diversity_pooled"]):
        v, mode = key.split("|")
        d = agg["diversity_pooled"][key]
        L.append(f"| `{v}` | `{mode}` | {_f(d['distinct3_pooled'], 3)} | "
                 f"{_f(d['unique_outputs_frac'], 3)} | {_f(d['first16_mode_share'], 3)} |")
    L.append("")

    L += ["## 8 key 面板（记忆敏感，**只作展示**）", ""]
    for key in sorted(agg["key_panel"]):
        v, mode = key.split("|")
        L += [f"**`{v}` / `{mode}`**", "",
              "| 提示词 | 生成 token | 有效字 | 汉字 | 标点循环次数 | token 循环次数 | 输出 |",
              "|---|---:|---:|---:|---:|---:|---|"]
        for r in agg["key_panel"][key]:
            txt = r["text"].replace("\ufffd", "⟨U+FFFD⟩").replace("|", "\\|")[:120]
            L.append(f"| {r['prompt']} | {r['gen_tokens']} | {r['n_chars']:.0f} | "
                     f"{r['n_cjk']:.0f} | {r['punct_cycle_reps']:.0f} | "
                     f"{r['tok_cycle_reps']:.0f} | `{txt}` |")
        L.append("")

    L += ["## 9 结论（由上面的数算出来，不是写出来的）", ""]
    L += _verdicts(agg)
    return "\n".join(L)


def _verdicts(agg: dict) -> list[str]:
    """把关键判断变成由数据算出的句子。"""
    modes, variants = agg["modes"], agg["variants"]
    base = baseline_sentence()
    out = []
    # ⚠️ tag 不许写死：它是 `<口径>·<n>seed` 拼出来的，n 跟着臂走（写死就会在换臂后说谎）
    tag = next(t for t in _bpb_tags(agg) if t.startswith("val_bpb") and "seed0" not in t)
    for mode in modes:
        flips = [k for k, _, _ in RANK_AXES
                 if agg["rank_vs_bpb"][mode][k][tag]["n_pair_flips"] > 0]
        top = [k for k, _, _ in RANK_AXES
               if agg["rank_vs_bpb"][mode][k][tag]["top1_gen"]
               != agg["rank_vs_bpb"][mode][k][tag]["top1_bpb"]]
        out.append(f"- 模式 `{mode}`：{len(RANK_AXES)} 个轴中 {len(flips)} 个与 BPB 排序"
                   f"至少翻转一对；{len(top)} 个轴的**第一名**与 BPB 的第一名不同。")
    for mode in modes:
        best_k = max(RANK_AXES, key=lambda t: agg["pairs"][mode][t[0]]["n_sep_t3"])
        r = agg["pairs"][mode][best_k[0]]
        out.append(f"- 模式 `{mode}`：**全部轴里**分辨力最强的是「{best_k[2]}」，"
                   f"{r['n_pairs']} 对里分开 **{r['n_sep_t3']}** 对"
                   f"（Bonferroni {r['n_sep_bonferroni']}）。"
                   f"⚠️ 该轴与有效字数的逐样本秩相关 ρ = "
                   f"{agg['artifact'][mode][best_k[0]]['rho_with_n_chars']:+.3f}，"
                   f"所以这份分辨力多半就是**长度本身**。")
    # 关键一问：扣掉长度之后还剩多少分辨力（|ρ| < 0.5 才算与长度无关）
    free = []
    for mode in modes:
        cand = [(k, lb, lab) for k, lb, lab in RANK_AXES
                if abs(agg["artifact"][mode][k]["rho_with_n_chars"]) < 0.5]
        if not cand:
            out.append(f"- 模式 `{mode}`：**没有一个轴**与长度无关（全部 |ρ| ≥ 0.5）。")
            continue
        k, lb, lab = max(cand, key=lambda t: agg["pairs"][mode][t[0]]["n_sep_t3"])
        r = agg["pairs"][mode][k]
        free.append((mode, lab, r["n_sep_t3"], r["n_pairs"], r["n_sep_bonferroni"]))
        out.append(f"- 模式 `{mode}`：**扣掉长度之后**分辨力最强的轴是「{lab}」"
                   f"（ρ(轴, 有效字数) = {agg['artifact'][mode][k]['rho_with_n_chars']:+.3f}），"
                   f"分开 **{r['n_sep_t3']}/{r['n_pairs']}** 对"
                   f"（Bonferroni {r['n_sep_bonferroni']}/{r['n_pairs']}）。{base}")
    for mode in modes:
        row = agg["addressed"][mode]
        best = None
        for k, _, label in RANK_AXES:
            d = row[k].get("val_bpb")
            if d and (best is None or d["n_sep_paired"] > best[1]):
                best = (label, d["n_sep_paired"], d["n_tied"], d["which_welch"])
        if best:
            out.append(f"- 模式 `{mode}`：BPB 末点判为并列的 {best[2]} 对里，"
                       f"「{best[0]}」在**逐提示词配对**口径下能分开 **{best[1]}** 对"
                       f"（Welch 口径分开 {len(best[3])} 对）。")
    return out


# ---------------------------------------------------------------------------
# 6. 入口
# ---------------------------------------------------------------------------
def machine_info(workers: int, threads: int, ckpts: dict | None = None) -> dict:
    """把机器与权重来源写进产物 —— ⚠️ 跨机 bf16 不可比（实测折 BPB 差 +0.0231），
    所以「这一轮全在本机 CPU 上算」必须留痕。"""
    import os
    import platform
    return {
        "device": "cpu",
        "torch": torch.__version__,
        "cores": os.cpu_count(),
        "torch_threads_main": torch.get_num_threads(),
        "workers": workers,
        "threads": threads,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "checkpoints_note": "L 档每变体只存了 seed 0 的 .pt，生成侧 n=1 权重/变体",
        "checkpoints": ckpts or {},
    }


def protocol_info(corpus: pathlib.Path, doc: dict | None = None) -> dict:
    return {
        "n_tokens": N_TOKENS, "temperature": TEMPERATURE, "top_k": TOP_K,
        "top_p": TOP_P, "repeat_penalty": REPEAT_PENALTY, "seed": SEED,
        "modes": list(MODES), "eq_bytes": EQ_BYTES,
        "prompt_source": (doc or {}).get("generator", "research.compositional.build_probe_sets"),
        "prompt_groups": (doc or {}).get("groups", list(PROMPT_GROUPS)),
        "prompt_chars": PROMPT_CHARS, "per_group": PER_GROUP,
        "corpus": str(corpus),
    }


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="L 档生成侧面板（本地 CPU）")
    p.add_argument("cmd", choices=("prompts", "run", "report", "verify"))
    p.add_argument("--corpus", default=str(PROJECT / "corpus" / "wiki-330m"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--limit", type=int, default=None, help="只跑前 N 条提示词（冒烟用）")
    p.add_argument("--check", action="store_true",
                   help="report：只校验已存产物与现算一致，**不写盘**；不一致则退出码非 0")
    args = p.parse_args()
    corpus = pathlib.Path(args.corpus)

    if args.cmd == "prompts":
        doc = build_prompts(corpus)
        n = sum(len(v) for v in doc["prompts"].values())
        print(f"提示词 {n} 条 / {len(doc['groups'])} 组 → {PROMPTS_FILE}")
        return 0

    doc = None
    if args.cmd in ("run", "report", "verify"):
        doc = build_prompts(corpus)

    if args.cmd == "verify":
        rows, _ = read_jsonl(RESULTS_L, require=("variant", "val_bpb"))
        ckpts = {v: resolve_checkpoint(r["checkpoint"])
                 for v, r in sorted(_checkpoint_meta(rows).items())}
        ok = True
        for v, ck in ckpts.items():
            r = verify_decode_matches(ck, "中国的首都是辽宁", n=8)
            ok &= r
            print(f"  {v}: 解码与 sample.generate_text 一致 = {r}")
        print("自检", "通过" if ok else "**失败**")
        return 0 if ok else 1

    if args.cmd == "run":
        out = run_panel(corpus, workers=args.workers, threads=args.threads,
                        parts=args.parts, limit=args.limit, prompts_doc=doc)
        print(f"完成：新增 {out['n_new']} 条，{out['seconds']}s")
        return 0

    rows, _ = read_jsonl(RESULTS_L, require=("variant", "val_bpb"))
    ckpts = {v: str(resolve_checkpoint(r["checkpoint"]))
             for v, r in sorted(_checkpoint_meta(rows).items())}
    agg = analyse(machine=machine_info(args.workers, args.threads, ckpts),
                  protocol=protocol_info(corpus, doc))
    if args.check:
        # ⚠️ 「跑过了」不等于「接上了」：这里只回答一个问题 —— **盘上的产物还是不是本生成器
        #    现在会写出来的那一份**。上游产物（two-keys / 臂）一变而 md 没跟着重生成，
        #    这条就会红。红才是证据；绿只说明现在一致。
        want_md = render(agg) + "\n"
        got_md = MD_FILE.read_text(encoding="utf-8") if MD_FILE.is_file() else ""
        want_json = dumps_json(agg, indent=1)
        got_json = AGG_FILE.read_text(encoding="utf-8") if AGG_FILE.is_file() else ""
        bad = []
        for name, want, got in ((MD_FILE.name, want_md, got_md),
                                (AGG_FILE.name, want_json, got_json)):
            if want == got:
                continue
            d_want = want.splitlines()
            d_got = got.splitlines()
            first = next((i for i, (a, b) in enumerate(zip(d_got, d_want)) if a != b),
                         min(len(d_got), len(d_want)))
            bad.append(f"  {name}: 第 {first + 1} 行起不一致\n"
                       f"    盘上: {d_got[first][:160] if first < len(d_got) else '<EOF>'}\n"
                       f"    重算: {d_want[first][:160] if first < len(d_want) else '<EOF>'}")
        if bad:
            raise SystemExit("--check 失败：产物与现算不一致（先重跑 report）\n" + "\n".join(bad))
        print(f"--check 通过：{MD_FILE.name} 与 {AGG_FILE.name} 与现算逐字节一致")
        return 0
    AGG_FILE.write_text(dumps_json(agg, indent=1), encoding="utf-8")
    MD_FILE.write_text(render(agg) + "\n", encoding="utf-8")
    print(f"已写入 {AGG_FILE}\n已写入 {MD_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

