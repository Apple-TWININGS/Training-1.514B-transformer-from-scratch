"""重跑评价面板之后的对照：新旧指标并排 + 「cloze 为什么全 0」的口径分解。

为什么需要这个文件
------------------
旧的评价面板里知识类指标是坏的：``cloze_exact`` 在基座 / CPT / SFT / DPO 四档上
**全是 0.00**，四次对比等于没有信息。修好之后（``posttrain.mc_accuracy``）要回答三个
问题，而这三个问题都不该靠眼睛看数字：

1. 换了度量，四档的**排序**变了吗？
2. 全 0 的 cloze 是**彻底没用**，还是只是阈值/口径太严？
3. 有没有「指标 A 说 X 最好、指标 B 说 Y 最好」这种自相矛盾？

所以本模块做两件事，各一个子命令：

``table``
    读旧报告目录与新报告目录里的 ``*.report.json``，把两版指标并排放进一张表，
    **同时**逐个指标算出四档的排序（方向写死在 :data:`HIGHER_BETTER` 里）。
    顺带核对：两版里的**旧指标**必须逐位相同 —— 若不同，说明两次跑的语料/分词器/
    设备不一致，那张表就没有对照意义。这一步让「可比性」变成一次断言而不是一句声明。

``cloze-probe``
    把 cloze 拆成「有没有测到」而不是「对没对」：一段续写里**有多少是形式上就
    够不着**答案的。判据从最严到最松排成一条链（逐字 → 前 4 字 → 首字 → 原文包含
    任意位置）。链上每一格都是 0 才能说「这条尺子在这类模型上无效」；如果松判据
    明显更高，那只是口径太严，换个阈值就能救。

``mc-probe``
    逐条记下 mc 的名次并做**配对**检验。n=100 时 0.05 的差距只有约 1.2 个标准误，
    不配对的话会把噪声读成「CPT 不如基座」。同一批 100 道题喂给四档模型，
    所以用 McNemar 而不是两独立比例检验；同时给出 Wilson 区间。

用法::

    python -m research.posttrain_mc table --old-dir A --new-dir B \
        --probe-json research/results/posttrain-mc-probe.json \
        --out-json research/results/posttrain-mc.json \
        --out-md   research/results/posttrain-mc.md
    python -m research.posttrain_mc mc-probe --stage base=ckpt.pt \
        --items research/results/pilot-l-cloze-val.json --device cuda:0 \
        --out-json research/results/posttrain-mc-probe.json
    python -m research.posttrain_mc cloze-probe --stage base=ckpt.pt \
        --items research/results/pilot-l-cloze-val.json --device cuda:0 \
        --out-json research/results/posttrain-mc-cloze.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402

#: 四档的固定顺序与报告文件名前缀。**不能**按 report 里的 init/stage 排序 ——
#: base 与 cpt 的 init 是同一个 checkpoint，排不出来。
STAGES = ("base", "cpt", "sft", "dpo")

#: 每个指标「哪边更好」。方向写死在这里，排序才不会各说各话。
HIGHER_BETTER = {
    "format_raw": True,
    "cloze_exact_raw": True,
    "cloze_prefix4_raw": True,
    "repeated_raw": False,
    "format_instruct": True,
    "cloze_exact_instruct": True,
    "cloze_prefix4_instruct": True,
    "repeated_instruct": False,
    "val_bpb": False,
    "mc_acc": True,
    "mc_mrr": True,
    "mc_rank": False,
}

#: 旧面板就有的指标。两版之间必须逐位相同，否则不可对照。
LEGACY = ("format_raw", "cloze_exact_raw", "cloze_prefix4_raw", "repeated_raw",
          "format_instruct", "cloze_exact_instruct", "cloze_prefix4_instruct",
          "repeated_instruct", "val_bpb")

#: 本次新增的三个判别式指标。
NEW_MC = ("mc_acc", "mc_rank", "mc_mrr")

#: 表里的列顺序：先旧后新，最后是最坏情况指标 val_bpb。
TABLE_KEYS = LEGACY + NEW_MC

#: 判定「一模一样」的容差。浮点重跑应当逐位相同，给 0 容差更严格，但 1e-12
#: 能挡住 JSON 往返的尾数噪音而不放过任何真实差异。
EXACT_TOL = 1e-12


def load_panels(dirpath: pathlib.Path) -> dict[str, dict]:
    """目录里的 ``<序号>-<阶段>.report.json`` → ``{阶段: panel}``。"""
    out: dict[str, dict] = {}
    for i, stage in enumerate(STAGES):
        p = pathlib.Path(dirpath) / f"{i}-{stage}.report.json"
        if not p.is_file():
            raise SystemExit(f"缺报告：{p}")
        rep = json.loads(p.read_text(encoding="utf-8"))
        out[stage] = dict(rep.get("panel") or {})
    return out


def ranked(panels: dict[str, dict], key: str) -> tuple[list[str], dict[str, int]]:
    """按方向给出名次。**数值相同者并列** —— 这条不是细节。

    ⚠️ 四档的 ``cloze_exact`` 全是 0.00。若按「排序后取位置」给名次，会输出
    base=1 / cpt=2 / sft=3 / dpo=4 这样一张**看着像有排序**的表 —— 而实际上四者
    完全无法区分。名次必须由「有多少档严格优于它」算出来，全 0 才会显示成四者并列。
    """
    higher = HIGHER_BETTER[key]
    vals = {s: panels[s][key] for s in STAGES}
    order = sorted(STAGES, key=lambda s: (-vals[s] if higher else vals[s], STAGES.index(s)))
    ranks = {}
    for s in STAGES:
        better = sum(1 for t in STAGES
                     if (vals[t] > vals[s] if higher else vals[t] < vals[s]))
        ranks[s] = better + 1
    return order, ranks


def ordering(panels: dict[str, dict], key: str) -> list[str]:
    """该指标下四档的先后次序（并列者按固定阶段序，仅用于展示）。"""
    return ranked(panels, key)[0]


def champions(panels: dict[str, dict], key: str) -> list[str]:
    """该指标下并列第一的全部阶段（全 0 的 cloze 会返回四档）。"""
    _, ranks = ranked(panels, key)
    return [s for s in STAGES if ranks[s] == 1]


def legacy_drift(old: dict, new: dict) -> dict:
    """两版之间旧指标的最大绝对偏差（应为 0）。"""
    worst = 0.0
    where = ""
    for stage in STAGES:
        for k in LEGACY:
            if k not in old[stage] or k not in new[stage]:
                continue
            d = abs(float(old[stage][k]) - float(new[stage][k]))
            if d > worst:
                worst, where = d, f"{stage}.{k}"
    return {"max_abs_diff": worst, "at": where,
            "comparable": worst <= EXACT_TOL}


def contradictions(panels: dict[str, dict]) -> dict:
    """每个指标各自的冠军；冠军不一致即互相矛盾。

    ⚠️ 四档并列第一的指标**没有分辨力**（正是修复前的 cloze），它不参与「矛盾」判定 ——
    一个谁都测不出来的指标既不能说 A 好也不能说 B 好。
    """
    champ: dict[str, list[str]] = {}
    for k in TABLE_KEYS:
        if all(k in panels[s] for s in STAGES):
            champ[k] = champions(panels, k)
    # 知识 / 格式 / 退化三组分开看，避免把不相关指标的各说各话当成矛盾
    groups = {
        "知识(mc)": [k for k in NEW_MC if k in champ],
        "知识(cloze，已失效)": [k for k in ("cloze_exact_raw", "cloze_exact_instruct")
                                if k in champ],
        "格式": [k for k in ("format_raw", "format_instruct") if k in champ],
        "退化": [k for k in ("repeated_raw", "repeated_instruct", "val_bpb") if k in champ],
    }
    per_group: dict[str, list[str]] = {}
    for g, ks in groups.items():
        if not ks:
            continue
        ws = sorted({c for k in ks for c in champ[k]})
        per_group[g] = ws
    discriminating = {g: ws for g, ws in per_group.items() if len(ws) < len(STAGES)}
    winners = sorted({w for ws in discriminating.values() for w in ws})
    return {"per_metric_winner": champ, "per_group_winners": per_group,
            "degenerate_metrics": [k for k, cs in champ.items() if len(cs) == len(STAGES)],
            "distinct_winners": winners,
            "cross_group_conflict": len(winners) > 1}


def _significance_md(sig: dict) -> list[str]:
    L = ["## 表 6  mc_acc 的 95% 区间与两两配对检验（同一批 100 题，McNemar）", ""]
    L.append("| 阶段 | mc_acc | 95% Wilson 区间 |")
    L.append("|---|---:|---|")
    for s in STAGES:
        if s not in sig["ci95"]:
            continue
        c = sig["ci95"][s]
        L.append(f"| {s} | {c['acc']:.2f} | [{c['lo']:.2f}, {c['hi']:.2f}] |")
    L.append("")
    L.append("| 对比 | Δacc（后者 − 前者） | p | 0.05 下显著 |")
    L.append("|---|---:|---:|:---:|")
    for k, v in sig["pairs"].items():
        L.append(f"| {k} | {v['delta']:+.2f} | {v['p']:.4f} | "
                 f"{'**是**' if v['p'] < sig['alpha'] else '否'} |")
    L.append("")
    L.append(f"（{sig['note']}）")
    L.append("")
    return L


def _contamination_md(c: dict) -> list[str]:
    """题面污染检查与「剔除泄漏后重算」的表。"""
    L = ["## 表 7  题面污染检查（去语料里搜原文针，不看声明）", ""]
    L.append("| 语料流 | 60 字针命中 | 24 字针命中 |")
    L.append("|---|---:|---:|")
    for label, d in c["result"].items():
        if "error" in d:
            L.append(f"| {label} | 跳过：{d['error'][:50]} | — |")
        elif "long_hits" in d:
            L.append(f"| {label} | {d['long_hits']}/{d['n']} | {d['short_hits']}/{d['n']} |")
    L.append("")
    for tag, title in (("clean_recheck_strict", "严格：剔除 60 字针命中的条目"),
                       ("clean_recheck_loose", "宽松：剔除 24 字针命中的条目")):
        r = c.get(tag)
        if not r:
            continue
        L.append(f"### {title}（剔除 {r['n_leaked']} 条，剩 {r['n_keep']} 条）")
        L.append("")
        L.append("| 阶段 | 全 100 条 | 干净集 | 95% Wilson（干净集） |")
        L.append("|---|---:|---:|---|")
        for s, d in r["stages"].items():
            L.append(f"| {s} | {d['acc_all']:.2f} | {d['acc_clean']:.2f} | "
                     f"[{d['ci95_clean'][0]:.2f}, {d['ci95_clean'][1]:.2f}] |")
        L.append("")
        L.append(f"次序（干净集）：**{' > '.join(r['order_clean'])}**")
        L.append("")
        L.append("| 对比（干净集） | Δacc | p | 0.05 下显著 |")
        L.append("|---|---:|---:|:---:|")
        for k, v in r["pairs_clean"].items():
            L.append(f"| {k} | {v['delta']:+.3f} | {v['p']:.4f} | "
                     f"{'**是**' if v['p'] < 0.05 else '否'} |")
        L.append("")
    return L


def render_md(old: dict, new: dict, cmp: dict) -> str:
    """生成对照表（全部数字来自报告文件，不手写）。"""
    L: list[str] = []
    L.append("# 后训练评价面板：修 mc_accuracy 前后对照")
    L.append("")
    L.append(f"四档 = {', '.join(STAGES)}；每格是同一份评测集、同一份 BPB 语料下的实测值。")
    L.append("")
    L.append("## 表 1  修复后（含新的判别式指标 mc_*）")
    L.append("")
    L.append(_table(TABLE_KEYS, new))
    L.append("")
    L.append("## 表 2  修复前（同一面板、旧代码）")
    L.append("")
    L.append(_table(TABLE_KEYS, old))
    L.append("")
    L.append("## 表 3  旧指标在两版之间的偏差（应为 0 —— 证明两次跑可比）")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|---|---:|")
    L.append(f"| 旧指标最大绝对偏差 | {cmp['legacy_drift']['max_abs_diff']:.3e} |")
    L.append(f"| 出现在 | {cmp['legacy_drift']['at'] or '—'} |")
    L.append(f"| 可比 | {'是' if cmp['legacy_drift']['comparable'] else '**否**'} |")
    L.append("")
    L.append("## 表 4  每个指标自己排出来的名次（1 = 该指标下最好；并列则同为 1）")
    L.append("")
    L.append("| 指标 | 方向 | " + " | ".join(STAGES) + " | 冠军 |")
    L.append("|---|:---:|" + "---:|" * (len(STAGES) + 1))
    for k in TABLE_KEYS:
        if not all(k in new[s] for s in STAGES):
            continue
        _, rank = ranked(new, k)
        cs = champions(new, k)
        champ = "**四档并列（无分辨力）**" if len(cs) == len(STAGES) else ", ".join(cs)
        L.append(f"| {k} | {'↑越高越好' if HIGHER_BETTER[k] else '↓越低越好'} | "
                 + " | ".join(f"{rank[s]}" for s in STAGES)
                 + f" | {champ} |")
    L.append("")
    deg = cmp["contradictions"]["degenerate_metrics"]
    L.append(f"四档并列、毫无分辨力的指标（{len(deg)} 个）："
             + (", ".join(deg) if deg else "无"))
    L.append("")
    L.append("## 表 5  各指标的冠军汇总（用来看「谁说谁最好」）")
    L.append("")
    L.append("| 分组 | 冠军集合 |")
    L.append("|---|---|")
    for g, ws in cmp["contradictions"]["per_group_winners"].items():
        L.append(f"| {g} | {', '.join(ws)} |")
    L.append("")
    conflict = cmp["contradictions"]["cross_group_conflict"]
    L.append(f"跨组冠军是否互相矛盾：**{'是' if conflict else '否'}**")
    L.append("")
    if cmp.get("significance"):
        L.extend(_significance_md(cmp["significance"]))
    if cmp.get("contamination"):
        L.extend(_contamination_md(cmp["contamination"]))
    return "\n".join(L)


def _table(keys: tuple[str, ...], panels: dict[str, dict]) -> str:
    L = ["| 阶段 | " + " | ".join(keys) + " |",
         "|---" + "|---:" * len(keys) + "|"]
    for s in STAGES:
        cells = []
        for k in keys:
            v = panels[s].get(k)
            if v is None:
                cells.append("—")
            elif k == "val_bpb":
                cells.append(f"{v:.4f}")
            else:
                cells.append(f"{v:.2f}")
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def build_comparison(old_dir, new_dir, probe_json=None, contamination_json=None) -> dict:
    old, new = load_panels(pathlib.Path(old_dir)), load_panels(pathlib.Path(new_dir))
    out = {"stages": list(STAGES), "old": old, "new": new,
           "legacy_drift": legacy_drift(old, new),
           "contradictions": contradictions(new),
           "orderings": {k: ordering(new, k) for k in TABLE_KEYS
                         if all(k in new[s] for s in STAGES)}}
    if probe_json:
        probe = json.loads(pathlib.Path(probe_json).read_text(encoding="utf-8"))
        out["significance"] = significance(probe)
        # 自洽：逐条重算的 acc 必须等于面板里的 mc_acc，否则两处判据已经漂移
        drift = {s: abs(probe["stages"][s]["acc"] - new[s]["mc_acc"])
                 for s in STAGES if s in probe.get("stages", {})}
        out["probe_selfcheck"] = drift
    if contamination_json:
        out["contamination"] = json.loads(
            pathlib.Path(contamination_json).read_text(encoding="utf-8"))
    return out


# ---- 显著性：n=100 时 0.05 的差距值不值得当结论 ----
def wilson_ci(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 区间：小样本比例比正态近似稳（0/1 附近不会给出界外值）。"""
    if n == 0:
        return (float("nan"), float("nan"))
    p = hits / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_p(a: list[int], b: list[int]) -> float:
    """配对 McNemar 检验的 p 值（同一批题、两个模型）。

    ⚠️ 必须配对：四档模型做的是**同一批 100 道题**。当成两组独立样本会高估方差，
    把 0.79 vs 0.92 这种差距读成「不显著」而错过真实差异。
    """
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    if n01 + n10 == 0:
        return 1.0
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    # 截到 12 位：math.erfc 的末位在 Windows 与 Linux 上不同（实测同一份数据差 1 ulp，
    # 如 0.2672574931543878 vs …785），会让两地产物 md5 不同却没有任何实质差异。
    return round(math.erfc(math.sqrt(stat / 2)), 12)


def significance(probe: dict) -> dict:
    """由逐条命中算每个阶段的区间 + 两两之间的配对 p 值。"""
    hits = {s: probe["stages"][s]["hits"] for s in STAGES if s in probe.get("stages", {})}
    ci = {s: {"acc": sum(h) / len(h), "lo": wilson_ci(sum(h), len(h))[0],
              "hi": wilson_ci(sum(h), len(h))[1]} for s, h in hits.items()}
    pairs = {}
    names = [s for s in STAGES if s in hits]
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            pairs[f"{x}-{y}"] = {"p": mcnemar_p(hits[x], hits[y]),
                                 "delta": sum(hits[y]) / len(hits[y]) - sum(hits[x]) / len(hits[x])}
    return {"ci95": ci, "pairs": pairs,
            "alpha": 0.05,
            "note": "p 为配对 McNemar（同一批 100 题）；n=100 时 1 道题 = 0.01"}


def mc_per_item(model, bundle, items: list[dict], *, device: str = "cpu",
                n_distractors: int = 3, seed: int = 0) -> dict:
    """逐条记录 mc 名次。判据与 :func:`posttrain.mc_accuracy` 同一套。

    候选的构造（同 seed）与面板完全一致，所以这里重算的 ``acc`` 必须与报告里的
    ``mc_acc`` 相等 —— 调用方用它做一次自洽断言，防止两处判据悄悄漂移。
    """
    from research import posttrain as PT
    from research.posttrain_data import to_multiple_choice

    mc = to_multiple_choice(items, n_distractors=n_distractors, seed=seed)
    ranks = []
    for it in mc:
        pr = bundle.encode(it["prompt"].replace(PT.BLANK, "____"))
        scores = []
        for cand in it["candidates"]:
            cids = bundle.encode(cand)
            scores.append(float("-inf") if not cids else
                          float(PT._seq_logp(model, pr + cids, len(pr), device, "off"))
                          / len(cids))
        order = sorted(range(len(scores)), key=lambda k: -scores[k])
        ranks.append(order.index(it["correct_index"]) + 1)
    hits = [1 if r == 1 else 0 for r in ranks]
    return {"n": len(mc), "acc": sum(hits) / max(1, len(hits)), "ranks": ranks, "hits": hits}


# ---- cloze 口径分解 ----
def longest_common_prefix(a: str, b: str) -> int:
    """两个字符串从头开始相同的字符数。"""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def cloze_decomposition(model, bundle, items: list[dict], *, device: str = "cpu",
                        max_new: int = 24) -> dict:
    """把「对没对」拆成一条由严到松的判据链。

    ⚠️ 这一层存在的理由：``cloze_exact`` 全 0 时，两种解释的后果完全不同 ——
    「模型确实不会」（该换尺子）与「尺子只差一点」（该放宽阈值）。只看一个 0 分不出，
    所以把链上每一格都量出来：逐字相等 → 前 4 字 → 首字 → 答案**出现在任意位置**。
    最松那一格仍然接近 0 才能结论「这条尺子在这类模型上没有分辨力」。
    """
    from research import posttrain as PT

    out: dict = {}
    preds = []
    for style in ("raw", "instruct"):
        exact = p4 = p1 = contain = seg_empty = 0
        lcps: list[int] = []
        for it in items:
            body = it["prompt"].replace(PT.BLANK, "____")
            text = body if style == "raw" else PT._SFT_TEMPLATE.format(body=body)
            ids = bundle.encode(text)
            gen = bundle.decode(PT.generate_greedy(model, ids, max_new, device))
            gold = it["answer"].strip()
            m = PT._ANSWER_RE.search(gen.strip())
            seg = m.group(0).strip() if m else ""
            if not seg:
                seg_empty += 1
            if seg and seg == gold:
                exact += 1
            if seg and gold.startswith(seg[:4]):
                p4 += 1
            if seg and seg[:1] == gold[:1]:
                p1 += 1
            if gold and gold in gen:
                contain += 1
            lcps.append(longest_common_prefix(seg, gold))
        n = max(1, len(items))
        out[style] = {"n": len(items), "seg_empty": seg_empty / n,
                      "cloze_exact": exact / n, "prefix4": p4 / n,
                      "prefix1": p1 / n, "containment": contain / n,
                      "mean_lcp_chars": sum(lcps) / n,
                      "mean_answer_chars": sum(len(i["answer"].strip())
                                               for i in items) / n}
    return out


def _cmd_table(args) -> int:
    cmp = build_comparison(args.old_dir, args.new_dir, args.probe_json,
                           args.contamination_json)
    md = render_md(cmp["old"], cmp["new"], cmp)
    for p, text in ((args.out_json, json.dumps(cmp, ensure_ascii=False, indent=1)),
                    (args.out_md, md)):
        if not p:
            continue
        pp = pathlib.Path(p)
        pp.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n"：只在 Windows 上写会变成 CRLF，于是同一份产物在本地与 Linux
        # 上 md5 不同（实测 782 行全不一样）—— 内容一致却看不出为什么，纯浪费排查时间。
        pp.write_text(text, encoding="utf-8", newline="\n")
        print(f"  → {pp}")
    print(md)
    if not cmp["legacy_drift"]["comparable"]:
        print(f"⚠️ 旧指标在两版之间不一致（最大偏差 "
              f"{cmp['legacy_drift']['max_abs_diff']:.3e} @ {cmp['legacy_drift']['at']}）"
              " —— 这张表不可对照")
    for s, d in (cmp.get("probe_selfcheck") or {}).items():
        if d > EXACT_TOL:
            print(f"⚠️ {s}: 逐条重算的 mc_acc 与面板差 {d:.3e} —— 两处判据漂移了")
    return 0


def _load_and_run(args):
    """按 ``名字=路径`` 逐个加载 checkpoint 并跑一个探针。"""
    from research import posttrain as PT
    from research.qualitative import resolve_checkpoint
    from research.sample import resolve_tokenizer

    items = json.loads(pathlib.Path(args.items).read_text(encoding="utf-8"))["cloze"]
    res = {"items": str(args.items), "n_items": len(items), "stages": {}}
    for spec in args.stage:
        name, _, path = spec.partition("=")
        ck = resolve_checkpoint(path)
        if ck is None:
            raise SystemExit(f"找不到 checkpoint：{path}")
        model, meta = PT.load_ckpt(ck, args.device)
        bundle = resolve_tokenizer(meta)
        print(f"  {name}: {ck.name}  分词器={bundle.family}", flush=True)
        if args.cmd == "mc-probe":
            res["stages"][name] = mc_per_item(model, bundle, items, device=args.device)
        else:
            res["stages"][name] = cloze_decomposition(model, bundle, items,
                                                      device=args.device,
                                                      max_new=args.max_new)
        brief = {k: v for k, v in res["stages"][name].items() if k not in ("hits", "ranks")}
        print(f"    {json.dumps(brief, ensure_ascii=False)}", flush=True)
    op = pathlib.Path(args.out_json)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"  → {op}")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="面板重跑的对照表与 cloze 口径分解")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("table", help="新旧指标并排 + 排序比较")
    t.add_argument("--old-dir", required=True)
    t.add_argument("--new-dir", required=True)
    t.add_argument("--probe-json", default=None, help="mc-probe 的产物，给显著性用")
    t.add_argument("--contamination-json", default=None,
                   help="posttrain_mc_contamination 的产物，给污染检查用")
    t.add_argument("--out-json", default=None)
    t.add_argument("--out-md", default=None)
    t.set_defaults(fn=_cmd_table)

    m = sub.add_parser("mc-probe", help="逐条 mc 名次（供配对检验）")
    m.add_argument("--stage", action="append", required=True,
                   help="形如 base=/path/to.pt（可重复）")
    m.add_argument("--items", required=True)
    m.add_argument("--device", default="cpu")
    m.add_argument("--max-new", type=int, default=24)
    m.add_argument("--out-json", required=True)
    m.set_defaults(fn=_load_and_run)

    c = sub.add_parser("cloze-probe", help="cloze 由严到松的判据链")
    c.add_argument("--stage", action="append", required=True,
                   help="形如 base=/path/to.pt（可重复）")
    c.add_argument("--items", required=True)
    c.add_argument("--device", default="cpu")
    c.add_argument("--max-new", type=int, default=24)
    c.add_argument("--out-json", required=True)
    c.set_defaults(fn=_load_and_run)

    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
