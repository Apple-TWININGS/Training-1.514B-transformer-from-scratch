"""笔记探针（``notes_probe``）在多档 checkpoint 上的评测与配对显著性报告。

这个文件回答三个问题，全部由脚本产出、不手写任何一个数字：

1. 这把新尺子**有没有分辨力**？五档（基座 / 旧 CPT / 新 CPT / SFT / DPO）的成品多选
   命中率与随机基线 0.25 差多少，各自的 Wilson 区间是否把 0.25 包在里面；
2. **CPT 相对基座**有没有可检出的知识增益（同一批题的配对 McNemar）；
3. 代码子集与 cloze 子集是否表现不同（换域会不会换一把尺子），以及按**来源笔记**
   分组的成绩（code 家族的覆盖面只有一两篇笔记）。

为什么必须走 ``notes_probe.score_mc_items``
-------------------------------------------
代码题题面有几百字（本批最长 2888 字），直接喂 ``posttrain.mc_accuracy`` 会撞上
``assert T <= block_size``（block_size=1024）。``score_mc_items`` 从左边截断、保留
靠近答案的尾部，并**逐条**统计被截断的条数，报告里如实报出来。

为什么逐条调用而不是整批
------------------------
``score_mc_items`` 只返回聚合值，而配对检验要**逐条**的命中向量。逐条调用与整批读的
是同一份代码（同一函数、同一判据），且 ``run`` 会把两条路径的 acc/rank/mrr 对一遍，
差别超过 1e-9 就直接抛异常 —— 宁可炸掉，也不要把两处判据的漂移写进产物。

用法::

    python -m research.notes_probe_eval run --items research/results/notes-probe.json \\
        --stage base=checkpoints/runs/e1e04d0216beee28.pt \\
        --stage cpt_new=/root/autodl-tmp/posttrain-classics/cpt.pt \\
        --device cuda:0 --out-json research/results/notes-probe-eval.json
    python -m research.notes_probe_eval report \\
        --eval-json research/results/notes-probe-eval.json \\
        --out-json research/results/notes-probe-mc.json \\
        --out-md research/results/notes-probe-mc.md
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research import notes_probe as NP  # noqa: E402
from research.posttrain_data import BLANK  # noqa: E402

#: 五档的固定顺序：基座 → 两个 CPT → SFT/DPO。写死顺序，配对表里的
#: 「Δ（后者 − 前者）」才能一眼对应到「新旧」，而不必去读每一条的键名。
STAGE_ORDER = ("base", "cpt_old", "cpt_new", "sft", "dpo")

#: 档位的中文名（报告用）。缺失的档位不显示，不猜。
STAGE_LABEL = {
    "base": "基座（char, e1e04d02）",
    "cpt_old": "旧 CPT（md-mix）",
    "cpt_new": "新 CPT（classics-mix, 376 步）",
    "sft": "SFT",
    "dpo": "DPO",
}

#: 乱猜基线。四个候选 ⇒ 0.25。报告里不允许出现别的基线值。
CHANCE = 0.25

#: 逐条路径与整批路径的允许偏差。同一份代码不应有偏差，1e-9 只是挡浮点尾数。
SELFCHECK_TOL = 1e-9

#: 子集：全量 / cloze 家族 / 代码家族。代码题是新尺子最有价值的部分，必须单独报。
SUBSETS = ("all", "cloze", "code")


def load_mc_items(path) -> list[dict]:
    """读 ``notes-probe.json``，把 ``mc`` 下的四份成品多选摊平成一张列表。

    每个条目补一个 ``subset``：``cloze``（填空白）或 ``code``（问输出 / 补代码行）。
    分组用原生的 ``kind``（``cloze_number_mc`` 这种）与 ``source``（来源笔记文件名），
    不另造标签 —— 报告里的分组名就是数据里的字段值。
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    out: list[dict] = []
    for family, rows in (payload.get("mc") or {}).items():
        for it in rows or []:
            row = dict(it)
            row["subset"] = "cloze" if str(family).startswith("cloze") else "code"
            out.append(row)
    return out


def metrics(rows: list[dict], hits: list[int], ranks: list[int]) -> dict:
    """子集的 n / acc（命中率）/ rank（平均名次）/ mrr。三个向量必须等长同序。"""
    n = len(rows)
    if n == 0:
        return {"n": 0, "acc": float("nan"), "rank": float("nan"), "mrr": float("nan")}
    return {"n": n, "acc": sum(hits) / n, "rank": sum(ranks) / n,
            "mrr": sum(1.0 / r for r in ranks) / n}


def group_metrics(rows: list[dict], hits: list[int], ranks: list[int], key: str) -> dict:
    """按 ``key`` 字段分组打表；大组在前（组顺序随数据，不手排）。"""
    buckets: dict[str, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        buckets[str(r.get(key, "?"))].append(i)
    return {name: metrics([rows[i] for i in idx], [hits[i] for i in idx],
                          [ranks[i] for i in idx])
            for name, idx in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))}


def score_stage(model, bundle, items: list[dict], *, device: str, amp: str,
                progress_every: int = 50) -> dict:
    """一档模型的逐条命中向量 + 子集指标 + 与整批调用的一致性对账。

    ⚠️ ``notes_probe.score_mc_items`` 里没有任何随机性，所以逐条与整批必须**逐位**
    相等。不一致说明判据被改过（比如有人给候选加了随机顺序），抛异常而不是记一笔。
    """
    import torch

    budget = max(1, int(getattr(model.config, "block_size", 1024)) - 32)
    hits: list[int] = []
    ranks: list[int] = []
    t0 = time.time()
    with torch.no_grad():
        for i, it in enumerate(items):
            r = NP.score_mc_items(model, bundle, [it], device=device, amp=amp)
            if not r["mc_n"]:
                raise ValueError(f"第 {i} 条没有候选：{it.get('kind')} {it.get('prompt', '')[:60]!r}")
            hits.append(1 if r["mc_acc"] >= 0.5 else 0)
            ranks.append(int(round(r["mc_rank"])))
            if progress_every and (i + 1) % progress_every == 0:
                print(f"      {i + 1}/{len(items)}  {time.time() - t0:.1f}s", flush=True)
        bulk = NP.score_mc_items(model, bundle, items, device=device, amp=amp)
    got = metrics(items, hits, ranks)
    drift = {"acc": abs(got["acc"] - bulk["mc_acc"]), "rank": abs(got["rank"] - bulk["mc_rank"]),
             "mrr": abs(got["mrr"] - bulk["mc_mrr"])}
    worst = max(drift.values())
    if worst > SELFCHECK_TOL:
        raise AssertionError(f"逐条与整批的判据漂移 {worst:.3e}：{drift}；{bulk} vs {got}")
    subsets = {}
    for name in SUBSETS:
        idx = [i for i, r in enumerate(items) if name == "all" or r["subset"] == name]
        subsets[name] = metrics([items[i] for i in idx], [hits[i] for i in idx],
                                [ranks[i] for i in idx])
        subsets[name]["hits"] = [hits[i] for i in idx]
        subsets[name]["ranks"] = [ranks[i] for i in idx]
    code_idx = [i for i, r in enumerate(items) if r["subset"] == "code"]
    return {"n": len(items), "budget": budget,
            # ⚠️ 这两个清单取自**判据自己**的记账（``score_mc_items`` 的返回），
            #    驱动里不再重算一遍截断算术 —— 重算就是两处判据漂移的入口。
            "truncated": len(bulk["mc_truncated_idx"]),
            "truncated_idx": bulk["mc_truncated_idx"],
            "truncated_items": [_brief(items[i], i) for i in bulk["mc_truncated_idx"]],
            "reserved": len(bulk["mc_reserved_idx"]),
            "reserved_idx": bulk["mc_reserved_idx"],
            "reserved_items": [_brief(items[i], i) for i in bulk["mc_reserved_idx"]],
            "hits": hits, "ranks": ranks,
            "bulk": {k: bulk[k] for k in ("mc_n", "mc_acc", "mc_rank", "mc_mrr")},
            "selfcheck": drift, "metrics": got, "subsets": subsets,
            "by_kind": group_metrics(items, hits, ranks, "kind"),
            # ⚠️ 代码题的按来源分组必须**只在代码子集内部**做：混着 cloze 报的话，
            #    「Python 那篇 47 条」里 42 条是代码、5 条是填空，两个家族的成绩会互相
            #    稀释，看不出「是不是只有那一篇的题会做」。
            "by_source": group_metrics(items, hits, ranks, "source"),
            "by_source_code": group_metrics([items[i] for i in code_idx],
                                            [hits[i] for i in code_idx],
                                            [ranks[i] for i in code_idx], "source"),
            "wall_s": round(time.time() - t0, 1)}


def run_eval(args) -> dict:
    """按 ``名字=路径`` 逐档加载 checkpoint、打分、落一份原始 JSON。"""
    from research import posttrain as PT
    from research.qualitative import resolve_checkpoint
    from research.sample import resolve_tokenizer

    import torch

    items = load_mc_items(args.items)
    if getattr(args, "limit", 0):
        items = items[:args.limit]        # 只给冒烟用：先跑通链路再上整批
    raw = json.loads(pathlib.Path(args.items).read_text(encoding="utf-8"))
    res: dict = {"items": str(args.items), "n_items": len(items), "chance": CHANCE,
                 "probe": {k: len(raw.get(k) or []) for k in
                           ("cloze", "code_run", "code_fill", "code_expr")},
                 "audit": raw.get("audit"), "probe_meta": raw.get("meta"),
                 "device": args.device, "amp": args.amp, "started": time.strftime("%F %T"),
                 "subset_sizes": dict(collections.Counter(it["subset"] for it in items)),
                 "kind_sizes": dict(collections.Counter(it["kind"] for it in items)),
                 "stages": {}, "checkpoints": {}}
    print(f"成品多选 {len(items)} 条（{res['subset_sizes']}）；设备 {args.device}", flush=True)
    for spec in args.stage:
        name, _, path = spec.partition("=")
        ck = resolve_checkpoint(path)
        if ck is None:
            raise SystemExit(f"找不到 checkpoint：{path}")
        model, meta = PT.load_ckpt(ck, args.device)
        model.eval()
        bundle = resolve_tokenizer(meta)
        n_par = sum(p.numel() for p in model.parameters())
        res["checkpoints"][name] = {
            "path": str(ck), "tokenizer": bundle.family, "params": n_par,
            "block_size": int(model.config.block_size),
            "tokenizer_name": meta.get("tokenizer_name"),
            "init": meta.get("init"), "steps": meta.get("steps")}
        print(f"  [{name}] {ck.name} 分词器={bundle.family} 参数={n_par:,} "
              f"block_size={model.config.block_size}", flush=True)
        res["stages"][name] = score_stage(model, bundle, items, device=args.device, amp=args.amp)
        st = res["stages"][name]
        print(f"    n={st['n']} 截断={st['truncated']} "
              f"acc={st['metrics']['acc']:.4f} rank={st['metrics']['rank']:.3f} "
              f"mrr={st['metrics']['mrr']:.3f}  自洽={max(st['selfcheck'].values()):.1e}",
              flush=True)
        del model
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()
    res["finished"] = time.strftime("%F %T")
    out = pathlib.Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"  → {out}", flush=True)
    # ⚠️ 必须返回 int：main 是 ``raise SystemExit(main())``，返回字典会被 Python
    #    打印到 stderr 并**以退出码 1 结束** —— 一个跑成功的评测看起来像失败。
    return 0


def _significance(hits_by_stage: dict, names: tuple) -> dict:
    """复用 ``posttrain_mc.significance``（Wilson 区间 + 逐对 McNemar 都在里面）。

    ⚠️ 必须先把 ``PTM.STAGES`` 换成本次的档位名：那里的定值是
    ``("base", "cpt", "sft", "dpo")``，而本次有**两档** CPT。不改的话
    ``significance`` 按名字过滤，会**静默丢掉** cpt_old / cpt_new，产出一张
    少了档位却看不出少了谁的表。用完立刻还原。
    """
    from research import posttrain_mc as PTM

    saved = PTM.STAGES
    try:
        PTM.STAGES = tuple(names)
        return PTM.significance(
            {"stages": {n: {"hits": list(hits_by_stage[n])} for n in names}})
    finally:
        PTM.STAGES = saved


def build_report(ev: dict) -> dict:
    """由原始评测 JSON 汇总出表 + 配对检验 + 由数据算出的判定（不手写数字）。"""
    from research import posttrain_mc as PTM

    names = [s for s in STAGE_ORDER if s in ev["stages"]]
    names += [s for s in ev["stages"] if s not in STAGE_ORDER]
    sig: dict = {}
    for sub in SUBSETS:
        hits = {n: ev["stages"][n]["subsets"][sub]["hits"] for n in names}
        # ⚠️ 空子集必须先拦掉：``posttrain_mc.significance`` 里直接做 sum(h)/len(h)，
        #    喂空 hits 会抛 ZeroDivisionError 而不是给一张空表。
        if not next(iter(hits.values()), None):
            sig[sub] = {"ci95": {}, "pairs": {}, "alpha": 0.05, "skipped": "该子集为空"}
            continue
        sig[sub] = _significance(hits, names)
    rep = {"stages": names, "stage_labels": {n: STAGE_LABEL.get(n, n) for n in names},
           "n_items": ev["n_items"], "chance": ev["chance"], "device": ev["device"],
           "amp": ev["amp"], "subset_sizes": ev["subset_sizes"],
           "kind_sizes": ev["kind_sizes"], "checkpoints": ev["checkpoints"],
           "probe": ev.get("probe"), "audit": ev.get("audit"),
           "probe_meta": ev.get("probe_meta"),
           "selfcheck": {n: max(ev["stages"][n]["selfcheck"].values()) for n in names},
           "selfcheck_tol": SELFCHECK_TOL,
           "truncated": {n: ev["stages"][n]["truncated"] for n in names},
           "truncated_idx": {n: ev["stages"][n].get("truncated_idx", []) for n in names},
           "reserved": {n: ev["stages"][n].get("reserved", 0) for n in names},
           "reserved_idx": {n: ev["stages"][n].get("reserved_idx", []) for n in names},
           "truncated_items": {n: ev["stages"][n].get("truncated_items", []) for n in names},
           "subset_metrics": {sub: {n: ev["stages"][n]["subsets"][sub] for n in names}
                              for sub in SUBSETS},
           "by_kind": {n: ev["stages"][n]["by_kind"] for n in names},
           "by_source": {n: ev["stages"][n]["by_source"] for n in names},
           "by_source_code": {n: ev["stages"][n].get("by_source_code", {}) for n in names},
           "significance": sig}
    rep["verdict"] = _verdicts(rep, PTM)
    return rep


def _verdicts(rep: dict, PTM) -> dict:
    """把「尺子有没有分辨力」「CPT 有没有买到知识」变成由数据算出的布尔量。

    判据全部写在这里、只用 Wilson 区间与 McNemar（都是 ``posttrain_mc`` 里现成的）：
    某档「高于乱猜」= 0.25 落在它的 95% Wilson 区间**之外**；「无分辨力」= 全部档位的
    区间都包住 0.25 且档位极差小于 1 道题（1/n）。
    """
    names, chance = rep["stages"], rep["chance"]
    out = {"chance": chance, "tolerance_one_item": 1.0 / rep["n_items"], "subsets": {}}
    for sub in SUBSETS:
        hits = {n: rep["subset_metrics"][sub][n]["hits"] for n in names}
        n = len(next(iter(hits.values()), []))
        if n == 0:
            out["subsets"][sub] = {
                "n": 0, "note": "子集为空，未做任何检验", "ci95": {}, "acc": {},
                "above_chance": [], "below_chance": [], "all_within_chance": False,
                "spread": float("nan"), "spread_within_one_item": False,
                "significant_pairs_bonferroni": [], "n_pairs": 0,
                "alpha_bonferroni": float("nan")}
            continue
        ci = {n_: PTM.wilson_ci(sum(hits[n_]), len(hits[n_])) for n_ in names}
        acc = {n_: sum(hits[n_]) / len(hits[n_]) for n_ in names}
        above = [n_ for n_ in names if ci[n_][0] > chance]
        below = [n_ for n_ in names if ci[n_][1] < chance]
        spread = (max(acc.values()) - min(acc.values())) if acc else float("nan")
        pairs = rep["significance"][sub]["pairs"]
        alpha_bonf = 0.05 / max(1, len(pairs))
        sig_pairs = [k for k, v in pairs.items() if v["p"] < alpha_bonf]
        out["subsets"][sub] = {
            "n": n, "ci95": {n_: [round(v, 4) for v in ci[n_]] for n_ in names},
            "acc": {n_: round(v, 4) for n_, v in acc.items()},
            "above_chance": above, "below_chance": below,
            "all_within_chance": len(above) == 0 and len(below) == 0,
            "spread": round(spread, 4),
            "spread_within_one_item": spread <= out["tolerance_one_item"],
            "significant_pairs_bonferroni": sig_pairs,
            "n_pairs": len(pairs), "alpha_bonferroni": round(alpha_bonf, 5),
        }
    # 代码子集 vs cloze 子集：两者是**不同的题**，没有配对检验可用，
    # 所以只报差值 + 两个 Wilson 区间是否重叠（都由数据算出，不做推断）。
    ac, az = out["subsets"]["code"], out["subsets"]["cloze"]
    out["code_vs_cloze"] = {}
    for n_ in names:
        if n_ not in ac["acc"] or n_ not in az["acc"]:
            continue
        lo_c, hi_c = ac["ci95"].get(n_, [None, None])
        lo_z, hi_z = az["ci95"].get(n_, [None, None])
        overlap = None
        if None not in (lo_c, hi_c, lo_z, hi_z):
            overlap = not (hi_c < lo_z or hi_z < lo_c)
        out["code_vs_cloze"][n_] = {
            "acc_code": ac["acc"][n_], "acc_cloze": az["acc"][n_],
            "delta_code_minus_cloze": round(ac["acc"][n_] - az["acc"][n_], 4),
            "ci95_overlap": overlap}
    out["base_vs"] = {}
    for sub in SUBSETS:
        pairs = rep["significance"][sub]["pairs"]
        for other in names:
            if other == "base":
                continue
            key = f"base-{other}"
            if key in pairs:
                out["base_vs"][f"{sub}:{key}"] = pairs[key]
            elif f"{other}-base" in pairs:
                v = pairs[f"{other}-base"]
                out["base_vs"][f"{sub}:{key}"] = {"p": v["p"], "delta": -v["delta"]}
    cpt_new = out["base_vs"].get("all:base-cpt_new")
    out["cpt_new_buys_knowledge"] = (
        None if cpt_new is None else
        {"significant_at_0.05": cpt_new["p"] < 0.05, "delta_acc": cpt_new["delta"],
         "p": cpt_new["p"], "significant_after_bonferroni":
             cpt_new["p"] < out["subsets"]["all"]["alpha_bonferroni"]})
    return out


def _fmt(x, nd=4) -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and x != x:
        return "NaN"
    return f"{x:.{nd}f}"


def _brief(item: dict, idx: int) -> dict:
    """一条题的最小身份（下标 + 家族 + 来源笔记），用于报告里逐个点名。"""
    return {"idx": idx, "kind": item.get("kind", "?"), "source": item.get("source", "?")}


def _mc_family(kind: str) -> str:
    """原子 kind（``code_fill_mc``）→ 家族（``code_fill``）；对不上就给 ``other``。"""
    for fam in ("code_run", "code_fill", "code_expr", "cloze"):
        if str(kind).startswith(fam):
            return fam
    return "other"


def render_md(rep: dict) -> str:
    """排报告（所有数字来自 ``build_report`` 的字典，不手写）。"""
    names, labels = rep["stages"], rep["stage_labels"]
    # ⚠️ 档数由 ``stages`` 派生，不许写死：这条线不只服务五档（SFT 批量那次是 3 档），
    # 写死「五档」时那份 3 档的报告会顶着一个假标题，而其余每个数字都是对的。
    L: list[str] = [f"# 笔记探针（notes_probe）在 {len(names)} 档 checkpoint 上的分辨力评测", ""]
    L.append(f"- 题量：成品多选 {rep['n_items']} 条"
             f"（cloze {rep['subset_sizes'].get('cloze', 0)} / "
             f"code {rep['subset_sizes'].get('code', 0)}）；乱猜基线 {rep['chance']:.2f}")
    L.append(f"- 设备 {rep['device']}，amp={rep['amp']}；"
             f"判据只有一份：`notes_probe.score_mc_items`")
    L.append("")
    L.append("| 档位 | 权重 | 参数 | 分词器 | block_size |")
    L.append("|---|---|---:|---|---:|")
    for n in names:
        c = rep["checkpoints"][n]
        L.append(f"| {labels[n]} | `{pathlib.Path(c['path']).name}` | {c['params']:,} | "
                 f"{c['tokenizer']} | {c['block_size']} |")
    L.append("")
    L.append("## 尺子的构成（本次实际评的那批题）")
    L.append("")
    L.append("| 家族 | 原始题（cloze/run/fill/expr） | 成品多选 | 多选留存率 |")
    L.append("|---|---:|---:|---:|")
    mc_by_family = collections.Counter(
        _mc_family(k) for k, v in (rep["kind_sizes"] or {}).items() for _ in range(v))
    for fam in ("cloze", "code_run", "code_fill", "code_expr"):
        prim = (rep["probe"] or {}).get(fam, 0)
        keep = mc_by_family.get(fam, 0)
        L.append(f"| {fam} | {prim} | {keep} | "
                 f"{(keep / prim if prim else float('nan')):.3f} |")
    L.append("")
    au = rep.get("audit") or {}
    bad = {k: len(v) for k, v in au.items() if k != "n" and v}
    L.append(f"审计：{au.get('n', '—')} 条原始题，违规 {sum(bad.values())} 项"
             + (f"（{json.dumps(bad, ensure_ascii=False)}）" if bad else "（0 违规）"))
    pm = rep.get("probe_meta") or {}
    if pm:
        L.append(f"题源：{pm.get('n_notes')} 篇学习笔记（题面从未进过训练语料）；"
                 f"seed={pm.get('seed')}，干扰项 {pm.get('n_distractors')} 个，"
                 f"execute={pm.get('execute')}")
    L.append("")
    L.append("## 表 1  主表：档位 ×（mc_acc / mc_rank / mc_mrr）")
    for sub in SUBSETS:
        title = {"all": "全量", "cloze": "cloze 子集", "code": "代码子集"}[sub]
        n = rep["subset_metrics"][sub][names[0]]["n"]
        L.append("")
        L.append(f"**{title}（n={n}）**")
        L.append("")
        L.append("| 档位 | mc_acc | mc_rank | mc_mrr | 95% Wilson（acc） |")
        L.append("|---|---:|---:|---:|---|")
        for s in names:
            m = rep["subset_metrics"][sub][s]
            ci = rep["significance"][sub]["ci95"].get(s) or {}
            L.append(f"| {labels[s]} | {_fmt(m['acc'])} | {_fmt(m['rank'], 3)} | "
                     f"{_fmt(m['mrr'], 3)} | "
                     f"[{_fmt(ci.get('lo'), 3)}, {_fmt(ci.get('hi'), 3)}] |")
    L.append("")
    L.append("## 表 2  配对 McNemar（同一批题；Δ = 后者 − 前者，全部以 base 为参照）")
    for sub in SUBSETS:
        title = {"all": "全量", "cloze": "cloze 子集", "code": "代码子集"}[sub]
        L.append("")
        L.append(f"**{title}**")
        L.append("")
        L.append("| 对比 | Δacc | p | 0.05 下显著 | Bonferroni 后显著 |")
        L.append("|---|---:|---:|:---:|:---:|")
        v = rep["verdict"]["subsets"][sub]
        for k, pv in rep["significance"][sub]["pairs"].items():
            L.append(f"| {k} | {pv['delta']:+.4f} | {pv['p']:.4f} | "
                     f"{'**是**' if pv['p'] < 0.05 else '否'} | "
                     f"{'**是**' if pv['p'] < v['alpha_bonferroni'] else '否'} |")
        L.append("")
        # ⚠️ 不用 significance() 自带的那句 note：它写死了「同一批 100 题」，
        #    而本次 n 是 232。数字只能来自本次数据。
        if v["n"]:
            L.append(f"（p 为配对 McNemar；n={v['n']} 时 1 道题 = {1.0 / v['n']:.4f}；"
                     f"共 {v['n_pairs']} 对，Bonferroni 阈值 {v['alpha_bonferroni']}）")
        else:
            L.append(f"（{v.get('note', '子集为空')}）")
    L.append("")
    L.append("## 表 3  分辨力判定（由数据算出，不是写的）")
    L.append("")
    L.append("| 子集 | n | acc 极差 | 极差 ≤ 1 道题 | 全部档位区间包住 0.25 | 高于乱猜的档 | 低于乱猜的档 |")
    L.append("|---|---:|---:|:---:|:---:|---|---|")
    for sub in SUBSETS:
        v = rep["verdict"]["subsets"][sub]
        L.append(f"| {sub} | {v['n']} | {v['spread']:.4f} | "
                 f"{'是' if v['spread_within_one_item'] else '否'} | "
                 f"{'**是**' if v['all_within_chance'] else '否'} | "
                 f"{', '.join(v['above_chance']) or '无'} | "
                 f"{', '.join(v['below_chance']) or '无'} |")
    L.append("")
    ck = rep["verdict"].get("cpt_new_buys_knowledge")
    if ck:
        L.append("**base vs 新 CPT（全量）**：Δacc "
                 f"{ck['delta_acc']:+.4f}，p = {ck['p']:.4f}，0.05 下显著 = "
                 f"{'是' if ck['significant_at_0.05'] else '否'}，"
                 f"Bonferroni 后显著 = "
                 f"{'是' if ck['significant_after_bonferroni'] else '否'}。")
        L.append("")
    L.append("## 表 3b  代码子集 vs cloze 子集（两组是**不同的题**，无配对检验；只报差值与区间是否重叠）")
    L.append("")
    L.append("| 档位 | cloze acc | 代码 acc | Δ（代码 − cloze） | 两个 95% 区间是否重叠 |")
    L.append("|---|---:|---:|---:|:---:|")
    for n_ in names:
        d = rep["verdict"]["code_vs_cloze"].get(n_)
        if not d:
            continue
        L.append(f"| {labels[n_]} | {_fmt(d['acc_cloze'])} | {_fmt(d['acc_code'])} | "
                 f"{d['delta_code_minus_cloze']:+.4f} | "
                 f"{'是' if d['ci95_overlap'] else '**否**'} |")
    L.append("")
    L.append("## 表 4  按原子家族（kind）分组")
    kinds = list(rep["by_kind"][names[0]])
    L.append("")
    L.append("| kind | n | " + " | ".join(labels[n] for n in names) + " |")
    L.append("|---|---:|" + "---:|" * len(names))
    for k in kinds:
        n = rep["by_kind"][names[0]][k]["n"]
        L.append(f"| {k} | {n} | " + " | ".join(
            _fmt(rep["by_kind"][s][k]["acc"]) for s in names) + " |")
    L.append("")
    L.append("## 表 5  按来源笔记分组（acc；n 取该笔记的题数）")
    L.append("")
    srcs = list(rep["by_source"][names[0]])
    L.append("| 来源笔记 | n | " + " | ".join(labels[n] for n in names) + " |")
    L.append("|---|---:|" + "---:|" * len(names))
    for s_ in srcs:
        n = rep["by_source"][names[0]][s_]["n"]
        L.append(f"| {s_} | {n} | " + " | ".join(
            _fmt(rep["by_source"][st][s_]["acc"]) for st in names) + " |")
    L.append("")
    L.append("## 表 5b  代码子集内部、按来源笔记分组（问「是不是只有那一篇的题会做」）")
    L.append("")
    srcs = list(rep["by_source_code"][names[0]]) or []
    if srcs:
        L.append("| 来源笔记 | n（代码题） | " + " | ".join(labels[n] for n in names) + " |")
        L.append("|---|---:|" + "---:|" * len(names))
        for s_ in srcs:
            n = rep["by_source_code"][names[0]][s_]["n"]
            L.append(f"| {s_} | {n} | " + " | ".join(
                _fmt(rep["by_source_code"][st][s_]["acc"]) for st in names) + " |")
    else:
        L.append("（代码子集为空）")
    L.append("")
    L.append("## 表 6  逐条/整批两条路径的对账，与题面截断")
    L.append("")
    L.append("| 档位 | block_size−32 | 被左截断的题数 | 逐条汇总 vs 整批调用（acc/rank/mrr 最大偏差） | 因让位而多截的条目 |")
    L.append("|---|---:|---:|---:|---|")
    for n in names:
        c = rep["checkpoints"][n]
        L.append(f"| {labels[n]} | {c['block_size'] - 32} | {rep['truncated'][n]} | "
                 f"{rep['selfcheck'][n]:.1e} | "
                 f"{', '.join(f'#{i}' for i in rep['reserved_idx'][n]) or '—'} |")
    L.append("")
    L.append(f"（「逐条汇总 vs 整批调用」这一列**按定义应当是 0**：两条路径调用的是同一个 "
             f"`notes_probe.score_mc_items`，逐条那一条只是为了拿到配对检验要用的逐条命中"
             f"向量；偏差超过 {rep['selfcheck_tol']:g} 时 `run` 直接抛 AssertionError、"
             f"不写产物 —— 所以 0 是**通过**，不是「没测到」。可检出的最小差异是 1 道题 "
             f"= {1.0 / rep['n_items']:.4f}，是那个阈值的 {1.0 / rep['n_items'] / rep['selfcheck_tol']:.0e} 倍。）")
    L.append("")
    L.append(f"（截断按 `score_mc_items` 的做法从左边砍、保留靠近答案的尾部；"
             f"题面预算还要先扣掉最长候选 —— 否则 992 + 38 = 1030 > 1024，整条输入超长，"
             f"`models/gpt.py` 的 `assert T <= block_size` 当场抛错。「因让位而多截的条目」"
             f"是因此多截了几个 token 的那几条，见 `tests/test_notes_probe.py` 的同名回归测试。）")
    tr = rep.get("truncated_items") or {}
    if tr.get(names[0]):
        L.append("")
        L.append("被左截断的那几条是："
                 + "; ".join(f"#{r['idx']} {r['kind']}（{r['source']}）" for r in tr[names[0]]))
    return "\n".join(L) + "\n"


def cmd_report(args) -> int:
    """读原始评测 JSON，出汇总 JSON + markdown（不碰 GPU，可反复重跑）。"""
    ev = json.loads(pathlib.Path(args.eval_json).read_text(encoding="utf-8"))
    rep = build_report(ev)
    md = render_md(rep)
    for p, text in ((args.out_json, json.dumps(rep, ensure_ascii=False, indent=1)),
                    (args.out_md, md)):
        if not p:
            continue
        pp = pathlib.Path(p)
        pp.parent.mkdir(parents=True, exist_ok=True)
        pp.write_text(text, encoding="utf-8", newline="\n")
        print(f"  → {pp}")
    print(md)
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="笔记探针在多档 checkpoint 上的评测与显著性")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="逐档打分，落原始 JSON")
    r.add_argument("--stage", action="append", required=True,
                   help="形如 base=/path/to.pt（可重复，顺序不限）")
    r.add_argument("--items", default=str(HERE / "results" / "notes-probe.json"))
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--amp", default="bf16")
    r.add_argument("--limit", type=int, default=0, help="只评前 N 条（0 = 全部，冒烟用）")
    r.add_argument("--out-json", required=True)
    r.set_defaults(fn=run_eval)

    q = sub.add_parser("report", help="由原始 JSON 出表与显著性报告")
    q.add_argument("--eval-json", required=True)
    q.add_argument("--out-json", default=None)
    q.add_argument("--out-md", default=None)
    q.set_defaults(fn=cmd_report)

    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
