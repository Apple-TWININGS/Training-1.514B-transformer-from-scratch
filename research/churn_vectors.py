"""逐条预测向量：把「换手量」分解成「同变体内不同 seed」与「不同变体」。

为什么需要这个模块
------------------
论文里最有分量的正面结论是「BPB 说它们一样，但它们不是同一个模型」：
旧写法是「15 对里 12 对 BPB 并列，换手率 25.9%–46.6%，噪声底只有 1.7%」。
**那个对照是错的**：分解后**纯 seed 的地板就有 19.4%**（种内中位，18 对），
而跨变体中位 **34.9%**（45 对），差 +15.5pp、p = 1/20001 —— 地板比 amp
噪声底 1.7% 高一个数量级，25.9%–46.6% 与 1.7% 不能并排引用。

**而且旧结论是脏的** —— 每变体只有一个 seed 的权重，「换手」里同时装着
tokenizer 与 seed 两样东西，拆不开。

本模块补上分解用的那半边：让每个 run 都用**它自己的权重**在
``research/results/notes-probe.json`` 的 232 条成品多选上做一次前向，
落盘逐条 ``hits`` / ``ranks``。有了 (变体, seed) 两个维度的向量，就能把
「换手率」分给两类配对：

* **种内**（同变体、不同 seed）：纯种子效应 —— 这是信号的**地板**；
* **跨变体**（同 seed、不同变体）：tokenizer 效应 —— 这是论文要争的东西。

复用而不是另写一套
------------------
* 打分**逐字复用** ``research.notes_probe_eval.run_eval``：它内部走
  ``notes_probe.score_mc_items``（代码题题面超 block_size，直接喂
  ``posttrain.mc_accuracy`` 会 ``AssertionError``），并自带「逐条 vs 整批」
  的 1e-9 对账 —— 不一致直接抛，不写产物。本模块只负责遍历与落盘。
* 换手判据**逐字复用** ``research.probe_churn.pair_stats``（掉/得/换手/净差/
  McNemar b、c/名次均变），不自造。
* ``amp`` 与换手量那轮一致：**bf16**（那一轮的 ``tokenizer-churn-eval.json``
  记的就是 ``amp="bf16"``；fp32 那档是同一组权重的噪声底对照，不动它）。

用法::

    python -m research.churn_vectors run \\
        --results research/results/pilot-l.jsonl \\
        --results research/results/pilot-l-s2.jsonl \\
        --out-dir research/results/l-s2-vectors --amp bf16 --device cuda:0

    python -m research.churn_vectors compare \\
        --dir research/results/l-s2-vectors \\
        --reconcile-against research/results/tokenizer-churn-eval.json \\
        --out-json research/results/l-s2-churn-decomp.json \\
        --out-md   research/results/l-s2-churn-decomp.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import statistics as st
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research.jsonl import describe_bad, read_jsonl  # noqa: E402
from research.probe_churn import pair_stats  # noqa: E402

#: 逐条向量必须用同一批题。题目一旦变，``hits[i]`` 就不再指同一道题。
DEFAULT_ITEMS = "research/results/notes-probe.json"

#: 参与打分的代码指纹：这些文件任一变了，新向量与旧向量就不可比。
#: 含本模块自己 —— 换手率的算法若改了，旧向量同样失效。
CODE_FILES = ("research/notes_probe.py", "research/notes_probe_eval.py",
              "models/gpt.py", "research/posttrain.py", "research/sample.py",
              "research/churn_vectors.py", "research/probe_churn.py")

#: 分数自洽容差，抄自 ``notes_probe_eval.SELFCHECK_TOL`` —— 那边是唯一来源。
SELFCHECK_TOL = 1e-9


def canon(name: str) -> str:
    """``bpe-4000`` → ``bpe4000``：stage 名与变体名对齐用（与换手量那轮同规则）。"""
    return re.sub(r"[^a-z0-9]", "", str(name).lower().lstrip("l_").replace("l_", ""))


def stage_name(variant: str, seed: int) -> str:
    """``(bpe-4000, 3)`` → ``L_bpe4000_s3``。

    ⚠️ seed 必须进名字。换手量那轮用的是 ``L_char`` 这种**不带 seed** 的名字，
    而那正是「拆不开」的根源：名字里没有 seed，两个 seed 就会被当成同一档。
    """
    return f"L_{canon(variant)}_s{int(seed)}"


def sha256_of(path: pathlib.Path, *, text: bool = True) -> str:
    """文件哈希。``text=True`` 时**先做 LF 归一化**。

    ⚠️ 归一化不是洁癖，是这条溯源唯一能用的前提：训练机上的 ``.py`` / ``.json``
    是从 Windows 传上去的，带 CRLF，而本地是 LF。按原始字节哈希，两台机器会给出
    **两个不同的指纹**，于是「同一份代码/同一批题」这句话看起来永远不成立。
    实测：远端 notes-probe.json 原始 704,605 B、LF 后 695,096 B，两个哈希完全不同。
    二进制（checkpoint）**必须**按原始字节 —— 归一化会得到一个假指纹。
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk.replace(b"\r\n", b"\n") if text else chunk)
    return h.hexdigest()


#: 写进每个向量文件的溯源字段。``checkpoint_sha256`` 是**每 run 各不相同**的。
PROVENANCE_KEYS = ("amp", "items_sha256", "code_sha256", "checkpoint_sha256")

#: 必须**全目录一致**的溯源键：题、判分代码、精度。任一不同就不能合并。
IDENTITY_KEYS = ("amp", "items_sha256", "code_sha256")


def pending_runs(results: list[pathlib.Path], out_dir: pathlib.Path,
                 force: bool) -> tuple[list[dict], dict]:
    """扫结果文件，挑出「有 checkpoint 且还没算过逐条向量」的 run。

    只认 ``checkpoint`` 非空的 run —— 没有权重就没有向量，这是硬前提而不是
    可以跳过的步骤（一个 run 缺向量会让分解少一格，而报告上不会显示异常）。
    """
    seen: dict[str, dict] = {}
    jobs: list[dict] = []
    no_ck = 0
    for p in results:
        rows, report = read_jsonl(p, require=("run_id", "variant", "seed", "val_bpb"))
        describe_bad(report)
        for r in rows:
            rid = str(r["run_id"])
            if rid in seen:
                continue
            seen[rid] = r
            if not r.get("checkpoint"):
                no_ck += 1
                continue
            v, s = str(r["variant"]), int(r["seed"])
            target = out_dir / f"{v}-s{s}.json"
            jobs.append({"run_id": rid, "variant": v, "seed": s,
                         "checkpoint": str(r["checkpoint"]),
                         "stage": stage_name(v, s), "out": str(target),
                         "done": target.is_file() and not force})
    return jobs, {"n_runs_with_ckpt": len(jobs), "n_runs_without_ckpt": no_ck}


def cmd_run(args) -> int:
    """逐 run 打分，每 run 落一份 JSON（可续跑：已存在就跳过）。"""
    import argparse as ap

    from research import notes_probe_eval as NPE

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, meta = pending_runs([pathlib.Path(x) for x in args.results], out_dir, args.force)
    todo = [j for j in jobs if not j["done"]]
    print(f"  有 checkpoint 的 run {meta['n_runs_with_ckpt']} 个"
          f"（无 checkpoint 跳过 {meta['n_runs_without_ckpt']} 个）；待算 {len(todo)} 个")
    for j in jobs:
        print(f"    {'已有' if j['done'] else '待算'}  {j['stage']:<16} {j['checkpoint']}")
    if not todo:
        print("  没有要算的，退出")
        return 0

    items = pathlib.Path(args.items)
    items_sha = sha256_of(items)
    code_sha = {}
    for f in CODE_FILES:
        p = PROJECT / f
        if p.is_file():
            code_sha[f] = sha256_of(p)
    for i, j in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {j['stage']}  ← {pathlib.Path(j['checkpoint']).name}", flush=True)
        ns = ap.Namespace(items=str(items), limit=0, device=args.device, amp=args.amp,
                          stage=[f"{j['stage']}={j['checkpoint']}"], out_json=j["out"])
        t0 = time.time()
        NPE.run_eval(ns)
        # 在既有产物上**追加**一段溯源，不改 NPE 的代码：那一步的判据只能有一份。
        d = json.loads(pathlib.Path(j["out"]).read_text(encoding="utf-8"))
        d["provenance"] = {
            "amp": args.amp, "items": str(items), "items_sha256": items_sha,
            "code_sha256": code_sha, "variant": j["variant"], "seed": j["seed"],
            "run_id": j["run_id"], "checkpoint": j["checkpoint"],
            "checkpoint_sha256": sha256_of(pathlib.Path(j["checkpoint"]), text=False),
            "produced": time.strftime("%F %T"), "wall_s": round(time.time() - t0, 1),
        }
        pathlib.Path(j["out"]).write_text(
            json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        worst = max(d["stages"][j["stage"]]["selfcheck"].values())
        if worst > SELFCHECK_TOL:
            raise AssertionError(f"{j['stage']} 逐条 vs 整批漂移 {worst:.3e} > {SELFCHECK_TOL}")
    print(f"\n  完成 {len(todo)} 个 → {out_dir}")
    return 0


def load_vectors(dir_path: pathlib.Path) -> dict[str, dict]:
    """读逐条向量目录 → ``{stage: {...}}``，并核溯源是否同源。

    ⚠️ ``checkpoint_sha256`` **故意不在**一致性检查里 —— 每个 run 的权重本来就该不同，
    要求它一致是写错了（第一版就是这样，于是 18 条向量永远合并不了，报错还长得像
    「题源不一致」）。对它做的是**反向**检查：checkpoint 必须两两不同，否则就是把
    同一组权重的两次打分当成两个 run，「跨 seed 换手」会被算成一个假的小数。
    """
    out: dict[str, dict] = {}
    shas: dict[str, set] = {k: set() for k in IDENTITY_KEYS}
    ckpts: list[str] = []
    for f in sorted(dir_path.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        prov = d.get("provenance") or {}
        for k in IDENTITY_KEYS:
            if prov.get(k):
                val = json.dumps(prov[k], sort_keys=True) if isinstance(prov[k], dict) else prov[k]
                shas[k].add(val)
        if prov.get("checkpoint_sha256"):
            ckpts.append(str(prov["checkpoint_sha256"]))
        for st, body in d["stages"].items():
            out[st] = {
                "file": f.name, "variant": prov.get("variant"), "seed": prov.get("seed"),
                "amp": d.get("amp") or prov.get("amp"),
                "checkpoint": (d.get("checkpoints") or {}).get(st, {}).get("path"),
                "hits": list(body["hits"]), "ranks": list(body["ranks"]),
                "subsets": {k: {"hits": list(v["hits"]), "ranks": list(v["ranks"])}
                            for k, v in body["subsets"].items()},
            }
    bad = {k: sorted(v) for k, v in shas.items() if len(v) > 1}
    if bad:
        raise AssertionError(
            f"逐条向量不是同一批题/同一份代码/同一个 amp，不能合并：{bad}"
        )
    dup_ck = sorted({c for c in ckpts if ckpts.count(c) > 1})
    if dup_ck:
        raise AssertionError(
            f"有两个 run 用了**同一个** checkpoint（{dup_ck}）—— "
            f"那会把同一组权重的两次打分当成两个 run"
        )
    return out


def reconcile(vec: dict[str, dict], hist_path: pathlib.Path) -> dict:
    """与换手量那一轮的既有产物**逐位对账** —— 这是自证可比性的关键一步。

    那份 JSON 的 stage 名不带 seed（``L_char``），一律视为 **seed 0**；
    重命名写进产物，免得日后有人以为我改了题或改了判据。
    """
    if not hist_path.is_file():
        return {"available": False, "path": str(hist_path)}
    h = json.loads(hist_path.read_text(encoding="utf-8"))
    rows = []
    n_ok = n_mis = n_missing = 0
    for st, body in h["stages"].items():
        mine = vec.get(f"{st}_s0")
        if mine is None:
            n_missing += 1
            rows.append({"hist_stage": st, "mine": None, "match_hits": None,
                         "match_ranks": None})
            continue
        hh, hr = list(body["hits"]), list(body["ranks"])
        mh, mr = mine["hits"], mine["ranks"]
        ok_h, ok_r = hh == mh, hr == mr
        if ok_h and ok_r:
            n_ok += 1
        else:
            n_mis += 1
        rows.append({"hist_stage": st, "mine": f"{st}_s0", "match_hits": ok_h,
                     "match_ranks": ok_r, "n_items": len(hh),
                     "n_diff_hits": sum(1 for a, b in zip(hh, mh) if a != b),
                     "n_diff_ranks": sum(1 for a, b in zip(hr, mr) if a != b)})
    return {"available": True, "path": str(hist_path), "hist_amp": h.get("amp"),
            "n_stages": len(h["stages"]), "n_matched_bitwise": n_ok,
            "n_mismatched": n_mis, "n_not_yet_scored": n_missing, "rows": rows,
            "all_match": n_mis == 0 and n_missing == 0}


def classify_pairs(vec: dict[str, dict]) -> dict[str, list[dict]]:
    """把 232 题上的配对分成三类：种内 / 跨变体 / 两者都不同。

    跨变体那类**只在同 seed 内比**（``s_gap == 0``）—— 混着比就又把 seed 装进去了，
    而那正是要拆开的东西。
    """
    stages = sorted(vec)
    groups: dict[str, list[dict]] = {"within_variant": [], "across_variant_same_seed": [],
                                     "across_both": []}
    for i, a in enumerate(stages):
        for b in stages[i + 1:]:
            va, vb = vec[a], vec[b]
            st = pair_stats(va["hits"], vb["hits"], va["ranks"], vb["ranks"])
            row = dict(st, a=a, b=b, variant_a=va["variant"], variant_b=vb["variant"],
                       seed_a=va["seed"], seed_b=vb["seed"],
                       ckpt_a=va["checkpoint"], ckpt_b=vb["checkpoint"])
            if va["variant"] == vb["variant"]:
                groups["within_variant"].append(row)
            elif va["seed"] == vb["seed"]:
                groups["across_variant_same_seed"].append(row)
            else:
                groups["across_both"].append(row)
    return groups


def subset_pairs(vec: dict[str, dict], subset: str) -> dict[str, list[dict]]:
    """同上，但在指定子集（all / cloze / code）上 —— 换手量在代码题上最剧烈。"""
    if subset == "all":
        return classify_pairs(vec)
    sub = {s: {"hits": v["subsets"][subset]["hits"], "ranks": v["subsets"][subset]["ranks"],
               "variant": v["variant"], "seed": v["seed"], "checkpoint": v["checkpoint"]}
           for s, v in vec.items() if subset in v["subsets"]}
    return classify_pairs(sub)


def perm_test(within: list[float], across: list[float], n_perm: int = 20000,
              seed: int = 20261005) -> dict:
    """「跨变体换手 > 种内换手」的置换检验（统计量 = 中位数之差）。

    预先定死统计量与方向：种内换手是**地板**，若跨变体并不比它高，
    「BPB 分不开而模型不是同一个」就没有落脚点。用中位数而不是均值，
    免得被个别 46% 的极端对拉走。n 都很小，所以报的 p 只能当量级读。
    """
    if not within or not across:
        return {"available": False, "n_within": len(within), "n_across": len(across)}
    observed = st.median(across) - st.median(within)
    pool = list(within) + list(across)
    na = len(across)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if st.median(pool[:na]) - st.median(pool[na:]) >= observed - 1e-15:
            ge += 1
    return {"available": True, "statistic": "median(跨变体) − median(种内)",
            "observed": observed, "n_within": len(within), "n_across": len(across),
            "n_perm": n_perm, "p_perm": (ge + 1) / (n_perm + 1)}


def _rate_stats(rows: list[dict], field: str = "flip_rate") -> dict:
    xs = [r[field] for r in rows]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "min": min(xs), "median": st.median(xs), "max": max(xs),
            "mean": st.fmean(xs)}


def coverage(vec: dict[str, dict]) -> dict:
    """每个变体拿到了哪几个 seed，以及覆盖是否**参差**。

    ⚠️ 参差必须报出来：少一个向量不会报错，只会让那一格的种内配对从 3 对变成 1 对，
    而中位数照样算得出来 —— 于是「种内底色」被静默地换了样本。
    """
    by: dict[str, list[int]] = {}
    for v in vec.values():
        by.setdefault(str(v["variant"]), []).append(int(v["seed"]))
    for k in by:
        by[k] = sorted(by[k])
    counts = {len(s) for s in by.values()}
    return {"per_variant_seeds": {k: by[k] for k in sorted(by)},
            "ragged": len(counts) > 1,
            "n_seeds_min": min(counts) if counts else 0,
            "n_seeds_max": max(counts) if counts else 0}


def cmd_compare(args) -> int:
    """出分解表：种内底色 vs 跨变体信号，并附与既有产物的逐位对账。"""
    vec = load_vectors(pathlib.Path(args.dir))
    if not vec:
        raise SystemExit(f"{args.dir} 里没有逐条向量")
    cov = coverage(vec)
    if cov["ragged"]:
        print(f"  ⚠️ 每个变体的 seed 覆盖参差不齐：{cov['per_variant_seeds']}")
        print("     种内配对的分母会随变体而变，中位数不是同一个样本上的量。")
    res: dict = {
        "dir": args.dir, "n_stages": len(vec),
        "n_variants": len({v["variant"] for v in vec.values()}),
        "n_seeds": len({v["seed"] for v in vec.values()}),
        "seeds": sorted({v["seed"] for v in vec.values()}),
        "amp": sorted({str(v["amp"]) for v in vec.values()}),
        "stages": sorted(vec), "coverage": cov,
        "reconcile": reconcile(vec, pathlib.Path(args.reconcile_against))
        if args.reconcile_against else {"available": False},
        "subsets": {},
    }
    for sub in ("all", "cloze", "code"):
        g = subset_pairs(vec, sub)
        res["subsets"][sub] = {
            "within_variant": {"stats": _rate_stats(g["within_variant"]),
                               "pairs": g["within_variant"]},
            "across_variant_same_seed": {
                "stats": _rate_stats(g["across_variant_same_seed"]),
                "pairs": g["across_variant_same_seed"]},
            "across_both": {"stats": _rate_stats(g["across_both"]),
                            "pairs": g["across_both"]},
        }
        res["subsets"][sub]["test"] = perm_test(
            [r["flip_rate"] for r in g["within_variant"]],
            [r["flip_rate"] for r in g["across_variant_same_seed"]],
            n_perm=args.n_perm)
    md = render(res, vec)
    pathlib.Path(args.out_json).write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    if args.out_md:
        pathlib.Path(args.out_md).write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0


def _pct(x: float) -> str:
    return "NaN" if x != x else f"{x:.1%}"


def render(res: dict, vec: dict[str, dict]) -> str:
    L = ["# 换手量分解：种内（不同 seed） vs 跨变体（同 seed）", ""]
    L.append(f"- 逐条向量 {res['n_stages']} 条：{res['n_variants']} 变体 × "
             f"{res['n_seeds']} 个 seed（{res['seeds']}），amp={res['amp']}")
    L.append(f"- 题目：{DEFAULT_ITEMS} 的 232 条成品多选（与换手量那轮同源）")
    L.append("- 判据：`research.probe_churn.pair_stats`（掉/得/换手/净差/McNemar/名次）")
    cov = res.get("coverage") or {}
    if cov:
        L.append(f"- seed 覆盖："
                 + "，".join(f"`{v}` {s}" for v, s in cov["per_variant_seeds"].items()))
        if cov.get("ragged"):
            L.append(f"  ⚠️ **参差**（{cov['n_seeds_min']}–{cov['n_seeds_max']} 个/变体）："
                     f"种内配对的样本量随变体而变，读数前先看这一行。")
    L.append("")
    r = res["reconcile"]
    if r.get("available"):
        L.append("## 0 与换手量那轮既有产物的逐位对账")
        L.append("")
        L.append(f"`{r['path']}`（amp={r['hist_amp']}）里 {r['n_stages']} 档，"
                 f"**逐位相同 {r['n_matched_bitwise']}/{r['n_stages']}**")
        L.append("")
        L.append("| 既有 stage | 本次 stage | hits 相同 | ranks 相同 | 差异条数 |")
        L.append("|---|---|:---:|:---:|---:|")
        for row in r["rows"]:
            if row["mine"] is None:
                L.append(f"| `{row['hist_stage']}` | （缺） | — | — | — |")
                continue
            L.append(f"| `{row['hist_stage']}` | `{row['mine']}` | "
                     f"{'是' if row['match_hits'] else '**否**'} | "
                     f"{'是' if row['match_ranks'] else '**否**'} | "
                     f"{row['n_diff_hits']} / {row['n_diff_ranks']} |")
        L.append("")
        if r["n_mismatched"]:
            L.append(f"⇒ ⚠️ **{r['n_mismatched']} 档对不上**：本次管线与既有那一轮不可比，"
                     f"新 seed 的换手率不能与既有的 25.9%–46.6% 并列。先查清再往下读。")
        elif r["n_not_yet_scored"]:
            L.append(f"⇒ 已算的 {r['n_matched_bitwise']} 档**逐位相同**；另有 "
                     f"{r['n_not_yet_scored']} 档**还没算**（不是不一致 —— 这两件事必须分开写）。")
        else:
            L.append(f"⇒ 全部 {r['n_matched_bitwise']} 档逐位相同，意味着**同一条打分代码路径、"
                     f"同一份 amp、同一批题**；新算的 seed 与既有那一轮可以直接放进同一张表。")
        L.append("")
    L.append("## 1 两类配对的换手率")
    L.append("")
    L.append("| 子集 | 配对类别 | n 对 | 换手率 min | 中位 | max | 均值 |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for sub in ("all", "cloze", "code"):
        d = res["subsets"][sub]
        for key, label in (("within_variant", "**种内**（同变体、不同 seed）"),
                           ("across_variant_same_seed", "**跨变体**（同 seed、不同变体）"),
                           ("across_both", "两者都不同")):
            s = d[key]["stats"]
            if not s.get("n"):
                L.append(f"| {sub} | {label} | 0 | — | — | — | — |")
                continue
            L.append(f"| {sub} | {label} | {s['n']} | {_pct(s['min'])} | "
                     f"{_pct(s['median'])} | {_pct(s['max'])} | {_pct(s['mean'])} |")
    L.append("")
    for sub in ("all", "cloze", "code"):
        t = res["subsets"][sub]["test"]
        if t.get("available"):
            L.append(f"- 子集 `{sub}`：{t['statistic']} = **{t['observed']:+.4f}**，"
                     f"p = {t['p_perm']:.4f}（{t['n_perm']} 次置换；"
                     f"种内 {t['n_within']} 对 / 跨变体 {t['n_across']} 对）")
    L.append("")
    L.append("## 2 跨变体配对（同 seed 内逐对列出）")
    L.append("")
    for sub in ("all",):
        rows = sorted(res["subsets"][sub]["across_variant_same_seed"]["pairs"],
                      key=lambda r: (r["seed_a"], -r["flip_rate"]))
        L.append(f"**子集 {sub}**")
        L.append("")
        L.append("| seed | 变体对 | 掉 | 得 | 换手 | 换手率 | 净差 | 名次均变 |")
        L.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            L.append(f"| {row['seed_a']} | `{row['variant_a']}` vs `{row['variant_b']}` | "
                     f"{row['mcnemar_b']} | {row['mcnemar_c']} | **{row['flips']}** | "
                     f"{_pct(row['flip_rate'])} | {row['net_items']:+d} | "
                     f"{row['rank_mean_abs_delta']:.3f} |")
        L.append("")
    L.append("## 3 种内配对（同变体、不同 seed 逐对列出）")
    L.append("")
    rows = sorted(res["subsets"]["all"]["within_variant"]["pairs"],
                  key=lambda r: (r["variant_a"], r["seed_a"]))
    L.append("| 变体 | seed 对 | 掉 | 得 | 换手 | 换手率 | 净差 | 名次均变 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        L.append(f"| `{row['variant_a']}` | {row['seed_a']}↔{row['seed_b']} | "
                 f"{row['mcnemar_b']} | {row['mcnemar_c']} | **{row['flips']}** | "
                 f"{_pct(row['flip_rate'])} | {row['net_items']:+d} | "
                 f"{row['rank_mean_abs_delta']:.3f} |")
    L.append("")
    L.append("## 4 逐 run 的命中数（n=232）")
    L.append("")
    L.append("| stage | 变体 | seed | 命中 | acc | 平均名次 | checkpoint |")
    L.append("|---|---|---:|---:|---:|---:|---|")
    for s in sorted(vec, key=lambda s: (vec[s]["variant"] or "", vec[s]["seed"] or 0)):
        v = vec[s]
        L.append(f"| `{s}` | `{v['variant']}` | {v['seed']} | {sum(v['hits'])}/232 | "
                 f"{sum(v['hits'])/232:.4f} | "
                 f"{st.fmean(v['ranks']):.3f} | "
                 f"`{pathlib.Path(v['checkpoint']).name if v['checkpoint'] else '—'}` |")
    L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="逐条预测向量与换手量分解")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="逐 run 打分，落逐条向量（可续跑）")
    r.add_argument("--results", action="append", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--items", default=DEFAULT_ITEMS)
    r.add_argument("--amp", default="bf16", help="必须与换手量那轮一致（bf16）")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--force", action="store_true", help="已有的也重算")
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("compare", help="分解种内 / 跨变体换手")
    c.add_argument("--dir", required=True)
    c.add_argument("--reconcile-against", default=None)
    c.add_argument("--n-perm", type=int, default=20000)
    c.add_argument("--out-json", required=True)
    c.add_argument("--out-md", default=None)
    c.set_defaults(fn=cmd_compare)

    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
