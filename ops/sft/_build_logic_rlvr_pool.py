# -*- coding: utf-8 -*-
"""V36 逻辑 RLVR 池 + 验证集构建（SynLogic + Enigmata，2026-12-29）

输入（002 上已下载到 /root/autodl-tmp/quality_new_experts/v36_src/）：
  SynLogic/synlogic_{easy,hard}/{train,validation}.parquet   （MiniMaxAI/SynLogic）
  Enigmata-Data/<task>/en/train.jsonl                        （BytedTsinghua-SIA/Enigmata-Data）
  Enigmata-Eval/*.parquet                                    （BytedTsinghua-SIA/Enigmata-Eval）

输出：
  logic_rlvr_pool_v36.jsonl（训练池 4k-8k prompt）
  logic_rlvr_eval_v36.jsonl（验证集 500-1000：SynLogic validation 全量 + Enigmata-Eval 抽样）
  logic_rlvr_pool_v36.summary.json（任务/语言/judge 分布 + gold 自评通过率 + 覆盖说明）

字段：{id, task, q, gold, source, lang, judge, meta?, split, origin?}
  · source: synlogic_easy / synlogic_hard / enigmata_data（池）；synlogic_easy_val /
    synlogic_hard_val / enigmata_eval（验证集）。训练池与验证集按题目哈希去重，互不重叠。
  · gold 取任务自带 gold；SynLogic 部分任务 HF 的 answer 为空，取官方 metadata 的
    solution / solved_grid（口径写在 `_rl_reward_logic.py` docstring）。
  · mathador / game24 / countdown 额外带 meta={numbers,target,no_solution} 供表达式规则；
    math_path 带 meta={query_expr} 供官方路径规则；label 类带 meta={labels}。

用法（002）：
  /root/miniconda3/bin/python ops/sft/_build_logic_rlvr_pool.py
  /root/miniconda3/bin/python ops/sft/_build_logic_rlvr_pool.py --src <dir> --out <jsonl> ...
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import pathlib
import random
import re
import sys
from fractions import Fraction

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC_DEFAULT = "/root/autodl-tmp/quality_new_experts/v36_src"
OUT_DIR_DEFAULT = "/root/autodl-tmp/quality_new_experts"

# 每个（源, 任务）的池配额（zh 优先，不足用 en 补；en_quota 是上限而非必须）
SYN_EASY_QUOTA = {"zh": 110, "en": 30, "total": 140}
SYN_HARD_QUOTA = {"zh": 18, "en": 6, "total": 24}
ENIG_QUOTA = {"total": 24}
EVAL_ENIG_PER_TASK = 15


def _load_reward():
    p = REPO / "ops/train/_rl_reward_logic.py"
    spec = importlib.util.spec_from_file_location("rl_reward_logic", str(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _lang_of(q: str) -> str:
    return "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in str(q or "")) else "en"


def _hid(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(str(x) for x in parts).encode("utf-8")).hexdigest()[:16]


def _jloads(x):
    if isinstance(x, dict):
        return x
    if isinstance(x, str) and x.strip():
        try:
            return json.loads(x)
        except Exception:
            return {}
    return {}


def _mathador_expr(sol: str) -> str:
    """把官方 solutions 的 'nums: (9, 6, 6, 2, 5), ops: ('*', '/', '*', '+')' 还原为
    左结合表达式（官方 solutions 即按左到右合并生成）。"""
    m = re.match(r"nums:\s*\(([^)]*)\),\s*ops:\s*\(([^)]*)\)", str(sol or ""))
    if not m:
        return ""
    nums = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
    ops = [x.strip().strip("'\"") for x in m.group(2).split(",") if x.strip()]
    if not nums:
        return ""
    expr = str(nums[0])
    for op, n in zip(ops, nums[1:]):
        expr = f"({expr}{op}{n})"
    return expr


def _solve_expr(nums, target):
    """给 math_expr 类任务（game24/countdown）求一个只含原数字的合法表达式，
    仅用于 gold 自评（官方 gold 有时是带中间步骤的链式答案，不是单一表达式）。"""
    try:
        tgt = Fraction(int(target))
    except Exception:
        return None
    try:
        vals = [(Fraction(int(n)), str(int(n))) for n in nums]
    except Exception:
        return None

    def rec(items):
        if len(items) == 1:
            return items[0][1] if items[0][0] == tgt else None
        for i in range(len(items)):
            for j in range(len(items)):
                if i == j:
                    continue
                a, ea = items[i]
                b, eb = items[j]
                rest = [items[k] for k in range(len(items)) if k != i and k != j]
                cands = [(a + b, f"({ea}+{eb})"), (a - b, f"({ea}-{eb})"),
                         (a * b, f"({ea}*{eb})")]
                if b != 0:
                    cands.append((a / b, f"({ea}/{eb})"))
                for v, e in cands:
                    r = rec(rest + [(v, e)])
                    if r:
                        return r
        return None

    return rec(vals)


# ---------------------------------------------------------------- SynLogic
def syn_item(rl, row: dict, split: str, source: str):
    ds = str(row.get("data_source") or "")
    task = ds.replace("val/", "")
    judge = rl.SYN_JUDGE.get(task)
    if judge is None:
        return None                       # 无 gold 或未覆盖（minesweeper 等）
    gd = _jloads(row.get("extra_info", {}).get("game_data_str"))
    q = str(gd.get("question") or "")
    if not q.strip():
        return None
    md = gd.get("metadata") or {}
    ans = gd.get("answer")
    ans_s = "" if ans is None else str(ans).strip()
    if ans_s == "None":
        ans_s = ""
    gold = ans_s
    meta = None

    if task == "campsite":
        gold = json.dumps(md.get("solution"), ensure_ascii=False)
    elif task == "skyscraper_puzzle":
        gold = json.dumps(md.get("solved_grid") or md.get("solution"), ensure_ascii=False)
    elif task in ("star_placement_puzzle", "number_wall", "numbrix", "kukurasu", "norinori"):
        gold = json.dumps(md.get("solution"), ensure_ascii=False)
    elif task == "arrow_maze":
        if md.get("solution"):
            gold = json.dumps(md["solution"], ensure_ascii=False)
    elif task == "mathador":
        nums = [int(x) for x in (md.get("numbers") or [])]
        target = md.get("result")
        sols = md.get("solutions") or []
        meta = {"numbers": nums, "target": target, "no_solution": not sols}
        gold = _mathador_expr(sols[0]) if sols else ""
    elif task == "dyck_language_errors":
        gold = gold if gold else "-1"
    elif task == "word_sorting_mistake":
        gold = gold if gold else "No"
    elif task == "dyck_language_reasoning_errors":
        pass                                  # 空串 = 无错误（empty set）
    elif task == "math_path":
        meta = {"query_expr": md.get("query_expr")}

    if not str(gold).strip() and task != "dyck_language_reasoning_errors":
        return None
    return {
        "id": f"syn_{'v' if split == 'val' else 't'}_{task}_{_hid(q, str(gold))}",
        "task": task, "q": q, "gold": gold, "source": source,
        "lang": _lang_of(q), "judge": judge, "meta": meta,
        "split": "val" if split == "val" else "pool",
        "origin": f"synlogic_{'easy' if 'easy' in source else 'hard'}_{split}",
    }


# ---------------------------------------------------------------- Enigmata
def enig_item(rl, row: dict, source: str, split: str, origin: str):
    task = str(row.get("task_name") or "")
    judge = rl.ENIG_JUDGE.get(task)
    if judge is None:
        return None
    q = str(row.get("prompt") or "")
    ans = row.get("answer")
    if isinstance(ans, (dict, list)):
        ans = json.dumps(ans, ensure_ascii=False)
    gold = "" if ans is None else str(ans)
    if not q.strip():
        return None
    meta = None
    m = _jloads(row.get("meta"))
    if task in ("game24", "countdown"):
        nums = m.get("question")
        if isinstance(nums, str):
            nums = re.findall(r"-?\d+", nums)
        nums = [int(x) for x in (nums or [])]
        target = 24 if task == "game24" else int(m.get("target"))
        no_sol = "cannot form" in gold.lower()
        meta = {"numbers": nums, "target": target, "no_solution": no_sol}
    elif task == "knights_and_knaves":
        meta = {"labels": ["Entailment", "Contradiction", "Unknown"]}
    elif task == "FOLIO":
        meta = {"labels": ["True", "False", "Unknown"]}
    return {
        "id": f"enigm_{'v' if split == 'val' else 't'}_{task}_{_hid(q, gold)}",
        "task": task, "q": q, "gold": gold, "source": source,
        "lang": _lang_of(q), "judge": judge, "meta": meta,
        "split": "val" if split == "val" else "pool", "origin": origin,
    }


# ---------------------------------------------------------------- 采样
def _sample_rows(rng, rows, quota: dict, qkey=lambda r: r["q"]):
    """zh 优先采样：先抽 zh 至 zh 配额，再补 en 至 total；与行内含中文判定一致。"""
    zh = [r for r in rows if _lang_of(qkey(r)) == "zh"]
    en = [r for r in rows if _lang_of(qkey(r)) != "zh"]
    rng.shuffle(zh)
    rng.shuffle(en)
    out = zh[:quota.get("zh", quota.get("total", 0))]
    need = quota.get("total", 0) - len(out)
    en_take = min(need, max(quota.get("en", need), 0))
    out += en[:en_take]
    if len(out) < quota.get("total", 0):
        out += en[en_take:need]
        out += zh[len(out):]
    return out[:quota.get("total", 0)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_DEFAULT)
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--pool-name", default="logic_rlvr_pool_v36.jsonl")
    ap.add_argument("--eval-name", default="logic_rlvr_eval_v36.jsonl")
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--max-pool", type=int, default=8000)
    ap.add_argument("--max-eval", type=int, default=1000)
    a = ap.parse_args()

    import pyarrow.parquet as pq

    rl = _load_reward()
    rng = random.Random(a.seed)
    src = pathlib.Path(a.src)
    pool, val = [], []
    skipped = collections.Counter()

    # ---------- SynLogic train → pool
    for split in ("easy", "hard"):
        p = src / "SynLogic" / f"synlogic_{split}" / "train.parquet"
        if not p.is_file():
            print(f"[warn] missing {p}", flush=True)
            continue
        rows = pq.read_table(str(p)).to_pylist()
        by = collections.defaultdict(list)
        for r in rows:
            it = syn_item(rl, r, "train", f"synlogic_{split}")
            if it is None:
                skipped[r.get("data_source", "?")] += 1
                continue
            by[it["task"]].append(it)
        quota = SYN_EASY_QUOTA if split == "easy" else SYN_HARD_QUOTA
        for task in sorted(by):
            picked = _sample_rows(rng, by[task], quota, qkey=lambda r: r["q"])
            pool += picked
        print(f"[SynLogic {split}] tasks={len(by)} pool={sum(len(v) for v in by.values())} picked={sum(1 for x in pool if x['source'] == f'synlogic_{split}')}", flush=True)

    # ---------- SynLogic validation → val（全量）
    for split in ("easy", "hard"):
        p = src / "SynLogic" / f"synlogic_{split}" / "validation.parquet"
        if not p.is_file():
            print(f"[warn] missing {p}", flush=True)
            continue
        for r in pq.read_table(str(p)).to_pylist():
            it = syn_item(rl, r, "val", f"synlogic_{split}_val")
            if it is None:
                skipped["val/" + str(r.get("data_source", "?"))] += 1
                continue
            val.append(it)

    # ---------- Enigmata-Data → pool
    edir = src / "Enigmata-Data"
    if edir.is_dir():
        for task in sorted(rl.ENIG_JUDGE):
            f = edir / task / "en" / "train.jsonl"
            if not f.is_file():
                skipped["enigmata_data/" + task] += 1
                continue
            items = []
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    it = enig_item(rl, json.loads(line), "enigmata_data", "pool", f"enigmata_data/{task}")
                    if it is not None:
                        items.append(it)
            if not items:
                continue
            choose = sorted(rng.sample(range(len(items)), min(ENIG_QUOTA["total"], len(items))))
            pool += [items[i] for i in choose]
        print(f"[Enigmata-Data] pool={sum(1 for x in pool if x['source'] == 'enigmata_data')}", flush=True)

    # ---------- Enigmata-Eval → val 抽样（按任务跨难度轮询）
    evdir = src / "Enigmata-Eval"
    if evdir.is_dir():
        by_task = collections.defaultdict(list)
        for f in sorted(evdir.glob("*.parquet")):
            fn = f.name
            task = fn.rsplit("_", 1)[0]
            if task not in rl.ENIG_JUDGE:
                continue
            t = pq.read_table(str(f))
            for r in t.to_pylist():
                it = enig_item(rl, r, "enigmata_eval", "val", f"enigmata_eval/{fn}")
                if it is not None:
                    by_task[task].append(it)
        for task in sorted(by_task):
            items = by_task[task]
            rng.shuffle(items)
            take = items[:EVAL_ENIG_PER_TASK]
            val += take
        print(f"[Enigmata-Eval] tasks={len(by_task)} val={sum(1 for x in val if x['source'] == 'enigmata_eval')}", flush=True)

    # ---------- 去重：池内 + 与验证集隔离
    def qhash(it):
        return _hid(it["task"], re.sub(r"\s+", " ", it["q"]).strip())

    val_q = {qhash(x) for x in val}
    # 验证集内部去重
    seen, val2 = set(), []
    for x in val:
        h = qhash(x)
        if h in seen:
            continue
        seen.add(h)
        val2.append(x)
    val = val2 if len(val2) <= a.max_eval else val2[:a.max_eval]

    seen, pool2, dropped = set(), [], 0
    for x in pool:
        h = qhash(x)
        if h in seen or h in val_q:
            dropped += 1
            continue
        seen.add(h)
        pool2.append(x)
    pool = pool2[:a.max_pool]
    if dropped:
        print(f"[dedupe] pool dropped {dropped} (dup or leaked into val)", flush=True)
    # 训练时 `_grpo.py` 按顺序取 prompt；不洗牌会先刷完 SynLogic easy 的若干长题任务，
    # 导致前几百步覆盖不到 hard/Enigmata 且长 prompt 扎堆。这里固定种子洗牌。
    rng.shuffle(pool)

    # ---------- gold 自评（gold 直接当回复；验证抽取+判定链路）
    def self_eval(items):
        bad = []
        by_judge = collections.Counter()
        for it in items:
            v = rl.score_answer(it, str(it["gold"]))
            if not v["correct"] and it.get("judge") == "math_expr" \
                    and not (it.get("meta") or {}).get("no_solution"):
                # 官方 gold 是链式推导（含中间结果）时，用原数字求一个单一表达式再自评
                expr = _solve_expr((it.get("meta") or {}).get("numbers") or [],
                                   (it.get("meta") or {}).get("target"))
                if expr:
                    v = rl.score_answer(it, f"```\n{expr}\n```")
            by_judge[(it["judge"], bool(v["correct"]))] += 1
            if not v["correct"]:
                bad.append({"id": it["id"], "task": it["task"], "judge": it["judge"],
                            "why": v["why"], "gold": str(it["gold"])[:120]})
        return bad, by_judge

    bad_pool, bj_pool = self_eval(pool)
    bad_val, bj_val = self_eval(val)
    n_bad = len(bad_pool) + len(bad_val)
    if n_bad:
        print(f"[gold self-eval] FAIL {n_bad} items, e.g. {bad_pool[:5] + bad_val[:5]}", flush=True)
        # 自评不过的条目不能进池/验证集（防止 gold/verifier 不一致污染 RL）
        bad_ids = {b["id"] for b in bad_pool + bad_val}
        pool = [x for x in pool if x["id"] not in bad_ids]
        val = [x for x in val if x["id"] not in bad_ids]

    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = out_dir / a.pool_name
    val_path = out_dir / a.eval_name
    with open(pool_path, "w", encoding="utf-8") as f:
        for it in pool:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for it in val:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    def agg(items):
        return {
            "n": len(items),
            "by_source": dict(sorted(collections.Counter(x["source"] for x in items).items())),
            "by_lang": dict(sorted(collections.Counter(x["lang"] for x in items).items())),
            "by_judge": dict(sorted(collections.Counter(x["judge"] for x in items).items())),
            "by_task": dict(sorted(collections.Counter(f"{x['source']}:{x['task']}" for x in items).items())),
        }

    summary = {
        "version": "v36",
        "seed": a.seed,
        "pool_order": "shuffled(seed)",
        "src": str(src),
        "pool_path": str(pool_path),
        "eval_path": str(val_path),
        "pool": agg(pool),
        "eval": agg(val),
        "gold_self_eval": {
            "pool_pass": len(pool), "pool_total_before_drop": len(pool) + len(bad_pool),
            "eval_pass": len(val), "eval_total_before_drop": len(val) + len(bad_val),
            "bad_pool": bad_pool[:30], "bad_val": bad_val[:30],
            "pass_rate": (len(pool) + len(val)) / max(1, len(pool) + len(val) + n_bad),
        },
        "coverage": {
            "synlogic_easy_tasks": sorted(t for t in rl.SYN_JUDGE if t not in (
                "arrow_maze", "goods_exchange", "kukurasu", "norinori", "object_counting",
                "space_reasoning_tree", "wordscapes")),
            "synlogic_hard_tasks": sorted(t for t in rl.SYN_JUDGE),
            "synlogic_skipped": ["minesweeper (SynLogic hard: metadata 无 gold/solution)"],
            "enigmata_data_tasks": sorted(t for t in rl.ENIG_JUDGE
                                          if (edir / t / "en" / "train.jsonl").is_file()),
            "enigmata_eval_only_tasks": [t for t in ("FOLIO",)
                                         if (evdir / f"{t}_easy.parquet").is_file()],
            "enigmata_data_skipped": [
                "car_painting (多最优序)", "checkmate_in_one (需棋盘模拟)", "eight_puzzle",
                "fifteen_puzzle", "nine_puzzle", "sixteen_puzzle (多解移动序列)",
                "full_crosswords (填字/英文词表校验)", "hamiltonian_cycle", "hamiltonian_path",
                "maze (多解路径)", "stack_permutation (多解 push/pop 序列)", "tic_tac_toe (最优着法/棋盘比较)"],
            "notes": [
                "SynLogic easy 全 27 类覆盖；hard 34/35（跳过 minesweeper）。",
                "SynLogic HF 的 answer 为空时用官方 metadata 的 solution/solved_grid 作规范解"
                "（campsite/skyscraper_puzzle/star_placement_puzzle/number_wall/numbrix/kukurasu/norinori/arrow_maze）。",
                "Enigmata-Data 39 类里覆盖 27 类，Enigmata-Eval 覆盖其有评测文件的 24 类 + FOLIO；"
                "未覆盖为多解/模拟类（见 enigmata_data_skipped）。",
                "game24/countdown/mathador 用官方算术表达式规则；math_path 用官方 query_expr 规则；"
                "zebra_logic 用表格行集合；zebra_puzzle 用 JSON 结构；goods_exchange 用人物→物品映射。",
                "池与验证集按 task+question 哈希去重并隔离；gold 自评不过的条目自动剔除。",
            ],
        },
        "skipped_rows": dict(sorted(skipped.items())),
    }
    sp = out_dir / ("logic_rlvr_pool_v36.summary.json" if a.pool_name == "logic_rlvr_pool_v36.jsonl"
                    else a.pool_name.replace(".jsonl", ".summary.json"))
    json.dump(summary, open(sp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n=== V36 logic RLVR ===", flush=True)
    print(f"pool {len(pool)} 行 → {pool_path}", flush=True)
    print(f"eval {len(val)} 行 → {val_path}", flush=True)
    print(f"gold 自评通过率 {summary['gold_self_eval']['pass_rate']:.2%}（剔除 {n_bad}）", flush=True)
    for k in ("pool", "eval"):
        a_ = summary[k]
        print(f"[{k}] lang={a_['by_lang']} judge={a_['by_judge']}", flush=True)
        print(f"[{k}] sources={a_['by_source']}", flush=True)
    print(f"summary → {sp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
