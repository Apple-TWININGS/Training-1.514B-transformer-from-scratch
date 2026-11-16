"""组装 1.5B SFT v1 混料（2026-11-16）

按 docs/sft/1.5B-SFT-v1-计划-20261116.md §十四 的 11 桶配比，
从现有数据里采样、去重、卡长度，输出一份 jsonl + 清单。

用法：
  python ops/sft/_build_sft_v1_200k.py --total 200000 --out /root/autodl-tmp/sft/v1_200k.jsonl
  python ops/sft/_build_sft_v1_200k.py --total 20000  --out /tmp/smoke20k.jsonl   # 冒烟

缺失的桶（多轮 / 法律）会自动跳过并把配额按比例分摊到已有桶，同时在清单里写清楚。
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random

ROOT = pathlib.Path("/root/autodl-tmp/sft")

#: 桶 → (目标行数, 数据源文件列表)
PLAN: dict[str, tuple[int, list[str]]] = {
    "biz": (45_000, [
        "api_gen/gb_catalog.jsonl", "api_gen/audit_compliance.jsonl", "api_gen/cpa.jsonl",
        "api_gen/customs_trade.jsonl", "api_gen/nickel_smelting.jsonl",
        "api_gen/finance_tax.jsonl", "api_gen/hr.jsonl", "api_gen/marketing.jsonl",
        "api_gen/management.jsonl", "api_gen/equipment_mgmt.jsonl", "api_gen/media.jsonl",
        "api_gen/quant_fund.jsonl", "api_gen/id_regs.jsonl", "api_gen/tsinghua.jsonl",
        "api_gen/gb_standard.jsonl", "api_gen/art.jsonl", "api_gen/astronomy.jsonl",
    ]),
    "know": (45_000, [
        "api_gen/knowledge.jsonl", "api_gen/math_phys_cs.jsonl", "api_gen/cot_zh.jsonl",
        "api_gen/xiangyu.jsonl", "api_gen/llm_knowledge.jsonl", "api_gen/quote_instruct.jsonl",
        "api_gen/translation.jsonl", "api_gen/ind_lang.jsonl", "api_gen/creative.jsonl",
    ]),
    "tool": (26_000, [
        "api_gen/tool.jsonl", "api_gen/tool_args.jsonl", "api_gen/tool_multistep.jsonl",
        "api_gen/tool_no_call.jsonl", "api_gen/tool_refuse.jsonl", "api_gen/tool_seq.jsonl",
        "api_gen/tool_state.jsonl", "api_gen/tool_readout.jsonl",
    ]),
    "eq_safety": (14_000, [
        "api_gen/eq_action.jsonl", "api_gen/eq_action2.jsonl", "api_gen/eq_second_person.jsonl",
        "api_gen/safety.jsonl", "api_gen/refusal_v2.jsonl", "api_gen/refusal_v3.jsonl",
        "api_gen/refusal_v4.jsonl", "api_gen/refusal_v5.jsonl",
    ]),
    "code_exec": (35_000, ["code_exec/code_exec_full.jsonl"]),
    "notes": (4_000, ["supp_20261116/sft_notes_supp.jsonl"]),
    "law": (4_000, ["supp_20261116/sft_law_supp.jsonl"]),
    "multi": (20_000, ["multiturn_zh.jsonl"]),
    "persona": (1_500, ["final6/sft_persona.jsonl", "longform_chenshen.jsonl"]),
    "novel": (4_000, ["supp_20261116/sft_novel_docx.jsonl",
                      "supp_20261116/sft_novel_corpus.jsonl"]),
    "recipe": (2_000, ["supp_20261116/sft_recipe_supp.jsonl"]),
    "eq_crisis": (300, ["api_gen/eq_crisis.jsonl"]),
}

MIN_LEN, MAX_LEN = 40, 1600
#: 2026-11-16：代码样本的答案是完整程序，1600 字符卡掉一大半（35k → 11k）
MAX_LEN_BY_BUCKET = {"code_exec": 3600}
#: 菜谱/情绪/人格的答案本来就短（菜谱 p50=31 字），40 字下限会把它们全筛掉
MIN_LEN_BY_BUCKET = {"recipe": 12, "eq_crisis": 20, "persona": 15}      #: 答案长度（字符；40–1600 ≈ 20–800 token，seq 1024 下不会截断）
MAX_FAMILY = 0.15                #: 单一模板族占比上限
PREFIX_N = 13                    #: 13-gram 去重


def family(tag: str, prompt: str) -> str:
    """模板族：用于卡 15% 上限（菜谱 8 种问法、法条问答、工具调用都算族）"""
    head = prompt[:18].replace("\n", " ")
    return f"{tag}|{head}"


def load_bucket(name: str, files: list[str], want: int, rng: random.Random,
                seen: set[str], fam_count: collections.Counter,
                fam_cap: int) -> list[dict]:
    pool = []
    for rel in files:
        p = ROOT / rel
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                ans = str(d.get("answer") or "")
                _mx = MAX_LEN_BY_BUCKET.get(name, MAX_LEN)
                _mn = MIN_LEN_BY_BUCKET.get(name, MIN_LEN)
                if not (_mn <= len(ans) <= _mx):
                    continue
                pool.append({"prompt": str(d.get("prompt") or ""), "answer": ans,
                             "tag": name})
    print(f"    [池] {name}: {len(pool):,} 条可用")
    rng.shuffle(pool)
    out = []
    for r in pool:
        if len(out) >= want:
            break
        #: 2026-11-16：原来只取前 400 字 —— 代码/菜谱的同题多变异会全被当成重复（35k→11k）
        key = hashlib.md5(r["prompt"].encode()).hexdigest()
        if key in seen:
            continue
        fam = family(r["tag"], r["prompt"])
        if fam_count[fam] >= fam_cap:
            continue
        seen.add(key)
        fam_count[fam] += 1
        out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=200_000)
    ap.add_argument("--out", default=str(ROOT / "v1_200k.jsonl"))
    ap.add_argument("--seed", type=int, default=20261116)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    #: 缺失的桶按比例分摊
    have = {k: v for k, v in PLAN.items() if v[1]}
    miss = [k for k, v in PLAN.items() if not v[1]]
    total_plan = sum(v[0] for v in PLAN.values())
    scale = args.total / total_plan
    fam_cap = max(200, int(args.total * MAX_FAMILY))

    rows: list[dict] = []
    seen: set[str] = set()
    fam_count: collections.Counter = collections.Counter()
    report = {}
    for name, (want0, files) in have.items():
        want = int(want0 * scale)
        got = load_bucket(name, files, want, rng, seen, fam_count, fam_cap)
        report[name] = {"want": want, "got": len(got)}
        rows.extend(got)
        print(f"  {name:<10}{len(got):>7} / {want}")

    rng.shuffle(rows)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n合计 {len(rows):,} 行 · {out.stat().st_size/1e6:.1f} MB")
    if miss:
        print(f"跳过（数据未建）：{miss}")
    man = out.with_suffix(".manifest.json")
    man.write_text(json.dumps({"total": len(rows), "report": report, "missing": miss,
                               "seed": args.seed}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("清单:", man)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
