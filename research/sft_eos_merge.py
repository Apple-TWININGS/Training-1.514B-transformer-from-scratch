"""把分散在 6 份产物里的五臂读数**合并成一张同题面的表**。

动机：`talk_eval` 一次只能测一个 `--stop-tail` 取值，于是停止规则落到了文件名上
（`tb-b0` = 只遇 EOS 才停、`tb-b1` = 再加句末标点兜底），读的人很容易把两个**不同规则**
当同一份产物并列，从而把「规则的效果」误读成「评测不可复现」。本脚本把
**规则**变成表里的一列，并把**题面同一性**机械化核对出来。

产物只放**汇总**（各指标的命中数 / 总数），不复制逐条输出 —— 逐条原文仍在各源产物里。
"""
from __future__ import annotations

import argparse
import json
import pathlib

from console_utf8 import enable_utf8_output

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODES = ("greedy", "greedy_block3")
FAMS = ("对话（问/答模板）", "续写（留出笔记）")

#: 规则 → 每个 stage 的产物文件名。
#: ⚠️ `eos_only` 的四个 stage 来自**两次不同的跑**（`talk-eos.json` 一次、
#: `tb-b0` 一次），其中 `sft_cont_eos` **两边都有** —— 那正好是一次免费的可复现性核对。
RULES = {
    "eos_only": {"base": "sft-eos-talk.json", "sft_cont": "sft-eos-talk.json",
                 "sft_cont_eos": "sft-eos-tb-b0.json", "sft_A15": "sft-eos-tb-b0.json",
                 "sft_A15_eos": "sft-eos-ta-c0.json"},
    "eos_then_tail": {"sft_cont_eos": "sft-eos-tb-b1.json",
                      "sft_A15": "sft-eos-tb-b1.json", "sft_A15_eos": "sft-eos-tc-c1.json"},
}
STAGES = ("base", "sft_cont", "sft_cont_eos", "sft_A15", "sft_A15_eos")


def _load(fn: str) -> dict:
    return json.loads((RESULTS / fn).read_text(encoding="utf-8"))


def merged_rows(stage_obj: dict, stage: str) -> list[dict]:
    """该 stage 的逐条输出（只保留贪心两档 —— 采样档不进主表）。"""
    return [r for r in stage_obj["stages"][stage]["rows"] if r["mode"] in MODES]


def _files_for(stage: str) -> list[str]:
    """出现过 ``stage`` 的产物文件名（去重、排序）。"""
    return sorted({idx[stage] for idx in RULES.values() if stage in idx})


def identity_proof() -> dict:
    """**题面同一性**：同名 stage 在不同产物里必须有一模一样的题面集合。

    ⚠️ 不核这一条，跨产物并排就只是「看起来并排」—— 本节正是为了堵住这个误读。
    ⚠️ 一个 stage 都没核到时**抛异常**，不许返回空字典：本仓库栽过「空值读起来像通过」
    （初版 `identity_proof` 因参数传错而返回 `{}`，而调用方把它打印成「全部相同」）。
    """
    out: dict[str, dict] = {}
    for stage in STAGES:
        names = _files_for(stage)
        if not names:
            continue
        sets = {}
        for fn in names:
            sets[fn] = {(r["family"], r["mode"], r["prompt"])
                        for r in merged_rows(_load(fn), stage)}
        first = sets[names[0]]
        out[stage] = {"files": names, "n_prompts": len(first), "n_files": len(names),
                      "identical": all(sets[n] == first for n in names)}
    if not out:
        raise SystemExit("!! 题面同一性一个 stage 都没核到 —— 不许把它当「通过」报出去")
    return out


def cross_run_proof() -> dict:
    """**同口径、不同跑**的逐字复现（只含贪心两档）——「评测可复现」的直接读数。

    ⚠️ 登记的是**全部候选产物**（不是 `RULES` 里每格挑一份）：同一口径下同一个 stage
    可能落在**两份**产物里（例如 `sft_cont_eos` 同时出现在 `talk-eos.json` 与 `tb-b0.json`），
    那正是要核的对象。**只登记一份就会把这条读数整条藏掉。**
    ⚠️ 单跑的 stage **显式**记成 `applicable: false`，不从表里消失 ——
    一条不再出现的读数会被读成「已核过」。
    """
    reg: list[tuple[str, str]] = [
        ("sft-eos-talk.json", "eos_only"),      # 加 --stop-tail 之前产生，口径字段未标注
        ("sft-eos-tb-b0.json", "eos_only"),
        ("sft-eos-tb-b1.json", "eos_then_tail"),
        ("sft-eos-tb-b2.json", "eos_then_tail"),
        ("sft-eos-ta-c0.json", "eos_only"),
        ("sft-eos-tc-c1.json", "eos_then_tail"),
    ]
    cache = {fn: _load(fn) for fn, _r in reg}
    out: dict[str, dict] = {}
    for stage in STAGES:
        for rule in sorted({r for _f, r in reg}):
            files = [fn for fn, r in reg
                     if r == rule and stage in cache[fn]["stages"]]
            if not files:
                continue
            key = f"{rule}|{stage}"
            if len(files) < 2:
                out[key] = {"rule": rule, "stage": stage, "files": files, "n_files": 1,
                            "applicable": False,
                            "note": "该口径下只有一次跑，没有可比对象"}
                continue
            def texts(fn):
                return {(r["family"], r["mode"], r["prompt"]): r["generated"]
                        for r in merged_rows(cache[fn], stage)}
            base = texts(files[0])
            same = tot = 0
            for fn in files[1:]:
                cur = texts(fn)
                common = set(base) & set(cur)
                same += sum(1 for k in common if base[k] == cur[k])
                tot += len(common)
            out[key] = {"rule": rule, "stage": stage, "files": files,
                        "n_files": len(files), "applicable": True,
                        "same": same, "total": tot}
    return out


def default_unchanged_proof() -> dict:
    """**守卫**：加 `--stop-tail` 之后，**默认口径**的读数必须一字未动。

    比的是**逐条输出的全部字段**（剔掉本次新增的两个键），不是只比 `generated` ——
    只比文本会漏掉「判据字段被顺手改坏」这种情况。
    """
    added = {"n_gen_tokens", "stop_kind"}
    old = _load("sft-eos-talk.json")          # 加新开关**之前**产生的
    new = _load("sft-eos-tb-b0.json")         # 加新开关**之后**、默认口径产生的
    stage = "sft_cont_eos"
    a = {(r["family"], r["mode"], r["prompt"]):
         {k: v for k, v in r.items() if k not in added}
         for r in old["stages"][stage]["rows"]}
    b = {(r["family"], r["mode"], r["prompt"]):
         {k: v for k, v in r.items() if k not in added}
         for r in new["stages"][stage]["rows"]}
    common = set(a) & set(b)
    diff_rows = 0
    diff_keys: set[str] = set()
    for k in common:
        if a[k] != b[k]:
            diff_rows += 1
            diff_keys |= {f for f in set(a[k]) | set(b[k]) if a[k].get(f) != b[k].get(f)}
    return {"stage": stage, "old_file": "sft-eos-talk.json",
            "new_file": "sft-eos-tb-b0.json", "rows": len(common),
            "diff_rows": diff_rows, "diff_keys": sorted(diff_keys),
            "new_keys": sorted(added),
            "note": "同口径（eos_only）、两次独立跑、逐条全字段比对；"
                    "新增键本身不算差异（那是**新增**字段，不是被改的值）。"}


def cell(stage_obj: dict, stage: str, fam: str, mode: str) -> dict:
    """一格：五个指标**同进同出**（只报数，不排名）。"""
    rs = [r for r in merged_rows(stage_obj, stage)
          if r["family"] == fam and r["mode"] == mode]
    n = len(rs)
    if not n:
        return {}
    stopped = [r for r in rs if r["stop_pos"] >= 0]
    return {
        "stage": stage, "family": fam, "mode": mode, "n": n,
        "any_cal": sum(1 for r in rs if r["any_ok_cal"]),
        "first_cal": sum(1 for r in rs if r["first_ok_cal"]),
        "bare_cal": sum(1 for r in rs if r["bare_ok_cal"]),
        "repeated": sum(1 for r in rs if r["repeated"]),
        "stopped": len(stopped),
        "stop_rate": round(len(stopped) / n, 4),
        "stop_pos_1": sum(1 for r in stopped if r["stop_pos"] == 1),
        "one_sentence_out": sum(1 for r in rs
                                if r["first_sentence"].strip() == r["generated"].strip()),
        "first_ne_bare": sum(1 for r in rs
                             if bool(r["first_ok_cal"]) != bool(r["bare_ok_cal"])),
    }


def build() -> dict:
    art = {"rules": {}, "table": [], "first_vs_bare": {},
           "prompt_identity": identity_proof(),
           "cross_run": cross_run_proof(),
           "default_unchanged": default_unchanged_proof()}
    tot_ne = tot_rows = tot_one = 0
    for rule, idx in RULES.items():
        art["rules"][rule] = {}
        for stage, fn in idx.items():
            obj = _load(fn)
            art["rules"][rule][stage] = {
                "file": fn, "rows": len(obj["stages"][stage]["rows"]),
                # 口径**随产物走**：停止规则、句末标点集合、EOS id 都从产物里读。
                # ⚠️ 早期产物没有这三个键 ⇒ 显式写「未标注」，**不许留 None 让人猜**。
                "stop_rule": obj.get("stop_rule", "未标注"),
                "stop_tail_chars": obj.get("stop_tail_chars", "未标注"),
                "stop_tail_ids": obj["stages"][stage].get("stop_tail_ids", "未标注"),
                "eos_id": obj.get("eos_id", "未标注")}
            for fam in FAMS:
                for mode in MODES:
                    c = cell(obj, stage, fam, mode)
                    if c:
                        art["table"].append({"rule": rule, **c})
                        tot_ne += c["first_ne_bare"]
                        tot_one += c["one_sentence_out"]
                        tot_rows += c["n"]
    art["first_vs_bare"] = {
        "rows": tot_rows, "one_sentence_out": tot_one, "first_ne_bare": tot_ne,
        "note": "`first_cal` 判**第一句**、`bare_cal` 判**整段**；两者**不是别名**。"
                "整段只有一句时二者必然相等 —— 而「输出正好一句」正是停止规则要的效果。",
    }
    return art


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="五臂同题面合并表（唯一变量 = 停止规则）")
    p.add_argument("--out-json", default=str(RESULTS / "sft-eos-merged.json"))
    args = p.parse_args()
    art = build()
    pathlib.Path(args.out_json).write_text(
        json.dumps(art, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"  → {args.out_json}（{len(art['table'])} 行 = 规则 × stage × 家族 × 贪心档）")
    for stage, v in art["prompt_identity"].items():
        print(f"  题面同一性 {stage:<15} 文件 {v['n_files']} 份，"
              f"{'相同' if v['identical'] else '**不一致**'}（{v['n_prompts']} 个题面）")
    for k, v in art["cross_run"].items():
        if v["applicable"]:
            print(f"  跨跑复现 {k:<28} {v['same']}/{v['total']}")
    du = art["default_unchanged"]
    print(f"  默认口径守卫：同格 {du['rows']} 条，全字段不同的 {du['diff_rows']} 条"
          f"（新增键 {du['new_keys']}）")
    fv = art["first_vs_bare"]
    print(f"  单句输出 {fv['one_sentence_out']}/{fv['rows']} 行；"
          f"`first_cal != bare_cal` 的 {fv['first_ne_bare']} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
