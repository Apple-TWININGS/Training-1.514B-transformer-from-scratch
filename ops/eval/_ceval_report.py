# -*- coding: utf-8 -*-
"""Generate docs/bench/external-ceval-20261221.md from the V16 C-Eval result files."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import pathlib
import statistics
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "metrics" / "ceval_v16_20261221"
DATA = OUT / "ceval-exam"
REPORT = ROOT / "docs" / "bench" / "external-ceval-20261221.md"
sys.path.insert(0, str(ROOT / "ops" / "eval"))
import _ceval_lib as L  # noqa: E402

CKPT_SHA = "af9c0bbc20972c9c4786b491d2afc69c3a4b7940f7ae865edb1c79b0d02963d1"
CKPT_BYTES = 6054635639

# C-Eval README "Results On Validation Split" table (fetched 2026-12-21)
ANCHORS = [
    ("GPT-4", 66.7, 69.9),
    ("Claude-v1.3", 52.1, 55.5),
    ("ChatGPT", 50.8, 53.5),
    ("Claude-instant-v1.0", 43.2, 47.4),
    ("GLM-130B", 44.2, 40.8),
    ("Bloomz-mt-176B", 45.9, 38.0),
    ("ChatGLM-6B", 39.7, 37.1),
    ("LLaMA-65B", 38.6, 39.8),
    ("MOSS", 35.1, 28.9),
    ("Chinese-LLaMA-13B", 29.4, 33.1),
    ("Chinese-Alpaca-13B", 32.0, 27.2),
]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - hw, c + hw


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(tag: str):
    s = json.loads((OUT / f"v16_ceval_val_{tag}.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in
            (OUT / f"v16_ceval_val_{tag}.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert len(rows) == s["n_items"] == 1346, (len(rows), s["n_items"])
    assert sum(r["ok"] for r in rows) == s["n_ok"], (sum(r["ok"] for r in rows), s["n_ok"])
    return s, rows


def main() -> int:
    s0, r0 = load("0shot")
    s5 = r5 = None
    if (OUT / "v16_ceval_val_5shot.json").exists():
        s5, r5 = load("5shot")
    mapping = json.loads((OUT / "subject_mapping.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "data_manifest.json").read_text(encoding="utf-8"))
    lengths = json.loads((OUT / "prompt_length_audit.json").read_text(encoding="utf-8"))
    assert s0["n_subjects"] == 52 and manifest["n_subjects"] == 52 and manifest["total_val"] == 1346

    bys0 = collections.defaultdict(list)
    for r in r0:
        bys0[r["subject"]].append(r)
    bys5 = collections.defaultdict(list)
    for r in (r5 or []):
        bys5[r["subject"]].append(r)

    n = s0["n_items"]
    k = s0["n_ok"]
    lo, hi = wilson(k, n)
    # label-shuffle expectation keeping per-subject prediction & gold marginals
    exp_ok = 0.0
    for subj, rs in bys0.items():
        npred = collections.Counter(r["pred"] for r in rs)
        ngold = collections.Counter(r["gold"] for r in rs)
        exp_ok += sum(npred[c] * ngold[c] for c in "ABCD") / len(rs)
    exp_bias = exp_ok / n
    always_a = sum(r["gold"] == "A" for r in r0) / n

    def dist(rows):
        c = collections.Counter(r["pred"] for r in rows)
        return {x: c.get(x, 0) for x in "ABCD"}

    def gold_dist(rows):
        c = collections.Counter(r["gold"] for r in rows)
        return {x: c.get(x, 0) for x in "ABCD"}

    def confusion(rows):
        cm = collections.Counter((r["gold"], r["pred"]) for r in rows)
        return cm

    L_ = []
    A = L_.append
    A("# V16 C-Eval 全量 val 报告（52 科 / 1,346 题，2026-12-21）")
    A("")
    A("> 外部基准（中文四选一，C-Eval 官方 val 划分）。被测模型为 **V16**"
      "（`ckpt_sft_233000_v16_cmmlu_official.pt`，051 上当前 CMMLU 最好臂）。"
      "本次没有训练、没有改 checkpoint、没有 git commit；只新增本地评测脚本/结果与本报告。")
    A("")
    A("## 1. 结论摘要")
    A("")
    if s5 is not None:
        A(f"- **主口径 0-shot（官方 answer-only prompt，中文科目名，生成 A–D）："
          f"{s0['n_ok']}/{s0['n_items']} = {pct(s0['micro_acc'])}**（micro，按题加权）；"
          f"52 科宏平均 {pct(s0['macro_acc'])}。评测耗时 **{s0['eval_sec']:.1f}s ≈ {s0['eval_sec']/60:.1f} 分钟**"
          f"（不含 {s0['load_sec']:.1f}s 模型加载），并行占用下 {s0['sec_per_item']:.3f}s/题。")
        A(f"- **对照口径 5-shot（官方 dev 5 例/科，leaderboard 口径）："
          f"{s5['n_ok']}/{s5['n_items']} = {pct(s5['micro_acc'])}**；52 科宏平均 {pct(s5['macro_acc'])}；"
          f"评测耗时 **{s5['eval_sec']:.1f}s ≈ {s5['eval_sec']/60:.1f} 分钟**"
          f"（不含 {s5['load_sec']:.1f}s 加载），{s5['sec_per_item']:.3f}s/题。")
    else:
        A(f"- **主口径 0-shot（官方 answer-only prompt，中文科目名，生成 A–D）："
          f"{s0['n_ok']}/{s0['n_items']} = {pct(s0['micro_acc'])}**（micro，按题加权）；"
          f"52 科宏平均 {pct(s0['macro_acc'])}。评测耗时 **{s0['eval_sec']:.1f}s ≈ {s0['eval_sec']/60:.1f} 分钟**"
          f"（不含 {s0['load_sec']:.1f}s 模型加载），并行占用下 {s0['sec_per_item']:.3f}s/题。")
        A("- 5-shot（官方 dev 5 例/科）对照口径：运行中/未完成，完成后再补入本报告。")
    A(f"- 结论：V16 在 C-Eval 全量 val 上 **贴近随机线（25%）**——0-shot {pct(s0['micro_acc'])}"
      f"（Wilson 95% CI {pct(lo)}–{pct(hi)}），仅比 25% 高 {100*(s0['micro_acc']-0.25):.2f}pp；"
      f"同一模型在 CMMLU 全量（11,582 题，官方 zero-shot prompt）为 27.60%（3,197/11,582），"
      "两者都说明：**CMMLU 官方 prompt 格式的 SFT 没有带来可迁移的 C-Eval 知识/推理能力**。")
    A(f"- 预测行为：0-shot 下 **100% 只输出一个 A–D 字母**（1,346/1,346，无空答/无解析失败），"
      f"但位置偏置极重：**A 占 {100*dist(r0)['A']/n:.1f}%（{dist(r0)['A']}/{n}）**，B {dist(r0)['B']}、"
      f"D {dist(r0)['D']}、C {dist(r0)['C']}；按该预测分布与各科金标分布随机打乱（保留偏置、去掉知识）"
      f"的期望约 {pct(exp_bias)}，实测 {pct(s0['micro_acc'])} 仅高 {100*(s0['micro_acc']-exp_bias):.2f}pp。"
      "**0-shot 成绩基本可由 A 偏置 + 题目金标分布解释，不能当作真实学科能力。**")
    if s5 is not None:
        d5 = dist(r5)
        flips = [(a, b) for a, b in zip(r0, r5) if a["ok"] != b["ok"]]
        gained = sum(1 for a, b in flips if b["ok"])
        lost = len(flips) - gained
        A(f"- 5-shot 下字母分布：A {d5['A']} / B {d5['B']} / C {d5['C']} / D {d5['D']}，"
          f"答案跟随率 {100*s5['answer_only_follow_rate']:.1f}%，"
          f"相对 0-shot 变化 {100*(s5['micro_acc']-s0['micro_acc']):+.2f}pp（"
          f"{s5['n_ok']-s0['n_ok']:+d} 题）。5-shot 把 A 偏置进一步推到 {100*d5['A']/n:.1f}%、"
          f"C 只预测 {d5['C']} 次（{100*d5['C']/n:.1f}%）；两口径在 {len(flips)}/1346 题上对错翻转"
          f"（由错变对 {gained} 题、由对变错 {lost} 题，净 {gained-lost:+d} 题），"
          "few-shot 示例没有带来可用的区分能力。")
    A("")
    A("## 2. 评测对象与口径")
    A("")
    A("### 2.1 模型与运行环境")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A("| 模型 | V16 `ckpt_sft_233000_v16_cmmlu_official.pt`（051: `/root/autodl-tmp/ckpt_sft_233000_v16_cmmlu_official.pt`） |")
    A(f"| checkpoint 大小 / sha256 | {CKPT_BYTES:,} B / `{CKPT_SHA}` |")
    A("| 加载器 | `/root/repo/ops/eval/_eval610.py` 的 `build()`（importlib 动态加载，未改动） |")
    A("| tokenizer | `/root/autodl-tmp/tokenizer65k/tokenizer.json`（与 CMMLU 评测同一份） |")
    A(f"| 设备 | 051 · {s0['gpu']}，单卡，fp32 权重（`EVAL_DTYPE` 未设 = 默认），峰值显存 {s0['max_gpu_alloc_gb']} GB |")
    A(f"| 日期 / 机器时区 | 2026-12-21，051 为 CST（UTC+8）；0-shot 评测起止（加载完成后）{s0['started_at']} → {s0['finished_at']} |")
    A("")
    A("### 2.2 数据：C-Eval 全量 val（52 科，1,346 题）")
    A("")
    A("- 来源：HuggingFace `ceval/ceval-exam`，每个 subject 目录下 "
      "`val-00000-of-00001.parquet` 与 `dev-00000-of-00001.parquet`（经 `hf-mirror.com` 镜像下载到 051；"
      "本机保留了同一份 zip 与解压副本）。")
    A(f"- **52 个 subject 全部下载、全部评测**：val 合计 **{manifest['total_val']} 题**（各科 12–55 题），"
      f"dev 合计 {manifest['total_dev']} 题（每科恰好 5 题）。**没有子集/抽样/limit**（`limit_per_subject: null`）。")
    A("- 数据校验（本地 `ops/eval/_ceval_selftest.py`）：52 科、val 1,346 行、dev 每科 5 行；"
      "所有 `answer` ∈ {A,B,C,D}；题干/选项非空。逐文件字节数与 sha256 记录在 "
      "`metrics/ceval_v16_20261221/data_manifest.json`。")
    A("- 学科大类按官方 `subject_mapping.json`："
      + "、".join(f"{c} {d['n_subjects']} 科/{d['n']} 题" for c, d in
                 sorted(s0["categories"].items(), key=lambda kv: -kv[1]["n"])) + "。")
    A("")
    A("### 2.3 Prompt 与 0-shot / 5-shot 选择")
    A("")
    A("用 **C-Eval 官方 README 的 answer-only prompt**，`{科目}` 取官方 `subject_mapping.json` 的中文名，"
      "选项严格写成 `A. … / B. … / C. … / D. …`，以 `答案：` 结尾：")
    A("")
    A("```text")
    A("以下是中国关于{科目}考试的单项选择题，请选出其中的正确答案。")
    A("")
    A("{题目}")
    A("A. {选项A}")
    A("B. {选项B}")
    A("C. {选项C}")
    A("D. {选项D}")
    A("答案：")
    A("```")
    A("")
    A("- **主口径 = 0-shot**：不加任何示例。理由：(1) V16 是在 **0-shot 官方 CMMLU 模板**上 SFT 的"
      "（`_cmmlu_full_v16.py` 就是零样本 prompt），用同样的零样本设置才能和 V16 CMMLU 27.60% 对照；"
      "(2) C-Eval 官方 val 表同时给出 Zero-shot 与 Five-shot 两列，0-shot 是官方口径之一；"
      "(3) 任务给定的模板也是零样本。")
    A("- **对照口径 = 5-shot**：每科把官方 dev 的 5 道示例按同一 answer-only 模板接在 instruction 之后"
      "（每例 `题目\\nA. …\\nD. …\\n答案：X\\n\\n` 共 5 例，再跟测试题），**不放入 explanation**"
      "（官方 answer-only 模板只用答案字母）。这是 C-Eval 排行榜常用的 few-shot 设置，用作口径对照。")
    A("- 0-shot 实际输入样例（`computer_network` val id=0）：")
    A("")
    A("```text")
    cn = mapping["computer_network"][1]
    row0 = pd.read_parquet(DATA / "computer_network" / "val-00000-of-00001.parquet").to_dict("records")[0]
    A(L.render_prompt(row0, cn, ()))
    A("```")
    A("")
    A(f"- **长度审计**（本机 tokenizer65k，`ops/eval/_ceval_lengths.py`）：0-shot 题面 token 数 "
      f"min {lengths['zero_shot']['min']} / p50 {lengths['zero_shot']['p50']} / p95 {lengths['zero_shot']['p95']} / "
      f"max {lengths['zero_shot']['max']}；5-shot min {lengths['five_shot']['min']} / p50 {lengths['five_shot']['p50']} / "
      f"p95 {lengths['five_shot']['p95']} / max {lengths['five_shot']['max']}。**全部 < 2048**，"
      "没有触发左截断（0-shot 超 2048 的 0 题，5-shot 0 题）。")
    A("")
    A("### 2.4 解码与判分（与 V16 CMMLU 全量脚本逐行一致，只换 prompt）")
    A("")
    A("- 生成：greedy（`argmax`），`max_new=6` tokens，KV cache，fp32，无 repetition penalty/温度/top-p，EOS 提前停止。"
      "与 `/root/autodl-tmp/pilot/_cmmlu_full_v16.py` 的 `gen()` 同一实现（`cur = x[:, -1:] if past is not None else x[:, -2048:]`）。")
    A("- 判分：`pred = 解码文本中第一个属于 ABCD 的字符`，`gold = answer.strip().upper()[0]`；与 V16 CMMLU 脚本同一 `parse`。"
      "另记录严格解析（要求首字符/常见前缀后为 A–D）与 answer-only 跟随率作诊断。")
    A("- 判分全部本地可复算：`metrics/ceval_v16_20261221/v16_ceval_val_*.jsonl` 每行含 `subject, id, gold, pred, ok, raw`。")
    A("")
    A("## 3. 结果")
    A("")
    A("### 3.1 总表")
    A("")
    A("| 口径 | 正确/总数 | micro（按题） | macro（52 科平均） | 随机线 | Wilson 95% CI（micro） | 评测耗时 | s/题 |")
    A("|---|---:|---:|---:|---:|---|---:|---:|")
    A(f"| **0-shot（主口径）** | **{s0['n_ok']}/{s0['n_items']}** | **{pct(s0['micro_acc'])}** | {pct(s0['macro_acc'])} | 25.00% | "
      f"{pct(lo)} – {pct(hi)} | {s0['eval_sec']:.1f}s（{s0['eval_sec']/60:.1f} min） | {s0['sec_per_item']:.3f} |")
    if s5 is not None:
        lo5, hi5 = wilson(s5["n_ok"], s5["n_items"])
        A(f"| 5-shot（对照） | {s5['n_ok']}/{s5['n_items']} | {pct(s5['micro_acc'])} | {pct(s5['macro_acc'])} | 25.00% | "
          f"{pct(lo5)} – {pct(hi5)} | {s5['eval_sec']:.1f}s（{s5['eval_sec']/60:.1f} min） | {s5['sec_per_item']:.3f} |")
    A("")
    A("> micro = 总正确 / 总题数（本次报告的分数）；macro = 先算每科准确率再对 52 科等权平均"
      "（C-Eval 官方表的 Average 是这种按科平均）。")
    A("")
    A("### 3.2 分学科大类")
    A("")
    A("| 大类 | 科目数 | 题数 | 0-shot 正确 | 0-shot micro | 0-shot macro |"
      + (" 5-shot 正确 | 5-shot micro | 5-shot macro |" if s5 is not None else ""))
    A("|---|---:|---:|---:|---:|---:|" + ("---:|---:|---:|" if s5 is not None else ""))
    order = ["STEM", "Social Science", "Humanities", "Other"]
    for c in order:
        d = s0["categories"][c]
        line = (f"| {c} | {d['n_subjects']} | {d['n']} | {d['ok']} | {pct(d['micro_acc'])} | {pct(d['macro_acc'])} |")
        if s5 is not None:
            e = s5["categories"][c]
            line += f" {e['ok']} | {pct(e['micro_acc'])} | {pct(e['macro_acc'])} |"
        A(line)
    line = (f"| **合计** | **52** | **{s0['n_items']}** | **{s0['n_ok']}** | **{pct(s0['micro_acc'])}** | **{pct(s0['macro_acc'])}** |")
    if s5 is not None:
        line += f" **{s5['n_ok']}** | **{pct(s5['micro_acc'])}** | **{pct(s5['macro_acc'])}** |"
    A(line)
    A("")
    A("### 3.3 分科明细（52 科）")
    A("")
    if s5 is not None:
        A("| # | subject | 中文名 | 大类 | 题数 | 0-shot 正确 | 0-shot 准确率 | 5-shot 正确 | 5-shot 准确率 | Δ(5−0) |")
        A("|---:|---|---|---|---:|---:|---:|---:|---:|---:|")
    else:
        A("| # | subject | 中文名 | 大类 | 题数 | 0-shot 正确 | 0-shot 准确率 |")
        A("|---:|---|---|---|---:|---:|---:|")
    idx = 0
    for c in order:
        for s in sorted(k for k, v in s0["per_subject"].items() if v["category"] == c):
            idx += 1
            v0 = s0["per_subject"][s]
            row = (f"| {idx} | `{s}` | {v0['cn_name']} | {c} | {v0['n']} | {v0['ok']} | {100*v0['acc']:.1f}% |")
            if s5 is not None:
                v5 = s5["per_subject"][s]
                row += f" {v5['ok']} | {100*v5['acc']:.1f}% | {100*(v5['acc']-v0['acc']):+.1f}pp |"
            A(row)
    A("")
    ps = s0["per_subject"]
    accs = [v["acc"] for v in ps.values()]
    items = sorted(ps.items(), key=lambda kv: kv[1]["acc"])
    A(f"- 0-shot 分科准确率：均值 {100*statistics.mean(accs):.2f}% / 中位数 {100*statistics.median(accs):.2f}% / "
      f"标准差 {100*statistics.stdev(accs):.2f}% / min {100*min(accs):.1f}% / max {100*max(accs):.1f}%。")
    A("- 0-shot 最高 5 科：" + "、".join(f"`{k}` {v['ok']}/{v['n']}={100*v['acc']:.1f}%" for k, v in items[::-1][:5]) + "；")
    A("- 0-shot 最低 5 科：" + "、".join(f"`{k}` {v['ok']}/{v['n']}={100*v['acc']:.1f}%" for k, v in items[:5]) + "。")
    A("")
    A("## 4. 预测分布、位置偏置与解析质量")
    A("")
    g0 = gold_dist(r0)
    d0 = dist(r0)
    A("| 字母 | 金标数（占比） | 0-shot 预测数（占比） | 0-shot 按金标准确率 |"
      + (" 5-shot 预测数（占比） | 5-shot 按金标准确率 |" if s5 is not None else ""))
    A("|---|---:|---:|---:|" + ("---:|---:|" if s5 is not None else ""))
    d5 = dist(r5) if r5 is not None else None
    for c in "ABCD":
        gok = sum(1 for r in r0 if r["gold"] == c and r["ok"])
        line = (f"| {c} | {g0[c]}（{100*g0[c]/n:.1f}%） | {d0[c]}（{100*d0[c]/n:.1f}%） | "
                f"{gok}/{g0[c]} = {100*gok/g0[c]:.1f}% |")
        if s5 is not None:
            gok5 = sum(1 for r in r5 if r["gold"] == c and r["ok"])
            line += f" {d5[c]}（{100*d5[c]/n:.1f}%） | {gok5}/{g0[c]} = {100*gok5/g0[c]:.1f}% |"
        A(line)
    A("")
    A("0-shot 混淆矩阵（行 = 金标，列 = 预测；每格为题数）：")
    A("")
    cm = confusion(r0)
    A("| 金标 \\ 预测 | A | B | C | D |")
    A("|---|---:|---:|---:|---:|")
    for g in "ABCD":
        A(f"| {g} | " + " | ".join(str(cm[(g, p)]) for p in "ABCD") + " |")
    A("")
    if s5 is not None:
        A("5-shot 混淆矩阵（行 = 金标，列 = 预测）：")
        A("")
        cm5 = confusion(r5)
        A("| 金标 \\ 预测 | A | B | C | D |")
        A("|---|---:|---:|---:|---:|")
        for g in "ABCD":
            A(f"| {g} | " + " | ".join(str(cm5[(g, p)]) for p in "ABCD") + " |")
        A("")
    A("诊断指标：")
    A("")
    A("| 指标 | 0-shot |" + (" 5-shot |" if s5 is not None else ""))
    A("|---|---:|" + ("---:|" if s5 is not None else ""))
    A(f"| 解码为空或没有 A–D 的题数（unparsed） | {s0['unparsed']} |" + (f" {s5['unparsed']} |" if s5 is not None else ""))
    A(f"| 严格解析器与主解析一致的题数（/1346） | {s0['strict_parser_agree']} |"
      + (f" {s5['strict_parser_agree']} |" if s5 is not None else ""))
    A(f"| 严格解析器准确率 | {pct(s0['strict_parser_acc'])} |" + (f" {pct(s5['strict_parser_acc'])} |" if s5 is not None else ""))
    A(f"| 只输出单个 A–D（可带标点）比例（answer-only follow） | {pct(s0['answer_only_follow_rate'])} |"
      + (f" {pct(s5['answer_only_follow_rate'])} |" if s5 is not None else ""))
    A(f"| 预测 A 的占比 | {100*d0['A']/n:.1f}% |" + (f" {100*d5['A']/n:.1f}% |" if s5 is not None else ""))
    A(f"| 按预测分布随机打乱的期望准确率（保留偏置） | {pct(exp_bias)}（{exp_ok:.1f}/1346） |"
      + (f" — |" if s5 is not None else ""))
    A(f"| 永远选 A 的准确率 | {pct(always_a)}（{g0['A']}/1346） |"
      + (f" — |" if s5 is not None else ""))
    A("")
    A("> 解读：0-shot 输出格式 100% 合规（全是单字母，解析零失败），所以分数不是解析问题；问题是模型几乎总选 A。"
      "预测与金标同分布打乱后期望约 24.31%，实测 25.93%，**超出随机偏置基线仅约 1.6pp**；"
      "按金标字母看：金标 A 时 57.7% 答对，而金标 C 时只有 9.6%——模型并没有在四个选项间做有效区分。")
    A("")
    A("## 5. 与 C-Eval 官方 val 参考值对比")
    A("")
    A("C-Eval 官方 README「Results On Validation Split」（1,346 题，取自官方仓库 2026-12-21）：")
    A("")
    A("| 模型 | 0-shot | 5-shot |")
    A("|---|---:|---:|")
    for name, z, f in ANCHORS:
        A(f"| {name} | {z:.1f}% | {f:.1f}% |")
    A(f"| **V16（本次，V16 ckpt）** | **{100*s0['micro_acc']:.2f}%** | "
      + (f"**{100*s5['micro_acc']:.2f}%** |" if s5 is not None else "— |"))
    A("| 随机基线 | 25.0% | 25.0% |")
    A("")
    A("- 参考值都是官方 val 表的 Average（按科平均）。V16 的 0-shot 25.93%（micro）/ 25.74%（macro）"
      "低于官方表的 Chinese-LLaMA-13B 29.4%、Chinese-Alpaca-13B 32.0%，也低于 ChatGLM-6B 39.7%，"
      "**处于随机线附近**；与同模型 CMMLU 全量 27.60%（3,197/11,582，test）相互印证。")
    if s5 is not None:
        A(f"- 5-shot 对照 {pct(s5['micro_acc'])} 与 0-shot {pct(s0['micro_acc'])} 的差为 "
          f"{100*(s5['micro_acc']-s0['micro_acc']):+.2f}pp；官方表中不少开源模型 5-shot 反而低于 0-shot，"
          "V16 的情况见上表。")
    A("")
    A("## 6. 样例（0-shot；原文来自 val parquet，预测来自结果 jsonl）")
    A("")
    samples = [("正确", "art_studies", True), ("正确", "logic", True),
               ("错误", "high_school_chinese", False), ("错误", "computer_network", False),
               ("错误", "middle_school_biology", False)]
    for tag, subj, okflag in samples:
        cand = [r for r in bys0[subj] if r["ok"] == okflag]
        if not cand:
            continue
        r = cand[0]
        df = pd.read_parquet(DATA / subj / "val-00000-of-00001.parquet")
        row = df[df["id"] == r["id"]].iloc[0].to_dict()
        A(f"**{tag}样例 — `{subj}`（{mapping[subj][1]}）id={r['id']}：gold={r['gold']}，pred={r['pred']}，raw=`{r['raw']}`**")
        A("")
        A("```text")
        A(f"{row['question'].strip()}")
        for c in "ABCD":
            A(f"{c}. {str(row[c]).strip()}")
        A("```")
        A("")
    if s5 is not None:
        A("**5-shot 示例（与 0-shot 对照）**：")
        A("")
        m5 = {(r["subject"], r["id"]): r for r in r5}
        m0 = {(r["subject"], r["id"]): r for r in r0}
        for label, subj, rid in (("5-shot 由错变对", "accountant", 12),
                                 ("5-shot 由对变错", "college_economics", 0)):
            a0 = m0[(subj, rid)]
            b5 = m5[(subj, rid)]
            df = pd.read_parquet(DATA / subj / "val-00000-of-00001.parquet")
            row = df[df["id"] == rid].iloc[0].to_dict()
            A(f"**{label} — `{subj}`（{mapping[subj][1]}）id={rid}：gold={a0['gold']}，"
              f"0-shot pred=`{a0['raw']}`，5-shot pred=`{b5['raw']}`**")
            A("")
            A("```text")
            A(f"{row['question'].strip()}")
            for c in "ABCD":
                A(f"{c}. {str(row[c]).strip()}")
            A("```")
            A("")
        A("5-shot 总体并未改变“几乎总选 A”的主导偏置（A 62.0%、C 仅 0.7%），见第 4 节分布。")
        A("")
    A("## 7. 耗时与资源")
    A("")
    A("| 项 | 0-shot |" + (" 5-shot |" if s5 is not None else ""))
    A("|---|---:|" + ("---:|" if s5 is not None else ""))
    A(f"| 模型加载 | {s0['load_sec']:.1f}s |" + (f" {s5['load_sec']:.1f}s |" if s5 is not None else ""))
    A(f"| 评测（含 tokenize/生成/写入） | {s0['eval_sec']:.1f}s（{s0['eval_sec']/60:.1f} min） |"
      + (f" {s5['eval_sec']:.1f}s（{s5['eval_sec']/60:.1f} min） |" if s5 is not None else ""))
    A(f"| 总墙钟（含加载） | {s0['total_sec']:.1f}s |" + (f" {s5['total_sec']:.1f}s |" if s5 is not None else ""))
    A(f"| 平均每题 | {s0['sec_per_item']:.3f}s |" + (f" {s5['sec_per_item']:.3f}s |" if s5 is not None else ""))
    A(f"| 峰值显存（torch 统计） | {s0['max_gpu_alloc_gb']} GB |" + (f" {s5['max_gpu_alloc_gb']} GB |" if s5 is not None else ""))
    A("")
    A("- 051 当时同时有别的评测在跑（GPU 利用率 48–99%、显存被占 4–70 GB 不等），墙钟时间包含争用；"
      "V16 CMMLU 全量 11,582 题此前约 728.5s。本任务为单进程 batch=1 顺序 greedy 生成，未改并行设置。")
    if s5 is not None:
        A(f"- 0-shot 评测起止（不含加载）{s0['started_at']} → {s0['finished_at']}；"
          f"5-shot 评测起止 {s5['started_at']} → {s5['finished_at']}（051 CST）。")
    A("")
    A("## 8. 复现与文件")
    A("")
    A("本地（Windows 工作区）新增文件：")
    A("")
    A("- 报告：`docs/bench/external-ceval-20261221.md`")
    A("- 脚本：`ops/eval/_ceval_fetch.py`（本机直连 HF，备份）、`ops/eval/_ceval_fetch_remote.py`（051 上经 hf-mirror 下载）、"
      "`ops/eval/_ceval_lib.py`（prompt/解析纯函数）、`ops/eval/_ceval_full_v16.py`（评测主脚本，051 上）、"
      "`ops/eval/_ceval_selftest.py`、`ops/eval/_ceval_verify.py`、`ops/eval/_ceval_lengths.py`、"
      "`ops/eval/_ceval_explore.py`、`ops/eval/_ceval_extra.py`、`ops/eval/_ceval_report.py`、"
      "`ops/eval/_ceval_ssh.py`（paramiko SSH 助手）。")
    A("- 数据与结果：`metrics/ceval_v16_20261221/` — `ceval-exam/<52 科>/{val,dev}-00000-of-00001.parquet`、"
      "`subject_mapping.json`、`data_manifest.json`、`prompt_length_audit.json`、`ceval_val_dev.zip`、"
      f"`v16_ceval_val_0shot.json` / `.jsonl` / `.log`"
      + ("、`v16_ceval_val_5shot.json` / `.jsonl` / `.log`" if s5 is not None else "") + "。")
    A("")
    A("051 上（`/root/autodl-tmp/`）：")
    A("")
    A("- `/root/autodl-tmp/_ceval_full_v16.py`、`/root/autodl-tmp/_ceval_lib.py`、`/root/autodl-tmp/_ceval_fetch.py`")
    A("- `/root/autodl-tmp/ceval/ceval-exam/…`、`/root/autodl-tmp/ceval/results/v16_ceval_val_0shot.*`"
      + ("、`/root/autodl-tmp/ceval/results/v16_ceval_val_5shot.*`" if s5 is not None else ""))
    A("")
    A("复现命令（051，`/root/miniconda3/bin/python`；未设置 `EVAL_DTYPE`/`EVAL_DEVICE`，与 CMMLU 脚本相同）：")
    A("")
    A("```bash")
    A("python /root/autodl-tmp/_ceval_full_v16.py --shots 0 \\")
    A("    --out /root/autodl-tmp/ceval/results/v16_ceval_val_0shot.json")
    if s5 is not None:
        A("python /root/autodl-tmp/_ceval_full_v16.py --shots 5 \\")
        A("    --out /root/autodl-tmp/ceval/results/v16_ceval_val_5shot.json")
    A("```")
    A("")
    A("关键完整性证据：")
    A("")
    A(f"- checkpoint sha256 `{CKPT_SHA}`（`sha256sum` 于 051，就是 V16 `ckpt_sft_233000_v16_cmmlu_official.pt`；"
      "评测前后未修改）。")
    A("- 结果 jsonl 与汇总 json 的 `n_items=1346`、`n_subjects=52`、`sum(ok)=n_ok` 在本机脚本里做了 assert 校验；"
      "每行保留 `subject/id/gold/pred/ok/raw`，可逐题复算。")
    for tag, s in (("0-shot", s0), ("5-shot", s5)):
        if s is None:
            continue
        jp = OUT / f"v16_ceval_val_{'0shot' if tag == '0-shot' else '5shot'}.json"
        lp = jp.with_suffix(".jsonl")
        A(f"- {tag} 结果：`{jp.name}` sha256 `{sha256_file(jp)[:16]}…`、`{lp.name}` sha256 `{sha256_file(lp)[:16]}…`；"
          f"`limit_per_subject={s['limit_per_subject']}`。")
    A("")
    A("## 9. 局限与下一步")
    A("")
    A("- 这是官方 **val** split（1,346 题），不是私有标签的 test（12,342 题）；官方 val 表与本表同口径可比。"
      "本次只报 val，没有提交 test，也没有对 val 调任何超参。")
    A("- 只做了生成式 answer-only（greedy）评测，未做 logprob 选项打分、temperature 采样、CoT prompt 或多次采样；"
      "但 100% 单字母输出说明生成格式本身不是瓶颈。")
    A("- 0-shot 主口径与 V16 的训练/此前 CMMLU 口径一致；5-shot 是对官方 leaderboard 常用设置的补充对照。"
      if s5 is not None else
      "- 0-shot 主口径与 V16 的训练/此前 CMMLU 口径一致；5-shot 对照待完成。")
    A("- **结论：V16 的 C-Eval 全量 val 0-shot 25.93%"
      + (f" / 5-shot {100*s5['micro_acc']:.2f}%" if s5 is not None else "")
      + "，均贴近随机线，且由严重 A 位置偏置主导；"
      "与 CMMLU 27.60% 一起说明，靠 CMMLU 官方模板 SFT 并不能把 C-Eval 做出来。** "
      "下一步应走知识 CPT / 更大基座 / 真正覆盖多学科知识的数据，而不是继续在 1.5B 上做同分布 prompt SFT。")
    A("")
    REPORT.write_text("\n".join(L_), encoding="utf-8")
    print(f"wrote {REPORT} ({REPORT.stat().st_size} B)")
    print(f"0-shot: {s0['n_ok']}/{s0['n_items']} = {pct(s0['micro_acc'])} macro {pct(s0['macro_acc'])} eval {s0['eval_sec']}s")
    if s5 is not None:
        print(f"5-shot: {s5['n_ok']}/{s5['n_items']} = {pct(s5['micro_acc'])} macro {pct(s5['macro_acc'])} eval {s5['eval_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
