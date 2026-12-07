# Laniakea-1.5B — a 1.5B Transformer trained from scratch

A 1.51B-parameter modern decoder (d=2304, 28 layers, 16 heads, 4 KV heads, SwiGLU 5120,
RoPE, QK-norm, tied embeddings, 4096-token context) trained from scratch on two A800s,
and used as the model layer of an OSS risk/compliance audit chat product:
**295** for front-end chat, **305** for safety. English is the primary README;
中文版见 [`README.zh.md`](README.zh.md). Full run history lives in the archive notes below.

## Status — 2026-12-07

| | |
|---|---|
| **v8i4 continuation (running)** | resume step 172,500 (33.91B tokens seen) → **45.825B**; `step 178,470` at 09:35, **21.2k tok/s**, 4 processes, 2×A800 DDP + `torch.compile` |
| **Timeline** | LR decay (WSD `--stages 0.75,0.90`) starts at step **209,770** ≈ **2026-12-09 18:15**; run ends step **233,078** ≈ **2026-12-12 06:20** |
| **Data audit** | replay_math rebuilt from verified CoT (old `dl_math` was **95.2% C++**); replay_code de-licensed (1.20B tokens / 369,899 docs); new_zh ↔ MNBVC full-document hash: **38 shared docs / 14,337 tokens**; all buckets have docs == EOS |
| **Observed loss (v8i4)** | 441 logged records step 172,510–176,910: all-bucket mean **2.555** / median 2.573, new_zh 2.579, MNBVC 2.699, code 2.39, math 2.33; later windows plateau at **2.59–2.61**, last window 2.587 — no divergence |
| **Reference held-out validation (v7 checkpoint)** | **3.4463** vs resume93 **3.9502** at step 173,250 (0.74B new tokens): **−0.504 nat** (seq 4096, document-aligned Chinese held-out set) |
| **32B LoRA (side track)** | Qwen3-32B + OSS LoRA, 4-bit NF4 DDP on 2×A800: 610 rule **505** / semantic **574**; HardBench **45/90** (base 62/90) — not the product replacement |
| **Main run** | 36B-token budget, 183,105 steps of 196,608 tokens; final base `base100p` done; the 93% snapshot is the v7/v8 starting point |
| **SFT 长答改造 (2026-12-07)** | 295 基线规则 610 **281**；最佳臂 **t2r**（295 → teacher2 → refusal 300 步 lr5e-7）规则 **297/610**、safety **5.12**（295 4.78）、中位 70 字；从 base100p 直接长答 SFT 失败（234，safety 0.92、EQ 1.11）。长答数据审计删掉 40% 垃圾（OCR 教科书残页/英文代码/复读/广告）。账本见 [`训练账本-20261123.md`](docs/reports/训练账本-20261123.md) |
| **Vision (2026-12-07 审计,结论)** | 16 张新图约 7–8/16 像样；盲盒 36/36 作废（训练集内+宽松判据）。**P1/P2 合同字段抽取三轮全失败**：base100p JSON 0%、t2r JSON 94% 但字段 0%，v0/v1/v2 重训后解析 ≤28.6%、字段全程 0；“完美 OCR 文本 + 1.5B” 也抽不出字段。结论：**视觉臂只做图片描述/demo，合同字段走 OCR+规则/API 大模型**。详见 [`vision-ocr-p1-p2-report-20261207.md`](docs/vlm/vision-ocr-p1-p2-report-20261207.md) |

## Continuation: the v8 series

v8 replaces the earlier anneal-only continuation with a rebuilt 12.5B mixture drawn from
clean, mostly newly downloaded sources. v8i4 is the current running iteration; its whole
corpus and every audit script live in `ops/corpus/` and `docs/data/`.

### What is new in v8i4

- **Replay repaired, not recycled.** `replay_math` was rebuilt from verified CoT: the old
  `dl_math` source turned out to be **95.2% C++** (a mislabelled bucket), now replaced by
  831.6M tokens of real math CoT; `replay_code` lost its license-header shards and now holds
  1.20B tokens / 369,899 documents. This also removes the "same code stream seen three times"
  issue that the first v8 audit found (**99.97%** duplicate docs).
- **Chinese upgraded.** `new_zh` is the filtered CWT2.0-HQ + OpenCSG stream; MNBVC adds a
  cleaned 1.30B-token book/blog/crawler slice with political/news/junk filtered. The pair is
  cross-checked by full-document hash (38 shared docs / 14,337 tokens, 0.002%).
- **Knowledge and school subjects.** 116.3M tokens of Chinese+English textbooks
  (`new_subject`, OCR index pages removed), 13.5M tokens of K12 textbook/exam material
  (ModelScope `OpenDataLab/K12textbook` + strict-filtered MNBVC), plus letters and a small
  human-dialogue bucket.
- **Real project code.** 34.9M tokens from 5,533 files of real multi-file repositories
  (Raft consensus engine, training harness, carbon-aware serving, algorithm notes) — not
  standalone snippets.
- **Chinese instructions.** `new_instr_zh` (158k tokens: LeetCode/ACM/Python notes) fixes the
  "instr is all English" problem found in the spotcheck.
- **Bookkeeping fixes.** 8 truncated `replay_code` bins got a final EOS; every bucket now has
  docs == EOS; one single-batch gnorm outlier (46.95) was clipped and nothing else left the
  normal range.

### v8i4 mixture (12.5B tokens)

| group | B | share |
|---|---:|---:|
| Chinese new (`new_zh` + MNBVC) | 7.100 | 56.8% |
| replay (`replay_zh/en/code/math`) | 2.157 | 17.3% |
| new English (`new_foreign_en`) | 0.680 | 5.4% |
| new code (`new_foreign_code` + project code) | 0.817 | 6.5% |
| new math (`new_foreign_math`) | 0.490 | 3.9% |
| encyclopedia | 0.600 | 4.8% |
| `instr` + `new_instr_zh` | 0.200 | 1.6% |
| `new_subject` + `new_k12` | 0.165 | 1.3% |
| `table_rag` | 0.120 | 1.0% |
| `agent_traj` | 0.100 | 0.8% |
| `extra_zh_story` / `new_behavior` / letters / dialogue | 0.071 | 0.6% |

### Plan

- **2026-12-09 ≈ 18:15 (step 209,770)**: anneal restart. LR decay begins; at the same time
  `new_r1_short` enters the mixture — 0.05–0.08B tokens of filtered R1 reasoning traces
  (≤2048 tokens, complete verified answers, Chinese-first; OpenR1-Math-220k + Chinese
  R1-distill-110k), reallocated from `new_zh` inside the same 12.5B budget, so the total
  budget and ETA are unchanged.
- **2026-12-12 ≈ 06:20 (step 233,078)**: finish, checkpoint averaging and held-out validation,
  then the 610 / chat / long-form evaluation pass.
- **After CPT**: retrain SFT on the frozen v2.0 base (recorded as **v2.1** arms in the
  [SFT ledger](docs/sft/SFT臂账本-20261205.md)) — baseline recipe, a length-fixed arm, and
  hybrid-thinking experiments (70% direct answers + 30% short think traces with a textual
  control token, plus a cost router fallback); both modes are scored on 610 with latency.
  The same R1 short traces are the SFT source, so no new data is needed.

## Results (same semantic ruler; 295 = 289 / 246)

| model | 610 sem | 500 sem | note |
|---|---:|---:|---|
| OSS-1.5B legal-boost (304) | **293** | 250 | best 610 on this ruler |
| safety-boost (305) | 291 | 249 | product safety arm |
| repro295mix | 290 | 246 | **product front recipe** |
| 295 chatfix | 289 | 246 | front-end baseline |
| V10-fmt | 288 | **249** | best 500; format specialisation |
| Qwen2.5-7B + OSS LoRA (ours) | **549** | 442 | 7B with our LoRA recipe |
| Qwen3-32B (reference) | 566 | 458 | API semantic rejudge |

**HardBench v1 (90 deterministic items):** Qwen3-32B **62/90** (current #1); our best 1.5B arms **32/90**; direct table answering stays 0–5/20 for 1.5B — tables must go through tool execution.

> Judge note (2026-12-04): the arith/table rule "take the last number" marks every one of
> **117 tool-calling answers wrong**; executing the emitted `calc` expressions shows **28 were
> correct**, moving `exprv0` from 11/50 to 21/50. Reports now split **strict** (one number only)
> and **executed** (tool run) columns, and archive full answers — the old 300-char truncation
> made 32 rows unreproducible. See §7 of [`docs/status/v7-launch-20261204.md`](docs/status/v7-launch-20261204.md).

### SFT length audit (2026-12-05)

The 295 and 305 arms are under-answering, not just "concise": on the frozen 610 set, 295 has a
median answer of **62 characters**, **48.5%** of answers are at most one sentence, and the
knowledge dimension has a median of **25 characters** with **51.7%** one-sentence answers.
305 is nearly identical (median 64, 45.1% one-sentence; knowledge median 25, 49.4%).
Some one-sentence knowledge answers are also factually wrong (water density 9.2 g/cm³,
1011₂ = 36). The audit and examples are in
[`docs/bench/295-305-length-audit-20261205.md`](docs/bench/295-305-length-audit-20261205.md).
The fix belongs in SFT data, not in the CPT mixture: short social replies stay short, while
knowledge/technical questions need multi-paragraph answers and a length-matching rubric.

## Repository map

```
ops/train/        trainer (DDP + compile), sampler, validation, monitor
ops/corpus/       corpus builders, audits, dedup, tokenizer bins
ops/sft/          SFT / LoRA / QLoRA (1.5B and 32B)
ops/eval/         610 ruler, HardBench, semantic rejudge
ops/serve/        OpenAI-compatible adapter, vLLM serving, RAG
research/         model, trainer, schedules
paper/paper.tex   the paper (LaTeX)
docs/status/      run logs, gates, launch/verification notes
docs/bench/       boards, HardBench, judge versions
config-1_5b.yaml  model config
```

## Quick start

```bash
# unit tests / smoke
python -m pytest -q

# reproduce the v7 continuation (see the launch note for full flags and paths)
torchrun --nproc_per_node=2 ops/train/_train_1b_v2_smoke.py \
  --config config-1_5b.yaml --micro 3 --seq 4096 --accum 8 \
  --out /path/to/ckpt --tokens 45.825e9 --stages 0.75,0.90 --lr 1e-4
```

Runs are auditable: corpus ledger, checkpoints, per-row evaluation sheets and judge versions
are all in `docs/`. A 2-hour monitor writes loss/tok/s/gnorm/val to `docs/bench/v7-monitor.jsonl`;
the anneal checkpoint at step ≥209,700 is snapshotted to `resume90p_v7_anneal.pt`.

## Documentation

- Paper: [`paper/paper.tex`](paper/paper.tex) — from-scratch 1.5B run, WSD schedule, data audit,
  post-training arms, measurement-error cautions, v7/v8 continuation.
- Corpus ledgers: [`docs/data/v8i3-corpus-ledger-20261205.md`](docs/data/v8i3-corpus-ledger-20261205.md),
  [`docs/data/v8h-corpus-ledger-20261205.md`](docs/data/v8h-corpus-ledger-20261205.md),
  [`docs/data/v8g-bucket-ledger-20261205.md`](docs/data/v8g-bucket-ledger-20261205.md);
  current mix in [`weights_v8i4.json`](weights_v8i4.json) and [`ops/corpus/_build_v8i4.py`](ops/corpus/_build_v8i4.py)
- Per-bucket loss for v8i4: [`docs/bench/per-bucket-loss-v8i4-20261206.md`](docs/bench/per-bucket-loss-v8i4-20261206.md)
- SFT ledger (1.5B arms + 30B/32B side line + v2.1 plan):
  [`docs/sft/SFT臂账本-20261205.md`](docs/sft/SFT臂账本-20261205.md); version ladder
  workbook [`docs/sft/SFT版本阶梯-20261201.xlsx`](docs/sft/SFT版本阶梯-20261201.xlsx)
- SFT length audit: [`docs/bench/295-305-length-audit-20261205.md`](docs/bench/295-305-length-audit-20261205.md);
  v8i bucket spotcheck: [`docs/data/v8i-spotcheck-20261205.md`](docs/data/v8i-spotcheck-20261205.md)
- Launch/preflight gates: [`docs/status/v7-launch-20261204.md`](docs/status/v7-launch-20261204.md),
  [`docs/status/v7-preflight-20261204.md`](docs/status/v7-preflight-20261204.md)
- Boards: [`docs/bench/board610.json`](docs/bench/board610.json),
  [`docs/bench/hardbench-v1-leaderboard-20261202.md`](docs/bench/hardbench-v1-leaderboard-20261202.md)
- Historical README (before the 2026-12-04 trim): [`docs/_archive-README-20261204.md`](docs/_archive-README-20261204.md)

## Licence

See [`LICENSE`](LICENSE). Model weights and data artefacts are produced by this repository;
third-party evaluation models retain their own licences.
