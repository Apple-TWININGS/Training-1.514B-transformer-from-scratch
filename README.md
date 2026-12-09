# Laniakea-1.5B — a 1.5B Transformer trained from scratch

A 1.51B-parameter modern decoder (d=2304, 28 layers, 16 heads, 4 KV heads, SwiGLU 5120,
RoPE, QK-norm, tied embeddings, 4096-token context) trained from scratch on two A800s,
and used as the model layer of an OSS risk/compliance audit chat product:
**295** for front-end chat, **305** for safety. English is the primary README;
中文版见 [`README.zh.md`](README.zh.md). Full run history lives in the archive notes below.

## Status — 2026-12-09

| | |
|---|---|
| **CPT (002, running)** | `v8i17` mixture, step **207,250 / 233,078** (**40.74B / 45.825B tokens**), 21.7k tok/s on 2×A800 |
| **Anneal switch (this week)** | moved **earlier and re-weighted**: at the next save the run switches to `corpus-v2-full-v8ianneal-code22` — **code weight 14% → 22.6%** (see “anneal code22” below) |
| **Run end** | step 233,078 ≈ **2026-12-12 06:20**; LR decay is WSD (`--stages 0.75,0.90`) |
| **Code erosion found** | in `v8i17` the code buckets **regress**: `replay_code` loss **2.04 → 2.35**, `new_project_code` 1.49 → 2.19 over 199.5k→207k; 610 code dim for the **base is 0/25** and the execution probe gives base **2/10** |
| **Fix in flight** | anneal corpus rebuilt with extra code (+9.5B tokens hard-linked from `corpus-v21`), small buckets capped, code at **22.6%**, ~**0.43 passes** overall → no overfitting risk |
| **SFT ladder (051)** | V1–V6 arms trained on the live CPT base; **V3 is the best 610 arm** (rule **293**, semantic **314**) |
| **610 board** | one merged semantic board only: [`docs/bench/board_merged.png`](docs/bench/board_merged.png) / [`.html`](docs/bench/board_merged.html) / [`.xlsx`](docs/bench/board_merged.xlsx) |
| **Judge rulers** | rule `v5.6+patch+key1123b` (strict 0/1) **and** DeepSeek semantic rejudge — never mixed; code dim additionally re-judged by **execution** (`docs/bench/codeexec-*.json`) |
| **Housekeeping** | 002 freed **104G** (20 duplicate `ckpt_100p` arms removed after 4MB-sha256 match against the cold copy; kept `v10fmt` 288, `legal-boost` 284, `base100p`, rebuilt soup); `resume93_latest.pt` backed up to the cold box (18G + md5) |

### Why the anneal corpus changed (2026-12-09)

The 610 ruler showed our SFT arms are weak on code (`code 2/25` vs 11–22 for older arms), and the
CPT buckets confirmed it is a **pretraining regression**, not an SFT artefact:

- `replay_code` (the anti-forgetting replay bucket) loss rose **2.04 → 2.35** during `v8i17`,
  `new_project_code` **1.49 → 2.19**; code share sat at only **~12.3%** of tokens.
- Execution probes (10 hand tests, `ops/eval/_code_exec_probe.py`): `base100p` **0/10**,
  `snapshot 200,750` **3/10**, `base 205k` **2/10** — the base is simply weak at writing code.
- SFT *raises* executable code (V3 **6/10**, V4 4/10), so the model can learn it when the data is
  there; the problem is the CPT mixture starving the code buckets.
- The 610 code questions also carry tiny budgets (`max_tok` 64–400, mostly 96); re-running them
  with **400 tokens + “code only”** prompt lifts V3 from 2/25 to **4/25** — still weak, so this is
  a capability gap, not only a decoding cap.

**Action:** `corpus-v2-full-v8ianneal-code22` (hard-linked bins, edited `manifest.json`):

| | before (v8ianneal) | after (code22) |
|---|---:|---:|
| code (`replay_code` + `new_foreign_code` + `new_project_code` + `dl_code`/`dl_code2`/`code_add`/`code_gold`) | 14.0% | **22.6%** |
| extra code tokens | — | **+9.5B** (`corpus-v21` bins, previously unused in anneal) |
| `new_bio_zh` / `new_fiction_zh` / `new_rpg_rules` | 4.5 / 4.2 / 2.8 passes | **≤0.30 passes** |
| `new_encyclopedia` | 0.28 passes | 0.81 passes (capped) |
| overall | 0.35 passes | **0.43 passes** (5.07B tokens over a 11.68B weight pool) |

`/root/restart_anneal.sh` now points at it; a save-boundary watcher (`_wait_save_anneal.sh`)
performs the switch at a fresh 250-step checkpoint.

## SFT ladder on the live CPT base (051)

Recipe lessons came from the per-dimension best arms of the SFT ledger (2026-12-01): small,
precise “补课” runs win — `legal-boost` (37,964 law rows, 1 pass, 1,191 steps, lr 1e-6) is the
single best source of **knowledge / translation / code / domain**; `safety-boost` and
`honest-v2` own **safety / empathy**; `v8.3+补课` owns **tool** (57/125); soup-averaging of
`chatfix` + `clean-safe` is worth 5–10 points for free.

| arm | base | mix | 610 rule | 610 semantic | K12-200 | calc-210 | workflow (lenient) |
|---|---|---|---:|---:|---:|---:|---:|
| V2 | 200,750 | core 72k + calc 25k + agent 7k | — | — | 14.1% | **21.9%** | 25% |
| **V3** | 205k | core 72k + safety 9k + law 20k + calc 20k + agent 8k (1,500 steps, lr 1e-6) | **293** | **314** | **17.1%** | 18.1% | **70%** |
| V4 | 205k | V3 minus law/calc, plus calc 30k + agent 12k | 287 | — | 16.1% | 19.0% | — |
| V5 / V6 | 200,750 | V5 = V4 + code/translation; V6 = tool 22% + code 11% + translation 5% | queued | | | | |

Dimension notes for V3 (610 rule): domain **71/140**, agent **42/125**, knowledge 55/87,
safety 34/49, creative 15/30, **code 2/25** (the one collapse). V3’s agent-story data
(“story + structured trace”, 2k rows × 4) is what lifted workflow from 30% to **70%** lenient.

## Evaluation rulers (never mix)

1. **Rule ruler** `dist/judge_v5` (`v5.6+patch+key1123b`, 0/1, exact):
   `610 = v3(285, agent excluded) + tool_125 + supp_200`; run with `ops/eval/_board610_run.py`.
2. **Semantic ruler**: same 610, all rule failures re-judged by `deepseek-chat`; the semantic
   total = rule total + recovered failures (coverage = every failure, so it is comparable).
3. **Execution judge for code** (`ops/bench/_judge610_codeexec.py`): extracts the answer
   (`expr` / `func` / `snippet` / `stdout` kinds in `docs/bench/code_tests.json`) and runs
   asserts in a subprocess. Results: `docs/bench/codeexec-20261209.json`,
   `codeexec-400tok-20261209.json`, `codeexec-20261209-external.json`.

### Current merged board (semantic ruler, 2026-12-09)

Top rows: DeepSeek-v4-pro **590**, Kimi-K3 **590**, Qwen4-MAX **588** (legacy), GPT-6-Astra **583**,
Qwen3-32B+OSS LoRA **574** (legacy), DeepSeek-Flash **570** (legacy), Gemini-4-Argon **567**
(legacy), GLM-5.3 / Qwen3-32B **566**, Claude-Opus-5.5 **564**, Qwen2.5-7B LoRA **549** …
our arms: **Legal 293, t2r 292, 305 291, 295 289** (red in the figure).

Rows marked *legacy* only have a total score (no answer sheets left on any machine), so their
heat-map cells are intentionally neutral (`Qwen4-MAX`, `DeepSeek-Flash`, `Gemini-4-Argon`,
`32B+OSS LoRA`, `MiniCPM5-1B`, `Qwen2.5-1.5B LoRA` and the small HF models after dims were found
to be from a different ruler). Answer-sheet provenance:
`docs/_archive-610-20261123/dist/api_runs/` (9 API anchors + `eval_hf/` 12 small models, 69 files).

## History: the v8 series

`v8` replaced the earlier anneal-only continuation with a rebuilt 12.5B mixture drawn from
clean, mostly newly downloaded sources; `v8i4` → `v8i17` were successive rebalances
(fiction pool expansion, mnbvc/edu/law/tech additions, code/English replay). The v8i4 mixture
below is preserved as the historical record; the live `v8i17` mixture is in
[`docs/data/v8i3-corpus-ledger-20261205.md`](docs/data/v8i3-corpus-ledger-20261205.md) and
`weights_v8i4.json`.

| group (v8i4) | B | share |
|---|---:|---:|
| Chinese new (`new_zh` + MNBVC) | 7.100 | 56.8% |
| replay (`replay_zh/en/code/math`) | 2.157 | 17.3% |
| new English | 0.680 | 5.4% |
| new code | 0.817 | 6.5% |
| new math | 0.490 | 3.9% |
| encyclopedia | 0.600 | 4.8% |
| instr / subject+K12 / table_rag / agent_traj / stories | 0.656 | 5.3% |

**HardBench v1 (90 deterministic items):** Qwen3-32B **62/90**; our best 1.5B arms **32/90**;
direct table answering stays 0–5/20 for 1.5B — tables must go through tool execution.
HardBench v0 on V3/V4 (2026-12-09): arith 0–2/30, table 0/10, prompt-injection resistance
**10/10**, benign 17/20, agent 2/12.

> Judge note (2026-12-04): the arith/table rule “take the last number” marks every one of
> **117 tool-calling answers wrong**; executing the emitted `calc` expressions shows **28 were
> correct**, moving `exprv0` from 11/50 to 21/50. Reports split **strict** and **executed**
> columns. See §7 of [`docs/status/v7-launch-20261204.md`](docs/status/v7-launch-20261204.md).

### SFT length audit (2026-12-05)

The 295 and 305 arms are under-answering, not just “concise”: on the frozen 610 set, 295 has a
median answer of **62 characters**, **48.5%** of answers are at most one sentence, and the
knowledge dimension has a median of **25 characters**. The fix belongs in SFT data, not in the
CPT mixture: short social replies stay short, while knowledge/technical questions need
multi-paragraph answers and a length-matching rubric. See
[`docs/bench/295-305-length-audit-20261205.md`](docs/bench/295-305-length-audit-20261205.md).
V3 (core long-answer mix) is the first arm that breaks the pattern: K12-200 **17.1%** vs base
15.1%, workflow lenient **70%** vs 30%.

## Repository map

```
ops/train/        trainer (DDP + compile), sampler, validation, monitor
ops/corpus/       corpus builders, audits, dedup, tokenizer bins
ops/sft/          SFT / LoRA / QLoRA (1.5B and 32B)
ops/eval/         610 ruler, HardBench, semantic rejudge, code-exec probe
ops/bench/        board builders, execution judge for the code dim
ops/serve/        OpenAI-compatible adapter, vLLM serving, RAG
research/         model, trainer, schedules
paper/paper.tex   the paper (LaTeX)
docs/status/      run logs, gates, launch/verification notes
docs/bench/       boards, HardBench, judge versions
config-1_5b.yaml  model config
```

## Machines and operational contracts

| box | role | notes |
|---|---|---|
| **002** | CPT training (2×A800) | `V2_CORP` selects the corpus directory; swap only at a 250-step save; checkpoints every 250 steps (~18G) |
| **051** | SFT + evaluation (1×A800 80G) | `ops/train/_sft_from_ckpt_051.py`; dataset pulls from 002 over an SSH key |
| **cold** | backup | `from002_*/ckpt_100p` holds every historical SFT arm; verify by size/4MB-sha256 before deleting locally |

Hard rules learned the hard way:

1. **Never mix rulers** in one table; the merged board carries a `judge_id` per row.
2. **Back up before delete** — deleting `v8.15`/`soup` arms once cost a day; the rebuilt soup
   (`0.7 × chatfix + 0.3 × clean-safe`) is deterministic, and ledger corrections now only touch
   the rows that are provably wrong.
3. **A restart is only allowed on a fresh save**; the anneal switch is a save-boundary watcher,
   not a blind kill.

## Quick start

```bash
# unit tests / smoke
python -m pytest -q

# reproduce the continuation run (full flags in the launch note)
torchrun --nproc_per_node=2 ops/train/_train_1b_v2_smoke.py \
  --config config-1_5b.yaml --micro 3 --seq 4096 --accum 8 \
  --out /path/to/ckpt --tokens 45.825e9 --stages 0.75,0.90 --lr 1e-4
```

Runs are auditable: corpus ledger, checkpoints, per-row evaluation sheets and judge versions
are all in `docs/`. A watcher writes loss/tok/s/gnorm and alerts to `docs/bench/v7-monitor.jsonl`.

## Documentation

- Paper: [`paper/paper.tex`](paper/paper.tex) — from-scratch 1.5B run, WSD schedule, data audit,
  post-training arms, measurement-error cautions, v7/v8 continuation.
- Board (single, merged semantic): [`board_merged.png`](docs/bench/board_merged.png),
  [`board_merged.json`](docs/bench/board_merged.json); provenance:
  [`judge-provenance-20261204.md`](docs/bench/judge-provenance-20261204.md),
  [`DeepSeek重判-20261126.md`](docs/bench/DeepSeek重判-20261126.md)
- Execution judging for the code dim: [`_judge610_codeexec.py`](ops/bench/_judge610_codeexec.py),
  results [`codeexec-20261209.json`](docs/bench/codeexec-20261209.json)
- Corpus ledgers: [`docs/data/v8i3-corpus-ledger-20261205.md`](docs/data/v8i3-corpus-ledger-20261205.md),
  [`docs/data/v8h-corpus-ledger-20261205.md`](docs/data/v8h-corpus-ledger-20261205.md),
  [`docs/data/v8g-bucket-ledger-20261205.md`](docs/data/v8g-bucket-ledger-20261205.md)
- Anneal corpus (code22) builder/rebalance scripts: `/root/_mk_code22.py`,
  `/root/_final_balance.py` on 002; manifest `corpus-v2-full-v8ianneal-code22/manifest.json`
- Per-bucket loss: [`docs/bench/per-bucket-loss-v8i4-20261206.md`](docs/bench/per-bucket-loss-v8i4-20261206.md)
- SFT ledger: [`docs/sft/SFT臂账本-20261205.md`](docs/sft/SFT臂账本-20261205.md);
  version ladder workbook [`docs/sft/SFT版本阶梯-20261201.xlsx`](docs/sft/SFT版本阶梯-20261201.xlsx)
  (corrected copy `SFT版本阶梯-20261208-修正.xlsx`)
- SFT length audit: [`docs/bench/295-305-length-audit-20261205.md`](docs/bench/295-305-length-audit-20261205.md)
- Launch/preflight gates: [`docs/status/v7-launch-20261204.md`](docs/status/v7-launch-20261204.md)
- Historical README (before the 2026-12-04 trim):
  [`docs/_archive-README-20261204.md`](docs/_archive-README-20261204.md)

## Licence

See [`LICENSE`](LICENSE). Model weights and data artefacts are produced by this repository;
third-party evaluation models retain their own licences.
