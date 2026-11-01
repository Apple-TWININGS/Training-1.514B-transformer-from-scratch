## Running it

### What it costs

<!-- BEGIN GENERATED: pilot-costs -->
> 本表由 `python -m research.budget --write` 从 `research/sweeps/*.yaml` 生成，**请勿手改**。
> 配置里的 `steps` / `batch` / `seq_len` / `cost` 是唯一来源；改配置后重跑该命令即可。

| 阶段 | 层/维度 | 非嵌入参数 | token/run | run 数 | 卡时/run | 卡时合计 | 费用 | 1 卡墙钟 | 4 卡墙钟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pilot-s` | 6/384 | 10,647,552 | 163,840,000 | 18 | 0.09 | **2** | **¥9** | 2 小时 | 0 小时 |
| `pilot-m` | 12/512 | 37,829,632 | 1,998,848,000 | 18 | 2.02 | **36** | **¥204** | 36 小时 | 9 小时 |
| `pilot-l` | 12/768 | 85,056,000 | 1,998,848,000 | 18 | 3.24 | **58** | **¥326** | 2.4 天 | 15 小时 |
| `pilot-base-s` | 6/384 | 10,647,552 | 163,840,000 | 12 | 0.09 | **1** | **¥6** | 1 小时 | 0 小时 |

（按 A800 ¥5.59/卡时 —— 实测租用价，不是市场参考价；吞吐取各配置的 `assumed_tflops`，S/L 为实测、M 为推断，见 `research/scales.py` 的说明。词表按 `vocab_pad` 补齐后计算 —— 输出投影 `6·V·d` 必须计入，漏掉会随词表系统性低估算力。）

> ⚠️ **实际可用算力是 1 张卡。** 「4 卡墙钟」一列由 `research/budget.py` 的 `WALL_CARDS = (1, 4)` 生成，是**假设值** —— 本项目**没有任何 4 卡机器**，那台 4×5090 已关机且 bf16 跨机不可比（偏差 +0.0231 BPB，见 `docs/runbook-pilot.md` §6.9），而本项目要争的最小效应只有 0.0019 BPB。**一切墙钟与费用估算都要读「1 卡」那一列。**
<!-- END GENERATED: pilot-costs -->

### Stage 0 — setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt        # pinned; requirements.txt allows ranges

# ⚠️ Verify CUDA before renting anything. A `+cpu` wheel turns a GPU-day run into
#    tens of thousands of CPU-hours.
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
#   want: 2.11.0+cu128 12.8 True
#   if you get +cpu / False:
pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128

pytest tests/ -q                            # 0 failed on a clean checkout
#   ⚠️ On a working copy where other agents are mid-flight this is RED, and the count is
#   about what else is in the tree, not about the code: the encoding / console guards also
#   scan untracked-but-not-gitignored files, so a half-written `_scratch_*.py` — or another
#   agent's in-repo `--basetemp` directory — fails them. Read the failure names before
#   believing "the code is broken"; see CURRENT STATE (d) 6-7.
#   ⚠️ Never pass a `--basetemp` path inside this repo: it makes every OTHER concurrent
#   pytest run read your fixtures. Use $TEMP/... instead.
```

`cu128` (not `cu126`): the training image tops out at CUDA 12.8, and on Blackwell
(sm_120) the `cu126` wheels carry no kernels for the architecture at all — the run
dies with `no kernel image is available`. `cu128` covers both A800 (sm_80) and
Blackwell. The URL lives in exactly one place in code
(`CUDA_TORCH_INDEX` in `research/runner.py`); tests compare these docs against it.

For the standalone (non-research) Transformer — training, sampling, and a guided
walkthrough of every component — see [`docs/teaching-guide.md`](docs/teaching-guide.md);
`train.py` and `teaching/generate.py` run off `config.yaml` and need no corpus download.

### Stage 1 — corpus A: single-domain (84 s, no upload needed)

```bash
export HF_ENDPOINT=https://hf-mirror.com      # required outside some regions

python -m data.pipeline sample \
    --sources wikipedia-zh-dump --tier main \
    --target-tokens 3.3e8 --val-frac 0.02 --min-chars 200 --shard-chars 3e7 \
    --out corpus/wiki-330m
```

Expect `corpus_version 3b93269852cf`, 330,001,322 characters kept, ~812 MB across 12
shards.

### Stage 1b — corpus B: 8-domain mixture (27 s, ~3.3 GB of MNBVC slices)

This is the arm that answers *"is the result a Wikipedia artefact?"*. It needs the MNBVC
domain slices on disk first (~3.3 GB, only `hf-mirror.com` was reachable during this
build):

```bash
python -m data.mnbvc build \
    --src /root/autodl-tmp/corpus-md --out corpus/md-mix \
    --target-tokens 4e8 \
    --per-domain-chars 4e7 \
    --domains book,code,finance,gov,law,news,paper,wiki
```

Expect `corpus_version 361db26e9943`, 320,935,452 characters, **8 domains at 12.5% each**.

> ⚠️ **`--target-tokens` must be set *above* `n_domains × --per-domain-chars`, or it
> becomes the binding constraint and the last domain is starved.** With the default
> `3e8`, the first seven domains consumed 280.9M of the 300M budget and `wiki` — last in
> alphabetical order — got only 19.1M characters (6.4% against everyone else's 14.2%).
> The arm whose entire purpose is to show the result is not Wikipedia-specific was the
> one starving Wikipedia. Check `per-domain` counters in the build log, not just the
> total.
>
> `--per-domain-chars` itself is **not optional**: measured document lengths differ by
> two orders of magnitude across these domains (`finance` 133,461 chars/doc vs `gov`
> 3,036). Mixing by *document count* would let annual reports drown the other seven
> domains while the corpus still looks "multi-domain" on paper.
>
> **Balancing by characters does not balance by documents**, and that gap is a
> limitation to state, not to hide: the same 40M characters are 301 `finance`
> documents and 15,198 `law` documents — a 50× spread in within-domain diversity.
>
> `math` is excluded: the mirror's transfer for that domain collapsed (~1 MB/min, 14 MB
> of 176 MB in 900 s). arXiv text is already covered by the `paper` domain.

### Stage 2 — tokenizers (automatic, paid once)

Tokenization is cached to disk per (corpus, tokenizer) on first use; the artifacts
survive restarts. To pre-build all six of the main matrix:

```bash
for t in byte char bpe-4000 bpe-8000 bpe-16000 bpe-32000; do
  python -m data.pipeline tokenize --corpus corpus/wiki-330m --tokenizer $t --vocab-pad 32000
done
```

> ⚠️ **`byte`/`char`/`subchar` may run in parallel; the BPE trainers must be strictly
> serial.** A single BPE trainer peaks at **~75 GB** (it accumulates the whole training
> corpus's token frequencies and merge heap in memory) against a container limit of
> ~120 GiB. Four in parallel hit the ceiling and get OOM-killed **with no error in their
> own logs** — this repo lost three of four that way. Check
> `/sys/fs/cgroup/memory/memory.failcnt` (non-zero = you were OOM-killed) rather than
> assuming it worked. Measured wall clock per BPE trainer on a 320M-character corpus:
> **~24.5 minutes**, remarkably consistent (24.1 / 24.3 / 24.9).

The two modern baselines are tokenizers like any other, so they go through the same stage:

```bash
python -m data.pipeline tokenize --corpus corpus/wiki-330m --tokenizer subchar --vocab-pad 32000
# entropybpe 的 spec 带两个旋钮（词表预算 + 目标平均块长），所以走 dict 形式：
python -c "from data.pipeline import stage_tokenize; stage_tokenize('corpus/wiki-330m', \
  {'family':'entropybpe','vocab_size':16000,'target_mean_bytes':6.0}, vocab_pad=32000)"
```

Measured on `wiki-330m` (330M characters, one A800-class **CPU** job each):
`subchar` **266 s** → 1.052 B/token; `entropybpe-16000` **~570 s** → 3.148 B/token. Both are
cheap next to the BPE trainers because neither runs a merge learner over the whole corpus
in one pass — but note that the entropy model is only as representative as the **head** of
the training stream it samples (2M characters), which is why the shard order must be
interleaved across domains.

### Stage 3 — the experiment

```bash
# 0. Pipeline check (~1 min, numbers are noise)
python -m research.sweep --sweep research/sweeps/pilot-smoke.yaml \
    --out research/results/pilot-smoke.jsonl

# 1a. Shakedown, single-domain (S tier) — validates the whole path
python -m research.sweep --sweep research/sweeps/pilot-s.yaml \
    --out research/results/pilot-s.jsonl --device cuda:0

# 1b. Domain-robustness arm (S tier, 8-domain corpus) — same config, corpus is the
#     only variable; otherwise the domain effect is confounded with everything else
python -m research.sweep --sweep research/sweeps/pilot-s-md.yaml \
    --out research/results/pilot-s-md.jsonl --device cuda:0

# 1c. Extra seeds for an arm whose variance turned out to be large
python -m research.sweep --sweep research/sweeps/pilot-s-md.yaml \
    --out research/results/pilot-s-md.jsonl --device cuda:0 --seeds 3,4,5

# 1d. Null-hypothesis calibration (one seed × six tokenizers is enough)
python -m research.sweep --sweep research/sweeps/pilot-s.yaml \
    --out research/results/pilot-nullcal.jsonl --device cuda:0 --seeds 0

# 2. The decision experiment (L tier, 2B tokens)
python -m research.sweep --sweep research/sweeps/pilot-l.yaml \
    --out research/results/pilot-l.jsonl --device cuda:0

# 3. Verdict — aggregate is the gate; pilot_analysis is the audit
python -m research.aggregate --results research/results/pilot-l.jsonl \
    --out research/results/pilot-l.md --pilot
python -m research.pilot_analysis --results research/results/pilot-l.jsonl \
    --out research/results/pilot-l-analysis.md
```

On 4 GPUs, add `--shard i/4 --device cuda:i` to step 2. Wall clock divides by roughly
the card count; **total GPU-hours and cost do not change** (see the cost table above —
deliberately the only place those numbers appear). Runs are idempotent —
`run_id = sha1(config + seed)` — so a preempted instance can simply be restarted.

> ⚠️ **There is no 4-GPU machine.** The line above is a capability of the runner, not a
> description of the hardware this project has: **exactly one A800** is available, and the
> "4 卡墙钟 / 4-card wall clock" column in the cost table is a hypothetical produced by
> `WALL_CARDS = (1, 4)` in `research/budget.py`. It was read as a statement of fact by an
> external reader. **Plan every wall clock on one card** — e.g. the L seed-hardening arm is
> 38.9 card-hours = **1.6 days**, not 10 hours. See [CURRENT STATE](#current-state) (a).

**Two tools, two jobs — and they disagree on the S-tier pilot.**

`aggregate --pilot` is the **gate**: it reports the Spearman correlations between the BPB
ranking and the probe ranking, and it drives the go/no-go decision.

| ρ | Meaning | Next step |
|---|---|---|
| ≈ +1 | Rankings agree | ⛔ The central claim is false → change direction, do **not** buy more compute |
| ≈ 0 or negative | Rankings disagree | ✅ Finding holds → add baselines and target COLM |

`pilot_analysis` is the **audit**, and it exists because a single ρ cannot carry the
project's direction. It reports the same comparison under three accounting conventions,
per-point leave-one-out stability, the byte-density artefact share, the null-probe zero
point, and the pairwise significance.

> ### This project's direction cannot be decided by a single ρ
>
> On the S-tier pilot the gate and the audit **disagree**, and that disagreement is a
> finding rather than a defect:
>
> - Read the gate alone: **ρ = +0.943** (rare_bound, raw gaps) → the central claim looks
>   *refuted*, and the rational response is to stop spending money.
> - Read the audit: the same data under three declared conventions gives
>   **+0.429 / +0.429 / −0.657** (rare_free) and **+0.943 / +0.257 / +0.029** (rare_bound)
>   → the conclusion moves from *"refuted"* to *"depends on which accounting you
>   declare"*, and two of the three conventions support the claim.
>
> **The deliverable is therefore not "ρ = X" but "here are the conventions, here is what
> each one says, and here is which one a tokenization study is obliged to declare."**
> Presenting one number would not be a simplification — it would be a different claim.
> Anyone reporting a single ρ for a tokenizer comparison is concealing a choice, not
> making a measurement.

Full operational detail, expected values and failure modes:
[`docs/runbook-pilot.md`](docs/runbook-pilot.md).

**After the runs, four generators produce everything that goes into the paper** — and none
of them takes a number typed by hand:

```bash
python -m research.summary_tables --out paper/tables.md   # every paper table (see the file)
python -m research.figures                                # Fig 1-2 -> paper/figures/
python -m research.qualitative \
    --results research/results/pilot-l.jsonl --corpus corpus/wiki-330m \
    --out research/results/pilot-l-qualitative.md         # side-by-side generations
python -m research.eval_windows \
    --results research/results/pilot-l.jsonl --corpus corpus/wiki-330m \
    --sets 8 --windows 64 --device cuda:0 \
    --out research/results/pilot-l-evalwindows.json       # the unmeasured error term
```

---
