# Training a 1.5B Transformer from Scratch

A from-scratch Chinese / English / Indonesian language model — **no pretrained weights, no
fine-tuning of somebody else's checkpoint**. Tokenizer, model code, training framework, data
pipeline and evaluation suite are all in this repository and were all written for this project.

**Status (2026-11-07):** main run in progress — step 95k / 1,261,393 (7.5%), throughput steady
at ~20.5k tok/s, zero errors since launch.

> **Canonical configuration (locked 2026-11-05)**: the main experiment is **1,513,627,776**
> parameters (`d2304 / L28 / h16 / kv4 / hidden5120 / max_seq 4096`), trained on **31B tokens**
> for the v1.0 delivery, plus a self-funded **15B** continuation (**46B total**).
> The 1.2207B / 1.171B / 1.03B figures in older documents are **obsolete**; the single source of
> truth is the `model:` section of `config-1_5b.yaml`, which the trainer reads at startup.
> Numbers without a source — or numbers that disagree between two documents — are not written here.

---

## At a glance

| | |
|---|---|
| **Parameters** | **1,513,627,776** (1.51B, embedding-tied) |
| **Main run (v1.0)** | **31B tokens** = **20.48×** params · 1,261,393 steps |
| **Follow-up (v2.0)** | **+15B from the 93% checkpoint → 46B total (30.4×)** |
| **Context** | 4K shipping · **32K ladder planned** · YaRN to 64K at inference |
| **Next model** | **3B**, 32K-native — architecture TBD |
| **Hardware** | 2× A100-80GB · 67.7 GB/card · GQA + SwiGLU + RMSNorm + RoPE |
| **Framework** | self-built (`ops/`): sampler, gate, archiver, monitor, eval |

---

## 1. Roadmap

| Version | Tokens | Data ratio | What it is | State |
|---|---:|---:|---|---|
| **v1.0** | 31B | 20.48× | Delivery model: weights + scoring report | **in training** |
| **v2.0** | 31B + 15B = **46B** | 30.4× | Full version, continued from the 93% checkpoint | planned |
| **32K** | 31B budget | 20.48× | Graduated context 4K → 8K → 16K → 32K | config ready |
| **3B** | — | — | Next generation, 32K-native | design |

**v1.0 and v2.0 are not "the same model trained longer."** They differ in data mixture and in
where the learning-rate decay lands. v2.0 continues from the **93% checkpoint** (LR still at
3e-4, not yet decayed) instead of the final one — resuming from a fully decayed model means
re-heating a converged one and wasting 2–3B tokens. That is why the watcher in §4 exists: it
snapshots the weights at exactly 93%.

---

## 2. Architecture

```python
GPT500(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4,
       hidden=5120, max_seq=4096, modern=True, tie=True)
# = 1,513,627,776 parameters, asserted against the config by the preflight gate
```

| Component | Choice | Note |
|---|---|---|
| Normalization | RMSNorm (pre-norm) + QK-Norm | `modern=True` |
| FFN | SwiGLU, hidden 5120 | ≈ 2.22 × d |
| Attention | GQA, 16 query / **4 KV** heads | 4× KV-cache reduction vs MHA |
| Position | RoPE | `theta=1e4` at 4K · **`5e5` for the 32K plan** |
| Embedding | tied input/output | saves 151M parameters |
| Vocab | 65,536 | custom tokenizer, trained in-repo |
| Optimizer | AdamW fused, β=(0.9, 0.95), wd 0.1, clip 1.0 | bf16 autocast + fp32 master weights |

Depth-to-width is deliberately **deep and narrow** (28 layers at d=2304): better parameter
efficiency at this scale, at a small cost in throughput.

---

## 3. Main run (v1.0)

| | |
|---|---|
| Tokens | 31,000,000,000 |
| Steps | **1,261,393** |
| Global batch | micro 3 × seq 4096 × accum 1 × 2 ranks = **24,576 tok/step** (12,288 per GPU) |
| LR | **3e-4**, warmup 2,000, **WSD** (`stages: 0.75,0.93`) |
| Checkpoint | every 500 steps, **atomic** (`.tmp` → `os.replace`) |
| Throughput | **~20,500 tok/s** · 67.7 GB/card · 60–70 °C |

The global-batch *product* is unchanged from the earlier `micro 6 × seq 2048`, so the 3e-4 /
2,000-warmup calibration still holds — no re-tuning was needed when sequence length doubled.

The 18-bucket mixture, per-bucket quota and epoch accounting live in
`docs/31B训练终版说明_*.md` and `config-1_5b.yaml`. Bucket-level up-weighting at decay is
intentional: the last 7% of tokens is where output style gets set.

### 3.1 Long-context plan (32K, config ready)

`config-1_5b-32k-train.yaml` — **Option A: raise theta during training, leave YaRN to inference.**

| Item | Value |
|---|---|
| `max_seq` | 32,768 · `rope_theta` **5e5** (up from 1e4) |
| **Sequence ladder** | 4K until 70% → 8K until 85% → 16K until 95% → **32K** |
| Batch | micro 1 × accum 4 = **131,072 tok/step** |
| LR | **5e-5**, warmup 500 (long-context continuation) |
| `save_every` | 1,000 (not 100 — that would be ~2,360 checkpoints) |
| Gradient checkpointing | on (mandatory at 32K) |

`config-1_5b-32k-infer.yaml` — YaRN only **if** the inference target exceeds 32K:

```yaml
rope_scaling: {type: yarn, factor: 2.0,          # 65536 / 32768
               original_max_seq: 32768,
               attention_factor: 1.069,           # = 0.1·ln(2)+1, never 1.0
               beta_fast: 32, beta_slow: 1}
```

Two concerns deliberately decoupled: training teaches the model **real** 32K positions; YaRN
is an inference-time extrapolation knob, and is never used to paper over a model that has not
seen long positions.

---

## 4. The framework we built

The model is not the only deliverable — the training stack is hand-written and audited.

| Component | Path | What it solves |
|---|---|---|
| **Trainer** | `ops/train/_train_1b_v2.py` | Single file; DDP, atomic checkpoints, zero-batch guard, WSD staging, per-step `bucket` / `profile` / `grad-norm` logging |
| **Block sampler** | `ops/corpus/_block_sampler.py` | 8M-token buffers from sequential shard cursors — one buffer = one profile ≈ 651 steps; background prefetch depth 8 |
| **Sampler fast-forward** | same | On resume, replays the sampler's own RNG to the resume step instead of re-reading data — **88,000 steps in 17.5 s**, zero skips |
| **Mask-aware sampling** | `ops/corpus/_masked_sampler.py` | Per-document dedup masks, **sliced by global document offset** |
| **Preflight gate** | `ops/train/_preflight_gate.py` | 40+ checks in 8 groups (code/config, mixture, data, weights, checkpoint, environment, known-unfixed); last run: 40 OK · 4 WARN · 0 FAIL. Refuses to launch on a single FAIL |
| **Stable-checkpoint watcher** | `ops/train/_watcher.py` | Snapshots the model at 93% for the 15B continuation |
| **Archiver** | `ops/diag/_archiver_once.py`, `_extract_model.py` | Six archive points, disk guard, 18 GB full / 6 GB model-only |
| **Mask accounting** | `ops/monitor/mask_table.py`, `make_mask_offsets.py` | Per-profile real epoch counts; derives the measured weight table |
| **Repetition monitor** | `ops/eval/rep_check.py`, `_rep_monitor.sh` | 30 fixed prompts × 6 categories, 5 metrics + cross-sample overlap; 2%-then-5% schedule, self-driving with heartbeat and stall detection |
| **Benchmark + leak gate** | `ops/eval/bench_*.json`, `_gate_new_bench2.py` | 533-question suite plus an **LCS-based** contamination gate |

One design rule is enforced throughout: **the gate is allowed to stop the launch — and it has.**
Every restart this project made went through those 43 checks, and checkpoints are only ever
written atomically.

---

## 5. Data pipeline

- **18 buckets / 31.000B quota**, measured after dedup masks rather than estimated.
- Three-level dedup: exact hash → near-duplicate (MinHash) → **per-document quality masks**
  (`keep.npy` / `dedup_keep.npy`) applied at sampling time, so a mask can be revised without
  retokenising the corpus.
- Epoch accounting is reported **per bucket and per profile** — bucket-level averages hide up
  to 3× spread inside a bucket.
- Corruption audits are **token-share** based: a 20% character share can be under 1% of tokens.

---

## 6. Evaluation

| Suite | Content |
|---|---|
| `bench300-v3` | 299 questions — knowledge / safety / tool use / logic |
| `bench_final` | 118 questions, end-of-term exam paper |
| `bench_100_v1` | 100 structured items — logic (40) · Indonesian regulations (20) · contract risk (20) · calculation (20) |
| `bench_ind_v1` | 30 industrial items (steelmaking, equipment, safety, procurement, warehousing, Indonesia operations) in 3 difficulty tiers |

Two gates protect the suite itself: a **5-gram gate** for verbatim reuse (superseded) and the
**LCS gate** we actually use (longest common substring ≥ 12 chars). The reason for the switch is
in §7: Chinese question stems are highly templated, so 5-gram overlap produces >70% false
positives on them.

---

## 7. Engineering pitfalls worth naming

Five that cost real time — kept short, because the fixes now live in the code.

1. **Sampler state is not in the checkpoint.** A naive restart re-reads training data from the
   start. Fixed with a deterministic fast-forward; a restart costs minutes instead of a replay.
2. **Dedup masks are global over concatenated documents.** Indexing them per-shard let 35 of 36
   shards inherit shard 0's verdicts, silently turning 30% dedup into ~0.03% coverage. Slicing on
   document offset changed the usable-token count by 177M.
3. **Long zero-token runs inside shards** produce zero-loss batches that DDP averages into real
   gradients. Guarded: batches that are >50% zeros are skipped and counted.
4. **The loss "staircase" is not instability.** One 8M-token buffer = one profile ≈ 651 steps, so
   97% of loss variance comes from profile switching. Judge with per-profile baselines, not global
   ones.
5. **Benchmarks leak through question templates, not only answers.** Both item-level duplication
   and template-level overlap inflated scores; both are gated now.

---

## 8. Repository layout

```
ops/
  train/     trainer · preflight gate · watcher · launcher · resume
  corpus/    block sampler · mask-aware sampler · tokenisation · dedup
  monitor/   mask accounting · archiver · model extraction
  eval/      bench suites · leak gates · repetition monitor
  diag/      one-off diagnostic scripts (each maps to a documented conclusion)
docs/        configuration notes, audits, restart records, benchmark reports
research/    reference implementations used for the model code
config-1_5b.yaml            main training config (v1.0)
config-1_5b-32k-train.yaml  32K training plan
config-1_5b-32k-infer.yaml  64K inference (YaRN)
```

---

## 9. Reproduction

```bash
# consistency: config / trainer / measured parameter count must agree
python ops/train/_preflight_gate.py --after-stop

# smoke: 2 GPUs, validates compile + DDP + memory + throughput (~5 min)
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py --smoke 200

# main run (v1.0)
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py \
  --tokens 31000000000 --steps 1261393 --micro 3 --seq 4096 \
  --out /root/autodl-tmp/ckpt_31b_v2

# follow-up (v2.0): from the 93% checkpoint, +15B
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py \
  --init /root/autodl-tmp/ckpt_31b_v2/ckpt_stable_31B_v2.pt \
  --tokens 15000000000 --steps 610351 --micro 3 --seq 4096 \
  --out /root/autodl-tmp/ckpt_46b
```

---

## 10. Where the evidence lives

| Question | Document |
|---|---|
| What exactly is in the 31B mixture? | `docs/31B训练终版说明_v14.16_20261105.md` |
| How were masks and quotas measured? | `docs/掩码审计_20261106.md` · `docs/掩码口径核对表_20261106.md` |
| Why does loss jump between steps? | `docs/文档连续性与loss抖动_20261106.md` |
| What was checked before each restart? | `docs/重启记录_20261106_v1417.md` |
| How is repetition health tracked? | `docs/复读率监控方案_20261106.md` |
| Is the benchmark contaminated? | `docs/bench审计与工业卷_20261107.md` · `docs/SFT语料与bench重叠检查_20261107.md` |

---

## License / disclaimer

Trained on publicly available and internally licensed corpora. Benchmark numbers are reported
together with their contamination status; where a measurement is confounded, the document says so
rather than rounding it away.
