# HANDOFF — 2026-12-03 v2 CPT 1B pilot

> **Post-compression first read.** If you are resuming after context compression, read this file first, then check the live training/monitor below. Do not start new GPU jobs from old memory.

## 1. TL;DR

- **v2 text CPT is running**, not planned: 002 (2×A800), 1B-token pilot from `resume93_latest.pt`.
- Live at 2026-12-03 10:13 CST: step **~320 / 340,?** (pilot target 5,086 smoke steps), **~21.6k tok/s**, loss **5.3–6.6** (new-mix early), 67.8 GB/card, gnorm ~2.7–3.0.
- Data is **doc-aligned, EOS-safe**; no mid-document truncation. 1B pilot corpus: `999,982,186` tokens.
- Checkpoint every 1000 steps (single atomic `latest.pt`, 17G, overwritten). 2h monitor writes loss/tok/s/gnorm/profile + held-out val loss.
- **Do not connect the full 10B from the pilot's short decay checkpoint.** Full run restarts from `resume93` with a proper base→mid→decay schedule.
- 021 is shut down; 019 is storage/no-GPU; 002 is the only active machine.

## 2. Live training (002)

| item | value |
|---|---|
| machine | 002, 2×A800-80GB, 2026-12-03 |
| start | from `resume93_latest.pt` (33.325B tokens) |
| trainer | `/root/repo/ops/train/_train_1b_v2_smoke.py` (copy of 002-era `_train_1b_v2.py` + V2Sampler + save-at-smoke-stop) |
| sampler | `/root/repo/ops/train/_v2_sampler.py` (`V2Sampler`, sequential memmap, 4 profiles) |
| data | `/root/autodl-tmp/corpus-v2-pilot1b3` |
| output | `/root/autodl-tmp/ckpt_v2_pilot1b3/latest.pt` |
| log | `/root/_v2_pilot1b3.log` |
| command | see §2.1 |
| checkpoint | every 1000 steps; atomic tmp+replace; single latest, not accumulating |
| monitor | 2h loop on local agent; records to `docs/bench/pilot1b-monitor.jsonl`; val script `ops/train/_val_loss_smoke.py`, val bin `corpus-v2-pilot1b3/val/val.bin` (2M tokens) |

### 2.1 exact launch

```bash
cd /root/repo && TRAIN_COMPILE=1 SAMPLER_FF=0 \
  V2_CORP=/root/autodl-tmp/corpus-v2-pilot1b3 \
  NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PREFETCH_DEPTH=16 \
  torchrun --nproc_per_node=2 --master_port=29611 \
  ops/train/_train_1b_v2_smoke.py --config config-1_5b.yaml \
  --micro 3 --seq 4096 --accum 8 --out /root/autodl-tmp/ckpt_v2_pilot1b3 \
  --tokens 45.825e9 --stages 0.75,0.93 --smoke 5086 \
  --save-every 1000 --log-every 10
```

Notes:
- This uses the **old fast trainer** (13,140 tok/s single card, ~21.6k dual). Our `_train_v2.py` was only 12.7k total on 2 cards and has `module._orig_mod.`/optimizer-state/arch loading pitfalls; do not switch back without re-testing.
- `--smoke 5086` stops at ~1B tokens; save-at-smoke-stop was patched in.
- `SAMPLER_FF=0` starts the new corpus from its beginning; no fast-forward replay.

## 3. 1B pilot corpus

Path: `/root/autodl-tmp/corpus-v2-pilot1b3`, manifest there. All profiles **end on token id 1 (EOS)**; slices are whole EOS-terminated docs; no mid-doc cut.

| profile | tokens | EOS | EOS/M | provenance |
|---|---:|---:|---:|---|
| zh_high | 399,999,962 | 1,057,290 | 2,643 | new 10B `ladder_10b_final`, audited new material |
| instr | 199,998,510 | 153,093 | 765 | UltraChat-200k `train_sft`, unseen; EOS per conversation |
| code_math | 199,994,839 | 100,046 | 500 | corpus-v21 replay, explicit replay |
| en | 199,988,875 | 182,963 | 915 | corpus-v21 `en_edu` replay, explicit replay |
| **total** | **999,982,186** | | | |

Dedup policy:
- zh_high: new 10B, 13-gram audit already done; do not replace with corpus-v21 (seen in 36B).
- instr: UltraChat, never in pretraining.
- code_math/en: **replay**, do not count as new.
- Never mix corpus-v21 MNBVC/books/wiki into zh_high without dedup; v21/v22 were largely consumed by the 36B run.

Builders:
- `ops/corpus/_build_instr_bin_eos.py`
- `ops/corpus/_build_pilot1b_v3.py` (doc-aligned/EOS copy)
- `ops/corpus/_build_val_bin.py` (held-out 2M from new10B, offset 410M; pilot uses first 400M)

## 4. Why not `_train_v2.py` / BlockSampler

- `_train_v2.py` on 2 cards: ~12.7k tok/s total; old trainer single card: 13.1k. The bottleneck is the trainer, not DDP/data/CE/bucket (old agent tested; CE bf16 was slower, micro3 no gain, prefetch no gain).
- `BlockSampler` on `corpus-v2-46b` fails (`_shards` empty → “采样失败”); its v21/mask layout is incompatible.
- `V2Sampler` is the working adapter: 4 profiles, sequential memmap, returns `need+1` tokens, sets `last_prof`.

## 5. Pending / next steps (priority order)

1. **Watch 1B pilot** to 5,086 steps (~10–11h). Check `pilot1b-monitor.jsonl` at 2h intervals; val loss on 2M held-out new10B.
2. **Story work** (user priority):
   - build 10% Chinese narrative bucket (whole docs/books, EOS); existing `guten_books`/`novel`/`books_zh_src` are corpus-v21 → **replay**, mark as such; need new public-domain/authorized narrative for truly new.
   - story-continuation SFT: prefix (65%) → real continuation (35%), 5–10万 pairs, + negative examples (restart/summary/meta/name drift); small DPO.
3. **Agent + table/RAG buckets**:
   - full 10B plan: agent **2% / 200M**, table+RAG **3% / 300M**; pilot-scale 30–50M each first.
   - agent format: `think → tool JSON → observation → next`; table/RAG: grounded doc→Q→A→citation.
   - sources: `ladder_toolpatch_v83` (99MB), `hard_sft_v0`, `math_struct`, `qa_v2`; template only for long tail, no giant synthetic repetition.
4. **Full 10B** only if pilot passes: restart from `resume93` (not pilot checkpoint), old trainer, total ~45.825e9, stages 0.75/0.93; add narrative 10% + agent 2% + table/RAG 3%; keep EOS/dedup audit.

## 6. 10B mix target (revised)

| bucket | share |
|---|---:|
| Chinese knowledge/encyclopedia/books | 30% |
| Chinese narrative/story | 10% |
| Chinese-English instruction/format | 20% |
| code + math (with process) | 20% |
| Agent trajectories | 2% |
| table/RAG grounded QA | 3% |
| high-quality English | 15% |

## 7. Vision + 8K context

- `v2.1-VL` (frozen SigLIP + projector + LoRA) is a **plug-in on the text base**. 10B CPT changes text weights:
  - the **old vision checkpoint remains usable as-is**;
  - a new vision model on the new base must **re-tune projector/LoRA**; text CPT does not preserve vision automatically.
- 8K/32K context is a **separate length ladder**. 4K CPT does not create it; old 8K/YaRN checkpoint is unaffected. After full CPT, rerun context extension on the new base if needed.

## 8. Infra

- 002: `ssh -p 20639 root@connect.nma1.seetacloud.com`, key `D:\from-laptop\.ssh\a800`; 2 GPUs; disk ~91G free.
- 021: shut down (was 2×A800); data copied to 002.
- 019: storage, no GPU; `/root/autodl-tmp/from002_unused/from021/` holds old 021 archives.
- 002 balance was low on 2026-12-02; user said will recharge. Check balance before launching multi-day full 10B.

## 9. Artifacts / commits

- README / README.zh / docs/PAPER.md updated: `cc4f8e9`, `7e21dcb`.
- HardBench v1 board: `docs/bench/hardbench-v1-leaderboard-20261202.md` / `.png`; v0 archived.
- Story probe: `docs/bench/story-probe-20261202.md` (our 1.5B collapses; Qwen/MiniCPM normal; R1 meta).
- Table-tool negative result: `docs/bench/table-tool-v0-20261202.md`.

## 10. Don'ts

- Do not resume training from the pilot's decay checkpoint into a 12B schedule (LR would jump decay→mid).
- Do not use `corpus-v21` MNBVC/books/wiki as “new” zh data; they are seen.
- Do not launch a multi-day full run without a 2h monitor and checkpoint/val plan.
- Do not “fix” table/agent by adding direct-answer SFT; use tool execution/system layer.
