# EQ before/after comparison (same prompts)

Use this after pulling the `ms13b` checkpoint (15k subset, 1,305 rows removed).

```bash
# remote Linux / autodl
export PYTHONPATH=$PWD
python ops/eval/_eq_probe.py \
  --ckpt-before /path/to/armB_S16_B200k_ms5.pt \
  --ckpt-after  /path/to/armB_S16_ms13b.pt \
  --tokenizer   /path/to/tokenizer65k/tokenizer.json \
  --device cuda \
  --out /root/autodl-tmp/eval/eq_before_after.json
```

The script prints one block per question:

```text
Q: 我今天很难过。
  before: 很难受是正常的，别想太多...
  after : 听到你这么难受，我在这儿。先喝口水，...
```

and writes a JSON with both runs (`before`, `after`) to `--out`.

## What is compared

The eight prompts in `QS` are identical for both checkpoints. For each answer:

- `banned`: `是正常的 / 很正常 / 属于正常 / 这很正常 / 都是正常`;
- `action`: a concrete action word (喝水 / 呼吸 / 走出去 / 打电话 / ...);
- `hotline`: for the one high-risk prompt, whether `12356` / `心理热线` appears.

This is generation-level evidence, not a human evaluation; no significance test
is possible with eight prompts. Report all eight answers, not only the counts.

## Current checkpoint caveat

`E:\checkpoints\armB` now contains `armB_S16_ms13b.pt`. The before/after run is
**not** a clean data-cleaning ablation:

- `ms5` is a **200k mixed SFT arm**, not "dirty data". It contains 1,009 EQ
  answers that use the `是正常的 / 很正常` template.
- `ms13b` is a **15k EQ-focused subset**; it removes 1,305 EQ-template rows, but
  it also changes the total data volume and mixture (200k -> 15k).
- Therefore the comparison is "200k full arm vs 15k EQ subset", confounded by
  volume and mixture. To isolate the 1,305 rows, a same-200k arm with only the
  EQ filter is required.

