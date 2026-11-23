## Data

Two corpora, on purpose. Both are gitignored rather than committed, because both rebuild
fast enough that shipping them would be worse than regenerating them.

| | `wiki-330m` | `md-mix` |
|---|---|---|
| Source | `wikipedia-zh-dump` (CC BY-SA) | MNBVC (8 domains, see `data/sources.py`) |
| `corpus_version` | `3b93269852cf` | `361db26e9943` |
| Characters | 330,001,322 | 320,935,452 |
| Domains | 1 (encyclopaedic prose) | 8, balanced at 12.5% each |
| Documents | ~? (uniform length) | 80,761 — but **301 (finance) to 15,198 (law)** |
| Rebuild time | 84 s | 27 s (from ~3.3 GB of local slices) |
| Redistributable | ✅ | ❌ MNBVC slices are `obtainable=True, redistributable=False` |

`wiki-330m` is the primary corpus: single-domain means the only variable is the
tokenizer. `md-mix` exists purely to test whether the conclusions survive a change of
domain — see [What the pilot found so far](#what-the-pilot-found-so-far).

`data/sources.py` registers 19 candidate sources with two independent flags —
`obtainable` (can we get it) and `redistributable` (may we ship it). Sources that fail
either test cannot enter the main corpus. The bundled `training_data.txt` is a small
sample of the author's own notes and exists only so the smoke tests run offline.

> ⚠️ **Do not build a corpus out of copyrighted textbooks, certification prep material,
> or similar.** Two independent reasons, either one sufficient: reviewers cannot obtain
> it, so the result is not reproducible; and licences such as the CFA Institute's are
> contractual, not merely copyright. Use registered sources with an explicit
> `redistributable` flag — that field exists for exactly this decision.

### Four more corpora, built for specific questions

None of these is a pretraining corpus; each exists to test one thing, and each is
gitignored like the two above.

| | `notes-bili` | `notes-code` | `classics` | `classics-mix` |
|---|---|---|---|---|
| Question it answers | a ruler whose text is in **no** training stream | the code domain alone (findings #9/#10) | a CPT corpus with an in-domain flavour | catastrophic forgetting under heavy oversampling |
| Source | author's own Bilibili columns (CC BY the author) | the code fences inside them | public-domain classical novels | 1 copy of `classics` + 30 copies of the author's stories |
| `corpus_version` | `88f1f2a12c91` | `d035f0694d68` | `286d647959c0` | `9e1bd22d32f8` |
| Characters | 359,640 | 161,668 | **4,521,859** | **9,075,997** |
| Documents | 5,046 (train 5,034 / val 12) | 691 (train 688 / val 3) | 5,945 (train 5,831 / val 114) | 151,223 |
| Mix | — | — | — | classics 5,422,194 (1 copy) : stories 3,957,690 (30 copies) = **57.8% / 42.2%** |

The notes corpus is **137,965 Chinese characters with 523 code blocks (423 Python, 100
C++)** taken from 12 columns that have body text (42 image-only posts were discarded).
`classics` was read from 18,953 files and lost 22 to deduplication and 12,986 to a
`--min-chars 200` floor.

> ### Why `classics-mix` exists, and the one number that had to be recomputed
>
> The intended CPT recipe was `--steps 4070`. Against the *old* corpus that was 0.65
> epochs; against this one it is **21.7 epochs** — because `4070 × 48 × 1024 = 2.0e8`
> tokens while the mixed corpus's train split is only **9.23M** tokens. The project's own
> `research/compression.py` records **≤10 epochs as the venue convention**, and above that
> the risk is that "wins by memorisation rather than generalisation" lands on **the
> tokenizer/corpus axis — which is the paper's independent variable.** So the run was
> recalibrated to **376 steps = 2.00 epochs** (1 epoch ≈ 188 steps), with `--warmup` cut
> from 100 to 40 in proportion. A budget inherited from a different corpus is not a budget.
>
> ⚠️ **`classics-mix`'s val split repeats paragraphs from its train split** — the
> unavoidable consequence of 30× oversampling with `--no-dedup` (which is itself required:
> deduplicating would eat the oversampling and collapse the ratio back to 41:1). **It
> cannot be used as a held-out set.** CPT evaluation therefore points at `wiki-330m`'s val,
> which is unaffected — but the next person to reach for it should know before they get a
> beautiful, meaningless number.

### Scaling past L: is the corpus a wall?

For larger scales the roadmap already identifies a source: **Ultra-FineWeb-zh**
(OpenBMB, ~120B Chinese tokens, Apache-2.0) — the pretraining data behind
MiniCPM4/MiniCPM5, with a technical report
([arXiv 2505.05427](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)). That is
the **same order of magnitude as the Chinchilla-optimal budget for a 7B model**
(131.8B tokens), so raw data availability is less of a wall than it first appears.

What actually stands between here and a larger run:

| | Cost |
|---|---|
| Download + storage | hundreds of GB |
| Tokenization CPU | tens of days across six tokenizers (paid once, cacheable) |
| Licensing | Apache-2.0 in aggregate, but the dataset card requires checking **each upstream source** individually |

Two very different questions are often collapsed into one, and they have different
answers:

- **Can we train a Chinchilla-optimal 2B / 3B / 7B model?** Plausibly yes, with this
  corpus. Roughly ¥15k / ¥31k / ¥120k of GPU time for one run.
- **Can we compete with the open-source frontier at those sizes?** No. Qwen2.5 was
  trained on **up to 18T tokens** — about 400× Chinchilla for a 3B, costing ~¥6–8.5M
  in GPU time alone. Frontier labs over-train small models precisely because it is
  cheap for them; that is the bar, and it is not a bar this project is trying to clear.

Price any scale before committing money:

```bash
python -m research.scaling --tier L --tier XL --tier 2b --tier 3b --tier 7b \
    --corpus-tokens 840308359,210426807 --corpus-names byte,bpe-32k
```

---
