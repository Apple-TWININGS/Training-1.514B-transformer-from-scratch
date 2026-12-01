# Closed decisions (do not re-open)

> Started 2026-12-01. These are decisions already paid for with experiments; re-opening them costs GPU time and re-litigates old evidence.

1. **Model layer does not chase safety/abstain.** Product boundary is the system gate; 295 is the front-end arm and 305 the safety-critical arm. No new honest-fix / repair-boost / ORPO safety arms. V9 keeps only a small hard-refusal core.
2. **Bench500 semantic is the primary KPI.** 610 rule is historical/diagnostic; 610 code is cover only. Code capability is measured by `docs/bench/code_tests.json` (currently 25 items; expanding to 100 is queued).
3. **No more SFT data expansion after V9-clean.** V6/V7/V8 all lost by dilution; V9-clean (124,925 unique rows, ~94.7% core) is the last data build. Next steps are ablations, low-lr patches, or the two-stage schedule — not new rows.
4. **Do not launch 100%+2B or 93%+2B CPT as a product path.** Base100 is better for SFT, but re-heating a fully decayed base with only 2B new tokens risks repetition; 93+2B is close to the existing 100 base and is not worth the run. Any CPT test must be a small controlled A/B, not a product launch.
5. **SFT continuation on 295 is closed.** Every continued run loses: patch-nofmt 610 sem 271, patch-fmtsaf 279, vs 295's 289; no patch recovered the gap. Do not launch more continuation SFT arms (including two-stage Stage B patches on 295). Two-stage is demoted from “preferred next experiment” to “not unless a new base/recipe is found”.
6. **No new safety arm, no new domain arm, no new tool-heavy full run until V9/V10 scores exist.**
7. **Training-paused hard gate** must precede any new bench score; concurrent training inflates rep_span ~3×.
8. **v2 remains on the 93% plan only as a pending experiment.** The 10B corpus and framework are on 002, but no v2 training starts until the V9/V10 SFT decision is closed.
9. **The 295 vs V6–V9 gap is a recipe mismatch, not data/权重/ruler.** 295 was launched by `ops/sft/_run_002_chatfix_b100.sh` **with `--mix` sampling weights** (empathy/crisis/eq/speech/greet/identity/helpful ×2–3, fmt ×2, halluc ×3, honest ×3, safety_v4 ×1.5; code 0.8, know/knowledge/cot/biz 0.6). V6/V7/V8/V9/patch runs all ran **without `--mix`** (logs have no “采样权重生效”). The trainer's only change since Nov 27 is an inert `--train-last` option; ruler drift is ≤6 (295 re-score 289 vs recorded 295, V8 262 vs 263). The current control is `repro295mix` = base100p + chatfix_b100 + 2 epochs + the original `--mix`. If it reproduces ≈289, the next V10 must be V9-like data **with the original mix**, not a reduced-fmt run.

Links: [`docs/status/README-status-20261129.md`](status/README-status-20261129.md) is an archived README snapshot.
