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
9. **The 295 vs V6–V9 gap is a recipe mismatch, and V10 confirms the extra data still dilutes.** 295 used `--mix` (empathy/crisis/eq/speech/greet/identity/helpful ×2–3, fmt ×2, halluc ×3, honest ×3, safety_v4 ×1.5; code 0.8, know/knowledge/cot/biz 0.6; 2 epochs). V6–V9/patch ran without it. `repro295mix` (same data + mix) = **610 sem 290 / 500 sem 246**, matching 295's 289/246. `V10` (V9-clean data + mix) = **610 sem 281 / 500 sem 242** — mix recovers +18/+16 over V9, and fmt rises to 9/15, but safety/domain/reasoning/creative each lose 4–6, so 295 stays best. Next is either **SFT closed at 295** or one narrow “295 core + fmt only + mix” run; no more full-mix SFT.

Links: [`docs/status/README-status-20261129.md`](status/README-status-20261129.md) is an archived README snapshot.
