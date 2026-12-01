# Closed decisions (do not re-open)

> Started 2026-12-01. These are decisions already paid for with experiments; re-opening them costs GPU time and re-litigates old evidence.

1. **Model layer does not chase safety/abstain.** Product boundary is the system gate; 295 is the front-end arm and 305 the safety-critical arm. No new honest-fix / repair-boost / ORPO safety arms. V9 keeps only a small hard-refusal core.
2. **Bench500 semantic is the primary KPI.** 610 rule is historical/diagnostic; 610 code is cover only. Code capability is measured by `docs/bench/code_tests.json` (currently 25 items; expanding to 100 is queued).
3. **No more SFT data expansion after V9-clean.** V6/V7/V8 all lost by dilution; V9-clean (124,925 unique rows, ~94.7% core) is the last data build. Next steps are ablations, low-lr patches, or the two-stage schedule — not new rows.
4. **Do not launch 100%+2B or 93%+2B CPT as a product path.** Base100 is better for SFT, but re-heating a fully decayed base with only 2B new tokens risks repetition; 93+2B is close to the existing 100 base and is not worth the run. Any CPT test must be a small controlled A/B, not a product launch.
5. **Two-stage SFT is the preferred next experiment after V9.** Stage A: core chatfix SFT at the same step budget (7,697). Stage B: low-lr patch on the targeted blocks (format / arithmetic / culture / API data) with core replay. Do not mix all blocks in one fresh full-mix run.
6. **No new safety arm, no new domain arm, no new tool-heavy full run until V9/V10 scores exist.**
7. **Training-paused hard gate** must precede any new bench score; concurrent training inflates rep_span ~3×.
8. **v2 remains on the 93% plan only as a pending experiment.** The 10B corpus and framework are on 002, but no v2 training starts until the V9/V10 SFT decision is closed.

Links: [`docs/status/README-status-20261129.md`](status/README-status-20261129.md) is an archived README snapshot.
