# judge_v6 notes (2026-12-29)

`judge_v6` is a copy of the historical `judge_v5` with targeted fixes for the
610-v2 **translation** and **tool/agent** dims.  `judge_v5` is unchanged and
remains the ruler for historical comparisons; scores are only comparable within
the same judge version.

## Fixes

1. `_kw_hit`
   - whitespace in keywords is normalised (flat text has no spaces, so
     `next week`, `p.m`, `go live` never matched in v5);
   - pure numeric keywords require digit boundaries (`100` no longer matches
     `1000`; a sentence-final `.` is allowed);
   - `strict=True` (translation dim) disables the subsequence fallback.
2. `_args_ok` (tool-call arguments)
   - whitespace-insensitive string comparison (`11 月 20 日` matches `11月20` / `11-20`);
   - numeric values compare by exact value when the got value is numeric
     (`250` no longer matches `2500`); text values (e.g. `EV-2026-7788` vs
     accepted `7788`) keep substring semantics.
3. translation dim only
   - the "short answer tolerance" (`<=20` chars may miss later keyword groups)
     is disabled;
   - the `want`-alias fallback is disabled;
   - `TRANSLATION_PATCHES` adds missing synonyms / semantic traps for 7 items
     (2172, 2179, 2180, 2181, 2184, 2185, 2190): e.g. `today` + `p.m` for 2180,
     `法律` for 2184, `评估风险/继续/推进` for 2185, `必训/必修/义务` for 2190,
     `not: not available / unavailable ...` for 2172.

## Known limits

* Keyword matching cannot decide whether an Indonesian (or free-form) answer
  is a correct translation; use COMET-22 (`ops/eval/_score_translation_comet.py`)
  and/or WMT23 for translation quality.
* The 48 `all+not` "answer without tools" items still check only keywords plus
  a tool-name ban; a wrong explanation containing the key token can pass.
* Multi-step `json_seq` failures in the archived arms are genuine (missing
  second call / wrong order), not caused by the judge.

## Effects (same answers, 32 arms)

See `docs/bench/judge-v6-audit-20261229.md` for the full v5/v6 table:
translation drops (e.g. base 28→21, V31 29→27, V33 28→27, DPO 29→28, DPO2 30→29),
agent rises +1..+3 from the date-argument fix, totals move by at most a few
points.  Ranking is stable: V29-MLP 326, V24 323, V21 codetool 321, base 314,
V31 knowledge 314, V33-DPO2 313.
