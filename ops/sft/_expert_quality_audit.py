#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Merge Stage-1 gate + Stage-2 teacher scores into a per-source audit report.

Reads every ``*.gated.jsonl`` under ``--gated-dir`` and the append-only teacher
score file, then writes:

* ``quality_report.md``  - keep rates, teacher score distribution per source,
                          threshold coverage, and rule-vs-teacher diagnostics;
* ``quality_report.json`` - the same numbers machine-readable;
* ``audit_samples.jsonl`` / ``audit_samples.md`` - deterministic samples for
                          human reading: lowest-scored rows, middle rows and
                          high-scored rows from every source.

No third-party imports, so it can run next to the CPU-only utils.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import pathlib
import random
import statistics


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    return float(sorted_vals[int(q * (len(sorted_vals) - 1))])


def _read_gated(gated_dir: pathlib.Path):
    out = []
    for p in sorted(glob.glob(str(gated_dir / "*" / "*.gated.jsonl"))):
        out.append(pathlib.Path(p))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gated-dir", required=True)
    ap.add_argument("--teacher", required=True, help="teacher score JSONL (append-only)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sample-per-source", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--threshold", type=float, default=4.0,
                    help="default teacher expected-score threshold for 'high' coverage stats")
    a = ap.parse_args()

    gated_paths = _read_gated(pathlib.Path(a.gated_dir))
    teacher: dict[str, dict] = {}
    with open(a.teacher, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            teacher[r["key"]] = r
    rng = random.Random(a.seed)

    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"sources": {}, "threshold": a.threshold, "teacher_n": len(teacher)}
    samples: list[dict] = []
    md_lines = ["# 新专家数据质量报告（Stage-1 规则门 + Stage-2 教师分）", ""]
    md_lines.append(f"- teacher records: {len(teacher):,}")
    md_lines.append(f"- default high threshold: expected score >= {a.threshold}")
    md_lines.append("")

    total_hard = total_kept = total_scored_teacher = 0
    for gp in gated_paths:
        src = gp.name.replace(".gated.jsonl", "")
        n_total = n_hard = n_kept = n_scored = 0
        argmax_hist = collections.Counter()
        scores: list[float] = []
        rule_scores: list[float] = []
        rows_for_samples: list[dict] = []
        high = low = mid = 0
        with gp.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("_q") or {}
                n_total += 1
                if q.get("hard_fail"):
                    n_hard += 1
                    continue
                n_kept += 1
                key = f"{r.get('_src', gp.name)}:{r.get('_line', '')}"
                t = teacher.get(key)
                if not t:
                    continue
                n_scored += 1
                sc = float(t["teacher_score"])
                scores.append(sc)
                argmax_hist[int(t["teacher_argmax"])] += 1
                rule_scores.append(float(q.get("rule_score", 0.0)))
                if sc >= a.threshold:
                    high += 1
                elif sc >= 3.0:
                    mid += 1
                else:
                    low += 1
                if len(rows_for_samples) < 5000:
                    rows_for_samples.append({
                        "src": src, "key": key, "tag": r.get("tag", ""),
                        "prompt": str(r.get("prompt", "")), "answer": str(r.get("answer", "")),
                        "teacher_score": sc, "teacher_argmax": int(t["teacher_argmax"]),
                        "teacher_probs": t.get("teacher_probs"),
                        "rule_score": float(q.get("rule_score", 0.0)),
                        "profile": q.get("profile", ""),
                    })

        scores_sorted = sorted(scores)
        summary = {
            "n_total": n_total,
            "n_hard_fail": n_hard,
            "n_kept_after_hard": n_kept,
            "n_teacher_scored": n_scored,
            "teacher_mean": round(statistics.mean(scores), 3) if scores else None,
            "teacher_p10": round(_quantile(scores_sorted, 0.10), 3) if scores else None,
            "teacher_p50": round(_quantile(scores_sorted, 0.50), 3) if scores else None,
            "teacher_p90": round(_quantile(scores_sorted, 0.90), 3) if scores else None,
            "argmax_hist": {str(k): argmax_hist.get(k, 0) for k in range(6)},
            "share_argmax_ge4": round(sum(argmax_hist.get(k, 0) for k in (4, 5)) / n_scored, 4) if n_scored else None,
            "share_expected_ge_threshold": round(high / n_scored, 4) if n_scored else None,
            "share_expected_3_to_threshold": round(mid / n_scored, 4) if n_scored else None,
            "share_expected_lt3": round(low / n_scored, 4) if n_scored else None,
            "rule_mean": round(statistics.mean(rule_scores), 3) if rule_scores else None,
        }
        report["sources"][src] = summary
        total_hard += n_hard
        total_kept += n_kept
        total_scored_teacher += n_scored

        md_lines.append(f"## {src}")
        md_lines.append("")
        md_lines.append(
            f"- hard gate: {n_hard}/{n_total} dropped; teacher scored {n_scored}/{n_kept} kept rows")
        md_lines.append(
            f"- teacher expected: mean {summary['teacher_mean']} · p10 {summary['teacher_p10']} · "
            f"p50 {summary['teacher_p50']} · p90 {summary['teacher_p90']}")
        md_lines.append(
            "- argmax 0..5: " + " / ".join(f"{k}:{summary['argmax_hist'][str(k)]}" for k in range(6)))
        md_lines.append(
            f"- share: expected>={a.threshold} {summary['share_expected_ge_threshold']} · "
            f"3..<{a.threshold} {summary['share_expected_3_to_threshold']} · "
            f"<3 {summary['share_expected_lt3']} · argmax>=4 {summary['share_argmax_ge4']}")
        md_lines.append("")

        # samples: lowest, middle, high, deterministic
        if rows_for_samples:
            picks: list[dict] = []
            by_score = sorted(rows_for_samples, key=lambda x: x["teacher_score"])
            picks += by_score[:2]
            mids = [x for x in rows_for_samples if 3.0 <= x["teacher_score"] < a.threshold]
            rng.shuffle(mids)
            picks += mids[:2]
            highs = [x for x in rows_for_samples if x["teacher_score"] >= a.threshold]
            rng.shuffle(highs)
            picks += highs[:2]
            seen_keys = set()
            for x in picks:
                if x["key"] in seen_keys:
                    continue
                seen_keys.add(x["key"])
                x["sample_kind"] = "low" if x["teacher_score"] < 3.0 else ("mid" if x["teacher_score"] < a.threshold else "high")
                samples.append(x)

    md_lines.insert(0, "")
    md_lines[2:2] = [
        f"- sources: {len(gated_paths)} · rows total: {sum(v['n_total'] for v in report['sources'].values()):,}",
        f"- hard-failed: {total_hard} · kept: {total_kept} · teacher-scored: {total_scored_teacher}",
        "",
    ]
    (out_dir / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "quality_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    with (out_dir / "audit_samples.jsonl").open("w", encoding="utf-8") as f:
        for x in samples:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    # readable markdown for the audit samples (truncate long answers)
    amd = ["# 质量审计样例（确定性抽样）", ""]
    for x in samples:
        amd.append(f"### {x['src']} · {x['sample_kind']} · teacher={x['teacher_score']} (argmax {x['teacher_argmax']}) · rule={x['rule_score']} · tag={x['tag']}")
        amd.append("")
        amd.append("**Q:** " + x["prompt"].replace("\n", " ")[:260])
        amd.append("")
        amd.append("**A:** " + x["answer"].replace("\n", " ")[:700])
        amd.append("")
    (out_dir / "audit_samples.md").write_text("\n".join(amd), encoding="utf-8")

    print(f"sources={len(gated_paths)} rows={sum(v['n_total'] for v in report['sources'].values())} "
          f"hard_fail={total_hard} kept={total_kept} teacher={total_scored_teacher}")
    for src, v in report["sources"].items():
        print(f"  {src:20s} n={v['n_total']:6d} kept={v['n_kept_after_hard']:6d} "
              f"teacher_mean={v['teacher_mean']} p10={v['teacher_p10']} p50={v['teacher_p50']} "
              f"argmax0-2={sum(v['argmax_hist'][str(k)] for k in range(3))} "
              f"argmax3={v['argmax_hist']['3']} argmax4-5={sum(v['argmax_hist'][str(k)] for k in (4, 5))}")
    print("wrote", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
