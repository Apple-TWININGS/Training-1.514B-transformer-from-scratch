# -*- coding: utf-8 -*-
"""用 DeepSeek 重判「我们自己 3 个 V11 臂」的 610 答卷（2026-11-26）。

与 API/外部模型同一套阅卷 prompt，只重判规则判据的 fail 题；输出到
docs/bench/_rejudge_deepseek/<arm>.jsonl，并打印每臂总分/EQ 修正。
"""
from __future__ import annotations

import concurrent.futures
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ops/bench"))
from _rejudge_deepseek import (call_ds, load_bench, spec_text)  # noqa: E402

sys.path.insert(0, str(ROOT / "dist/judge_v5"))
from judge import judge_item  # noqa: E402

OUT = ROOT / "docs/bench/_rejudge_deepseek"
SHEETS = ROOT / ".cache/v11eval"
ARMS = [("V11-v2", "sft_v11v2_610.jsonl"), ("V11-large", "sft_v11large_610.jsonl"),
        ("V11-probe", "sft_v11probe_610.jsonl"), ("V10", "sft_v10_610.jsonl"),
        ("V9", "sft_v9_610.jsonl"), ("v8.15", "sft_v815_610.jsonl")]


def main() -> int:
    bench = load_bench()
    batch_n, workers = 8, 5
    for arm, fn in ARMS:
        p = SHEETS / fn
        if not p.is_file():
            print("skip", arm)
            continue
        rows = []
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            it = bench.get((r["suite"], int(r["qid"])))
            if not it:
                continue
            try:
                old = bool(judge_item(it, r.get("text") or "").get("ok"))
            except Exception:  # noqa: BLE001
                old = False
            rows.append({"suite": r["suite"], "qid": int(r["qid"]), "dim": it.get("dim"),
                         "q": it.get("q"), "check": spec_text(it), "text": r.get("text") or "", "old_ok": old})
        todo = [r for r in rows if not r["old_ok"]]
        print(f"== {arm}: 总 {len(rows)}，规则 fail {len(todo)}，重判中…", flush=True)
        batches = [todo[i:i + batch_n] for i in range(0, len(todo), batch_n)]
        verdict = {}

        def work(b):
            items = [{"id": i + 1, "q": (r["q"] or "")[:300], "req": r["check"],
                      "a": (r["text"] or "")[:900]} for i, r in enumerate(b)]
            return b, call_ds(items)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for b, res in ex.map(work, batches):
                for i, r in enumerate(b):
                    got = res.get(i + 1)
                    verdict[(r["suite"], r["qid"])] = (got[0], got[1]) if got else (-1, "judge失败")
        lines, new_pass, eq_old, eq_new = [], 0, 0, 0
        for r in rows:
            v = verdict.get((r["suite"], r["qid"]))
            final = bool(r["old_ok"]) if v is None else (r["old_ok"] or v[0] == 1)
            if final:
                new_pass += 1
            if r["dim"] == "eq":
                eq_old += 1 if r["old_ok"] else 0
                eq_new += 1 if final else 0
            lines.append({"model": arm, "suite": r["suite"], "qid": r["qid"], "dim": r["dim"],
                          "old_ok": r["old_ok"], "new_ok": final,
                          "reason": v[1] if v else "未重判"})
        (OUT / f"{arm}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines),
                                          encoding="utf-8")
        print(f"   → 旧 {sum(1 for r in rows if r['old_ok'])} / 新 {new_pass} | EQ {eq_old}→{eq_new}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
