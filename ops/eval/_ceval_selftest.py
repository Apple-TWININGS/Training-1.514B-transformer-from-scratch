# -*- coding: utf-8 -*-
"""Local CPU self-test for the C-Eval prompt template + parser + data manifest."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _ceval_lib as L  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "metrics" / "ceval_v16_20261221"
DATA = OUT / "ceval-exam"


def main() -> int:
    mapping = json.loads((OUT / "subject_mapping.json").read_text(encoding="utf-8"))
    m = json.loads((OUT / "data_manifest.json").read_text(encoding="utf-8"))
    subs = sorted(m["subjects"])
    assert len(subs) == 52 and len(mapping) == 52
    assert m["total_val"] == 1346 and m["total_dev"] == 260

    # 1) prompt exact format on a real zero-shot example
    s = "computer_network"
    row = pd.read_parquet(DATA / s / "val-00000-of-00001.parquet").to_dict("records")[0]
    dev = pd.read_parquet(DATA / s / "dev-00000-of-00001.parquet").to_dict("records")
    cn = mapping[s][1]
    p0 = L.render_prompt(row, cn, ())
    expected0 = (f"以下是中国关于{cn}考试的单项选择题，请选出其中的正确答案。\n\n"
                 f"{row['question'].strip()}\n"
                 f"A. {str(row['A']).strip()}\nB. {str(row['B']).strip()}\n"
                 f"C. {str(row['C']).strip()}\nD. {str(row['D']).strip()}\n答案：")
    assert p0 == expected0, (p0, expected0)
    assert p0.count("答案：") == 1 and p0.endswith("答案：")
    print("[ok] 0-shot prompt matches official README template")
    print("----- sample prompt -----")
    print(p0)
    print("-------------------------")

    # 2) 5-shot prompt: 5 dev answers + final "答案：" = 6 occurrences, dev answers used
    p5 = L.render_prompt(row, cn, dev[:5])
    assert p5.count("答案：") == 6, p5.count("答案：")
    for d in dev[:5]:
        assert f"答案：{str(d['answer']).strip().upper()}\n\n" in p5
    assert p5.startswith(expected0.split("\n\n")[0] + "\n\n")
    assert p5.endswith(expected0.split("\n\n", 1)[1])
    print("[ok] 5-shot prompt = header + 5 dev demos (answer-only) + val question")

    # 3) parser
    cases = {
        "A": "A", "B.": "B", "C。": "C", " D": "D", "答案是C": "C", "故选A。": "A",
        "选项B": "B", "The answer is A": "A", "": "", "???": "", "E": "",
    }
    for raw, exp in cases.items():
        got = L.parse_pred(raw)
        assert got == exp, (raw, got, exp)
    strict_cases = {"A": "A", "B.": "B", "c": "C", "答案是C": "C", "故选A。": "A",
                    "D项": "D", "(B)": "B", "": "", "???": ""}
    for raw, exp in strict_cases.items():
        got = L.parse_pred_strict(raw)
        assert got == exp, (raw, got, exp)
    assert L.answer_only_follow("A") and L.answer_only_follow("B.") and not L.answer_only_follow("答案是A")
    print("[ok] parser cases pass")

    # 4) all 52 subjects: 1346 val rows, gold in A-D, dev 5 each, non-empty options
    total = 0
    for s in subs:
        v = pd.read_parquet(DATA / s / "val-00000-of-00001.parquet").to_dict("records")
        d = pd.read_parquet(DATA / s / "dev-00000-of-00001.parquet").to_dict("records")
        assert len(d) == 5
        for r in v + d:
            assert L.gold_letter(r) in "ABCD"
            assert str(r["question"]).strip()
            for k in "ABCD":
                assert str(r[k]).strip() != ""
        total += len(v)
    assert total == 1346
    print(f"[ok] {len(subs)} subjects · {total} val rows valid")
    print("ALL LOCAL SELFTESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
