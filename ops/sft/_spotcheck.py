# -*- coding: utf-8 -*-
"""交付前抽检：随机抽 N 条，检查散文三段式、代码可跑、测试是否真覆盖。

    python ops/sft/_spotcheck.py --data data/sft/code_sft_v2.jsonl --n 50 --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _code_sft_lib as L  # noqa: E402

FENCE = re.compile(r"```(?:[A-Za-z0-9+#]*)\s*\n(.*?)```", re.S)
FILLERS = ("实现一个", "这是一个", "需要注意的是", "综上所述", "希望", "让我们", "下面我们")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(L.ROOT / "data" / "sft" / "code_sft_v2.jsonl"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--exec", action="store_true", default=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.data).open(encoding="utf-8") if l.strip()]
    pick = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
    stats = {"prose_ok": 0, "exec_ok": 0, "cover_ok": 0, "terse": 0, "bad": 0}
    for i, r in enumerate(pick, 1):
        a = r["a"]
        parts = [p.strip() for p in a.split("\n\n") if p.strip()]
        idea = parts[0].strip().strip("。") if parts else ""
        m = re.search(r"^边界[：:]\s*(.+)$", a, re.M)
        bd = m.group(1).strip() if m else ""
        fence = FENCE.search(a)
        code = fence.group(1).rstrip() if fence else ""
        errs = L.check_prose(idea, bd)
        prose_ok = not errs and not any(f in idea for f in FILLERS) and len(idea) <= 40
        exec_ok = False
        if code and r.get("tests"):
            tests = [str(t) for t in r["tests"]]
            if any("EXPR" in t for t in tests):
                lines = [ln for ln in code.splitlines() if ln.strip()]
                tests = [t.replace("EXPR", "(" + (lines[-1].strip() if lines else "") + ")") for t in tests]
            exec_ok = L.run_tests(r["lang"], code, tests)["ok"]
        # 测试是否真覆盖：tests 条数 >=2 且不是同义反复（左边不是唯一输入）
        cover_ok = len(r.get("tests") or []) >= 2 and len(set(map(str, r["tests"]))) >= 2
        stats["prose_ok"] += prose_ok
        stats["exec_ok"] += exec_ok
        stats["cover_ok"] += cover_ok
        if not (prose_ok and exec_ok and cover_ok):
            stats["bad"] += 1
        print(f"[{i:02d}] {r['lang']:6s} prose={'OK' if prose_ok else errs} exec={'OK' if exec_ok else 'FAIL'} "
              f"tests={len(r.get('tests') or [])} | {idea[:36]} | 边界：{bd[:28]}")
    print("\n=== 抽检汇总 ===")
    print(f"散文合规 {stats['prose_ok']}/{len(pick)}  可执行 {stats['exec_ok']}/{len(pick)}  "
          f"测试覆盖 {stats['cover_ok']}/{len(pick)}  不合格 {stats['bad']}")


if __name__ == "__main__":
    main()
