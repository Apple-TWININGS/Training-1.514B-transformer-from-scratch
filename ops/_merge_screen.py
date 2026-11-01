# -*- coding: utf-8 -*-
"""合并候选的**筛选**：固定 91 题小卷，一次把若干 .pt 打分并排比。

为什么要专门的筛子：合并要试好几种方法，每个都跑 300 题太贵；但必须同一批题才可比。
题号固定在 `docs/bench/screen60.json`（13 维各 7 题）。

用法：
    python ops/_merge_screen.py --ckpts "L6=...,soup=..." --tag M336
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import subprocess
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

from research.bench_judge import MERGE, judge_item, score_dim_eq, score_strict  # noqa: E402

PY = sys.executable
RUNNER = R / "ops/_bench_pt_run.py"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True, help='name=path,name=path')
    ap.add_argument("--tag", default="screen")
    ap.add_argument("--out-dir", default=r"D:\my_projects\_merge_screen")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    ids = json.loads((R / "docs/bench/screen60.json").read_text(encoding="utf-8"))
    qids = ",".join(map(str, ids))
    bench = {it["id"]: it for it in json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
    sub = {q: bench[q] for q in ids}
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for spec in a.ckpts.split(","):
        name, path = spec.split("=", 1)
        out = out_dir / f"{a.tag}_{name}.jsonl"
        if not out.is_file() or out.stat().st_size == 0:
            cmd = [PY, str(RUNNER), "--ckpt", path, "--bench", str(R / "docs/bench/bench200.json"),
                   "--qids", qids, "--out", str(out), "--device", a.device]
            print(f"[{name}] 跑 {len(ids)} 题 …", flush=True)
            subprocess.run(cmd, check=False)
        recs = {}
        for line in out.read_text(encoding="utf-8").splitlines() if out.is_file() else []:
            if line.strip():
                d = json.loads(line)
                recs[d["qid"]] = d
        rs = {q: r for q, r in recs.items() if q in sub}
        if not rs:
            print(f"[{name}] 没有结果")
            continue
        ok, n = score_strict(sub, rs)
        eq, _ = score_dim_eq(sub, rs)
        by = collections.defaultdict(lambda: [0, 0])
        for q, r in rs.items():
            dim = MERGE.get(sub[q]["dim"], sub[q]["dim"])
            good = judge_item(sub[q], r.get("text") or "", r.get("stop_why") or "eos")["ok"]
            by[dim][0] += bool(good)
            by[dim][1] += 1
        rows.append({"name": name, "ok": ok, "n": n, "dimeq": round(eq, 1),
                     "by": {k: tuple(v) for k, v in by.items()}})
        print(f"[{name}] {ok}/{n} = {100*ok/max(1,n):.1f}% · 维度等权 {eq:.1f}%")

    print("\n=== 汇总（91 题筛子）===")
    for r in sorted(rows, key=lambda x: -x["dimeq"]):
        print(f"  {r['name']:16s} 逐题 {r['ok']:3d}/{r['n']:<3d} · 维度等权 {r['dimeq']:5.1f}%")
    if rows:
        best = max(rows, key=lambda x: x["dimeq"])
        base = next((x for x in rows if x["name"].lower() in ("l6", "r22l")), None)
        if base:
            print(f"\n对照 {base['name']}：{best['name']} 高出 {best['dimeq'] - base['dimeq']:+.1f} 点"
                  f"（判据：≥ +3 点才算有效）")
        (out_dir / f"{a.tag}_summary.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
