# -*- coding: utf-8 -*-
"""把**更多臂**的答案补进 `docs/bench/answers.json`（页面"看存档答案"读的就是它）。

背景（用户指出）：期末 4xxx 那批题上，页面只显示我们自己的几个臂、没有阿里/混元 ——
不是它们没跑，而是 `answers.json` 当初只覆盖了期中 259 题，**期末 118 题的存档是空的**。
它们的原始输出在 `_final_*.jsonl` 里。⚠️ 原本在 `_dsh_gpu/` 下，2026-10 精简 `_dsh_gpu`
（3550 → 11 个文件）时**归档到了 D 盘根目录的 `_dsh_gpu_archive`**；本脚本的 `G` 还指着
`_dsh_gpu`，所以现在实际上会退回到 `docs/bench` 下的目录去找（见 `recs_for`）。

用法：
    python ops/_fill_archives.py --arms qwen08base hunyuan-05b M500L_S11 M500L_REPAIR M500L_S10 N336S2 ...
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time

R = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))
from research.bench_judge import judge_item  # noqa: E402


def load_bench() -> dict[int, dict]:
    items = {}
    for name in ("bench200.json", "bench_final.json"):
        for it in json.loads((R / "docs/bench" / name).read_text(encoding="utf-8")):
            items[int(it["id"])] = it
    return items


def recs_for(arm: str) -> dict[int, dict]:
    """按臂名找它的输出：优先 `_final_*.jsonl` 或 `_bench_*/`（`_dsh_gpu` 下，现多为归档），
    再退回 docs/bench 下的目录。"""
    out: dict[int, dict] = {}
    for prefix, d in (("_final_", G), ("_bench_", G)):
        p = d / f"{prefix}{arm}.jsonl"
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    out.setdefault(int(r["qid"]), r)
    for sub in ("n336s2", "n336s3", "n336s4", "n336s8", "n336s10", "m500l_s2", "m500l_s6",
                "m500l_s8", "m500l_s9", "m500l_s9lite", "m500l_s10", "m500l_s11", "m500l_repair"):
        d = R / "docs" / "bench" / sub
        for kind in ("final", "bench"):
            p = d / f"{kind}_{arm}.jsonl"
            if p.is_file():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        out.setdefault(int(r["qid"]), r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    a = ap.parse_args()

    path = R / "docs" / "bench" / "answers.json"
    bak = path.with_name(f"answers.json.bak-{time.strftime('%Y%m%d-%H%M')}")
    shutil.copy2(path, bak)
    print(f"备份 → {bak.name}")

    saved = json.loads(path.read_text(encoding="utf-8"))
    bench = load_bench()
    for arm in a.arms:
        recs = recs_for(arm)
        if not recs:
            print(f"✗ {arm}：找不到任何输出，跳过")
            continue
        added = passed = 0
        for qid, r in recs.items():
            it = bench.get(qid)
            if it is None:
                continue
            j = judge_item(it, r.get("text", ""), r.get("stop_why", "eos"))
            saved.setdefault(str(qid), {})[arm] = {
                "a": r.get("text", ""), "ok": bool(j["ok"]), "why": j.get("why", ""),
                "trunc": False, "cap": int(r.get("max_tok") or 0),
                "nt": int(r.get("n_tokens") or 0), "src": f"{arm}（存档补录）"}
            added += 1
            passed += int(bool(j["ok"]))
        print(f"✓ {arm}：补 {added} 题 · 其中判据通过 {passed}")

    path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    n_arms = len(next(iter(saved.values())))
    print(f"写回 {path.name} · 每题现在有 {n_arms} 个臂")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
