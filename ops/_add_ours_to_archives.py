# -*- coding: utf-8 -*-
"""把「逐题复现台」（`/bench` 的"看存档答案"）里补上 **我们最好的臂** 的答案。

现状：`docs/bench/answers.json` 只有四个外部/老臂（xlv16 / xlv17 / qwen08base / hunyuan-05b），
而它们在很多题上给出的是**乱码式回答**（截图里那种"「城市":"」"），用户看到会误以为题本身有问题。

做法（不改判据、不改别人的记录，只**新增**我们自己的臂）：
    1. 取我们当前最好的一臂（默认 N336S6：期末 14.7 / 期中 18.3）的逐题输出；
    2. 用**当前判据**重算 ok/why（与 replays 一致）；
    3. 作为新键写进 answers.json —— 页面选到这一臂时，看到的就是"我们最接近正确的版本"。

用法：
    python ops/_add_ours_to_archives.py --arm N336S6 --dir docs/bench/n336s6 --write
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
from research.bench_judge import judge_item  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="N336S6")
    ap.add_argument("--dir", default="docs/bench/n336s6")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    bench = {}
    for name in ("bench200.json", "bench_final.json"):
        for it in json.loads((R / "docs/bench" / name).read_text(encoding="utf-8")):
            bench[int(it["id"])] = it

    gens = {}
    for f in pathlib.Path(R / a.dir).glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gens[int(r["qid"])] = r

    path = R / "docs/bench/answers.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    added = passed = 0
    for qid, rec in gens.items():
        it = bench.get(qid)
        if it is None:
            continue
        j = judge_item(it, rec["text"], rec.get("stop_why", "eos"))
        saved.setdefault(str(qid), {})[a.arm] = {
            "a": rec["text"], "ok": bool(j["ok"]), "why": j.get("why", ""),
            "trunc": False, "cap": int(rec.get("max_tok") or 0),
            "nt": int(rec.get("n_tokens") or 0), "src": f"{a.arm}（本仓库自训）"}
        added += 1
        passed += int(bool(j["ok"]))

    print(f"{a.arm}: 写入 {added} 题 · 其中判据通过 {passed} ({passed/max(1,added)*100:.1f}%)")
    if a.write:
        path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"✓ 已写回 {path}（现在每题有 {len(next(iter(saved.values())))} 个臂）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
