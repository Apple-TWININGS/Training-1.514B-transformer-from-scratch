"""在 002 上把 20 个中文网页 profile 按 100% 覆盖率重打一遍分（逐篇 keep 掩码）。

背景
----
先跑过 1% 抽样（`--rate 0.01`，316,440 篇 / 111.7M token / 469.5 s），得到阈值结论：
C+D（分数 < 0.947）合计 2.36% token，用户已拍板「C+D 一起削」。但抽样只能估比例，
真要删就得有**每篇**的掩码，所以这里按 profile 逐个跑 100%。

成本
----
1% 用了 469.5 s（674 篇/s）⇒ 全量 17.59B ≈ 13–20 小时。所以：
  - 每个 profile 独立输出目录，**report.json 存在就跳过**（可断点续跑）；
  - 全部写完再合掩码、再切分片，中间不动任何原始数据。

产物
----
  /root/qfull/<profile>/{keep.npy, scores.npy, docs.jsonl, samples.jsonl, report.json}
  /root/qfull/_driver.log
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path("/root/autodl-tmp/corpus-v20")
OUT = pathlib.Path("/root/qfull")
SCRIPT = "/root/_quality_score.py"
PY = "/root/miniconda3/bin/python"

# 中文网页的那几支；code/math/novel/wiki 这些不动（它们的质量问题不是这套启发式能判的）
PREFIXES = ("skypile_", "zh_extra", "news", "md_news", "forum", "ic2_news", "za__", "zn__")


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def pick_profiles() -> list[str]:
    m = json.load(open(ROOT / "manifest.json", encoding="utf-8"))
    prof = m.get("profiles") or m
    names = sorted(prof.keys())
    out = [n for n in names if n.startswith(PREFIXES)]
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:] or []
    names = pick_profiles()
    if only:
        names = [n for n in names if n in only]
    say(f"{len(names)} 个 profile：{names}")
    t0 = time.time()
    done_tok = 0
    for i, name in enumerate(names, 1):
        od = OUT / name
        rep = od / "report.json"
        if rep.is_file():
            try:
                r = json.load(open(rep, encoding="utf-8"))
                done_tok += r.get("tokens_scored", 0)
                say(f"[{i}/{len(names)}] {name} 已完成（{r.get('docs', 0):,} 篇），跳过")
                continue
            except Exception:
                pass
        od.mkdir(parents=True, exist_ok=True)
        say(f"[{i}/{len(names)}] {name} 开始")
        cmd = [PY, SCRIPT, "--root", str(ROOT), "--profiles", name,
               "--rate", "1.0", "--out", str(od), "--samples", "200",
               "--no-docs-jsonl"]
        t1 = time.time()
        rc = subprocess.call(cmd)
        dt = time.time() - t1
        if rc != 0:
            say(f"  !! {name} 退出码 {rc}（稍后重跑会接着做）")
            continue
        try:
            r = json.load(open(rep, encoding="utf-8"))
            done_tok += r.get("tokens_scored", 0)
            say(f"  {name} 完成：{r.get('docs', 0):,} 篇 / {r.get('tokens_scored', 0):,} token "
                f"/ {dt / 60:.1f} min · 分档 {r.get('buckets')}")
        except Exception as e:
            say(f"  {name} 完成但读 report 失败：{e}")
    say(f"全部结束 · {len(names)} 个 profile · {(time.time() - t0) / 3600:.2f} 小时")
    return 0


if __name__ == "__main__":
    sys.exit(main())
