"""核对：这三处笔记到底有没有进过语料 / SFT（用独特字符串做指纹）。

判据：挑每处独有的标题/句子，去
  ① 语料暂存 `D:\\my_projects\\_stage_projects\\*.jsonl.gz`（v20 的 my_docs/my_code 来源）
  ② SFT 各轮 `docs/sft/n336_s*.json`
里搜。
"""
from __future__ import annotations

import gzip
import json
import pathlib

STAGE = pathlib.Path(r"D:\my_projects\_stage_projects")
SFT_DIR = pathlib.Path("docs/sft")

#: 指纹：每处三句独有的话
PRINTS = {
    "HTML 笔记（D:\\my_projects\\HTML）": [
        "校队ACM训练题集中高难度题200道",
        "LeetCode Hot 100",
        "大模型全栈工程手册",
        "算力中心资产管理",
    ],
    "学堂在线（Desktop\\JL\\xuetangx\\docs）": [
        "AI 高频易混淆概念辨析",
        "机器人感知-决策-控制全栈技术架构",
        "从零掌握容器化运维",
        "量子计算基础 - 能向别人讲明白概念",
    ],
    "B站专栏（E:\\B站专栏 自己整理）": [
        "金融数学方法与应用",
        "天文学与天体物理",
        "机器学习与分布式系统",
        "量化投资",
    ],
}


def scan_gz(path: pathlib.Path, needles: list[str]) -> dict[str, int]:
    got = {n: 0 for n in needles}
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                for n in needles:
                    if n in line:
                        got[n] += 1
    except OSError:
        pass
    return got


def scan_text(path: pathlib.Path, needles: list[str]) -> dict[str, int]:
    got = {n: 0 for n in needles}
    try:
        t = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return got
    for n in needles:
        got[n] = t.count(n)
    return got


def main() -> int:
    stage_files = sorted(STAGE.glob("*.jsonl.gz")) if STAGE.is_dir() else []
    sft_files = sorted(SFT_DIR.glob("n336_s*.json")) + sorted(SFT_DIR.glob("*shen*.json*"))

    print(f"语料暂存 {len(stage_files)} 个文件；SFT 文件 {len(sft_files)} 个\n")
    for label, needles in PRINTS.items():
        print(f"== {label} ==")
        totals = {n: 0 for n in needles}
        for p in stage_files:
            got = scan_gz(p, needles)
            for k, v in got.items():
                totals[k] += v
                if v:
                    print(f"   语料 {p.name}: 「{k}」x{v}")
        for p in sft_files:
            got = scan_text(p, needles)
            for k, v in got.items():
                totals[k] += v
                if v:
                    print(f"   SFT  {p.name}: 「{k}」x{v}")
        hit = sum(1 for k, v in totals.items() if v)
        print(f"   → {hit}/{len(needles)} 个指纹命中\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
