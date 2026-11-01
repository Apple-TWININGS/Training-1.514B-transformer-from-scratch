"""盘点 SFT 数据的任务类型（kind/subject）与「补课」L1~L8 的资料。

后者用户提到做过：写信、长文本生成、读取理解、TOCALL、补课 L1~L8。
"""
from __future__ import annotations

import json
import pathlib
from collections import Counter

OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\sft_kinds.json")
DIRS = [pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\out")]
LESSON = [pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\lesson"),
          pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\_sft250m\lesson")]


def main():
    kinds, subjs, srcs = Counter(), Counter(), Counter()
    n_files = 0
    for d in DIRS:
        for p in sorted(d.glob("sft-*.json")):
            try:
                j = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            items = j.get("sft") if isinstance(j, dict) else j
            if not isinstance(items, list):
                continue
            n_files += 1
            for it in items:
                if not isinstance(it, dict):
                    continue
                kinds[str(it.get("kind") or "?")] += 1
                subjs[str(it.get("subject") or "?")] += 1
                s = str(it.get("source") or "")
                if s:
                    srcs[s.split("/")[0][:40]] += 1
    print(f"扫了 {n_files} 个 SFT 文件\n")
    print("=== kind 分布 ===")
    for k, v in kinds.most_common(30):
        print(f"  {k:28s} {v:>9,}")
    print("\n=== subject 分布 ===")
    for k, v in subjs.most_common(30):
        print(f"  {k:28s} {v:>9,}")
    print("\n=== source 前缀（前 20）===")
    for k, v in srcs.most_common(20):
        print(f"  {k:40s} {v:>9,}")

    print("\n=== 补课 L1~L8 资料 ===")
    for d in LESSON:
        if not d.is_dir():
            print(f"  {d} 不存在")
            continue
        fs = sorted(d.rglob("*"))
        fs = [f for f in fs if f.is_file()]
        tot = sum(f.stat().st_size for f in fs)
        print(f"  {d}: {len(fs)} 文件 / {tot/1e6:.1f} MB")
        for f in fs[:12]:
            print(f"     {f.stat().st_size/1024:8.1f} KB  {f.name}")

    OUT.write_text(json.dumps({"files": n_files, "kind": dict(kinds.most_common(40)),
                               "subject": dict(subjs.most_common(40)),
                               "source_prefix": dict(srcs.most_common(30))},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
