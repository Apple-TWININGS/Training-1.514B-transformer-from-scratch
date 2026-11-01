"""图片去重：按内容 SHA-256 分组，报告重复。

不改动文件（先只看），产出：
  · `_dup_report.json` —— 每组重复的文件名
  · 控制台报告
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from collections import defaultdict

D = pathlib.Path(r"D:\Users\wangx37\Documents\新建文件夹")
EXT = {".webp", ".png", ".jpg", ".jpeg"}

files = sorted(p for p in D.iterdir() if p.is_file() and p.suffix.lower() in EXT)
print(f"共 {len(files)} 张图\n")

groups: dict[str, list[pathlib.Path]] = defaultdict(list)
for p in files:
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    groups[h].append(p)

dup_groups = {h: ps for h, ps in groups.items() if len(ps) > 1}
print(f"唯一内容 {len(groups)} 组 · 其中重复组 {len(dup_groups)} 组\n")
print("=" * 78)
print("重复组（同内容多份）")
print("=" * 78)
save: dict[str, list[str]] = {}
for h, ps in sorted(dup_groups.items(), key=lambda kv: -len(kv[1])):
    names = [p.name for p in ps]
    print(f"  {len(ps)} 份: {', '.join(names)}")
    save[h[:16]] = names

#: 找出缺失的编号（1..67 里没出现的）
nums = set()
for p in files:
    stem = p.stem
    if stem.startswith("file"):
        s = stem.replace("file", "").strip(" ()")
        if s.isdigit():
            nums.add(int(s))
    elif stem == "file":
        nums.add(0)
missing = sorted(set(range(0, 68)) - nums)
print(f"\n编号 0..67 里缺的：{missing if missing else '无'}")

(D / "_dup_report.json").write_text(
    json.dumps({"total": len(files), "unique": len(groups),
                "dup_groups": save, "missing_numbers": missing},
               ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\n→ {D / '_dup_report.json'}")
