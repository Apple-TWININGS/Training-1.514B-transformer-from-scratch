"""对账：页面的 88 个臂 vs worker 盘上实际有的权重文件名。

读 `webchat_worker.py` 的 MODELS 注册表（正则提取 `"key": ("说明", 常量 / "文件名")`），
把常量解析成 worker 上的目录，再用 worker 传来的文件清单做存在性判断。
"""
from __future__ import annotations

import json
import pathlib
import re

P = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\serve\webchat_worker.py")
src = P.read_text(encoding="utf-8", errors="replace")

#: MODELS 段（从 `MODELS = {` 到第一个顶格 `}`）
m = re.search(r"^MODELS = \{", src, re.M)
start = m.start()
end = src.index("\n}\n", start)
block = src[start:end]

#: 形如  "r17b": ("描述…", SFT250 / "sft250m-r17b.pt"),
pat = re.compile(r'"([A-Za-z0-9_]+)"\s*:\s*\(\s*(?:"(?:[^"\\]|\\.)*"|f?"[^"]*")\s*,\s*([A-Z0-9_]+)\s*/\s*"([^"]+)"')
rows = pat.findall(block)
print(f"从注册表解析到 {len(rows)} 个臂")

#: 常量 → worker 实际目录（与 webchat_worker.py 里改过的一致）
BASES = {
    "SFT250": r"D:\from-laptop\checkpoints",
    "ARCHIVE": r"D:\from-laptop\checkpoints",
    "LESSON": r"D:\from-laptop\checkpoints",
    "EVID": r"D:\from-laptop\checkpoints",
    "HF08": r"D:\from-laptop\checkpoints",
    "REPO": r"D:\from-laptop\repo",
}

have = set(json.loads(pathlib.Path(r"D:\my_projects\_dsh_gpu\_whave.json").read_text(encoding="utf-8")))
print(f"worker 上实际有 {len(have)} 个 .pt（含别名）")

ok, miss = [], []
for key, const, fn in rows:
    if fn in have:
        ok.append((key, const, fn))
    else:
        miss.append((key, const, fn))

print(f"\n✅ 可点（文件在）{len(ok)} 个")
print(f"⬜ 灰的（文件不在）{len(miss)} 个")
if miss:
    print("\n缺的清单：")
    for key, const, fn in miss:
        print(f"  {key:22s} 期望 {const}/{fn}")

#: 磁盘上有但注册表没引用的（孤儿）
used = {fn for _k, _c, fn in rows}
orphan = sorted(have - used)
print(f"\n盘上有但页面没登记的：{len(orphan)} 个")
for o in orphan[:25]:
    print("  ", o)
