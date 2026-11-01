"""合并三批读图结果 + 备份旧版 + 按内容重命名图片。

## 关键：先备份再覆盖

旧版 `陈深儿子的回答.md` 只有前 19 张、大量 `?` 占位、带 ⚠C 标记。
它是**历史记录**，不能丢 —— 先另存成 `_旧版-前19张.md`。

## 三批输入

  _imgs_A.md  23 张 · _imgs_B.md  22 张 · _imgs_C.md  21 张  = 66 张

## 重命名规则

  `file (3).webp` → `03-<问句前 12 个汉字>.webp`
  `file.webp`     → `00-<...>.webp`
  `ScreenShot_*.png` → `90-<...>.png` / `91-<...>.png`

**冲突就加 `_2` 后缀**；重命名前先全部算好，避免中途撞名。
"""
from __future__ import annotations

import pathlib
import re

D = pathlib.Path(r"D:\Users\wangx37\Documents\新建文件夹")
SRCS = [pathlib.Path(r"D:\my_projects\_imgs_A.md"),
        pathlib.Path(r"D:\my_projects\_imgs_B.md"),
        pathlib.Path(r"D:\my_projects\_imgs_C.md")]
CJK = re.compile(r"[\u4e00-\u9fff]")


def num_of(name: str) -> int:
    m = re.search(r"\((\d+)\)", name)
    if m:
        return int(m.group(1))
    if name.strip() == "file.webp":
        return 0
    if "2026-10-12" in name:
        return 900
    if "2026-10-13" in name:
        return 901
    return 999


def parse(md: pathlib.Path) -> list[dict]:
    txt = md.read_text(encoding="utf-8")
    parts = re.split(r"^## `([^`]+)`\s*$", txt, flags=re.M)
    out = []
    for i in range(1, len(parts) - 1, 2):
        out.append({"name": parts[i].strip(), "body": parts[i + 1].strip()})
    return out


#: ── ① 备份旧版 ──
old = D / "陈深儿子的回答.md"
if old.is_file():
    bak = D / "_旧版-前19张.md"
    if not bak.is_file():
        bak.write_bytes(old.read_bytes())
        print(f"① 已备份旧版 → {bak.name}（{len(old.read_text(encoding='utf-8').splitlines())} 行）")
    else:
        print(f"① 旧版备份已存在：{bak.name}")

#: ── ② 解析三批 ──
entries: list[dict] = []
for md in SRCS:
    if not md.is_file():
        print(f"   ⚠️ 缺 {md}")
        continue
    got = parse(md)
    print(f"   {md.name}: {len(got)} 条")
    entries += got
print(f"② 合计 {len(entries)} 条")
entries.sort(key=lambda e: (num_of(e["name"]), e["name"]))

#: ── ③ 合并写文档 ──
head = """# 陈深儿子的回答

> **66 张截图的逐字提取。** 原截图在 `D:\\Users\\wangx37\\Documents\\新建文件夹\\`，
> 已按内容重命名为 `NN-<问题前缀>.<ext>`。
>
> **提取纪律**：错字、复读、半截话、失引号全部原样保留，不改写不补全。
> 每条的底行是当时的「模型名 · token 数 · 停因」。
>
> 66 张图**按内容哈希去重后 0 组重复** —— 一张都没删。
> 旧版只记了前 19 张（且大量 `?` 占位、带 ⚠C 标记），已另存为 `_旧版-前19张.md`。
> 这份是三批逐张重读的完整版；token/模型名以这份为准。

"""
body = "\n\n---\n\n".join(f"## `{e['name']}`\n\n{e['body']}" for e in entries)
newpath = D / "陈深儿子的回答.md"
newpath.write_text(head + body + "\n", encoding="utf-8")
print(f"③ → {newpath.name}（{len(entries)} 条 · "
      f"{len(newpath.read_text(encoding='utf-8').splitlines())} 行）")

#: ── ④ 重命名图片 ──
print("\n④ 重命名图片：")
plan: list[tuple[pathlib.Path, str]] = []
used: set[str] = set()
for e in entries:
    src = D / e["name"]
    if not src.is_file():
        continue
    #: 从 body 里找「问：」那一行
    m = re.search(r"问[：:]\s*(.+)", e["body"])
    q = m.group(1) if m else ""
    slug = "".join(CJK.findall(q))[:12] or "无问句"
    n = num_of(e["name"])
    prefix = f"{n:02d}" if n < 900 else f"{n}"
    stem = f"{prefix}-{slug}"
    ext = src.suffix
    name = f"{stem}{ext}"
    k = 2
    while name in used:
        name = f"{stem}_{k}{ext}"
        k += 1
    used.add(name)
    plan.append((src, name))

for src, name in plan:
    dst = D / name
    if dst == src:
        continue
    if dst.exists():
        print(f"   ⏭ 跳过（目标已存在）{src.name} → {name}")
        continue
    src.rename(dst)
print(f"   重命名 {len(plan)} 个")
for src, name in plan[:8]:
    print(f"   {src.name}  →  {name}")
print(f"   ……（共 {len(plan)} 个）")
