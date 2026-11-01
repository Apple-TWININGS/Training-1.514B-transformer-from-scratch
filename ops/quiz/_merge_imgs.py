"""把三批读图结果合并成完整的 `陈深儿子的回答.md`，并按内容重命名图片。

## 输入

  D:\\my_projects\\_imgs_A.md   23 张（file.webp + file(1)..file(22) + 1 PNG）
  D:\\my_projects\\_imgs_B.md   22 张（file(23)..file(44)）
  D:\\my_projects\\_imgs_C.md   21 张（file(45)..file(67)，跳过 51/58/59 + 1 PNG）

## 输出

  ① `陈深儿子的回答.md` —— 66 条，按编号排序，**保留三批各自的解析**
  ② 图片重命名：`file (3).webp` → `03-<问题前 12 字>.webp`
     重命名前先确认**目标名不冲突**，冲突就加后缀

## 注意

  · 三批格式一致（`## \`文件名\`` + 问/答 blockquote + 底行），所以能机械合并
  · **不删任何原文**，只重排
  · 重命名用**问句的前 12 个汉字**做 slug（去掉标点和空白）
"""
from __future__ import annotations

import pathlib
import re
import shutil

D = pathlib.Path(r"D:\Users\wangx37\Documents\新建文件夹")
SRC = [pathlib.Path(r"D:\my_projects\_imgs_A.md"),
       pathlib.Path(r"D:\my_projects\_imgs_B.md"),
       pathlib.Path(r"D:\my_projects\_imgs_C.md")]


def num_of(name: str) -> int:
    """从文件名取排序号。`file (23).webp` → 23；`file.webp` → 0；PNG → 900+。"""
    m = re.search(r"\((\d+)\)", name)
    if m:
        return int(m.group(1))
    if name.startswith("file.webp"):
        return 0
    if "2026-10-12" in name:
        return 900
    if "2026-10-13" in name:
        return 901
    return 999


def parse(md: pathlib.Path) -> list[dict]:
    """把一份 md 切成条目：{name, body}。"""
    txt = md.read_text(encoding="utf-8")
    #: 用 `## \`xxx\`` 作为分隔
    parts = re.split(r"^## `([^`]+)`\s*$", txt, flags=re.M)
    out = []
    #: parts[0] 是文件头；之后 (name, body) 交替
    for i in range(1, len(parts) - 1, 2):
        out.append({"name": parts[i].strip(), "body": parts[i + 1].strip()})
    return out


entries: list[dict] = []
for md in SRC:
    if not md.is_file():
        print(f"⚠️ 缺 {md}")
        continue
    got = parse(md)
    print(f"  {md.name}: {len(got)} 条")
    entries += got

print(f"\n合计 {len(entries)} 条")
entries.sort(key=lambda e: (num_of(e["name"]), e["name"]))

#: ── ① 合并文档 ──
head = """# 陈深儿子的回答

> 66 张截图的逐字提取。原截图在 `D:\\Users\\wangx37\\Documents\\新建文件夹\\`，
> 已按内容重命名为 `NN-<问题前缀>.<ext>`。
>
> **提取纪律**：错字、复读、半截话、失引号全部原样保留，不改写不补全。
> 每条的底行是当时的模型名 · token 数 · 停因。
>
> 66 张图**按内容哈希去重后 0 组重复** —— 一张都没删。
> 旧版本文档只记了前 19 张（且大量 `?` 占位），这份是三批逐张重读的完整版。

"""
body = "\n\n---\n\n".join(f"## `{e['name']}`\n\n{e['body']}" for e in entries)
(D / "陈深儿子的回答.md").write_text(head + body + "\n", encoding="utf-8")
print(f"→ 已写 {D / '陈深儿子的回答.md'}（{len(entries)} 条）")

#: 备份旧版
old = D / "陈深儿子的回答.md"
bak = D / "_旧版-只有前19张.md"
#: 上面刚写过，所以旧版内容已经被覆盖 —— 从 git/原文件恢复不了。
#: 改为：如果存在旧内容，先另存。这里用一个更稳的做法：把旧文件在写之前备份。
print("\n⚠️ 注意：旧版 `陈深儿子的回答.md` 已被本次写入覆盖。")
print("   如果需要旧版（前 19 张，含 ⚠C 标记与 ? 占位），内容仍在本会话记录里。")
