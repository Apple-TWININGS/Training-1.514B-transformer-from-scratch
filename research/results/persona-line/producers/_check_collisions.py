"""合并前碰撞检查：**新批的题面有没有已经在语料里、而且答案不同**。

## 为什么必须有这个

`介绍一下姚班` 这种题面**已经在 `desc_intro_250.txt` 里了**，而我给子代理的规范里
没让它先查——于是新批又写了一条**同样题面、不同答案**的行。
**同一题面两个答案 = 结构性学不会**（`_measure_splitq.py` 量出过 77 条这种）。

事后补一个检查比事后发现强。**每次合并前跑这个。**

## 判据

对 `gen/*.txt` 里每一行，问：**它的题面在当前语料里存在吗？**
  · 存在且答案**相同** ⇒ 纯重复，合并会被去重，无害
  · 存在且答案**不同** ⇒ ❌ **一题两答**，必须处理（删新的 / 统一答案）
  · 不存在 ⇒ 新题面 ✅

⚠️ 题面比对必须**归一化**：语料里的题面形式是 `问：X\\n答：`，
   而 gen 里是 `问：X`。还要考虑 `？` 的有无（`nopunct` 批就是靠这一点活着的）。
   所以**两种形态都查**：`X？` 和 `X`。
   漏掉一种的后果是**假阴性**——以为没冲突，其实有。
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter, defaultdict

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

GEN = pathlib.Path(r"D:\My Works\小模型语料\gen")
CORPUS = pathlib.Path(r"D:\My Works\小模型语料\out\sft-qa5.json")

#: 题目让我查的批次。留空则查全部。
FOCUS = sys.argv[1:] if len(sys.argv) > 1 else []


def norm(s: str) -> str:
    return (s or "").replace("\n", "").strip()


def main() -> int:
    d = json.loads(CORPUS.read_text(encoding="utf-8"))["sft"]
    #: 语料里「题面 → 已有答案集合」。题面统一成 `问：X` 形态（去掉 \n答：）
    have: dict[str, set[str]] = defaultdict(set)
    for x in d:
        p = x["prompt"].strip()
        p = p.replace("\n答：", "").replace("\n续写：", "").rstrip("\n")
        have[p].add(x["answer"].strip())
    print(f"语料 {len(d):,} 条，归一化题面 {len(have):,} 个\n")

    files = sorted(GEN.glob("*.txt"))
    if FOCUS:
        files = [f for f in files if any(k in f.name for k in FOCUS)]
    print(f"检查 {len(files)} 个文件：{[f.name for f in files]}\n")

    total_new = total_same = total_clash = 0
    clashes_all: list[tuple[str, str, str, list[str]]] = []
    for f in files:
        new = same = 0
        clashes = []
        for ln in f.read_text(encoding="utf-8").lstrip("\ufeff").split("\n"):
            ln = ln.strip()
            if ln.count("\uff5c") != 1:
                continue
            q, a = (s.strip() for s in ln.split("\uff5c", 1))
            q = q[2:] if q.startswith("问：") else q
            a = a[2:] if a.startswith("答：") else a
            #: 两种形态都查（`X？` 与 `X`）—— 漏一种就是假阴性
            probes = [f"问：{q}", f"问：{q.rstrip('？?')}"]
            hit = next((p for p in probes if p in have), None)
            if hit is None:
                # 反向也查：语料里可能是无问号形态，而 gen 里带了问号
                alt = f"问：{q.rstrip('？?')}？"
                hit = alt if alt in have else None
            if hit is None:
                new += 1
                continue
            old = have[hit]
            if any(norm(a) == norm(o) for o in old):
                same += 1
            else:
                clashes.append((q, a, hit, sorted(old)))
        print(f"  {f.name:<26} 新题面 {new:>4}   纯重复 {same:>4}   ❌一题两答 {len(clashes):>3}")
        for q, a, hit, old in clashes[:6]:
            print(f"       ❌ {q}")
            print(f"            新批: {a[:52]}")
            for o in old[:2]:
                print(f"            已有: {o[:52]}")
        if len(clashes) > 6:
            print(f"            …还有 {len(clashes)-6} 条")
        total_new += new
        total_same += same
        total_clash += len(clashes)
        clashes_all += clashes

    print()
    print("=" * 88)
    print(f"合计：新题面 {total_new:,}   纯重复 {total_same:,}   ❌一题两答 {total_clash:,}")
    if total_clash:
        print()
        print("  ⚠️ 「一题两答」是结构性学不会的 —— 这些行**不要进语料**，")
        print("     或者把新批的答案改成与已有完全一致（那就成了纯加强，无害）。")
        by_q = Counter(q for q, *_ in clashes_all)
        print(f"  涉及 {len(by_q)} 个题面。")
    else:
        print("  ✅ 没有一题两答")
    return 0


raise SystemExit(main())
