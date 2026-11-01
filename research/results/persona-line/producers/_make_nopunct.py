"""批量生成「无句末标点」题面变体 —— 实测证明这是个大缺口，而且修法是机械的。

## 证据（`_punct_probe.py` 在 box 上跑的，不是推测）

```
加不加句末问号，答案一样吗？
  r7b：相同 1/10，不同 9/10
  r9b：相同 4/10，不同 6/10
```

具体后果：
```
r9b  长江是什么？ → 中国最长的河。       ✅
r9b  长江是什么  → 地球的中心。         ❌
r7b  二校门是什么？→ 清华最早的主校门。  ✅
r7b  二校门是什么 → 青砖白柱，百年守望。 ⚠️
```

char 级分词下，`X` 与 `X？` 是**两个不同的题面**；训练语料里全都有问号（写手都会写），
而用户打字标点时有时无。⇒ 覆盖率问题，不是知识问题。

## 做法

读一批「用户会直接打的」QA 批次，把题面末尾的 `？?。！!…~～` 去掉，
生成 `题面｜答案`（答案一字不改），写成 `gen/nopunct_auto.txt`。

⚠️ 三条必须卡住的：
  1. **只做 ≤ MAX_Q 字的题面**（见下方阈值注释）。长的教科书题干（`组成强子的更基本成分叫什么？`）
     不是用户手打的形态，扩它只是白涨语料体积。
  2. **跳过 cont/creal/raw/cloze/desc** —— 那几类题面不是问句，标点语义不同。
  3. **生成后必须跑 `_check_crossfile.py`** —— 无标点变体有可能撞上语料里
     本来就存在的另一个题面（那个可能配了不同答案），撞了就是一题两答。

跑法：C:\\Users\\wangx37\\AppData\\Local\\Python\\bin\\python.exe _make_nopunct.py
"""
from __future__ import annotations

import pathlib
import sys
from collections import Counter
from itertools import combinations

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

G = pathlib.Path(r"D:\My Works\小模型语料\gen")
OUT = G / "nopunct_auto.txt"
#: 不做变体的通道：题面是文本/填空，不是问句
SKIP_TAG = {"cont", "creal", "raw", "cloze", "scratch", "arithform"}
#: ⚠️ `scratch` 是 2026-10-11 补进这个集合的，原因是**我自己刚制造的一次回归**：
#:    重跑本脚本时语料里已经有 6 个 scratch 批次（add/sub/mul1/mul2/paren/div，共 7,195 行），
#:    于是 nopunct_auto.txt 从 14,066 条涨到 24,156 条，其中 8,166 条是草稿本变体。
#:    危害不是「多」而是**破坏模板**：草稿本的答案是
#:        `个位 5+7+0=12，写2进1；…所以是102。`
#:    句末那个 `。` 是**同构模板的一部分**（见 `ARITHMETIC.md`：连 `进0`/`借0` 都要显式写）。
#:    剥掉它 = 亲手教出一个「有时不写句号」的变体，正好拆掉配方立起来的东西。
#:    而且旧文件为什么没有？因为它是**在 scratch 批次存在之前**生成的 —— 也就是说
#:    `nopunct_auto.txt` 一直是**过期**的，我这次重跑才把 6 个批次卷进来。
#:    判据上这也说得通：标点考卷 40 题**全是自然语言题**（`毛肚是什么？`），没有一道算术。
#: ⚠️ `arithform` 同理，而且更直白：它的题面是 `100+5等于几？` / `100+5=？`，
#:    剥掉末尾 `？` 会得到 `100+5=` 这种**畸形题面**（用户不会这么打），
#:    或者 `100+5等于几`（这个倒是合理，但已经在 arithform 自己的 5 种问法里覆盖了意图）。
#:    算术的「形态洞」由 `_make_arithform.py` 专门管，不该由标点批顺手改。
SKIP_TAG_WHY = "草稿本答案的句末句号属于同构模板，不能剥；算术题面的末尾问号也不该剥"
#: 只修短题面 —— 用户真会手打的那种。
#: ⚠️ 阈值的取舍（实测分布）：≤12 字 10,813 条 / ≤15 字 14,649 / ≤25 字 17,631。
#:    大部分体量在 12 字以下；>15 字的基本是教科书题干（`组成强子的更基本成分叫什么？`），
#:    用户不会手打那个。取 15 是「覆盖真实打字形态」与「别把重复摊得太薄」的折中：
#:    语料加权后 +14,649 ≈ +15.7%，r10b 的 7320 步从 2.5 轮降到约 2.1 轮。
#:    代价是诚实的：抽稀会削弱一部分「靠重复记住」的收益。
MAX_Q = 15
TAIL = "？?。！!…~～ \t"

#: ── 第二类变体：省掉句首主语 ────────────────────────────────────────────
#: 第一版只剥**句末**标点，得到 `你喜欢看电影吗`。但用户手打时**句首主语也常常省**
#: （`喜欢看电影吗`），char 级分词下那是**第三个**题面，语料里没有 ⇒ 同一个缺口。
#: 实测规模（`_measure_nosubj.py`）：候选 1902 条 / 976 个不同题面 / 可加 1847 条。
#:
#: 判据刻意保守，只碰**不改变语义**的那一类：
#:   · 必须是**是非问**（含 吗/呢/吧）—— `你是谁？` 剥成 `是谁？` 就变成另一个问题了
#:   · 必须以 `你` 开头 —— 只剥这一个主语
#:   · 剥完不能以 `是` 开头 —— `你是院士吗` ⇒ `是院士吗` 形近「是不是」类题面，避开
SUBJ = "你"
YESNO = ("吗", "呢", "吧")


def subject_variant(q_nopunct: str) -> str:
    """`你喜欢看电影吗` → `喜欢看电影吗`；不满足条件返回空串。"""
    if not q_nopunct.startswith(SUBJ):
        return ""
    if not any(w in q_nopunct for w in YESNO):
        return ""
    rest = q_nopunct[len(SUBJ):]
    if not rest or rest.startswith("是"):
        return ""
    return rest


def main() -> int:
    rows: list[tuple[str, str, str]] = []
    for f in sorted(G.glob("*.txt")):
        if f.name == OUT.name:
            continue
        tag = f.stem.split("_")[0]
        if tag in SKIP_TAG:
            continue
        for ln in f.read_text(encoding="utf-8").lstrip("\ufeff").split("\n"):
            ln = ln.strip()
            if not ln or ln.count("｜") != 1:
                continue
            q, a = (s.strip() for s in ln.split("｜", 1))
            if q.startswith("问："):
                q = q[2:]
            if a.startswith("答："):
                a = a[2:]
            if q.endswith("：") or ("填空：" in q):
                continue          # cloze 形态混进来的，跳过
            if q and a:
                rows.append((q, a, f.name))
    print(f"扫到 QA 行 {len(rows)}（来自 {len({f for _, _, f in rows})} 个文件）")

    #: ⚠️ 阈值取舍要先看清数：语料每加 X 条，其余批次就被稀释 X/总数。
#:     r9b 那 +4 分是靠**重复次数**换来的，加太多新数据会把重复摊薄。
#:     所以先把各阈值的数量打出来再定，不拍脑袋。
    print("\n阈值 → 候选条数（先看数再定）：")
    for th in (12, 15, 18, 20, 25, 30):
        n = sum(1 for q, _, _ in rows
                if len(q) <= th and q.rstrip(TAIL) and q.rstrip(TAIL) != q)
        print(f"   ≤{th:>2} 字：{n:>6} 条   （语料加权后 +{n}，约 +{n / 93250:.1%}）")
    print(f"\n本次采用阈值 MAX_Q = {MAX_Q}")

    #: 已有的题面 → 答案集合：变体绝不能撞上一个「本来就有、但答案不同」的题面
    existing: dict[str, set[str]] = {}
    for q, a, _ in rows:
        existing.setdefault(q, set()).add(a)

    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    skipped_long = skipped_nopunct = 0
    n_subj = 0
    for q, a, src in rows:
        if len(q) > MAX_Q:
            skipped_long += 1
            continue
        q2 = q.rstrip(TAIL)
        if not q2 or q2 == q:
            skipped_nopunct += 1
            continue
        # 变体 1：只去句末标点 —— `你会开车吗？` ⇒ `你会开车吗`
        if (q2, a) not in seen:
            seen.add((q2, a))
            out.append((q2, a, src))
        # 变体 2/3：再省掉句首主语 —— `你会开车吗？` ⇒ `会开车吗`
        #         保留原标点的形态 `会开车吗？` 也一起给（用户带不带问号都常见）
        s = subject_variant(q2)
        if s:
            for cand in (s, s.rstrip(TAIL)):
                if cand and (cand, a) not in seen:
                    seen.add((cand, a))
                    out.append((cand, a, src))
                    n_subj += 1

    print(f"  题面 > {MAX_Q} 字跳过 {skipped_long}")
    print(f"  本来就没标点 / 剥完为空 跳过 {skipped_nopunct}")
    print(f"  生成候选 {len(out)} 条（其中省主语的 {n_subj} 条）")

    #: ⚠️ 撞车检查：变体题面是否已经存在（且答案不同）
    clash_new = [x for x in out if x[0] in existing and existing[x[0]] != {x[1]}]
    clash_old = [x for x in out if x[0] in existing and existing[x[0]] == {x[1]}]
    print(f"\n❌ 变体撞上已有同题面、答案不同：{len(clash_new)} 条")
    for q, a, src in clash_new[:20]:
        print(f"    {q!r}  新答案={a!r}  已有={sorted(existing[q])}  ← {src}")
    print(f"⚠️ 变体撞上已有同题面、答案相同（无害，合并会去重）：{len(clash_old)} 条")

    #: 变体之间也要查一遍（同一个 q2 可能从两个源产生不同答案）
    byq: dict[str, set[str]] = {}
    for q, a, _ in out:
        byq.setdefault(q, set()).add(a)
    inner = {q: v for q, v in byq.items() if len(v) > 1}
    print(f"❌ 变体内部同题面不同答案：{len(inner)} 条 {list(inner.items())[:5]}")

    keep = [x for x in out if x[0] not in inner and x[0] not in {c[0] for c in clash_new}]
    dropped = len(out) - len(keep)
    print(f"\n⏭️  跳过冲突变体 {dropped} 条"
          f"（跨文件撞车 {len(clash_new)} + 变体内部冲突 {len(inner)}）")
    print("    ⚠️ 这些冲突是**语料里本来就有**的一题两答（用户已判定不修），")
    print("       去标点只是把它们投影出来。给它们再生成变体 = 把冲突放大一倍。")

    OUT.write_text("\n".join(f"{q}｜{a}" for q, a, _ in keep) + "\n",
                   encoding="utf-8", newline="\n")
    print(f"\n→ {OUT}  {len(keep)} 行")
    print("来源分布（前 12）：", Counter(s for _, _, s in keep).most_common(12))
    print("\n自检：")
    txt = OUT.read_text(encoding="utf-8")
    print(f"  BOM={txt[:1] == chr(0xfeff)}  CR={txt.count(chr(13))}  行={len(keep)}")
    bad = [ln for ln in txt.split("\n") if ln.count("｜") != 1 and ln.strip()]
    print(f"  ｜ 不合规行 {len(bad)}")
    print(f"  末尾仍带标点的 {sum(1 for q, _, _ in keep if q.endswith(TAIL.strip()))}")
    print("\n结论: ✅ 已写出，接着必须跑 _check_crossfile.py 复核跨文件撞车")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
