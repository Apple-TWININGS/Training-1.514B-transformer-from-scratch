# -*- coding: utf-8 -*-
"""代码 SFT 的**入库前闸门**：去重 + 清洗 + 准确性验证。

为什么必须过一遍（不是洁癖，是三条实测教训）：
1. **准确性**：LeetCode 题解和项目函数里混着"只有签名没有实现""答案其实是一段注释"的脏样本；
2. **可编译性**：Python 用 `ast` 真解析，Go 用 `gofmt -e` 真解析，C++ 没有编译器就退化为括号配平；
3. **代码里不能有中文标识符** —— 我们自己的评测闸（`bench_judge._code_hygiene`）就是拒这个，
   训练集里如果全是中文变量名，等于教它写出自己评测时会被拒的代码。

另外修一个结构问题：项目抽取的 `prompt` 原来是"函数签名"，等于**把答案的头一行给了模型**。
这里改成：prompt = 注释/文档字符串（一句需求），answer = 签名 + 函数体。

用法：
    python ops/clean_code_sft.py            # 清理并写 docs/doc-index/code_sft_clean.json
    python ops/clean_code_sft.py --dry-run  # 只看统计
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import tempfile
import textwrap

SRC = ["docs/doc-index/code_sft_html.json", "docs/doc-index/code_sft_projects.json",
       "docs/doc-index/code_sft_go.json"]
OUT = pathlib.Path("docs/doc-index/code_sft_clean.json")
REPORT = pathlib.Path("docs/代码SFT-清洗报告.md")
CJK = re.compile(r"[\u4e00-\u9fff]")


def strip_comments_strings(code: str, lang: str) -> str:
    """去掉注释与字符串字面量，只留**代码本体**再查中文。

    为什么必须这样：LeetCode 题解里满是中文注释（`// 双指针`），那是好数据——
    我们评测闸 `bench_judge._code_hygiene` 也是**先剥注释和字符串**再判"中文标识符"。
    第一版直接对原文查中文，把 1645 条带中文注释的好样本全误杀了（保留率被压到 22%）。
    """
    s = code
    s = re.sub(r'"""(?:.|\n)*?"""|\'\'\'(?:.|\n)*?\'\'\'', " ", s)      #: 三引号
    s = re.sub(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'', " ", s)  #: 普通字符串
    if lang == "Python":
        s = re.sub(r"#[^\n]*", " ", s)
    else:
        s = re.sub(r"//[^\n]*", " ", s)
        s = re.sub(r"/\*(?:.|\n)*?\*/", " ", s)
    return s


def simhash(text: str, bits: int = 64) -> int:
    toks = re.findall(r"[A-Za-z_]\w*|\d+", text.lower())
    vec = [0] * bits
    for t in toks:
        h = int(hashlib.md5(t.encode()).hexdigest()[:16], 16)
        for i in range(bits):
            vec[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i in range(bits):
        if vec[i] > 0:
            out |= 1 << i
    return out


def balanced(code: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in code:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


def py_ok(code: str) -> tuple[bool, str]:
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as exc:
        return False, f"py:{exc.msg}"


def go_ok(code: str) -> tuple[bool, str]:
    gofmt = shutil.which("gofmt")
    if not gofmt:
        return (code.lstrip().startswith("func "), "go:无 gofmt，只看开头")
    with tempfile.NamedTemporaryFile("w", suffix=".go", delete=False, encoding="utf-8") as f:
        f.write("package p\n\n" + code)
        path = f.name
    r = subprocess.run([gofmt, "-e", path], capture_output=True, text=True)
    pathlib.Path(path).unlink(missing_ok=True)
    return r.returncode == 0, ("" if r.returncode == 0 else f"go:{r.stderr.strip()[:60]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    rows, src_stat = [], collections.Counter()
    for f in SRC:
        p = pathlib.Path(f)
        if not p.is_file():
            continue
        for it in json.loads(p.read_text(encoding="utf-8")).get("sft", []):
            it["_src"] = p.name
            rows.append(it)
            src_stat[p.name] += 1

    keep, seen_hash, seen_sim = [], set(), []
    drop = collections.Counter()
    samples = collections.defaultdict(list)

    def reject(reason: str, it: dict) -> None:
        drop[reason] += 1
        if len(samples[reason]) < 2:
            samples[reason].append((it.get("prompt", "")[:70], it.get("answer", "")[:70]))

    for it in rows:
        q = (it.get("prompt") or "").strip()
        #: ⚠️ 保留前导缩进：项目样本的函数体首行带 4 空格，`.strip()` 一去掉，
        #: 后面再贴签名就变成 "def x():\nif ..." —— 语法必然不过（我们为此误杀了 2100 条）。
        code = (it.get("answer") or "").strip("\r\n")
        lang = "Python" if "Python" in q else "C++" if "C++" in q else "Go" if "Go" in q else "?"

        # ---- Python 项目样本：答案只有函数体（缩进开头），把签名从题面挪回答案
        #: 为什么：项目抽取时题面=签名、答案=函数体，等于把答案头一行送给了模型；
        #: 这里把签名贴回答案，题面只留注释里那句"要它干什么"。
        #: ⚠️ 签名可能跨多行（camel 里很多），所以不能用单行正则 —— 按行扫描到"顶格且以冒号结尾"为止。
        #: ⚠️ 判据不能看 `code[:1]` 是不是缩进 —— 上面 `.strip()` 已经把缩进去掉了。
        #: 改成看"答案是不是**没有开头**"（不是 def/class/decorator/文档字符串），那它就是纯函数体。
        if lang == "Python" and not code.startswith(("def ", "async def ", "class ", "@", '"""', "'''")):
            qlines = q.splitlines()
            for i, ln in enumerate(qlines):
                if ln.lstrip().startswith(("def ", "async def ")):
                    sig_lines = [ln]
                    for nxt in qlines[i + 1:]:
                        sig_lines.append(nxt)
                        if nxt.rstrip().endswith(":") and not nxt.startswith((" ", "\t")):
                            break
                    sig = "\n".join(sig_lines).strip()
                    if sig.endswith(":"):
                        code = sig + "\n" + code
                        q = "\n".join(qlines[:i]).strip()
                    break

        # ---- 结构：题面不能是答案的头一行（项目抽取的旧毛病）
        first = code.splitlines()[0].strip() if code else ""
        if first and first in q:
            q = q.replace(first, "").replace("只给代码，不要解释：", "只给代码，不要解释：")
            q = re.sub(r"\s{2,}", " ", q).strip()
            if len(q) < 12:
                reject("题面为空（只剩签名）", it)
                continue

        if len(code) < 60:
            reject("答案过短(<60字符)", it)
            continue
        if CJK.search(strip_comments_strings(code, lang)):
            reject("代码含中文标识符", it)
            continue
        if not balanced(code):
            reject("括号不配平", it)
            continue

        ok, why = {"Python": py_ok, "Go": go_ok}.get(lang, (lambda c: (True, "")))(code)
        if not ok:
            reject(f"语法不过（{why.split(':')[0]}）", it)
            continue

        h = hashlib.md5(re.sub(r"\s+", " ", code).encode()).hexdigest()
        if h in seen_hash:
            reject("完全重复", it)
            continue
        sh = simhash(code)
        if any(bin(sh ^ s).count("1") <= 4 for s in seen_sim):
            reject("近似重复(汉明≤4)", it)
            continue
        seen_hash.add(h)
        seen_sim.append(sh)
        keep.append({"prompt": q, "answer": textwrap.dedent(code).strip(), "lang": lang,
                     "src": it["_src"]})

    langs = collections.Counter(k["lang"] for k in keep)
    total_in = len(rows)
    print(f"输入 {total_in} 条 → 保留 {len(keep)} 条（{len(keep)/max(1,total_in)*100:.1f}%）")
    print("保留语言：", dict(langs))
    print("剔除原因：", dict(drop.most_common()))
    for r, s in samples.items():
        print(f"\n  ✗ {r} 例：")
        for q, ans in s:
            print(f"     Q: {q}")
            print(f"     A: {ans}")

    if not a.dry_run:
        OUT.write_text(json.dumps({"sft": keep}, ensure_ascii=False), encoding="utf-8")
        lines = ["# 代码 SFT 清洗报告", "",
                 f"输入 **{total_in}** 条 → 保留 **{len(keep)}** 条（{len(keep)/max(1,total_in)*100:.1f}%）", "",
                 "| 来源 | 输入 |", "|---|---:|"]
        for k, v in src_stat.items():
            lines.append(f"| {k} | {v} |")
        lines += ["", "| 语言 | 保留 |", "|---|---:|"]
        for k, v in langs.items():
            lines.append(f"| {k} | {v} |")
        lines += ["", "| 剔除原因 | 条数 |", "|---|---:|"]
        for k, v in drop.most_common():
            lines.append(f"| {k} | {v} |")
        lines += ["", "## 验证方式", "",
                  "- **Python**：`ast.parse` 真解析（语法错直接丢）；",
                  "- **Go**：`gofmt -e` 真解析；没装 gofmt 时退化为「以 func 开头 + 括号配平」；",
                  "- **C++**：无编译器，用括号配平 + 长度 + 无中文标识符三道闸（已知的弱验证）；",
                  "- **去重**：答案规范化后 md5 完全重复 + simhash 汉明距离 ≤4 的近似重复；",
                  "- **题面**：修掉「题面里已经包含答案首行（签名）」的泄露样本。"]
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n→ {OUT} · {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
