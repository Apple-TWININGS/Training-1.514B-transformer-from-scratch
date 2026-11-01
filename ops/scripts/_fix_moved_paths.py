"""修 ops/ 下 8 个一次性脚本里因根目录归拢而失效的路径。

只改字符串字面量：
   研究报告-*.md / 训练报告*.md / 论文素材-*.md / 模型金句.md / 陈深儿子的回答.md /
   training_data.txt            → docs/reports/
   HANDOVER*.md / STATUS-NOW.md / PROVENANCE.md / 纪律.md /
   session-log-*.json / README.full-20261023.md → docs/sessions/
   mini_transformer.py / rag.py / generate.py / quantize.py / dashboard.py /
   complete_ai_toolkit.py / build_corpus.py     → teaching/
   _scratch_*.py / vocab.json / _pull_list.tsv  → ops/scratch/

原则：只在**字符串内部**替换，不动注释里的举例文字（避免误改说明文案）。
"""
from __future__ import annotations

import ast
import pathlib
import re

ROOT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")

MOVES = {
    "docs/reports/": ["研究报告-", "训练报告", "论文素材-", "模型金句.md", "陈深儿子的回答.md",
                      "training_data.txt"],
    "docs/sessions/": ["HANDOVER", "STATUS-NOW.md", "PROVENANCE.md", "纪律.md",
                       "session-log-", "README.full-20261023.md"],
    "teaching/": ["mini_transformer.py", "rag.py", "generate.py", "quantize.py",
                  "dashboard.py", "complete_ai_toolkit.py", "build_corpus.py"],
    "ops/scratch/": ["_scratch_", "vocab.json", "_pull_list.tsv"],
}

SCRIPTS = ["ops/doc_lint.py", "ops/doc_tools.py", "ops/_sync_300.py",
           "ops/_sync_bench_v3_docs.py", "ops/_sync_bench_v3b_docs.py",
           "ops/_sync_bench_v4_docs.py", "ops/quiz/_verify_docs_1023.py",
           "ops/quiz/_verify_readme_slim.py"]

#: 匹配 `"name"` / `'name'` / Path("name") 这类字符串字面量（不含路径分隔符的裸名）
STR_LIT = re.compile(r"""(['"])([^'"/\\\n]{2,40})\1""")


def target_dir(name: str) -> str | None:
    if name.startswith(("docs/", "teaching/", "ops/", "./", "../")):
        return None
    for d, keys in MOVES.items():
        for k in keys:
            if name == k or (k.endswith(("-", "_")) and name.startswith(k)):
                return d
            if k.endswith(".md") or k.endswith(".py") or k.endswith(".json") \
                    or k.endswith(".jsonl") or k.endswith(".txt") or k.endswith(".tsv"):
                if name == k:
                    return d
    return None


def main():
    for rel in SCRIPTS:
        p = ROOT / rel
        if not p.is_file():
            print(f"  ⚠️ 缺文件 {rel}")
            continue
        src = p.read_text(encoding="utf-8", errors="replace")
        hits = []

        def repl(m: re.Match) -> str:
            q, name = m.group(1), m.group(2)
            d = target_dir(name)
            if d is None:
                return m.group(0)
            hits.append(name)
            return f"{q}{d}{name}{q}"

        new = STR_LIT.sub(repl, src)
        if new == src:
            print(f"  {rel}: 无需修改")
            continue
        try:
            ast.parse(new)
        except SyntaxError as e:
            print(f"  ❌ {rel} 改后语法错：{e}")
            continue
        p.write_text(new, encoding="utf-8")
        print(f"  ✅ {rel}: 改 {len(hits)} 处 → {sorted(set(hits))[:4]}")


if __name__ == "__main__":
    main()
