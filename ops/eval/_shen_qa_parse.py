r"""把 `陈深儿子的回答.md` 解析成结构化记录（只读，跑在本机）。

那份 md 是 86 张聊天截图的逐字提取，每条长这样：

    ## `file.webp`

    **问**（模板：问/答）
    > 问：写一段Python代码，判断一个数是不是质数。不许用现成库。   [模板：问/答]

    **答**
    > 用S1的库函数。

    `xlSFv2 · 7 token · 停因 eos`

产物：`docs/evidence-20261030/shen_qa.json`（file/prompt/answer/arm/tokens/stop）
"""
from __future__ import annotations

import json
import pathlib
import re

SRC = pathlib.Path(r"D:\Users\wangx37\Documents\新建文件夹\陈深儿子的回答.md")
OUT = pathlib.Path("docs/evidence-20261030/shen_qa.json")


def parse(text: str) -> list[dict]:
    recs: list[dict] = []
    blocks = re.split(r"\n##\s+`([^`]+)`\s*\n", text)
    # blocks[0] 是头部；之后成对出现 (文件名, 内容)
    for i in range(1, len(blocks) - 1, 2):
        name, body = blocks[i], blocks[i + 1]
        lines = [ln.rstrip() for ln in body.splitlines()]
        q, a, meta = [], [], ""
        mode = None
        for ln in lines:
            s = ln.strip()
            if not s or s == "---":
                continue
            if s.startswith("**问"):
                mode = "q"
                continue
            if s.startswith("**答"):
                mode = "a"
                continue
            if s.startswith("`") and "token" in s:
                meta = s.strip("`").strip()
                continue
            if s.startswith(">"):
                txt = s[1:].strip()
                if mode == "q":
                    q.append(txt)
                elif mode == "a":
                    a.append(txt)
        qtxt = "\n".join(q)
        # 去掉截图里重复的「[模板：…]」尾巴和题面的「问：」前缀，保留原样给复现用
        arm = meta.split("·")[0].strip() if meta else ""
        tok = ""
        m = re.search(r"·\s*(\d+)\s*token", meta)
        if m:
            tok = m.group(1)
        recs.append({"file": name, "prompt": qtxt, "answer": "\n".join(a),
                     "arm": arm, "tokens": int(tok) if tok.isdigit() else None,
                     "meta": meta})
    return recs


def main() -> int:
    text = SRC.read_text(encoding="utf-8")
    recs = parse(text)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"解析 {len(recs)} 条 → {OUT}")
    arms: dict[str, int] = {}
    for r in recs:
        arms[r["arm"]] = arms.get(r["arm"], 0) + 1
    print("臂分布:", arms)
    lens = sorted((r["tokens"] or 0) for r in recs)
    print(f"token 数：min {lens[0]} · p50 {lens[len(lens)//2]} · max {lens[-1]}")
    print("最长 5 条:")
    for r in sorted(recs, key=lambda x: -(x["tokens"] or 0))[:5]:
        print(f"  {r['file'][:30]:32} {r['arm']:10} {r['tokens']:>4} token  "
              f"{r['prompt'][:40]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
