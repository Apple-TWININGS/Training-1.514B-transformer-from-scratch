# -*- coding: utf-8 -*-
"""把卡片类 HTML 里的 JS 数据**真正解析出来**（不是正则捞中文），并转成面试问答。

上一版失败的原因：这批页面把数据写成 `const knowledgeData = { ... }` 这样的 **JS 对象字面量**，
用正则捞字符串只能捞到碎片，公式和英文全会丢。正确做法是：
    ① 以 `=` 为锚点做**大括号配对**，把这些对象整段截出来；
    ② 用 `json5` 解析（它允许无引号键、单引号、尾逗号，正好是 JS 方言）。

产出：
    docs/doc-index/cards.json          原始结构化数据
    docs/doc-index/cards_sft.json      面试问答 SFT（题目 → 要点）
"""
from __future__ import annotations

import json
import pathlib
import re

import json5

BASE = pathlib.Path(r"C:\Users\wangx37\.dsh\attachments\v1\files")
OUT_RAW = pathlib.Path("docs/doc-index/cards.json")
OUT_SFT = pathlib.Path("docs/doc-index/cards_sft.json")
FILES = {
    "工程师卡片": "64/64b25fd99fdb2f5ae60cc6d7412809bd063b35284fa8250eb314fae6ccd48345/工程师卡片.html",
    "工科卡片": "0e/0ef2c56a7f509e6a1a5ed87ea05cb7f866735e96a25b852aef407c231d62e394/工科卡片.html",
    "理科卡片": "0d/0dbe7052fde6dfc6b9473829d445db684595392150fa532311232765a2289897/理科卡片.html",
    "风控量化卡片": "6c/6cd285ecf86bf8c408e191ef1a46afeb37c8af8408fa1382339ed0ac8f5ef43b/风控量化卡片.html",
    "大厂面试V2": "54/5444ee2e603a9feed89c509ecc1a068c1ab778b8c2be56b1d08526880967f440/大厂面试V2.html",
}
ANCHOR = re.compile(r"(?:const|let|var)\s+(\w+)\s*=\s*(=\s*)?")


def find_objects(src: str) -> list[tuple[str, str]]:
    """返回 [(变量名, 字面量文本)]。用大括号配对，跳过字符串里的括号。"""
    out = []
    for m in re.finditer(r"(?:const|let|var)\s+(\w+)\s*=\s*([\[{])", src):
        name, open_ch = m.group(1), m.group(2)
        i = m.end() - 1
        depth, in_s, q = 0, False, ""
        while i < len(src):
            ch = src[i]
            if in_s:
                if ch == "\\":
                    i += 2
                    continue
                if ch == q:
                    in_s = False
            elif ch in "\"'":
                in_s, q = True, ch
            elif ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
                if depth == 0:
                    out.append((name, src[m.start(): i + 1]))
                    break
            i += 1
    return out


def walk(node, path="") -> list[dict]:
    """把任意嵌套结构压平成"条目"：只要有 title/name/题目 就当一个卡片。"""
    items = []
    if isinstance(node, dict):
        title = next((node[k] for k in ("title", "name", "题目", "question", "q")
                      if isinstance(node.get(k), str)), None)
        points = []
        for k in ("points", "desc", "description", "content", "answer", "a", "解释", "要点"):
            v = node.get(k)
            if isinstance(v, str) and len(v) > 8:
                points.append(v)
            elif isinstance(v, list):
                points += [str(x) for x in v if isinstance(x, (str, int)) and len(str(x)) > 4]
        if title and points:
            items.append({"title": title.strip(), "points": points, "path": path})
        for k, v in node.items():
            if isinstance(v, (dict, list)) and k not in ("points", "desc"):
                items += walk(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            items += walk(v, f"{path}[{i}]")
    return items


def main() -> int:
    raw, sft = {}, []
    for name, rel in FILES.items():
        p = BASE / rel
        if not p.is_file():
            print(f"{name}: 缺失")
            continue
        src = p.read_text(encoding="utf-8", errors="ignore")
        parsed_any = False
        for var, literal in find_objects(src):
            body = literal[literal.index("=") + 1:] if "=" in literal else literal
            try:
                data = json5.loads(body)
            except Exception:                     # noqa: BLE001
                continue
            items = walk(data)
            if not items:
                continue
            parsed_any = True
            raw[name] = {"var": var, "items": items}
            for it in items:
                ans = "\n".join(f"- {x}" for x in it["points"])
                sft.append({"prompt": f"面试题：{it['title']}\n请给出要点。", "answer": ans,
                            "src": name})
        print(f"{name:10s} {'✓ 解析出 ' + str(len(raw.get(name, {}).get('items', []))) + ' 张卡' if parsed_any else '✗ 没解析出结构化数据'}")

    OUT_RAW.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_SFT.write_text(json.dumps({"sft": sft}, ensure_ascii=False), encoding="utf-8")
    print(f"\n卡片 {sum(len(v['items']) for v in raw.values())} 张 → {OUT_RAW}")
    print(f"问答 {len(sft)} 条 → {OUT_SFT}")
    for name, v in raw.items():
        print(f"\n== {name} 例 ==")
        for it in v["items"][:2]:
            print("  Q:", it["title"][:60])
            print("  A:", it["points"][0][:80])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
