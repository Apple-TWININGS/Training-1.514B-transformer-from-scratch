"""探针：从 zh.wikipedia「中国朝代」条目的 wikitable 解析出朝代年表。

输出 `_zh_dynasty_table.json`，供生成器使用。表格是维基百科条目里维护的
「朝代 / 建立 / 滅亡 / 國祚」四列，属于结构化来源，不是模型记忆。
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

from _wd_cache import EV

SRC = EV / "_zh_dynasties.wikitext"
OUT = EV / "_zh_dynasty_table.json"


def strip_wiki(s: str) -> str:
    #: 0) 先拆掉语言转换标记 -{...}-（里面带花括号会让模板匹配失效）
    s = re.sub(r"-\{[^{}]*\}-", lambda m: m.group(0)[2:-2], s)
    #: 1) 去 <ref>...</ref> 与自闭合 ref
    s = re.sub(r"<ref[^>]*>.*?</ref>", " ", s, flags=re.S)
    s = re.sub(r"<ref[^>]*/>", " ", s)
    #: 2) 递归去掉 {{...}} 模板（含嵌套），把 NoteTag 一类整段丢掉
    for _ in range(12):
        new = re.sub(r"\{\{[^{}]*\}\}", " ", s)
        if new == s:
            break
        s = new
    #: 3) <br/> → 空格；其它 html 标签丢掉
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    #: 4) [[a|b]] → b，[[a]] → a
    s = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]*)\]\]", r"\1", s)
    s = s.replace("'''", "").replace("''", "")
    s = s.replace("-{", "").replace("}-", "")
    s = re.sub(r"\s+", " ", s)
    return s.strip(" |")


ATTR = re.compile(r'^\s*[a-zA-Z_-]+\s*=')


def split_row(row: str) -> list[str]:
    """按行首 `|` 切单元格。

    wikitable 里 `|style="..."|内容` 是「带属性的单个单元格」，本表的空单元格
    写成 `|style="..."|` 独占一行，必须整格丢掉，否则列序会错位。
    """
    cells, cur = [], []
    for line in row.split("\n"):
        if line.startswith("|") and not line.startswith("|}"):
            cells.append("\n".join(cur))
            cur = [line.lstrip("|")]
        else:
            cur.append(line)
    cells.append("\n".join(cur))
    out = []
    for c in cells:
        c = c.strip()
        if not c:
            continue
        #: 纯属性格 / 属性前缀格
        if c.endswith("|") and ATTR.search(c.split("|")[0]):
            continue
        if ATTR.match(c) and "|" in c:
            head, _, rest = c.partition("|")
            if ATTR.match(head):
                c = rest
        if "||" in c and c.count("\n") == 0:
            out.extend(c.split("||"))
        else:
            out.append(c)
    return [x for x in (strip_wiki(y) for y in out) if x]


def parse_year(s: str):
    """'公元前2070年' / '前1600年' / '公元9年' / '1912年' → 整数年份（公元前为负）。"""
    if not s:
        return None
    m = re.search(r"(公元前|前)\s*(\d{1,4})\s*年?", s)
    if m:
        return -int(m.group(2))
    m = re.search(r"(\d{1,4})\s*年", s)
    if m:
        return int(m.group(1))
    return None


def main():
    text = SRC.read_text(encoding="utf-8")
    i = text.find('{| class="wikitable"')
    j = text.find("|}", i)
    table = text[i:j]
    rows = re.split(r"\n\|-[^\n]*", table)
    print(f"表格 {j - i:,} 字符，{len(rows)} 个 row 块")

    recs = []
    for r in rows:
        if not r.strip() or r.lstrip().startswith("{|"):
            continue
        if r.lstrip().startswith("!") and "朝代" in r:
            continue  #: 表头
        cells = split_row(r)
        if len(cells) < 4:
            continue
        name = cells[0]
        name = re.sub(r"（.*?）|\(.*?\)", "", name).strip()
        if not name or len(name) > 12:
            continue
        rec = {"dynasty": name, "clan": cells[1] if len(cells) > 1 else "",
               "people": cells[2] if len(cells) > 2 else ""}
        start, end = parse_year(cells[3]), parse_year(cells[4] if len(cells) > 4 else "")
        if start is not None:
            rec["start"] = start
        if end is not None:
            rec["end"] = end
        if len(cells) > 5:
            m = re.search(r"(\d+)\s*年", cells[5])
            if m:
                rec["span_text"] = int(m.group(1))
        if "start" in rec and "end" in rec:
            rec["span"] = rec["end"] - rec["start"]
        if len(cells) > 7:
            rec["first_ruler"] = cells[6]
            rec["last_ruler"] = cells[7]
        recs.append(rec)

    print(f"解析到 {len(recs)} 个朝代")
    for x in recs[:25]:
        print("  ", x)
    OUT.write_text(json.dumps({"source": "zh.wikipedia:中国朝代", "rows": recs},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("写出", OUT)


if __name__ == "__main__":
    raise SystemExit(main() or 0)
