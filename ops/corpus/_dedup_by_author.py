"""按「书名 + 作者」去重（不用主题聚类）。

为什么不能按主题
----------------
主题聚类会把「同一系列的不同专著」并成一组：`数学丛书[82册]` 里 82 本完全不同的书
（控制论·信息论 / 复变函数逼近论 / 代数几何(Hartshorne) …）被判成 82 份拷贝，
只留 1 本删 81 本。抽象代数同理（组合矩阵论、实分析反例、李代数…被当重复）。

本脚本的判据
------------
① 剥掉**系列前缀**（现代数学基础丛书NN / 数学丛书.-.[xx] / 华章数学译丛NN /
   俄罗斯数学教材选译 / 图灵数学·统计学丛书NN / 法兰西数学精品译丛 …）
② 取**书名**（剥前缀后的第一段）
③ 取**作者**（`[美]Name`、`（莫绍揆）`、`-柳柏濂-`、`著/编著/译` 前后的人名、西方人名）
④ 分组键 =（归一化书名, 归一化作者, 语种）
⑤ 组内择优：页数最多 → 体积最大

保守措施
--------
作者抽取失败的（conf=None）**不参与删除**，只标出来供人工看。
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
from collections import defaultdict, Counter

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
OUTDIR = pathlib.Path(r"E:\BaiduNetdiskDownload")

#: 系列前缀（出现在书名前面的那些）
SERIES = [
    r"现代数学基础丛书", r"现代数学基础", r"数学丛书\.?-?\.?\[[^\]]*\]\.?-?",
    r"华章数学译丛", r"俄罗斯数学教材选译", r"图灵数学[·.]?统计学丛书",
    r"法兰西数学精品译丛", r"数学名著译丛", r"汉译世界学术名著丛书",
    r"国外数学名著系列", r"北京大学数学教学系列丛书", r"中国科学技术经典文库",
    r"经典力学科普丛书", r"新时代数学", r"普林斯顿数学", r"Springer",
]
SERIES_RE = re.compile("|".join(SERIES), re.I)
NUM_PREFIX = re.compile(r"^\d{1,4}[-–—.、_\s]*")

#: 作者线索
AUTHOR_BRACKET = re.compile(r"[\[【(（]([^\]】)）]{2,20})[\]】)）]")
AUTHOR_MARK = re.compile(r"([\u4e00-\u9fff]{2,4})\s*(?:著|编著|主编|编|译)")
WESTERN = re.compile(r"\b([A-Z][a-z]+(?:\.[A-Z]?\.?)?(?:\s+[A-Z][a-z]+){0,2})\b")
CN_NAME = re.compile(r"^[\u4e00-\u9fff]{2,4}$")


def strip_series(s: str) -> str:
    s2 = SERIES_RE.sub(" ", s)
    s2 = NUM_PREFIX.sub("", s2.strip())
    return s2.strip(" -–—._,，、")


def split_parts(s: str) -> list[str]:
    return [x.strip() for x in re.split(r"\s*[-–—_]\s*", s) if x.strip()]


def parse(name: str) -> dict:
    stem = re.sub(r"\.pdf$", "", name, flags=re.I)
    stem = re.sub(r"_?\d{12,}(_\d+)?", "", stem)
    stem = re.sub(r"(?i)z-lib(rary)?(\.org)?|libgen", "", stem)
    stem = re.sub(r"(扫描版|清晰版|高清版|带笔记|带书签|完整版|修订版|影印版)", "", stem)
    body = strip_series(stem)
    parts = split_parts(body)
    title = parts[0] if parts else body
    title = re.sub(r"[\[\]【】()（）「」《》]", "", title)
    title = re.sub(r"\s+", "", title)

    #: 作者候选：先看带标记的人名，再看 `著/编/译`，最后看西方人名
    author = ""
    for p in parts[1:]:
        m = AUTHOR_MARK.search(p)
        if m:
            author = m.group(1)
            break
    if not author:
        for p in parts[1:]:
            for b in AUTHOR_BRACKET.findall(p):
                if CN_NAME.match(b) or WESTERN.search(b):
                    author = b
                    break
            if author:
                break
    if not author:
        for p in parts[1:]:
            w = WESTERN.search(p)
            if w:
                author = w.group(1)
                break
    author = re.sub(r"^[\[【(（]|[\]】)）]$", "", author)
    author = re.sub(r"(著|编著|主编|编|译|等)$", "", author).strip()
    return {"title": title, "author": author, "parts": parts,
            "conf": "high" if author else "none"}


def is_zh(n: str) -> bool:
    han = sum(1 for c in n if "\u4e00" <= c <= "\u9fff")
    return han >= max(2, len(n) * 0.2)


def main():
    pages = {}
    for r in csv.DictReader(open(BASE / "_pdf_split.csv", encoding="utf-8-sig", errors="replace")):
        try:
            pages[pathlib.Path(r["path"]).stem] = int(r.get("pages") or 0)
        except Exception:  # noqa: BLE001
            pass

    rows = []
    for p in sorted(BASE.rglob("*.pdf")):
        meta = parse(p.name)
        rows.append({**meta, "path": str(p), "name": p.name,
                     "pages": pages.get(p.stem, 0),
                     "mb": round(p.stat().st_size / 1e6, 2),
                     "lang": "中" if is_zh(p.stem) else "英"})

    have = Counter(r["conf"] for r in rows)
    print(f"PDF {len(rows)} 本 · 抽到作者 {have['high']} 本 · 抽不到 {have['none']} 本\n")

    #: 只对「抽到作者」的书分组删除；抽不到的只报告
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        if r["conf"] != "high":
            continue
        key = (r["title"].lower(), r["author"].lower(), r["lang"])
        groups[key].append(r)

    dup = {k: v for k, v in groups.items() if len(v) > 1}
    plan = []
    for k, items in dup.items():
        items.sort(key=lambda x: (-x["pages"], -x["mb"]))
        for i, it in enumerate(items):
            plan.append({**it, "group": f"{k[0]}|{k[1]}|{k[2]}",
                         "action": "保留" if i == 0 else "删除",
                         "keep_name": items[0]["name"]})

    print(f"按「书名+作者+语种」分组 {len(groups)} 个 · 有重复的组 {len(dup)} 个")
    drops = [x for x in plan if x["action"] == "删除"]
    print(f"建议删 {len(drops)} 本 · {sum(x['mb'] for x in drops)/1024:.2f} GB\n")

    print("重复组样例（前 10）：")
    for k, items in sorted(dup.items(), key=lambda kv: -len(kv[1]))[:10]:
        print(f"  {k[0][:30]} | 作者 {k[1][:16]} | {k[2]} · {len(items)} 本")
        for i, it in enumerate(items[:3]):
            print(f"     {'留' if i == 0 else '删'} {it['pages']:5d} 页  {it['name'][:56]}")

    #: ── 产出同格式的 csv + md ──
    csv_p = OUTDIR / "_去重结果2_书名作者.csv"
    with open(csv_p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "keep", "tier", "pages", "lang", "score", "title", "author", "path"])
        for i, x in enumerate(sorted(plan, key=lambda y: y["group"])):
            w.writerow([x["group"], x["action"], "", x["pages"], x["lang"],
                        round(x["pages"] / max(1, x["pages"]), 1), x["name"], x["author"], x["path"]])
    print(f"\nCSV → {csv_p}")

    by_group: dict[str, list] = defaultdict(list)
    for x in plan:
        by_group[x["group"]].append(x)
    md_p = OUTDIR / "_去重建议2_书名作者.md"
    with open(md_p, "w", encoding="utf-8") as f:
        f.write("# 按「书名 + 作者」去重建议（不是主题聚类）\n\n")
        f.write(f"全书 {len(rows)} 本 · 抽到作者 {have['high']} 本 · "
                f"抽不到作者 {have['none']} 本（**这部分不删**）\n\n")
        f.write(f"涉及重复组 {len(dup)} 个 · 建议保留 {len(plan)-len(drops)} 本 · "
                f"建议删除 {len(drops)} 本（{sum(x['mb'] for x in drops)/1024:.2f} GB）\n\n")
        f.write("> 判据：剥掉系列前缀后**书名一致 + 作者一致 + 语种一致**才算同一本书；\n"
                "> 组内保留页数最多（最全）那本。作者抽不到的书**一律不动**。\n\n")
        for g, items in sorted(by_group.items(), key=lambda kv: -len(kv[1])):
            t, a, l = g.split("|")
            f.write(f"## {t}（作者 {a or '?'} · {l} · {len(items)} 本）\n\n")
            for x in items:
                mark = "✅ **保留**" if x["action"] == "保留" else "❌ 删除"
                f.write(f"- {mark}：{x['name']}（{x['pages']} 页）\n")
            f.write("\n")
    print(f"MD  → {md_p}")

    (OUTDIR / "_去重2_summary.json").write_text(json.dumps({
        "pdfs": len(rows), "author_parsed": have["high"], "author_missing": have["none"],
        "dup_groups": len(dup), "keep": len(plan) - len(drops), "drop": len(drops),
        "drop_mb": round(sum(x["mb"] for x in drops), 1),
        "criteria": "剥系列前缀后：书名 + 作者 + 语种 全一致；抽不到作者的不删",
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
