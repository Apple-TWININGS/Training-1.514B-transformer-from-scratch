"""按 PDF **自身元数据**（Title / Author）去重，而不是猜文件名。

为什么换方法
------------
从文件名猜作者在 1741 本上只成功 136 本，而且会把《物理揭秘》《药理学揭秘》
《大学代数揭秘》判成同一本（作者字段抽到了「英文版」）。文件名是人写的，脏。
PDF 的 `/Title`、`/Author` 是出版方写的，可靠得多。

判据（三重，全满足才算同一本）
------------------------------
① 书名：优先用元数据 Title，没有则用文件名剥掉系列前缀后的部分；
   归一化时**保留**上册/下册/第N卷（那是分卷），去掉版次与扫描标记
② 作者：元数据 Author，归一化到姓氏/主名（去掉「著/译/主编」与方括号国别）
③ 语种：中文 / 英文

输出：与 `_去重结果.csv` 同格式的 CSV + 中文 MD 建议。
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
from collections import Counter, defaultdict

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
OUTDIR = pathlib.Path(r"E:\BaiduNetdiskDownload")

SERIES = [r"现代数学基础丛书", r"现代数学基础", r"数学丛书\.?-?\.?\[[^\]]*\]\.?-?",
          r"华章数学译丛", r"俄罗斯数学教材选译", r"图灵数学[·.]?统计学丛书",
          r"法兰西数学精品译丛", r"数学名著译丛", r"通俗数学名著译丛",
          r"20世纪科普经典特藏", r"揭秘系列", r"国外数学名著系列",
          r"北京大学数学教学系列丛书", r"汉译世界学术名著丛书", r"Springer", r"Universitext"]
SERIES_RE = re.compile("|".join(SERIES), re.I)
NUM_PREFIX = re.compile(r"^\d{1,4}[-–—.、_\s]*")
VOL = re.compile(r"(上册|下册|上卷|下卷|第[一二三四五六七八九十0-9]+卷|第[一二三四五六七八九十0-9]+册)", re.I)
VOL_KEEP = {"上册": "上", "下册": "下", "上卷": "上", "下卷": "下"}
NOT_AUTHOR = {"英文版", "中文版", "扫描版", "高清版", "清晰版", "修订版", "影印版", "第2版", "第3版", "z-lib"}


def norm_title(s: str) -> str:
    s = re.sub(r"\.pdf$", "", s, flags=re.I)
    s = re.sub(r"_?\d{12,}(_\d+)?", "", s)
    s = re.sub(r"(?i)z-lib(rary)?(\.org)?|libgen", "", s)
    s = re.sub(r"(扫描版|清晰版|高清版|带笔记|带书签|完整版|影印版)", "", s)
    s = re.sub(r"第\s*[0-9一二三四五六七八九十]+\s*版", "", s)
    s = SERIES_RE.sub(" ", s)
    s = NUM_PREFIX.sub("", s.strip())
    #: 分卷标记统一成「上」/「下」/「卷N」
    vol = ""
    m = re.search(r"(上册|下册|上卷|下卷|第[一二三四五六七八九十\d]+卷|第[一二三四五六七八九十\d]+册)", s)
    if m:
        v = m.group(1)
        vol = VOL_KEEP.get(v, "卷" + re.sub(r"\D", "", v) if re.search(r"\d", v) else v)
    s = re.sub(r"[\[\]【】()（）「」《》\s_\-–—·．.,，:：]", "", s)
    return (s.lower() + ("#" + vol if vol else ""))


def norm_author(s: str) -> str:
    if not s:
        return ""
    a = re.sub(r"[\[\]【】()（）]", "", s)
    a = re.sub(r"(著|编著|主编|编|译|等|着)$", "", a.strip())
    for bad in NOT_AUTHOR:
        if bad in a:
            return ""
    #: 中文名取 2-4 字；西文取姓氏（最后一个词）
    if re.search(r"[\u4e00-\u9fff]", a):
        m = re.search(r"[\u4e00-\u9fff]{2,4}", a)
        return m.group(0) if m else ""
    words = [w for w in re.split(r"[\s.,]+", a) if len(w) > 1]
    return words[-1].lower() if words else ""


def is_zh(n: str) -> bool:
    han = sum(1 for c in n if "\u4e00" <= c <= "\u9fff")
    return han >= max(2, len(n) * 0.2)


def read_meta(p: pathlib.Path) -> tuple[str, str]:
    try:
        import pymupdf
        with pymupdf.open(str(p)) as d:
            md = d.metadata or {}
            return (md.get("title") or "").strip(), (md.get("author") or "").strip()
    except Exception:  # noqa: BLE001
        return "", ""


def main():
    pages = {}
    for r in csv.DictReader(open(BASE / "_pdf_split.csv", encoding="utf-8-sig", errors="replace")):
        try:
            pages[pathlib.Path(r["path"]).stem] = int(r.get("pages") or 0)
        except Exception:  # noqa: BLE001
            pass

    pdfs = sorted(BASE.rglob("*.pdf"))
    print(f"读 {len(pdfs)} 个 PDF 的元数据…", flush=True)
    rows = []
    for i, p in enumerate(pdfs, 1):
        mt, ma = read_meta(p)
        title = norm_title(mt) if len(mt) >= 3 else norm_title(p.stem)
        author = norm_author(ma) or norm_author(
            (re.search(r"[（(]([^）)]{2,12})[）)]", p.stem) or [None, ""])[1]
            if re.search(r"[（(]([^）)]{2,12})[）)]", p.stem) else "")
        rows.append({"path": str(p), "name": p.name, "title": title, "author": author,
                     "meta_title": mt[:60], "meta_author": ma[:40],
                     "pages": pages.get(p.stem, 0),
                     "mb": round(p.stat().st_size / 1e6, 2),
                     "lang": "中" if is_zh(p.stem) else "英"})
        if i % 400 == 0:
            print(f"  {i}/{len(pdfs)}", flush=True)

    got_t = sum(1 for r in rows if r["meta_title"])
    got_a = sum(1 for r in rows if r["meta_author"])
    have_a = sum(1 for r in rows if r["author"])
    print(f"\n元数据：Title {got_t} 本 · Author {got_a} 本 · 归一化后作者可用 {have_a} 本")

    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        if not r["author"]:
            continue                      #: 无作者 → 不参与删除
        groups[(r["title"], r["author"], r["lang"])].append(r)

    dup = {k: v for k, v in groups.items() if len(v) > 1}
    plan = []
    for k, items in dup.items():
        items.sort(key=lambda x: (-x["pages"], -x["mb"]))
        for i, it in enumerate(items):
            plan.append({**it, "group": f"{k[0]}|{k[1]}|{k[2]}",
                         "action": "保留" if i == 0 else "删除",
                         "keep_name": items[0]["name"]})
    drops = [x for x in plan if x["action"] == "删除"]
    print(f"分组 {len(groups)} 个 · 重复组 {len(dup)} 个 · 建议删 {len(drops)} 本 "
          f"({sum(x['mb'] for x in drops)/1024:.2f} GB)\n")

    print("重复组（全部，含判定依据）：")
    for k, items in sorted(dup.items(), key=lambda kv: -len(kv[1]))[:14]:
        print(f"  《{k[0][:34]}》 作者[{k[1][:14]}] {k[2]} · {len(items)} 本")
        for i, it in enumerate(items[:3]):
            print(f"     {'留' if i == 0 else '删'} {it['pages']:5d} 页  {it['name'][:54]}")

    csv_p = OUTDIR / "_去重结果2_书名作者.csv"
    with open(csv_p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "keep", "tier", "pages", "lang", "score", "title",
                    "author", "meta_title", "meta_author", "path"])
        for x in plan:
            w.writerow([x["group"], x["action"], "", x["pages"], x["lang"], "",
                        x["name"], x["author"], x["meta_title"], x["meta_author"], x["path"]])

    md_p = OUTDIR / "_去重建议2_书名作者.md"
    with open(md_p, "w", encoding="utf-8") as f:
        f.write("# 按「书名 + 作者」去重建议（读 PDF 元数据，不是主题聚类）\n\n")
        f.write(f"全书 {len(rows)} 本 · 元数据 Title {got_t} 本 / Author {got_a} 本 · "
                f"归一化后作者可用 {have_a} 本\n\n")
        f.write(f"重复组 {len(dup)} 个 · 建议保留 {len(plan)-len(drops)} 本 · "
                f"建议删除 {len(drops)} 本（{sum(x['mb'] for x in drops)/1024:.2f} GB）\n\n")
        f.write("> 判据：**同名 + 同作者 + 同语种**才算一本书；组内保留页数最多那本。\n"
                "> 作者取不到的书**一律不删**。分卷（上册/下册/第N卷）视为不同文件。\n\n")
        by = defaultdict(list)
        for x in plan:
            by[x["group"]].append(x)
        for g, items in sorted(by.items(), key=lambda kv: -len(kv[1])):
            t, a, l = g.split("|")
            f.write(f"## 《{t}》 作者：{a} · {l} · {len(items)} 本\n\n")
            for x in items:
                mk = "✅ **保留**" if x["action"] == "保留" else "❌ 删除"
                f.write(f"- {mk}：{x['name']}（{x['pages']} 页，{x['mb']} MB）\n")
            f.write("\n")

    print(f"\nCSV → {csv_p}\nMD  → {md_p}")
    (OUTDIR / "_去重2_summary.json").write_text(json.dumps({
        "pdfs": len(rows), "meta_title": got_t, "meta_author": got_a,
        "author_usable": have_a, "dup_groups": len(dup),
        "keep": len(plan) - len(drops), "drop": len(drops),
        "drop_mb": round(sum(x["mb"] for x in drops), 1),
        "criteria": "PDF 元数据 Title/Author + 语种；无作者不删",
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
