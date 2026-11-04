"""内容级 PDF 去重：文本指纹 + 扫描版图像指纹。

为什么必须看内容
----------------
· 文件名：作者只能抽出 136/1741，还会把《物理揭秘》《药理学揭秘》并成一本
· PDF 元数据：扫描版全是 `ssreaderprint` / `administrator`，按作者归组会并掉 102 本不同的书
· 只有内容不会骗人

算法
----
① 文本通道（有文字层的书）：取前 12 页文本 → 5-gram shingle → MinHash 128 个底
② 图像通道（扫描版，文本几乎为空）：渲染前 4 页 72dpi 灰度 → 每页 dHash 64bit
③ 相似度：文本通道用 MinHash Jaccard；图像通道用 dHash 汉明距离
④ 聚类：并查集，J ≥ 0.85（文本）或 汉明 ≤ 6/64（图像）认为同一本
⑤ 组内保留页数最多（最全）那本

输出：`_去重结果3_内容级.csv` + `_去重建议3_内容级.md`（与另两份同格式）
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import sys
import time
from collections import defaultdict

import numpy as np

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
OUTDIR = pathlib.Path(r"E:\BaiduNetdiskDownload")
CACHE = pathlib.Path(r"D:\my_projects\_dsh_gpu\_pdfpickle")
CACHE.mkdir(parents=True, exist_ok=True)

K = 128          #: MinHash 维度
SHINGLE = 5
TEXT_PAGES = 24
IMG_PAGES = 6
JACCARD = 0.85
HAMMING = 6


def text_sig(p: pathlib.Path) -> tuple[np.ndarray | None, int]:
    """返回 (minhash 签名, 文本字符数)。文本太少返回 None。"""
    try:
        import pymupdf
        with pymupdf.open(str(p)) as d:
            parts = []
            #: ⚠️ 必须**均匀采样全书**：只取前 12 页会被系列书共有的扉页/目录/序言主导，
            #: 把《复数在初等几何中的应用》和《概率破玄机》判成同一本。
            n = d.page_count
            if n <= TEXT_PAGES:
                idxs = range(n)
            else:
                step = n / TEXT_PAGES
                idxs = [min(n - 1, int(k * step)) for k in range(TEXT_PAGES)]
            for i in idxs:
                parts.append(d[i].get_text() or "")
            text = re.sub(r"\s+", "", "".join(parts))
    except Exception:  # noqa: BLE001
        return None, 0
    if len(text) < 400:
        return None, len(text)
    grams = {hash(text[i:i + SHINGLE]) & 0xFFFFFFFF for i in range(len(text) - SHINGLE)}
    if not grams:
        return None, len(text)
    #: 用固定的行哈希做 MinHash（不使用随机性 → 结果可复现）
    rng = np.random.default_rng(20261029)
    a = rng.integers(1, 2**31 - 1, size=K, dtype=np.int64)
    b = rng.integers(0, 2**31 - 1, size=K, dtype=np.int64)
    g = np.fromiter(grams, dtype=np.int64, count=len(grams))
    #: (K, N) 取模后按列最小值
    sig = np.full(K, 2**31 - 1, dtype=np.int64)
    for i in range(K):
        sig[i] = int(((a[i] * g + b[i]) % 2147483647).min())
    return sig, len(text)


def img_sig(p: pathlib.Path) -> list[int]:
    """扫描版：前 IMG_PAGES 页的 dHash（64bit）。"""
    out = []
    try:
        import pymupdf
        with pymupdf.open(str(p)) as d:
            _n = d.page_count
            _idxs = (range(_n) if _n <= IMG_PAGES else
                     [min(_n - 1, int(k * _n / IMG_PAGES)) for k in range(IMG_PAGES)])
            for i in _idxs:
                pm = d[i].get_pixmap(dpi=72, colorspace=pymupdf.csGRAY)
                import numpy as _np
                arr = _np.frombuffer(pm.samples, dtype=_np.uint8)
                if arr.size < pm.width * pm.height:
                    continue
                img = arr[:pm.width * pm.height].reshape(pm.height, pm.width)
                #: 缩到 9x8 后比较相邻像素
                h = _np.array([img[int(y * pm.height / 8):max(int((y + 1) * pm.height / 8), int(y * pm.height / 8) + 1),
                                   int(x * pm.width / 9):max(int((x + 1) * pm.width / 9), int(x * pm.width / 9) + 1)].mean()
                               for y in range(8) for x in range(9)]).reshape(8, 9)
                bits = (h[:, 1:] > h[:, :-1]).flatten()
                v = 0
                for bit in bits:
                    v = (v << 1) | int(bit)
                out.append(v)
    except Exception:  # noqa: BLE001
        pass
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    pages = {}
    for r in csv.DictReader(open(BASE / "_pdf_split.csv", encoding="utf-8-sig", errors="replace")):
        try:
            pages[pathlib.Path(r["path"]).stem] = int(r.get("pages") or 0)
        except Exception:  # noqa: BLE001
            pass

    pdfs = sorted(BASE.rglob("*.pdf"))
    say = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731
    say(f"{len(pdfs)} 本，抽取指纹…")

    recs = []
    for i, p in enumerate(pdfs, 1):
        sig, nchars = text_sig(p)
        rec = {"path": str(p), "name": p.name, "pages": pages.get(p.stem, 0),
               "mb": round(p.stat().st_size / 1e6, 2), "mode": "text" if sig is not None else "image",
               "nchars": nchars}
        if sig is not None:
            rec["sig"] = sig.tolist()
        else:
            rec["imgs"] = img_sig(p)
        recs.append(rec)
        if i % 200 == 0:
            say(f"  {i}/{len(pdfs)} · 文本通道 {sum(1 for r in recs if r['mode']=='text')}")

    n_text = sum(1 for r in recs if r["mode"] == "text")
    say(f"文本通道 {n_text} 本 · 图像通道 {len(recs)-n_text} 本")

    dsu = DSU(len(recs))
    #: 文本通道两两比（1741²/2 ≈ 1.5M 次，向量化很快）
    idx_t = [i for i, r in enumerate(recs) if r["mode"] == "text"]
    if len(idx_t) > 1:
        S = np.array([recs[i]["sig"] for i in idx_t], dtype=np.int64)
        say(f"文本两两比较 {len(idx_t)} 本…")
        step = 200
        for s in range(0, len(idx_t), step):
            for e in range(s + 1, len(idx_t), step):
                A = S[s:s + step]
                B = S[e:e + step]
                eq = (A[:, None, :] == B[None, :, :]).mean(axis=2)
                for u, v in zip(*np.where(eq >= JACCARD)):
                    dsu.union(idx_t[s + u], idx_t[e + v])
            #: 同段内
            A = S[s:s + step]
            eq = (A[:, None, :] == A[None, :, :]).mean(axis=2)
            for u, v in zip(*np.where(np.triu(eq >= JACCARD, 1))):
                dsu.union(idx_t[s + u], idx_t[s + v])
    #: 图像通道两两比
    idx_i = [i for i, r in enumerate(recs) if r["mode"] == "image"]
    say(f"图像两两比较 {len(idx_i)} 本…")
    for a_i in range(len(idx_i)):
        for b_i in range(a_i + 1, len(idx_i)):
            A = recs[idx_i[a_i]]["imgs"]
            B = recs[idx_i[b_i]]["imgs"]
            if not A or not B:
                continue
            ds = [hamming(x, y) for x, y in zip(A, B)]
            if ds and sum(d <= HAMMING for d in ds) >= max(1, len(ds) // 2):
                dsu.union(idx_i[a_i], idx_i[b_i])

    clusters = defaultdict(list)
    for i in range(len(recs)):
        clusters[dsu.find(i)].append(recs[i])
    dup = {k: v for k, v in clusters.items() if len(v) > 1}
    plan = []
    for k, items in dup.items():
        items.sort(key=lambda x: (-x["pages"], -x["mb"]))
        for i, it in enumerate(items):
            plan.append({**it, "group": f"cluster{k}",
                         "action": "保留" if i == 0 else "删除",
                         "keep_name": items[0]["name"]})
    drops = [x for x in plan if x["action"] == "删除"]
    say(f"重复簇 {len(dup)} 个 · 建议删 {len(drops)} 本 ({sum(x['mb'] for x in drops)/1024:.2f} GB)")

    for k, items in sorted(dup.items(), key=lambda kv: -len(kv[1]))[:10]:
        say(f"簇 {k} · {len(items)} 本 · {items[0]['mode']}")
        for i, it in enumerate(items[:3]):
            print(f"     {'留' if i==0 else '删'} {it['pages']:5d} 页  {it['name'][:56]}")

    csv_p = OUTDIR / "_去重结果3_内容级.csv"
    with open(csv_p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "keep", "pages", "lang", "mode", "title", "path", "keep_name"])
        for x in plan:
            w.writerow([x["group"], x["action"], x["pages"], "", x["mode"], x["name"],
                        x["path"], x["keep_name"]])
    md_p = OUTDIR / "_去重建议3_内容级.md"
    by = defaultdict(list)
    for x in plan:
        by[x["group"]].append(x)
    with open(md_p, "w", encoding="utf-8") as f:
        f.write("# 内容级 PDF 去重建议（文本指纹 + 扫描版图像指纹）\n\n")
        f.write(f"全书 {len(recs)} 本（文本通道 {n_text} · 图像通道 {len(recs)-n_text}）\n\n")
        f.write(f"重复簇 {len(dup)} 个 · 建议保留 {len(plan)-len(drops)} 本 · "
                f"建议删除 {len(drops)} 本（{sum(x['mb'] for x in drops)/1024:.2f} GB）\n\n")
        f.write(f"> 判据：文本 5-gram MinHash Jaccard ≥ {JACCARD}；扫描版前 {IMG_PAGES} 页 "
                f"dHash 汉明 ≤ {HAMMING}/64。组内留页数最多那本。\n\n")
        for g, items in sorted(by.items(), key=lambda kv: -len(kv[1]))[:80]:
            f.write(f"## {g}（{items[0]['mode']} · {len(items)} 本）\n\n")
            for x in items:
                mk = "✅ **保留**" if x["action"] == "保留" else "❌ 删除"
                f.write(f"- {mk}：{x['name']}（{x['pages']} 页）\n")
            f.write("\n")
    say(f"CSV → {csv_p}\nMD  → {md_p}")
    (OUTDIR / "_去重3_summary.json").write_text(json.dumps({
        "pdfs": len(recs), "text_channel": n_text, "image_channel": len(recs) - n_text,
        "dup_clusters": len(dup), "drop": len(drops),
        "drop_mb": round(sum(x["mb"] for x in drops), 1),
        "params": {"k": K, "shingle": SHINGLE, "jaccard": JACCARD, "hamming": HAMMING},
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
