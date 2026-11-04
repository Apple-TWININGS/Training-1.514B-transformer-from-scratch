#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""抓取中国法律与印尼法律 → 纯文本语料。

设计原则
--------
* **每个来源一个适配器**，失败不影响其它来源；
* 限速（默认 1.2 s/请求）+ 断点（已抓过的 URL 记在 state.json，重跑跳过）；
* 中文来源优先 HTML 正文；印尼来源常见 PDF，用 pymupdf 抽文本层（不 OCR）；
* 输出：`<out>/raw/*.txt` 与 `state.json`（后续再用 `_hf_to_bin` 那套分词）。

已确认/待确认的来源
------------------
中国：
  1. 国家法律法规数据库 `flk.npc.gov.cn` —— 页面是 SPA，但有 JSON 接口
     `POST /api/?type=xzfg&searchType=title;accurate&sortTr=f_bbrq_s;desc&page=N&size=20`
     （若接口改版，脚本会打印响应头 400/404 并跳过）
  2. 中国政府网 `gov.cn` 的政策文件页（HTML 正文，稳定）
印尼：
  1. `peraturan.bpk.go.id` —— 法规列表页 + 详情页（HTML/PDF）
  2. `peraturan.go.id`（JDIH 国家秘书处）

用法
----
    python _crawl_laws.py --lang zh --max 200 --out /root/autodl-tmp/corpus-v21/law_zh_crawl
    python _crawl_laws.py --lang id --max 200 --out /root/autodl-tmp/corpus-v21/law_id
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (research corpus; contact: local)",
      "Accept-Language": "zh-CN,zh;q=0.9,id;q=0.8,en;q=0.7"}


def get(url: str, timeout: int = 40, data: bytes | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=UA, data=data)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception:  # noqa: BLE001
        return 0, b""


def html_text(raw: bytes) -> str:
    t = raw.decode("utf-8", errors="ignore")
    t = re.sub(r"<script.*?</script>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<style.*?</style>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<br\s*/?>|</p>|</div>|</li>|</h\d>", "\n", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"&nbsp;|&amp;|&lt;|&gt;", " ", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def pdf_text(raw: bytes) -> str:
    import pymupdf as fitz
    tmp = pathlib.Path("/tmp/_law.pdf")
    tmp.write_bytes(raw)
    d = fitz.open(tmp)
    t = "\n".join(d[i].get_text("text") or "" for i in range(d.page_count))
    d.close()
    tmp.unlink(missing_ok=True)
    return t


# ── 中国：国家法律法规数据库（JSON 接口）────────────────────────────────
def zh_flk(pages: int = 10) -> list[tuple[str, str]]:
    """返回 [(url, text)]。接口改版时返回空。"""
    out: list[tuple[str, str]] = []
    for page in range(1, pages + 1):
        qs = urllib.parse.urlencode({
            "type": "xzfg", "searchType": "title;accurate", "sortTr": "f_bbrq_s;desc",
            "page": page, "size": 20})
        status, raw = get(f"https://flk.npc.gov.cn/api/?{qs}")
        if status != 200 or not raw.strip().startswith(b"{"):
            print(f"  flk 接口不可用（HTTP {status}）", flush=True)
            break
        try:
            j = json.loads(raw)
        except json.JSONDecodeError:
            break
        items = (j.get("result") or {}).get("data") or []
        if not items:
            break
        for it in items:
            title = it.get("title") or ""
            detail_id = it.get("id") or ""
            body = it.get("body") or ""
            text = html_text(body.encode()) if body else ""
            if text and len(text) > 200:
                out.append((f"flk:{detail_id}", f"{title}\n{text}"))
        time.sleep(1.2)
    return out


# ── 中国：gov.cn 政策文件（HTML）───────────────────────────────────────
def zh_govcn(max_items: int = 100) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for page in range(1, 6):
        url = f"https://sousuo.www.gov.cn/search-gov/data?t=zhengcelibrary&q=%E6%B3%95%E5%BE%8B&timetype=timeqb&mintime=&maxtime=&sort=score&sortType=1&searchfield=title&pcodeJiguan=&childtype=&subchildtype=&tsbq=&pubtimeyear=&puborg=&pcodeYear=&pcodeNum=&filetype=&p={page}&n=20&inpro=&bmfl=&dup=&orpro=&type=gwyzcwjk"
        status, raw = get(url)
        if status != 200:
            print(f"  gov.cn 搜索接口 HTTP {status}", flush=True)
            break
        try:
            j = json.loads(raw)
        except json.JSONDecodeError:
            break
        items = ((j.get("searchVO") or {}).get("listVO")) or []
        if not items:
            break
        for it in items:
            link = it.get("url") or ""
            if not link.startswith("http"):
                continue
            st2, page_raw = get(link)
            if st2 != 200:
                continue
            text = html_text(page_raw)
            if len(text) > 400:
                out.append((link, text))
            time.sleep(1.2)
            if len(out) >= max_items:
                return out
    return out


# ── 印尼：peraturan.bpk.go.id ────────────────────────────────────────
def id_bpk(max_items: int = 200) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for page in range(1, 30):
        if len(out) >= max_items:
            break
        listing = f"https://peraturan.bpk.go.id/Details/{page}"   # 详情页 ID 递增，先用详情页
        status, raw = get(listing)
        if status != 200:
            continue
        text = html_text(raw)
        if len(text) > 800:
            out.append((listing, text))
        time.sleep(1.2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["zh", "id"], required=True)
    ap.add_argument("--max", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    state_p = out / "state.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.is_file() else {"done": []}
    done = set(state["done"])

    if a.lang == "zh":
        batches = [zh_flk(10), zh_govcn(a.max)]
    else:
        batches = [id_bpk(a.max)]

    kept = 0
    for batch in batches:
        for url, text in batch:
            if url in done:
                continue
            name = re.sub(r"[^\w\-]+", "_", url)[-60:] + ".txt"
            (out / "raw" / name).write_text(text, encoding="utf-8")
            done.add(url)
            state["done"] = list(done)
            state_p.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
            kept += 1
            if kept >= a.max:
                break
        if kept >= a.max:
            break
    print(f"{a.lang}: 抓取 {kept} 篇 · 累计 {len(done)} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
