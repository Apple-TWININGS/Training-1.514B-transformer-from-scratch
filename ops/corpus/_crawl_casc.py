"""抓中国会计学会「企业会计准则」下的**实施问答**与**应用案例**（官方，权威、免费）。

站点特点
--------
· 编码是 **GBK**，不是 UTF-8（用错编码全是乱码）
· 站内链接是协议相对 `//www.casc.org.cn/...`
· 列表页分页形如 `index_1.shtml`、`index_2.shtml`

    py _crawl_casc.py --sections wenda case --pages 6
"""
from __future__ import annotations

import argparse
import pathlib
import re
import time
import urllib.request

SECTIONS = {
    "wenda": ("https://www.casc.org.cn/cqgqtzzzsswd/", "实施问答"),
    "case": ("https://www.casc.org.cn/srzzyyal/", "应用案例"),
    "jiedu": ("https://www.casc.org.cn/qykjzzjd/", "准则解读"),
}
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def get(url: str, gbk: bool = True) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
    return raw.decode("gbk", "replace") if gbk else raw.decode("utf-8", "replace")


def strip_html(html: str) -> str:
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", "", html)
    html = re.sub(r"(?i)</(p|div|br|li|h\d|tr)>", "\n", html)
    html = re.sub(r"(?s)<[^>]+>", "", html)
    html = html.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return re.sub(r"\n{3,}", "\n\n", html).strip()


def article_links(html: str, base_dir: str) -> list[tuple[str, str]]:
    out = []
    for m in re.finditer(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, re.S):
        href, title = m.group(1), strip_html(m.group(2)).strip()
        if not title or len(title) < 6:
            continue
        if not re.search(r"/\d{4}/\d{4}/\d+\.shtml$", href):
            continue
        if href.startswith("//"):
            href = "https:" + href
        elif href.startswith("/"):
            href = "https://www.casc.org.cn" + href
        out.append((href, title))
    #: 去重保序
    seen, res = set(), []
    for h, t in out:
        if h not in seen:
            seen.add(h)
            res.append((h, t))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", nargs="+", default=["wenda", "case"])
    ap.add_argument("--pages", type=int, default=6)
    ap.add_argument("--out", default=r"D:\_work\casc")
    ap.add_argument("--sleep", type=float, default=0.8)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for key in a.sections:
        if key not in SECTIONS:
            print(f"未知分节 {key}")
            continue
        base, label = SECTIONS[key]
        d = out / key
        d.mkdir(parents=True, exist_ok=True)
        links: list[tuple[str, str]] = []
        for p in range(a.pages):
            url = base if p == 0 else f"{base}index_{p}.shtml"
            try:
                html = get(url)
            except Exception as exc:
                print(f"  列表页失败 {url}: {type(exc).__name__}")
                break
            got = article_links(html, base)
            if not got:
                break
            links += got
            time.sleep(a.sleep)
        #: 去重
        seen, uniq = set(), []
        for h, t in links:
            if h not in seen:
                seen.add(h)
                uniq.append((h, t))
        print(f"[{label}] 找到 {len(uniq)} 篇文章", flush=True)

        n = 0
        for i, (url, title) in enumerate(uniq, 1):
            fn = d / (re.sub(r'[\\/:*?"<>|]', "_", title)[:80] + ".txt")
            if fn.exists():
                n += 1
                continue
            try:
                body = strip_html(get(url))
            except Exception:
                continue
            if len(body) < 200:
                continue
            fn.write_text(f"# {title}\n\n来源：{url}\n\n{body}", encoding="utf-8")
            n += 1
            total += 1
            if i % 20 == 0:
                print(f"  {label} {i}/{len(uniq)}", flush=True)
            time.sleep(a.sleep)
        print(f"[{label}] 抓下 {n} 篇", flush=True)

    print(f"\n合计 {total} 篇 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
