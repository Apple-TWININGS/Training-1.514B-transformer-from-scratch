"""Wikidata/维基 抓取的公共设施：磁盘缓存 + 429 退避 + 强制请求间隔 ≥2s。

被 `_wd_fetch_*.py` 共用。所有网络结果先落盘到 `_cache/`，同名 key 直接复用，
不再打网络，避免重复触发速率限制。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
EV = ROOT / "docs" / "evidence-20261028"
CACHE = ROOT / "ops" / "sft" / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)

SPARQL = "https://query.wikidata.org/sparql"
WIKI_API = "https://zh.wikipedia.org/w/api.php"
UA = {
    "User-Agent": "dsh-corpus-research/1.0 (SFT corpus verification; contact: local)",
    "Accept": "application/sparql-results+json",
    "Accept-Encoding": "identity",
}

MIN_GAP = 2.0          #: 每次请求之间至少 2 秒
_last = [0.0]

#: 本次进程的请求计数，供报告使用
STATS = {"net": 0, "cache": 0, "retry": 0, "backoff_s": 0.0}


def _throttle() -> None:
    wait = MIN_GAP - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()


def _key(tag: str, payload: str) -> pathlib.Path:
    h = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)[:48]
    return CACHE / f"{safe}.{h}.json"


def _get(req: urllib.request.Request, tag: str, payload: str, tries: int = 6):
    """带缓存 + 429/5xx 指数退避的单次 GET。"""
    cf = _key(tag, payload)
    if cf.exists():
        STATS["cache"] += 1
        return json.loads(cf.read_text(encoding="utf-8"))

    delay = 5.0
    for i in range(tries):
        _throttle()
        try:
            STATS["net"] += 1
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read().decode("utf-8")
            data = json.loads(raw)
            cf.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return data
        except urllib.error.HTTPError as e:
            STATS["retry"] += 1
            wait = delay
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                if ra and ra.isdigit():
                    wait = max(float(ra), delay)
                wait = min(wait, 120.0)
            elif e.code in (500, 502, 503, 504):
                pass
            else:  #: 400 等是查询本身错，重试无意义
                try:
                    detail = e.read().decode("utf-8", "replace")[:800]
                except Exception:  # noqa: BLE001
                    detail = ""
                print(f"    [{tag}] HTTP {e.code} 查询被拒：{detail}")
                raise
            STATS["backoff_s"] += wait
            print(f"    [{tag}] HTTP {e.code} 退避 {wait:.0f}s（{i + 1}/{tries}）")
            time.sleep(wait)
            delay = min(delay * 1.8, 120.0)
        except Exception as e:  # noqa: BLE001
            STATS["retry"] += 1
            STATS["backoff_s"] += delay
            print(f"    [{tag}] {type(e).__name__} 退避 {delay:.0f}s（{i + 1}/{tries}）")
            time.sleep(delay)
            delay = min(delay * 1.8, 120.0)
    raise RuntimeError(f"{tag}: 重试 {tries} 次仍失败")


def sparql(query: str, tag: str) -> list[dict]:
    """跑一条 SPARQL，返回 bindings 列表（已缓存）。"""
    data = urllib.parse.urlencode({"query": query, "format": "json"}).encode("utf-8")
    req = urllib.request.Request(SPARQL, data=data, headers=UA, method="POST")
    out = _get(req, "sparql_" + tag, query)
    return out["results"]["bindings"]


def wiki_api(params: dict, tag: str):
    """zh.wikipedia API 调用（已缓存）。"""
    params = {**params, "format": "json"}
    q = urllib.parse.urlencode(params)
    req = urllib.request.Request(WIKI_API + "?" + q, headers={
        "User-Agent": UA["User-Agent"], "Accept-Encoding": "identity"})
    return _get(req, "wiki_" + tag, q)


def http_bytes(url: str, tag: str, accept: str = "*/*") -> bytes:
    """任意 URL 的原始字节抓取（已缓存到 `_cache/`，返回 bytes 存成 .bin.json 包装）。"""
    cf = _key("raw_" + tag, url)
    if cf.exists():
        STATS["cache"] += 1
        import base64
        return base64.b64decode(json.loads(cf.read_text(encoding="utf-8"))["b64"])
    import base64
    req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"],
                                              "Accept": accept,
                                              "Accept-Encoding": "identity"})
    delay = 5.0
    for i in range(6):
        _throttle()
        try:
            STATS["net"] += 1
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read()
            cf.write_text(json.dumps({"b64": base64.b64encode(raw).decode()}), encoding="utf-8")
            return raw
        except urllib.error.HTTPError as e:  # noqa: PERF203
            STATS["retry"] += 1
            wait = min(delay, 120.0)
            if e.code != 429 and e.code < 500:
                raise
            STATS["backoff_s"] += wait
            print(f"    [{tag}] HTTP {e.code} 退避 {wait:.0f}s（{i + 1}/6）")
            time.sleep(wait)
            delay = min(delay * 1.8, 120.0)
    raise RuntimeError(f"{tag}: 下载失败")


def val(b: dict, k: str, default=None):
    v = b.get(k)
    return v["value"] if isinstance(v, dict) else default


def qid(b: dict, k: str):
    v = val(b, k)
    if not v:
        return None
    return v.rsplit("/", 1)[-1]


def year_of(s: str | None):
    """把 Wikidata 时间字面量转成带符号年份（公元前为负）。"""
    if not s:
        return None
    s = s.strip()
    neg = s.startswith("-")
    s = s.lstrip("+-")
    head = s.split("T")[0]
    parts = head.split("-")
    try:
        y = int(parts[0])
    except ValueError:
        return None
    if len(parts) >= 2 and parts[1].isdigit():
        m = int(parts[1])
        if m <= 0:
            m = 1
    return -y if neg else y


def dump(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  写出 {path.name}（{path.stat().st_size:,} B）")
