"""Tiny cached HTTP helper for the corpus-source feasibility probe (2026-10-29).

Rules encoded here (see task brief):
  * every response cached on disk, so reruns never hit the network
  * a minimum interval between requests to the same host (>= 2s for wiki/wikidata)
  * exponential backoff on 429 / 5xx / timeouts, max 5 attempts
  * a real User-Agent (Wikimedia requires one)
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache")
os.makedirs(CACHE, exist_ok=True)

UA = ("corpus-feasibility-probe/1.0 "
      "(research; contact: local-only script) python-urllib/3.14")

_last_hit: dict[str, float] = {}


def _key(url: str) -> str:
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    tail = urllib.parse.urlparse(url).path.rsplit("/", 1)[-1][:40] or "root"
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in tail)
    return f"{safe}.{h}"


def _cache_path(url: str, ext: str) -> str:
    return os.path.join(CACHE, _key(url) + ext)


def _throttle(host: str, min_interval: float) -> None:
    if min_interval <= 0:
        return
    last = _last_hit.get(host, 0.0)
    wait = min_interval - (time.monotonic() - last)
    if wait > 0:
        time.sleep(wait)
    _last_hit[host] = time.monotonic()


def fetch(url: str, *, min_interval: float = 0.0, timeout: float = 60.0,
          tries: int = 5, binary: bool = False, headers: dict | None = None):
    """GET url with disk cache + backoff. Returns bytes (binary) or str."""
    ext = ".bin" if binary else ".txt"
    path = _cache_path(url, ext)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as fh:
            data = fh.read()
        return data if binary else data.decode("utf-8", "replace")

    host = urllib.parse.urlparse(url).netloc
    hdrs = {"User-Agent": UA, "Accept-Encoding": "gzip"}
    if headers:
        hdrs.update(headers)

    delay = 3.0
    last_err = None
    for attempt in range(1, tries + 1):
        _throttle(host, min_interval)
        req = urllib.request.Request(url, headers=hdrs, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    import gzip
                    raw = gzip.decompress(raw)
            with open(path, "wb") as fh:
                fh.write(raw)
            return raw if binary else raw.decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504):
                retry_after = exc.headers.get("Retry-After")
                sleep = float(retry_after) if retry_after else delay
                print(f"  [retry {attempt}/{tries}] HTTP {exc.code} {host} sleep {sleep:.1f}s")
                time.sleep(sleep)
                delay = min(delay * 2, 60)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            print(f"  [retry {attempt}/{tries}] {type(exc).__name__} {host} sleep {delay:.1f}s")
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"GET failed after {tries} tries: {url} ({last_err})")


def fetch_json(url: str, *, min_interval: float = 0.0, **kw):
    return json.loads(fetch(url, min_interval=min_interval, **kw))


def head(url: str, *, min_interval: float = 2.0, timeout: float = 45.0):
    """HEAD request; returns dict(status, length, extra headers). Cached."""
    path = _cache_path(url, ".head.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    host = urllib.parse.urlparse(url).netloc
    for attempt in range(1, 4):
        _throttle(host, min_interval)
        req = urllib.request.Request(url, headers={"User-Agent": UA}, method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = {
                    "status": resp.status,
                    "length": resp.headers.get("Content-Length"),
                    "type": resp.headers.get("Content-Type"),
                    "last_modified": resp.headers.get("Last-Modified"),
                    "accept_ranges": resp.headers.get("Accept-Ranges"),
                }
            break
        except urllib.error.HTTPError as exc:
            if attempt == 3:
                out = {"status": exc.code, "error": str(exc)}
            else:
                time.sleep(3 * attempt)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == 3:
                out = {"status": None, "error": str(exc)}
            else:
                time.sleep(3 * attempt)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    return out


def save(name: str, obj) -> str:
    path = os.path.join(CACHE, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    return path
