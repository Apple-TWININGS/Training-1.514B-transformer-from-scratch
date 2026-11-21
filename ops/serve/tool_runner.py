# -*- coding: utf-8 -*-
"""工具执行器（2026-11-21）：calc / doc / search 三个工具 + 缓存 + 失败降级

模型只负责“说要调什么”，真正执行在宿主：
    {"tool": "calc", "expr": "30*4000/8"}
    {"tool": "doc",  "q": "合同管理制度 审批权限"}
    {"tool": "search", "q": "2026 年印尼镍矿出口政策"}

search 需要环境变量（任选其一）：
    SEARCH_API_KEY + SEARCH_PROVIDER=bocha|serper|bing
未配置时 search 自动降级到本地 doc 检索，不会报错。
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import time
import urllib.parse
import urllib.request

CACHE = pathlib.Path(os.environ.get("TOOL_CACHE", r"C:\my_projects\Training-a-transformer-from-scratch\.cache\tool"))
CACHE.mkdir(parents=True, exist_ok=True)
TTL = 6 * 3600


# ---------------- calc ----------------
def calc(expr: str) -> dict:
    e = str(expr or "").replace("×", "*").replace("÷", "/").replace(",", "")
    if not re.fullmatch(r"[0-9.+\-*/() ]{3,80}", e):
        return {"ok": False, "error": "表达式不合法"}
    try:
        v = eval(e, {"__builtins__": {}}, {})  # noqa: S307
    except Exception as ex:
        return {"ok": False, "error": str(ex)[:80]}
    return {"ok": True, "expr": e, "value": f"{v:.6g}"}


# ---------------- doc（本地 RAG） ----------------
def doc(q: str, k: int = 5) -> dict:
    import sys
    repo = str(pathlib.Path(__file__).resolve().parents[2])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    try:
        from ops.rag.search import search  # noqa: PLC0415
        hits = search(q, k, pathlib.Path(repo) / "ops/rag/index.json.gz")
        return {"ok": True, "hits": [{"doc": h.get("doc"), "text": str(h.get("text"))[:200]}
                                     for h in hits]}
    except Exception as ex:
        return {"ok": False, "error": f"本地检索失败: {ex}"[:120]}


# ---------------- search（外部，可降级） ----------------
def _cache_path(key: str) -> pathlib.Path:
    import hashlib
    return CACHE / (hashlib.sha1(key.encode()).hexdigest() + ".json")


def search_web(q: str, k: int = 5) -> dict:
    key = os.environ.get("SEARCH_API_KEY", "")
    prov = os.environ.get("SEARCH_PROVIDER", "bocha").lower()
    cp = _cache_path(f"{prov}:{q}")
    if cp.exists() and time.time() - cp.stat().st_mtime < TTL:
        return json.loads(cp.read_text(encoding="utf-8"))
    if not key:
        r = doc(q, k)
        r["degraded"] = "no_search_key → 本地检索"
        return r
    try:
        if prov == "bocha":
            req = urllib.request.Request(
                "https://api.bochaai.com/v1/web-search",
                data=json.dumps({"query": q, "count": k, "summary": True}).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as f:
                d = json.loads(f.read())
            items = (d.get("data") or {}).get("webPages", {}).get("value") or []
            out = {"ok": True, "provider": prov,
                   "hits": [{"title": i.get("name"), "url": i.get("url"),
                             "text": (i.get("summary") or i.get("snippet") or "")[:300]} for i in items[:k]]}
        else:
            raise RuntimeError(f"未实现的 provider: {prov}")
        cp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return out
    except Exception as ex:
        r = doc(q, k)
        r["degraded"] = f"{prov} 失败({type(ex).__name__}) → 本地检索"
        return r


TOOLS = {"calc": lambda a: calc(a.get("expr") or a.get("q") or ""),
         "doc": lambda a: doc(a.get("q") or a.get("expr") or ""),
         "search": lambda a: search_web(a.get("q") or a.get("expr") or "")}


def extract_call(text: str) -> dict | None:
    """从模型输出里抽 {"tool":..., ...}；容忍前后有废话与 ```json 代码块。"""
    m = re.search(r"\{[^{}]*\"tool\"[^{}]*\}", str(text or ""), re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    return obj if obj.get("tool") in TOOLS else None


def execute(call: dict) -> dict:
    fn = TOOLS.get(str(call.get("tool")))
    if not fn:
        return {"ok": False, "error": "未知工具"}
    return fn(call)


def format_result(call: dict, res: dict) -> str:
    tool = call.get("tool")
    if not res.get("ok"):
        return f"（工具 {tool} 执行失败：{res.get('error')}）"
    if tool == "calc":
        return f"（计算结果：{res['expr']} = {res['value']}）"
    hits = res.get("hits") or []
    body = "\n".join(f"- {h.get('doc') or h.get('title')}: {h.get('text')}" for h in hits[:5])
    tag = "本地检索" if res.get("degraded") else tool
    return f"（{tag}结果：\n{body}\n）"
