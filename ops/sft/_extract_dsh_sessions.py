#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Excerpt real tool-calling traces from DeepSeek Harness (DSH) session logs.

Reads ~/.dsh/sessions/<workspace>/<session>/session.v4.jsonl.zstd, reconstructs
per-turn tool-call sequences, maps the harness tools onto the compact tool
vocabulary used by the agent probes (run_shell / read_file / write_file /
edit_file / list_dir / search_web), applies strict redaction, and emits
gated-style rows: {"prompt","answer","tag":"dsh_agent_excerpt"}.

Sanitisation: local user name, SSH key paths, IPs, seetacloud/autodl hosts,
API tokens / bearer tokens / password assignments are replaced; any row that
still trips the forbidden-pattern check is dropped.
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import re
import sys

import zstandard

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / ".cache/new_expert_work/dsh_agent_excerpt.jsonl"
SESSIONS = pathlib.Path(os.environ.get("DSH_SESSIONS_DIR", str(pathlib.Path.home() / ".dsh" / "sessions")))
CAP = int(os.environ.get("DSH_EXCERPT_CAP", "8000"))
R = random.Random(20261228)

TOOLS = ("可用工具：run_shell(cmd) 运行命令；read_file(path) 读取文件；write_file(path, content) 写入文件；"
         "edit_file(path, old, new) 修改文件；list_dir(path) 列出目录/文件；search_web(query) 联网搜索。")

FORBID = re.compile(
    r"(?i)(key_filename|\.ssh\b|ssh-rsa|OPENSSH|seetacloud|autodl|夜神月|sk-[A-Za-z0-9]{10}|ghp_|hf_[A-Za-z0-9]{10}|Bearer\s+[A-Za-z0-9])")


def san(s, limit=400):
    s = str(s or "")
    s = s.replace("夜神月GSK", "user")
    s = re.sub(r"[A-Za-z]:[\\/][^\s\"'<>]*?\.ssh[^\s\"'<>]*", "<key>", s)
    s = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<ip>", s)
    s = re.sub(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:seetacloud|autodl)\.com\b", "<host>", s)
    s = re.sub(r"(?i)(sk-|ghp_|hf_|xoxb-)[A-Za-z0-9_\-]{8,}", "<token>", s)
    s = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}", r"\1<token>", s)
    s = re.sub(r"(?i)(password|passwd|pwd|secret|api[_-]?key|token)\s*[=:]\s*\S+", r"\1=<redacted>", s)
    s = re.sub(r"\s+", " ", s).strip()
    if limit and len(s) > limit:
        s = s[:limit] + "…"
    return s


def canon(name, arguments):
    try:
        a = json.loads(arguments or "{}")
    except Exception:
        a = {}
    if not isinstance(a, dict):
        a = {}
    if name in ("pwsh", "ops_bash"):
        return "run_shell", {"cmd": san(a.get("command") or a.get("cmd") or "", 160)}
    if name == "read":
        return "read_file", {"path": san(a.get("file_path") or a.get("path") or "", 120)}
    if name == "write":
        return "write_file", {"path": san(a.get("file_path") or a.get("path") or "", 120),
                              "content": san(a.get("content", ""), 80)}
    if name == "edit":
        return "edit_file", {"path": san(a.get("file_path") or "", 120),
                             "old": san(a.get("old_string", ""), 60), "new": san(a.get("new_string", ""), 60)}
    if name == "glob":
        return "list_dir", {"path": san(a.get("pattern") or "", 100)}
    if name == "web_search":
        q = a.get("query")
        if not q and a.get("queries"):
            q = " ".join(str(x) for x in a.get("queries", [])[:2])
        return "search_web", {"query": san(q or "", 100)}
    return None, None


def text_of(content):
    if isinstance(content, str):
        return content
    out = []
    if isinstance(content, list):
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                out.append(str(b.get("text", "")))
    return "".join(out)


def extract_session(path):
    try:
        raw = zstandard.ZstdDecompressor().stream_reader(open(path, "rb")).read()
    except Exception:
        return []
    events = []
    for l in raw.decode("utf-8", "replace").splitlines():
        if not l.strip():
            continue
        try:
            events.append(json.loads(l))
        except Exception:
            pass
    turns = []
    cur = None
    for o in events:
        t = o.get("type")
        d = o.get("data") or {}
        if t == "turn/start":
            cur = {"user": "", "items": [], "results": {}, "last_text": ""}
            turns.append(cur)
        elif cur is None:
            continue
        elif t == "user/message":
            cur["user"] = (cur["user"] + "\n" + text_of(d.get("content"))).strip()
        elif t == "assistant/message":
            msg = d.get("message") or {}
            content = msg.get("content") or []
            for b in content:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool-call":
                    cname, cargs = canon(b.get("name", ""), b.get("arguments", "{}"))
                    if cname:
                        cur["items"].append((cname, cargs, b.get("id", "")))
                elif b.get("type") == "text":
                    cur["last_text"] = text_of([b])
        elif t == "tool/result":
            msg = d.get("message") or {}
            cid = msg.get("toolCallId") or (msg.get("source") or {}).get("callId") or ""
            if cid:
                cur["results"][cid] = text_of(msg.get("content"))
    rows = []
    for tr in turns:
        user = san(tr["user"], 260)
        items = tr["items"]
        if not user or not items:
            continue
        lines = []

        def hist():
            return "\n".join(lines[-6:])
        for j, (cname, cargs, cid) in enumerate(items):
            ans = json.dumps({"tool": cname, "args": cargs}, ensure_ascii=False)
            if j == 0:
                prompt = (TOOLS + "\n用户请求：" + user + "\n只输出一个 JSON 调用，形如 {\"tool\": \"函数名\", \"args\": {...}}；不要解释。")
            else:
                prompt = (TOOLS + "\n用户请求：" + user + "\n已完成：\n" + hist() + "\n下一步？")
            if not FORBID.search(prompt) and not FORBID.search(ans):
                rows.append({"prompt": prompt, "answer": ans, "tag": "dsh_agent_excerpt"})
            res = san(tr["results"].get(cid, ""), 60)
            lines.append(f"{len(lines) + 1}) {cname}({json.dumps(cargs, ensure_ascii=False)[:90]}) → {res or 'ok'}")
        if tr["last_text"] and lines:
            final = san(tr["last_text"], 240)
            prompt = (TOOLS + "\n用户请求：" + user + "\n已完成：\n" + hist() + "\n给出最终答复（自然语言，不要 JSON）。")
            if not FORBID.search(prompt) and not FORBID.search(final):
                rows.append({"prompt": prompt, "answer": final, "tag": "dsh_agent_excerpt"})
    if len(rows) > 28:
        # keep the earliest 14 (tool selection + early steps) and sample the rest
        head, rest = rows[:14], rows[14:]
        R.shuffle(rest)
        rows = head + rest[:14]
    return rows


def main() -> int:
    files = sorted(SESSIONS.glob("*/*/session.v4.jsonl.zstd"))
    print(f"[dsh] session files: {len(files)}", flush=True)
    all_rows = []
    per_session = []
    for i, p in enumerate(files):
        r = extract_session(p)
        all_rows += r
        per_session.append(len(r))
        if (i + 1) % 100 == 0:
            print(f"[dsh] {i + 1}/{len(files)} sessions, rows={len(all_rows)}", flush=True)
    R.shuffle(all_rows)
    rows = all_rows[:CAP]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[dsh] candidate rows={len(all_rows)} kept={len(rows)} sessions_with_rows={sum(1 for n in per_session if n)} -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
