# -*- coding: utf-8 -*-
"""把本机 DSH / DSH old 的 session 日志（.jsonl.zstd）转成 CPT 用的 Agent 轨迹 JSONL。

本地跑（Windows，需要 zstandard），输出后 scp 到 002：
  python ops/corpus/_build_dsh_agent_logs.py --out .cache/dsh_agent/docs.jsonl --max-chars 90000000
  scp -P 20639 -i D:\\from-laptop\\.ssh\\a800 .cache/dsh_agent/docs.jsonl \\
      root@connect.nma1.seetacloud.com:/root/autodl-tmp/dsh_agent/docs.jsonl

每条文档 = 一个 turn：用户任务 → assistant 思考/工具调用 → 工具观察 → …… → 最终回答。
只保留至少 1 次工具调用且有工具返回的 turn；纯聊天不要。
所有内容过 secrets/隐私脱敏（HF token、API key、私钥、手机号、身份证、邮箱）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import time

import zstandard as zstd

HOME = pathlib.Path.home()
ROOTS = [HOME / ".dsh" / "sessions"]
OLD = pathlib.Path(r"D:\_dsh_old\sessions")

SECRET_PATTERNS = [
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "[HF_TOKEN]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), "[API_KEY]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[GH_TOKEN]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[AWS_KEY]"),
    (re.compile(r"AIza[0-9A-Za-z_-]{30,}"), "[GCP_KEY]"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"), "[SLACK_TOKEN]"),
    (re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token)\b\s*[:=]\s*\S+"),
     r"\1=[REDACTED]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
     "[PRIVATE_KEY]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[PHONE]"),
    (re.compile(r"(?<!\d)\d{6}(?:19|20)\d{2}[01]\d[0-3]\d\d{3}[\dXx](?!\d)"), "[ID_CARD]"),
    (re.compile(r"(?<![\w.])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w.])"), "[EMAIL]"),
]


def redact(text: str) -> str:
    text = text.replace("\ufffd", "")
    for pat, rep in SECRET_PATTERNS:
        text = pat.sub(rep, text)
    return text


def clip(text: str, n: int) -> str:
    text = (text or "").strip()
    if len(text) <= n:
        return text
    return text[:n].rstrip() + "…"


def content_text(content) -> str:
    parts = []
    for c in content or []:
        if isinstance(c, dict) and c.get("type") == "text":
            parts.append(c.get("text") or "")
    return "\n".join(p for p in parts if p)


def load_raw(path: pathlib.Path) -> str:
    d = zstd.ZstdDecompressor()
    with path.open("rb") as fh:
        with d.stream_reader(fh) as r:
            return r.read().decode("utf-8", "replace")


def session_docs(raw: str, src: str, session_id: str, max_steps: int = 6):
    """按 turn 生成轨迹文档。"""
    events = []
    cur = None
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        t = o.get("type")
        data = o.get("data") or {}
        if t == "turn/start":
            cur = {"user": "", "steps": [], "final": "", "n": data.get("turn", 0)}
        elif t == "turn/end":
            if cur is not None:
                events.append(cur)
                cur = None
        elif cur is not None:
            if t == "user/message":
                if not cur["user"]:
                    cur["user"] = content_text(data.get("message", {}).get("content") or data.get("content"))
            elif t == "assistant/message":
                msg = data.get("message") or {}
                content = msg.get("content") or []
                think = " ".join(c.get("text", "") for c in content
                                 if isinstance(c, dict) and c.get("type") == "reasoning")
                calls = [(c.get("id"), c.get("name"), c.get("arguments"))
                         for c in content if isinstance(c, dict) and c.get("type") == "tool-call"]
                texts = content_text(content)
                if calls:
                    cur["steps"].append({"think": think, "calls": calls, "obs": {}})
                elif texts:
                    cur["final"] = texts
            elif t == "tool/result":
                msg = data.get("message") or {}
                cid = data.get("toolCallId") or msg.get("toolCallId")
                obs = content_text(msg.get("content"))
                for step in reversed(cur["steps"]):
                    if cid is not None and any(cid == c[0] for c in step["calls"]):
                        step["obs"][cid] = obs
                        break
    out = []
    for ev in events:
        task = clip(ev["user"], 1200)
        if len(task) < 15:
            continue
        steps = [s for s in ev["steps"] if any(cid in s["obs"] for cid, _, _ in s["calls"])]
        if not steps:
            continue
        steps = steps[:max_steps]
        lines = [f"【任务】{task}"]
        for i, st in enumerate(steps, 1):
            lines.append(f"【第{i}步】")
            if st["think"]:
                lines.append(f"思考：{clip(' '.join(st['think'].split()), 500)}")
            for cid, name, args in st["calls"]:
                obs = st["obs"].get(cid)
                if obs is None:
                    continue
                arg_text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                lines.append("调用：" + json.dumps({"tool": name, "args": json.loads(arg_text) if _is_json(arg_text) else {"raw": clip(arg_text, 800)}}, ensure_ascii=False))
                lines.append(f"【观察】{clip(obs, 800)}")
        if len("\n".join(lines)) > 6200:
            keep = len(lines) - 1
            for i in range(len(lines) - 1, 0, -1):
                if lines[i].startswith("【第"):
                    keep = i
                    break
            if keep > 1:
                lines = lines[:1] + ["…（中间步骤省略）"] + lines[keep:]
        if ev["final"]:
            remain = max(300, 6200 - len("\n".join(lines)))
            lines.append(f"【回答】{clip(ev['final'], min(1200, remain))}")
        doc = redact("\n".join(lines))
        if len(doc) < 120:
            continue
        out.append((doc, ev["n"]))
    return out


def _is_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".cache/dsh_agent/docs.jsonl")
    ap.add_argument("--max-chars", type=int, default=90_000_000)
    ap.add_argument("--per-session", type=int, default=60)
    ap.add_argument("--max-files", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    roots = [r for r in ROOTS + [OLD] if r.exists()]
    files = []
    for root in roots:
        for p in root.rglob("session*.jsonl.zstd"):
            try:
                if p.is_file():
                    files.append((p, "dsh" if root != OLD else "dsh_old"))
            except Exception:
                pass
    files.sort(key=lambda x: x[0].stat().st_size, reverse=True)
    if a.max_files:
        files = files[:a.max_files]
    print(f"session files: {len(files)}")
    seen = set()
    stats = {"files": 0, "sessions": 0, "turns": 0, "docs": 0, "chars": 0,
             "drop_dup": 0, "drop_short": 0, "bytes": 0}
    t0 = time.time()
    with out.open("w", encoding="utf-8") as fh:
        for i, (p, src) in enumerate(files):
            if stats["chars"] >= a.max_chars:
                break
            try:
                raw = load_raw(p)
            except Exception:
                continue
            stats["files"] += 1
            stats["bytes"] += len(raw)
            sid = p.parent.name
            try:
                docs = session_docs(raw, src, sid)
            except Exception:
                continue
            if not docs:
                continue
            stats["sessions"] += 1
            for doc, turn in docs[: a.per_session]:
                stats["turns"] += 1
                if len(doc) < 120:
                    stats["drop_short"] += 1
                    continue
                h = hashlib.blake2b(doc.encode("utf-8"), digest_size=8).hexdigest()
                if h in seen:
                    stats["drop_dup"] += 1
                    continue
                seen.add(h)
                fh.write(json.dumps({"text": doc, "src": src, "session": sid, "turn": turn},
                                    ensure_ascii=False) + "\n")
                stats["docs"] += 1
                stats["chars"] += len(doc)
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(files)} files · docs {stats['docs']} · chars {stats['chars']/1e6:.1f}M · {time.time()-t0:.0f}s", flush=True)
    stats["seconds"] = round(time.time() - t0, 1)
    (out.parent / "manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
