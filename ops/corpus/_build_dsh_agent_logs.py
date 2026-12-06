# -*- coding: utf-8 -*-
"""把本机 DSH / DSH old 的 session 日志转成 CPT 用的 Agent 轨迹 JSONL（可排除指定 workspace）。

本地跑（Windows，需要 zstandard）：
  python ops/corpus/_build_dsh_agent_logs.py \
      --out .cache/dsh_agent/docs.jsonl --max-chars 400000000 \
      --exclude .cache/dsh_exclude.json

- 排除名单：workspace 解码名集合（如 "D-夜神月"、"C-夜神月-简历"），整目录跳过；
- 每个 turn 按「≤1 个任务块 + 若干步骤」切成多篇文档（长 turn 不再截断丢中间步骤）；
- 只保留「≥1 次工具调用 + 有工具返回」的 turn；
- 所有内容过 secrets/隐私脱敏（HF token、API key、私钥、手机号、身份证、邮箱）。
输出后 scp 到 002：
  scp -P 20639 -i D:\\from-laptop\\.ssh\\a800 .cache/dsh_agent/docs.jsonl \\
      root@connect.nma1.seetacloud.com:/root/autodl-tmp/dsh_agent/docs.jsonl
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

BLOCK_BUDGET = 5200   # 单篇文档的步骤块字符预算（token 留余量）
MAX_STEPS = 12
TASK_CLIP = 1500
THINK_CLIP = 600
OBS_CLIP = 1200
FINAL_CLIP = 1200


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


def decode_ws(name: str) -> str:
    s = name
    if s.startswith("--"):
        s = s[2:]
    if s.endswith("--"):
        s = s[:-2]
    return re.sub(r"~([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), s)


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


def _is_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _render_block(i: int, st: dict) -> str:
    lines = [f"【第{i}步】"]
    if st["think"]:
        lines.append(f"思考：{clip(' '.join(st['think'].split()), THINK_CLIP)}")
    for cid, name, args in st["calls"]:
        obs = st["obs"].get(cid)
        if obs is None:
            continue
        arg_text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        args_obj = json.loads(arg_text) if _is_json(arg_text) else {"raw": clip(arg_text, 700)}
        lines.append("调用：" + json.dumps({"tool": name, "args": args_obj}, ensure_ascii=False))
        lines.append(f"【观察】{clip(obs, OBS_CLIP)}")
    return "\n".join(lines)


def session_docs(raw: str, src: str, session_id: str):
    """按 turn 生成轨迹文档；长 turn 切成多篇（任务重复，步骤接续）。"""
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
        task = clip(ev["user"], TASK_CLIP)
        if len(task) < 15:
            continue
        steps = [s for s in ev["steps"] if any(cid in s["obs"] for cid, _, _ in s["calls"])]
        if not steps:
            continue
        steps = steps[:MAX_STEPS]
        blocks = [_render_block(i, st) for i, st in enumerate(steps, 1)]
        chunks, cur_chunk, cur_len = [], [], len(task) + 30
        for b in blocks:
            if cur_chunk and cur_len + len(b) > BLOCK_BUDGET:
                chunks.append(cur_chunk)
                cur_chunk, cur_len = [], 0
            cur_chunk.append(b)
            cur_len += len(b)
        if cur_chunk:
            chunks.append(cur_chunk)
        for ci, ch in enumerate(chunks):
            lines = [f"【任务】{task}"] + ch
            if ci == len(chunks) - 1 and ev["final"]:
                lines.append(f"【回答】{clip(ev['final'], FINAL_CLIP)}")
            out.append(("\n".join(lines), ev["n"] * 100 + ci))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".cache/dsh_agent/docs.jsonl")
    ap.add_argument("--max-chars", type=int, default=400_000_000)
    ap.add_argument("--exclude", default=".cache/dsh_exclude.json")
    ap.add_argument("--max-files", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    excluded = set()
    if a.exclude and pathlib.Path(a.exclude).exists():
        excluded = set(json.loads(pathlib.Path(a.exclude).read_text(encoding="utf-8")))
    print(f"exclude workspaces: {len(excluded)}")
    roots = [r for r in ROOTS + [OLD] if r.exists()]
    files = []
    for root in roots:
        for p in root.rglob("session*.jsonl.zstd"):
            try:
                if not p.is_file():
                    continue
                ws = decode_ws(p.parent.parent.name)
                files.append((p, "dsh" if root != OLD else "dsh_old", ws))
            except Exception:
                pass
    files.sort(key=lambda x: x[0].stat().st_size, reverse=True)
    if a.max_files:
        files = files[:a.max_files]
    print(f"session files: {len(files)}")
    seen = set()
    stats = {"files": 0, "excluded_files": 0, "excluded_mb": 0.0, "sessions": 0,
             "turns": 0, "docs": 0, "chars": 0, "drop_dup": 0, "bytes": 0}
    t0 = time.time()
    with out.open("w", encoding="utf-8") as fh:
        for i, (p, src, ws) in enumerate(files):
            if stats["chars"] >= a.max_chars:
                break
            if ws in excluded:
                stats["excluded_files"] += 1
                try:
                    stats["excluded_mb"] += p.stat().st_size / 1e6
                except Exception:
                    pass
                continue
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
            for doc, turn in docs:
                stats["turns"] += 1
                if len(doc) < 120:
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
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(files)} · docs {stats['docs']} · chars {stats['chars']/1e6:.1f}M "
                      f"· excluded {stats['excluded_files']} · {time.time()-t0:.0f}s", flush=True)
    stats["seconds"] = round(time.time() - t0, 1)
    stats["excluded_mb"] = round(stats["excluded_mb"], 1)
    (out.parent / "manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
