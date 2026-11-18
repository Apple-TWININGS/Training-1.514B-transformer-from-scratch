# -*- coding: utf-8 -*-
"""OpenAI 兼容适配器：把 deepseek-web（或任何 OpenAI 客户端）接到本机模型页

背景：`C:\\鲸鱼\\deepseek-web` 是自带 server 的聊天前端，用 `DEEPSEEK_BASE_URL`
      指向 OpenAI 兼容接口（`/chat/completions`、`/models`）。我们的
      `ops/chat/webchat.py` 用的是自己的 NDJSON 流（`/chat/stream`）。
      与其改前端，不如加一层薄适配：OpenAI 进 → NDJSON 出。

映射：
  POST /v1/chat/completions  → 取最后一条 user 消息当题面，history 作为多轮
  GET  /v1/models            → 列出 webchat 里的臂
  GET  /health               → 适配器自检

用法：
  python ops/serve/openai_adapter.py --port 8768 --upstream http://127.0.0.1:8766
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "http://127.0.0.1:8766"
MAX_TOKENS = 160
SINGLE_TURN = True     #: 只用最后一条用户消息，不带上文（演示要"单句问话"）
BUFFER = True          #: 先攒完整答案再一次性推给前端（视觉上不是流式）
DEFAULT_MODEL = "sft_v4_1p5b"
MODELS: list[str] = [DEFAULT_MODEL]


def _split(host_url: str) -> tuple[str, int]:
    u = urllib.parse.urlparse(host_url)
    return u.hostname or "127.0.0.1", u.port or 80


def _upstream_chat(prompt: str, model: str, history: list[dict], n: int):
    """向 webchat 的 /chat/stream 发请求，逐块返回 (delta 文本) 迭代器。"""
    host, port = _split(UPSTREAM)
    body = json.dumps({"prompt": prompt, "model": model, "n": n, "history": history},
                      ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=900)
    conn.request("POST", "/chat/stream", body=body,
                 headers={"Content-Type": "application/json; charset=utf-8"})
    resp = conn.getresponse()
    if resp.status != 200:
        detail = resp.read()[:400].decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"上游 {resp.status}: {detail}")
    buf = b""
    while True:
        chunk = resp.read(2048)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if not line.strip():
                continue
            try:
                ev = json.loads(line.decode("utf-8"))
            except Exception:  # noqa: BLE001
                continue
            t = ev.get("t")
            if t == "d":
                yield ev.get("v") or ""
            elif t == "end":
                conn.close()
                return
            elif t == "err":
                conn.close()
                raise RuntimeError(str(ev.get("error"))[:300])
    conn.close()


def _messages_to_prompt(messages: list[dict]) -> tuple[str, list[dict]]:
    """把 OpenAI messages 拆成「最后一条 user」+「前面轮次」。"""
    hist = []
    last = ""
    for m in messages:
        role = str(m.get("role") or "")
        content = m.get("content")
        if isinstance(content, list):        # 多段内容取文本段
            content = "".join(str(c.get("text") or "") for c in content if isinstance(c, dict))
        content = str(content or "").strip()
        if not content:
            continue
        if role == "assistant":
            hist.append({"role": "assistant", "text": content})
        elif role == "user":
            if last:
                hist.append({"role": "user", "text": last})
            last = content
        #: system 消息忽略：本机模型没有 system 槽位，硬塞会污染 问/答 格式
    return last, hist


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):      # 安静一点
        pass

    def _json(self, code: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/v1/models"):
            self._json(200, {"object": "list", "data": [
                {"id": m, "object": "model", "owned_by": "self-trained"} for m in MODELS]})
            return
        if self.path.startswith("/health"):
            self._json(200, {"ok": True, "upstream": UPSTREAM, "models": MODELS})
            return
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.startswith("/v1/chat/completions"):
            self._json(404, {"error": {"message": "not found"}})
            return
        try:
            ln = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            self._json(400, {"error": {"message": f"bad json: {e}"}})
            return

        model = str(req.get("model") or DEFAULT_MODEL)
        if model not in MODELS and not model.startswith("sft_"):
            model = DEFAULT_MODEL
        n = int(req.get("max_tokens") or MAX_TOKENS)
        #: 前端会发 8192/32768（那是给云端大模型的），本机 CPU 只有 ~3 tok/s，
        #: 必须压到 MAX_TOKENS，否则一句话要等几分钟
        n = max(8, min(MAX_TOKENS, n))
        prompt, hist = _messages_to_prompt(req.get("messages") or [])
        if SINGLE_TURN:
            hist = []      #: 单句问答：上下文一律丢掉
        if not prompt:
            self._json(400, {"error": {"message": "no user message"}})
            return
        stream = bool(req.get("stream"))

        if not stream:
            try:
                text = "".join(_upstream_chat(prompt, model, hist, n))
            except Exception as e:  # noqa: BLE001
                self._json(500, {"error": {"message": str(e)[:300]}})
                return
            self._json(200, {
                "id": "chatcmpl-local", "object": "chat.completion", "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(text),
                          "total_tokens": len(prompt) + len(text)},
            })
            return

        #: SSE 流
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.close_connection = True

        def send(obj) -> None:
            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()

        def chunk(delta: str, finish=None) -> dict:
            return {"id": "chatcmpl-local", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": ({"content": delta} if delta else {}),
                                 "finish_reason": finish}]}

        try:
            send(chunk(""))
            if BUFFER:
                full = "".join(_upstream_chat(prompt, model, hist, n))
                if full:
                    send(chunk(full))           #: 一次性给完整答案（不是流式）
            else:
                for piece in _upstream_chat(prompt, model, hist, n):
                    if piece:
                        send(chunk(piece))
            send(chunk("", "stop"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except Exception as e:  # noqa: BLE001
            try:
                send({"error": {"message": str(e)[:300]}})
            except Exception:  # noqa: BLE001
                pass


def main() -> int:
    global UPSTREAM, MODELS, DEFAULT_MODEL, MAX_TOKENS, SINGLE_TURN, BUFFER
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--upstream", default=UPSTREAM)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--single-turn", dest="single_turn", action="store_true", default=True,
                    help="只回答最后一条用户消息（默认开）")
    ap.add_argument("--multi-turn", dest="single_turn", action="store_false",
                    help="保留多轮上下文")
    ap.add_argument("--stream", dest="buffer", action="store_false", default=True,
                    help="逐字流式（默认关，一次性返回）")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                    help="单次生成长度上限（本机 CPU 3 tok/s，128 约 45 秒）")
    a = ap.parse_args()
    UPSTREAM = a.upstream.rstrip("/")
    DEFAULT_MODEL = a.model
    MAX_TOKENS = a.max_tokens
    SINGLE_TURN = a.single_turn
    BUFFER = a.buffer
    MODELS = [a.model]
    #: 顺手从上游拉一下臂列表（失败就用单个默认臂）
    try:
        host, port = _split(UPSTREAM)
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("GET", "/v1/models")
        r = conn.getresponse()
        if r.status == 200:
            data = json.loads(r.read().decode())
            ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
            if ids:
                MODELS = ids
        conn.close()
    except Exception:  # noqa: BLE001
        pass
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"OpenAI 适配器：http://127.0.0.1:{a.port}/v1 → {UPSTREAM} · 模型 {MODELS[:3]}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
