# -*- coding: utf-8 -*-
"""在 021(A800) 上把 Qwen2-7B-Instruct 起成 OpenAI 兼容服务（2026-11-18）

用途：给本地演示页做「合同审查/复杂问答」的后端。数据只走 021 ↔ 本机隧道，不出内网。

启动（021）：
  HF_HOME=/root/autodl-tmp/hf setsid nohup /root/miniconda3/bin/python -u /root/serve_qwen7b.py \
      --model /root/autodl-tmp/models/Qwen2-7B-Instruct --port 8770 > /root/_qwen7b.log 2>&1 &

本地隧道：
  ssh -N -L 8770:127.0.0.1:8770 -p 13597 root@connect.nma1.seetacloud.com
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = None
TOK = None
LOCK = threading.Lock()


def load(path: str) -> None:
    global MODEL, TOK
    print(f"[load] {path}", flush=True)
    t0 = time.time()
    TOK = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    MODEL = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()
    print(f"[load] 完成 {time.time()-t0:.1f}s · 显存 {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)


def gen(messages, max_new=512, temperature=0.0):
    text = TOK.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = TOK(text, return_tensors="pt").to(MODEL.device)
    with torch.inference_mode():
        out = MODEL.generate(**ids, max_new_tokens=max_new, do_sample=temperature > 0,
                             temperature=max(temperature, 1e-5), top_p=0.9,
                             pad_token_id=TOK.eos_token_id)
    return TOK.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/health"):
            self._json(200, {"ok": True, "model": "Qwen2-7B-Instruct",
                             "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if not self.path.startswith("/v1/chat/completions"):
            self._json(404, {"error": "not found"})
            return
        ln = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(ln).decode())
        msgs = req.get("messages") or []
        n = int(req.get("max_tokens") or 512)
        temp = float(req.get("temperature") or 0.0)
        t0 = time.time()
        with LOCK:
            try:
                txt = gen(msgs, max_new=min(2048, max(16, n)), temperature=temp)
            except Exception as ex:  # noqa: BLE001
                self._json(500, {"error": f"{type(ex).__name__}: {ex}"})
                return
        dt = time.time() - t0
        self._json(200, {"id": "chatcmpl-qwen7b", "object": "chat.completion",
                         "model": "Qwen2-7B-Instruct",
                         "choices": [{"index": 0, "finish_reason": "stop",
                                      "message": {"role": "assistant", "content": txt}}],
                         "usage": {"seconds": round(dt, 2)}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2-7B-Instruct")
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    load(a.model)
    print(f"[serve] http://0.0.0.0:{a.port}/v1/chat/completions", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()
