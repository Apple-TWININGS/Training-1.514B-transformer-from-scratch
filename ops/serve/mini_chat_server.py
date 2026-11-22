# -*- coding: utf-8 -*-
"""极简对话服务器（2026-11-22）：在盒子上跑，本机用 SSH 隧道打开网页就能跟模型说话。

为什么单独写：`ops/chat/webchat.py` 依赖本机权重目录结构；这个只认 `--ckpt-dir` 里的 *.pt。
用法（021）：
    python ops/serve/mini_chat_server.py --port 8899 --ckpt-dir /root/autodl-tmp/ckpt1p5
本机：
    ssh -L 8899:127.0.0.1:8899 -p 13597 root@connect.nma1.seetacloud.com
    浏览器打开 http://127.0.0.1:8899
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from tokenizers import Tokenizer

REPO = pathlib.Path("/root/repo")
sys.path.insert(0, str(REPO))
from research.pretrain500 import GPT500  # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
_lock = threading.Lock()
_state = {"name": None, "model": None, "tok": None}


def build(path: pathlib.Path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"] if isinstance(ck, dict) else ck
    meta = (ck.get("meta") or {}) if isinstance(ck, dict) else {}
    cfg = dict(meta.get("arch_cfg") or {})
    pref = ("module._orig_mod.", "module.", "_orig_mod.")
    m = {str(k): v for k, v in m.items()}
    for p in pref:
        if any(k.startswith(p) for k in m):
            m = {k[len(p):] if k.startswith(p) else k: v for k, v in m.items()}
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    qn = m.get("blocks.0.attn.q_norm.weight")
    head_dim = int(qn.shape[0]) if qn is not None else 0
    n_head = int(cfg.get("heads") or (wq.shape[0] // head_dim if head_dim else wq.shape[0] // 64))
    n_kv = int(cfg.get("kv_heads") or max(1, round(n_head * wk.shape[0] / wq.shape[0])))
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    wpe = m.get("wpe.weight")
    model = GPT500(vocab=int(m["tok_emb.weight"].shape[0]), d=int(m["tok_emb.weight"].shape[1]),
                   n_layer=layers, n_head=n_head, n_kv=n_kv, hidden=int(hidden),
                   max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=bool(cfg.get("tie", False)))
    sd = {k: v.float() for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda()


def get_model(name: str):
    with _lock:
        if _state["name"] == name and _state["model"] is not None:
            return _state["model"], _state["tok"]
        for key in ("model",):
            _state[key] = None
        torch.cuda.empty_cache()
        p = pathlib.Path(CKPT_DIR) / name
        _state["model"] = build(p)
        _state["tok"] = Tokenizer.from_file(TOK)
        _state["name"] = name
        return _state["model"], _state["tok"]


@torch.no_grad()
def generate(model, tok, prompt: str, n_tokens=256, temp=0.7, top_p=0.9,
             repeat_penalty=1.15, no_repeat_ngram=3) -> str:
    ids = tok.encode(prompt).ids
    out: list[int] = []
    x = torch.tensor([ids], device="cuda")
    past = None
    for _ in range(n_tokens):
        step = x[:, -1:] if past is not None else x[:, -1024:]
        logits, past = model(step, past, use_cache=True)
        lg = logits[:, -1, :].float()
        if repeat_penalty > 1.0 and out:
            t = torch.tensor(sorted(set(out)), device=lg.device)
            vals = lg[0, t]
            lg[0, t] = torch.where(vals > 0, vals / repeat_penalty, vals * repeat_penalty)
        if no_repeat_ngram > 0:
            n = no_repeat_ngram
            cur = ids + out
            if len(cur) >= n:
                tail = tuple(cur[-(n - 1):])
                for i in range(len(cur) - n + 1):
                    if tuple(cur[i:i + n - 1]) == tail:
                        lg[0, cur[i + n - 1]] = float("-inf")
        lg = lg / max(1e-6, temp)
        if top_p < 1.0:
            srt, idx = torch.sort(lg, descending=True, dim=-1)
            cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
            drop = cum > top_p
            drop[..., 1:] = drop[..., :-1].clone()
            drop[..., 0] = False
            lg = lg.masked_fill(torch.zeros_like(lg, dtype=torch.bool).scatter(1, idx, drop), float("-inf"))
        nxt = torch.multinomial(torch.softmax(lg, dim=-1), num_samples=1)
        t = int(nxt.item())
        out.append(t)
        x = torch.cat([x, nxt], dim=1)
        if t == EOS:
            break
    return tok.decode(out).strip()


PAGE = """<!doctype html><meta charset="utf-8"><title>1.5B 对话</title>
<style>body{background:#111;color:#ddd;font:15px/1.6 system-ui;margin:0;padding:20px}
.wrap{max-width:900px;margin:0 auto}select,textarea,button{background:#1c1c1c;color:#eee;border:1px solid #333;border-radius:8px;padding:8px;font:inherit}
textarea{width:100%;height:90px}button{cursor:pointer;padding:10px 18px}#out{white-space:pre-wrap;background:#181818;border:1px solid #2a2a2a;border-radius:10px;padding:14px;margin-top:14px;min-height:120px}
.hint{color:#777;font-size:13px}</style>
<div class=wrap><h2>1.5B 对话（盒子上的模型）</h2>
<select id=m></select> <span class=hint id=s></span>
<textarea id=q placeholder="说点什么…"></textarea>
<div style="margin-top:8px"><button onclick="send()">发送</button> <span class=hint>温度 0.7 · top_p 0.9 · 硬禁 3-gram · 最长 256 token</span></div>
<div id=out></div></div>
<script>
let models=[];
fetch('/models').then(r=>r.json()).then(ms=>{models=ms;const s=document.getElementById('m');ms.forEach(x=>{const o=document.createElement('option');o.value=x;o.text=x;s.appendChild(o)});document.getElementById('s').textContent='共 '+ms.length+' 个权重'});
async function send(){const q=document.getElementById('q').value.trim();if(!q)return;const out=document.getElementById('out');out.textContent='生成中…';
const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:document.getElementById('m').value,q})});
const d=await r.json();out.textContent=(d.answer||d.error||'')+'\\n\\n— '+(d.seconds||0).toFixed(1)+'s '+(d.tokens||0)+' tok';}
document.getElementById('q').addEventListener('keydown',e=>{if(e.key==='Enter'&&e.ctrlKey)send()});
</script>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):  # noqa: D401, ANN002
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            b = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/models":
            files = sorted(p.name for p in pathlib.Path(CKPT_DIR).glob("*.pt"))
            self._json(files)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path != "/chat":
            self.send_response(404)
            self.end_headers()
            return
        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
            model_name = req.get("model") or ""
            q = str(req.get("q") or "")
            t0 = time.time()
            model, tok = get_model(model_name)
            ans = generate(model, tok, f"问：{q}\n答：")
            self._json({"answer": ans, "seconds": time.time() - t0, "tokens": len(tok.encode(ans).ids)})
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--ckpt-dir", default="/root/autodl-tmp/ckpt1p5")
    a = ap.parse_args()
    CKPT_DIR = a.ckpt_dir
    print(f"serving http://0.0.0.0:{a.port}  ckpt-dir={CKPT_DIR}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()
