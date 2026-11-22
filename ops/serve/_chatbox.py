# -*- coding: utf-8 -*-
"""021 上的聊天小站：一个下拉框选 checkpoint，一条输入框说话，直接看它怎么回。

为什么自己写：机器上只有 SSH 端口对外，所以走「远程起服务 + 本地 SSH 隧道」。
只用标准库 + torch，不装任何新依赖；显存只留 1 个模型（切换时先释放）。

用法（021）：
    nohup python -u ops/serve/_chatbox.py --port 8899 > /root/_chatbox.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from tokenizers import Tokenizer

import sys

ROOT = pathlib.Path("/root/repo")
sys.path.insert(0, str(ROOT))
from research.pretrain500 import GPT500  # noqa: E402

TOKP = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
DIRS = [pathlib.Path("/root/autodl-tmp/ckpt1p5")]
LOCK = threading.Lock()
STATE: dict = {"name": None, "model": None, "tok": None}


def ckpts() -> list[str]:
    out = []
    for d in DIRS:
        if d.is_dir():
            out += sorted(p.name for p in d.glob("*.pt"))
    return out


def build(path: pathlib.Path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    if isinstance(m, dict) and "model" in m and isinstance(m["model"], dict):
        m = m["model"]
    meta = (ck.get("meta") or {}) if isinstance(ck, dict) else {}
    cfg = dict(meta.get("arch_cfg") or {})
    m = {str(k): v for k, v in m.items()}
    for p in ("module._orig_mod.", "module.", "_orig_mod.", "model."):
        if any(k.startswith(p) for k in m):
            m = {k[len(p):] if k.startswith(p) else k: v for k, v in m.items()}
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    if layers == 0:
        raise RuntimeError(f"无法识别结构：{list(m)[:6]}")
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    qn = m.get("blocks.0.attn.q_norm.weight")
    hd = int(qn.shape[0]) if qn is not None else 64
    nh = int(cfg.get("heads") or (wq.shape[0] // hd))
    nkv = int(cfg.get("kv_heads") or max(1, round(nh * wk.shape[0] / wq.shape[0])))
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    wpe = m.get("wpe.weight")
    model = GPT500(vocab=int(m["tok_emb.weight"].shape[0]), d=int(m["tok_emb.weight"].shape[1]),
                   n_layer=layers, n_head=nh, n_kv=nkv, hidden=int(hidden),
                   max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=bool(cfg.get("tie", True)))
    model.load_state_dict({k: v.float() for k, v in m.items() if torch.is_tensor(v)}, strict=False)
    return model.eval()


def ensure(name: str):
    if STATE["name"] == name:
        return STATE["model"], STATE["tok"]
    if STATE["model"] is not None:
        STATE["model"] = None
        torch.cuda.empty_cache()
    path = next((d / name for d in DIRS if (d / name).is_file()), None)
    if path is None:
        raise RuntimeError(f"没有 {name}")
    t0 = time.time()
    model = build(path).to("cuda")
    tok = Tokenizer.from_file(TOKP)
    print(f"[load] {name} · {time.time()-t0:.1f}s", flush=True)
    STATE.update({"name": name, "model": model, "tok": tok})
    return model, tok


@torch.no_grad()
def gen(model, tok, prompt: str, ntok: int = 200, temp: float = 0.0,
        top_p: float = 0.9, rp: float = 1.15, ban: int = 3) -> str:
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], device="cuda")
    out: list[int] = []
    for _ in range(ntok):
        logits = model(x[:, -ban * 8:])[:, -1, :].float()[0]
        if rp != 1.0 and out:
            for t in set(out[-48:]):
                logits[t] /= rp
        if temp <= 0:
            nxt = int(torch.argmax(logits))
        else:
            logits = logits / temp
            v, idx = torch.sort(logits, descending=True)
            probs = torch.softmax(v, dim=-1)
            cut = int(torch.searchsorted(torch.cumsum(probs, 0), top_p).item()) + 1
            keep = idx[:max(1, cut)]
            p = torch.softmax(logits[keep], dim=-1)
            nxt = int(keep[torch.multinomial(p, 1)])
        out.append(nxt)
        if nxt == 1:
            break
        x = torch.cat([x, torch.tensor([[nxt]], device="cuda")], dim=1)
        if x.size(1) > 3800:
            x = x[:, -2000:]
    return tok.decode(out).strip()


PAGE = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>跟盒子说话 · 021</title>
<style>
body{font-family:system-ui,-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;max-width:860px;margin:0 auto;padding:16px;background:#0f1115;color:#e6e6e6}
h1{font-size:18px;margin:0 0 12px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
select,textarea,button,input{background:#1a1d24;color:#e6e6e6;border:1px solid #2c313c;border-radius:8px;padding:8px;font-size:14px}
textarea{width:100%;min-height:78px;resize:vertical}
button{background:#2b6cb0;border:none;cursor:pointer;padding:9px 16px}
button:disabled{opacity:.5;cursor:default}
.turn{border-left:3px solid #2b6cb0;padding:6px 10px;margin:10px 0;white-space:pre-wrap;line-height:1.55}
.turn.me{border-color:#3f8f5f}
.meta{color:#8b93a1;font-size:12px;margin-bottom:2px}
.hint{color:#8b93a1;font-size:12px}
label{font-size:13px;color:#9aa4b2}
</style></head><body>
<h1>跟 021 上的模型说话</h1>
<div class="row">
  <label>模型</label><select id="ck"></select>
  <label>模板</label><select id="tp">
    <option value="qa">问：… 答：</option>
    <option value="raw">原样输入</option>
  </select>
  <label>温度</label><input id="temp" type="number" value="0.7" step="0.1" min="0" max="1.5" style="width:70px">
  <label>长度</label><input id="ntok" type="number" value="180" step="20" min="20" max="600" style="width:76px">
</div>
<textarea id="q" placeholder="在这里说一句话，Ctrl+Enter 发送"></textarea>
<div class="row"><button id="send">发送</button><span class="hint" id="st"></span></div>
<div id="log"></div>
<script>
const $=id=>document.getElementById(id);
fetch('/api/models').then(r=>r.json()).then(d=>{
  $('ck').innerHTML=d.models.map(m=>`<option>${m}</option>`).join('');
});
const log=$('log');
function add(cls,who,text){const d=document.createElement('div');d.className='turn '+cls;
  d.innerHTML=`<div class="meta">${who}</div>`+text.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));log.appendChild(d);d.scrollIntoView({block:'end'});return d;}
async function send(){
  const q=$('q').value.trim(); if(!q) return;
  add('me','你',q); $('q').value=''; $('send').disabled=true; $('st').textContent='生成中…';
  const t0=Date.now();
  try{
    const r=await fetch('/api/chat',{method:'POST',headers:{'content-type':'application/json'},
      body:JSON.stringify({ckpt:$('ck').value,prompt:q,template:$('tp').value,
        temp:parseFloat($('temp').value),ntok:parseInt($('ntok').value)})});
    const d=await r.json();
    add('','模型', d.answer || ('[错误] '+(d.error||'?')));
    $('st').textContent=`${((Date.now()-t0)/1000).toFixed(1)}s`;
  }catch(e){ add('','错误',String(e)); $('st').textContent='失败'; }
  $('send').disabled=false;
}
$('send').onclick=send;
$('q').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)) send();});
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *a):  # 安静点
        pass

    def do_GET(self):
        if self.path.startswith("/api/models"):
            self._send(200, json.dumps({"models": ckpts()}).encode(), "application/json")
        else:
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._send(400, b'{"error":"bad json"}', "application/json")
        out = {"answer": "", "error": ""}
        try:
            with LOCK:
                model, tok = ensure(req["ckpt"])
                q = str(req["prompt"])
                if req.get("template", "qa") == "qa":
                    q = "问：" + q + "\n答："
                t0 = time.time()
                out["answer"] = gen(model, tok, q, ntok=int(req.get("ntok", 180)),
                                    temp=float(req.get("temp", 0.0)))
                out["secs"] = round(time.time() - t0, 1)
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        self._send(200, json.dumps(out, ensure_ascii=False).encode(), "application/json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8899)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), H)
    print(f"[chatbox] http://0.0.0.0:{a.port} · {len(ckpts())} 个 ckpt", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
