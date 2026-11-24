# -*- coding: utf-8 -*-
"""极简对话服务器 v3（2026-11-22）：盒子上的模型 + 本机 SSH 隧道打开网页就能聊。

v3 新增（按需求）：
  · **换壁纸**：5 套预设（纯 CSS 渐变，不依赖外网图片）+ 支持粘贴自定义图片 URL
  · **毛玻璃**：内容面板 backdrop-filter: blur(16px)，壁纸透出来
  · **保存对话**：按钮把当前会话（含模板/温度/长度等参数）追加写进
    `/root/_chatlog/chat-YYYYMMDD.jsonl`，并按模型分文件，返回路径

开关（沿用 v2）：模板 4 种 / 长度 6 档 / 重复惩罚 4 档 / 温度 5 档

用法（021）：
    setsid nohup python -u ops/serve/mini_chat_server.py --port 8912 \
        --ckpt-dir /root/autodl-tmp/ckpt1p5 > /root/_minichat.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import pathlib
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
LOGDIR = pathlib.Path("/root/_chatlog")
WALLDIR = pathlib.Path("/root/_wallpaper")
_lock = threading.Lock()
_state = {"name": None, "model": None, "tok": None}
CKPT_DIR = "/root/autodl-tmp/ckpt1p5"

TEMPLATES = {
    "qa": ("问：", "\n答："),
    "raw": ("", ""),
    "note": ("", " 续写："),
    "chat": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"),
}


def build(path: pathlib.Path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"] if isinstance(ck, dict) else ck
    if isinstance(m, dict) and "model" in m and isinstance(m["model"], dict):
        m = m["model"]
    meta = (ck.get("meta") or {}) if isinstance(ck, dict) else {}
    cfg = dict(meta.get("arch_cfg") or {})
    for p in ("module._orig_mod.", "module.", "_orig_mod.", "model."):
        if any(str(k).startswith(p) for k in m):
            m = {k[len(p):] if str(k).startswith(p) else k: v for k, v in m.items()}
    m = {str(k): v for k, v in m.items()}
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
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
    return model.eval().cuda()


def get_model(name: str):
    with _lock:
        if _state["name"] == name and _state["model"] is not None:
            return _state["model"], _state["tok"]
        _state["model"] = None
        torch.cuda.empty_cache()
        t0 = time.time()
        _state["model"] = build(pathlib.Path(CKPT_DIR) / name)
        _state["tok"] = Tokenizer.from_file(TOK)
        _state["name"] = name
        print(f"[load] {name} {time.time()-t0:.1f}s", flush=True)
        return _state["model"], _state["tok"]


@torch.no_grad()
def generate(model, tok, prompt: str, n_tokens: int = 256, temp: float = 0.8,
             top_p: float = 0.9, repeat_penalty: float = 1.15,
             no_repeat_ngram: int = 3) -> tuple[str, bool, int]:
    """返回 (文本, 是否遇到 EOS, 实际生成 token 数)。

    为什么要报 EOS：模型"打满长度还没停"和"说完自己停"是两种完全不同的状态——
    前者说明它不知道收尾（或长度设太短），后者才叫会讲话。
    """
    ids = tok.encode(prompt).ids
    out: list[int] = []
    hit_eos = False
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
        if temp <= 0:
            nxt = torch.argmax(lg, dim=-1, keepdim=True)
        else:
            lg = lg / max(1e-6, temp)
            if top_p < 1.0:
                srt, idx = torch.sort(lg, descending=True, dim=-1)
                cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
                drop = cum > top_p
                drop[..., 1:] = drop[..., :-1].clone()
                drop[..., 0] = False
                lg = lg.masked_fill(
                    torch.zeros_like(lg, dtype=torch.bool).scatter(1, idx, drop), float("-inf"))
            nxt = torch.multinomial(torch.softmax(lg, dim=-1), num_samples=1)
        t = int(nxt.item())
        out.append(t)
        x = torch.cat([x, nxt], dim=1)
        if t == EOS:
            hit_eos = True
            break
    return tok.decode(out).strip(), hit_eos, len(out)


PAGE = r"""<!doctype html><meta charset="utf-8"><title>Laniakea-1.5B 对话</title>
<style>
:root{--wp:linear-gradient(135deg,#1b2735 0%,#090a0f 100%)}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif;color:#e8e8ea;
     background:var(--wp);background-size:cover;background-position:center;background-attachment:fixed}
.wrap{max-width:1000px;margin:0 auto;padding:20px 18px 40px}
/* 毛玻璃：面板半透明 + 背景模糊，壁纸会从下面透出来 */
.glass{background:rgba(18,20,26,.55);border:1px solid rgba(255,255,255,.10);border-radius:16px;
       backdrop-filter:blur(16px) saturate(130%);-webkit-backdrop-filter:blur(16px) saturate(130%);
       box-shadow:0 10px 30px rgba(0,0,0,.35);padding:16px}
.head{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px}
h2{margin:0;font-size:18px;font-weight:600;letter-spacing:.5px}
select,textarea,button,input{background:rgba(28,31,39,.75);color:#eee;border:1px solid rgba(255,255,255,.12);
       border-radius:10px;padding:8px;font:inherit;backdrop-filter:blur(4px)}
select{max-width:300px}
textarea{width:100%;height:170px;margin-top:10px;resize:vertical;font-size:19px;line-height:1.7}
button{cursor:pointer;padding:9px 16px;background:rgba(43,108,176,.85);border:none;font-size:15px}
button.ghost{background:rgba(255,255,255,.10)}
button:hover{filter:brightness(1.15)}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:10px}
label{color:#aab3c0;font-size:13px}
.exchange{margin-bottom:6px}
.turn{border-radius:12px;padding:12px 14px;margin-top:12px;font-size:19px;line-height:1.75;
      background:rgba(255,255,255,.055);border:1px solid rgba(255,255,255,.07)}
.turn.q{background:rgba(43,108,176,.16);border-color:rgba(43,108,176,.35)}
.turn .who{font-size:12px;color:#9aa4b2;margin-bottom:4px}
.hint{color:#8b95a3;font-size:12px}
#toast{position:fixed;left:50%;bottom:26px;transform:translateX(-50%);background:rgba(20,22,28,.9);
       border:1px solid rgba(255,255,255,.12);padding:10px 16px;border-radius:10px;font-size:14px;
       opacity:0;pointer-events:none;transition:.25s;backdrop-filter:blur(10px)}
#toast.on{opacity:1}
</style>
<div class="wrap">
<div class="glass">
  <div class="head">
    <h2>Laniakea-1.5B 对话</h2>
    <select id="m"></select>
    <span class="hint" id="s"></span>
    <span style="flex:1"></span>
    <button class="ghost" onclick="nextWall()">🖼 换壁纸</button>
    <button class="ghost" onclick="$('wf').click()">📷 上传壁纸</button>
    <button class="ghost" onclick="saveChat()">💾 保存对话</button>
    <input id="wf" type="file" accept="image/*" style="display:none" onchange="upWall(this)">
  </div>
  <div class="row">
    <label>模板</label><select id="t">
      <option value="qa" selected>问：{题面} 答： ← 对话语境（短、会停）</option>
      <option value="raw">不套（原样）</option>
      <option value="note">{题面} 续写： ← 笔记语境（列表、不刹车）</option>
      <option value="chat">原生 chat（微调时那套）← HF 0.8B 用这个</option>
    </select>
    <label>长度</label><select id="n">
      <option value="64">短 · 64</option><option value="128">中 · 128</option>
      <option value="256" selected>长 · 256</option><option value="384">长文 · 384</option>
      <option value="512">小说 · 512</option><option value="1024">超长 · 1024</option>
    </select>
    <label>重复惩罚</label><select id="r">
      <option value="1.0">关</option><option value="1.15" selected>1.15 轻压</option>
      <option value="1.3">1.3 压短语（伤推理）</option><option value="1.5">1.5 最狠</option>
    </select>
    <label>温度</label><select id="g">
      <option value="0">0 纯贪心</option><option value="0.6">0.6</option>
      <option value="0.8" selected>0.8 推荐</option><option value="1.0">1.0</option><option value="1.2">1.2 更发散</option>
    </select>
  </div>
  <textarea id="q" placeholder="说点什么…（Ctrl+Enter 发送）"></textarea>
  <div class="row"><button onclick="send()">问它</button><span class="hint" id="st"></span></div>
  <div id="log"></div>
</div>
</div>
<div id="toast"></div>
<script>
const $=i=>document.getElementById(i);
const WALLS=[
 'linear-gradient(135deg,#1b2735 0%,#090a0f 100%)',
 'linear-gradient(135deg,#232526 0%,#414345 100%)',
 'linear-gradient(135deg,#0f2027 0%,#203a43 50%,#2c5364 100%)',
 'linear-gradient(135deg,#42275a 0%,#734b6d 100%)',
 'radial-gradient(circle at 30% 20%,#3a1c71,#d76d77,#ffaf7b)',
 'linear-gradient(160deg,#141e30 0%,#243b55 100%)'
];
let wi=0;
function applyWall(){document.documentElement.style.setProperty('--wp',WALLS[wi]);localStorage.setItem('wp',wi)}
function nextWall(){wi=(wi+1)%WALLS.length;applyWall();toast('壁纸 '+ (wi+1) +'/'+WALLS.length)}
try{wi=parseInt(localStorage.getItem('wp')||'0')||0}catch(e){}
//: 如果之前上传过自定义壁纸，优先用它（存在服务器上，换浏览器也在）
(function(){
  const saved=localStorage.getItem('wpUser');
  if(saved){document.documentElement.style.setProperty('--wp',`url('${saved}')`)}
})();
applyWall();
if(localStorage.getItem('wpUser')){document.documentElement.style.setProperty('--wp',`url('${localStorage.getItem('wpUser')}')`)}

async function upWall(input){
  const f=input.files && input.files[0];
  if(!f) return;
  if(f.size > 8*1024*1024){ toast('图片太大（>8MB），换一张吧'); return; }
  toast('上传中…');
  const data = await new Promise(res=>{const r=new FileReader();r.onload=()=>res(r.result);r.readAsDataURL(f)});
  try{
    const r=await fetch('/wallpaper',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({data:data})});
    const d=await r.json();
    if(d.error){ toast('上传失败：'+d.error); return; }
    const url='/wallpaper?t='+Date.now();
    localStorage.setItem('wpUser',url);
    document.documentElement.style.setProperty('--wp',`url('${url}')`);
    toast('壁纸已换成你上传的（已存在服务器上）');
  }catch(e){ toast('上传失败：'+e); }
}

const conv=[];
fetch('/models').then(r=>r.json()).then(ms=>{const s=$('m');ms.forEach(x=>{const o=document.createElement('option');o.value=x;o.text=x;s.appendChild(o)});$('s').textContent='共 '+ms.length+' 个权重'});

function toast(t){const el=$('toast');el.textContent=t;el.classList.add('on');clearTimeout(el._t);el._t=setTimeout(()=>el.classList.remove('on'),2200)}
//: 新的对话放最上面、老的往下沉；每轮内部仍是「你 → 模型」
function newExchange(){
  const ex=document.createElement('div');ex.className='exchange';
  $('log').prepend(ex); window.scrollTo({top:0,behavior:'smooth'}); return ex;
}
function addInto(el,cls,who,text){
  const d=document.createElement('div');d.className='turn '+cls;
  const w=document.createElement('div');w.className='who';w.textContent=who;
  const b=document.createElement('div');b.textContent=text;
  d.appendChild(w);d.appendChild(b);el.appendChild(d);
}
async function send(){
  const q=$('q').value.trim(); if(!q) return;
  const params={model:$('m').value,template:$('t').value,n_tokens:parseInt($('n').value),
                repeat_penalty:parseFloat($('r').value),temp:parseFloat($('g').value)};
  const ex=newExchange();
  addInto(ex,'q','你',q); conv.push({role:'user',text:q,params});
  //: 不清空输入框——对话完提示词留着，方便改一点再问
  $('st').textContent='生成中…';
  const t0=Date.now();
  try{
    const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({model:params.model,q:q,template:params.template,
        n_tokens:params.n_tokens,repeat_penalty:params.repeat_penalty,temp:params.temp})});
    const d=await r.json();
    const ans=d.answer||('['+(d.error||'?')+']');
    addInto(ex,'','模型',ans); conv.push({role:'assistant',text:ans});
    //: 状态行显示：耗时 · token 数 · 温度 · 是否 EOS 收尾
    const eosTxt = d.eos ? '✓ EOS 收尾' : `✗ 打满 ${d.limit} 未 EOS`;
    $('st').className='hint';
    $('st').innerHTML=`${((Date.now()-t0)/1000).toFixed(1)}s · ${d.gen_tokens||d.tokens||0} tok · `
      + `温度 <b>${(d.temp??$('g').value)}</b> · 惩罚 <b>${(d.repeat_penalty??$('r').value)}</b> · `
      + `<span style="color:${d.eos?'#5bd08a':'#e0a03c'}">${eosTxt}</span>`;
    conv[conv.length-1].meta={temp:d.temp,repeat_penalty:d.repeat_penalty,eos:d.eos,
                              gen_tokens:d.gen_tokens,limit:d.limit};
  }catch(e){ addInto(ex,'','错误',String(e)); $('st').textContent='失败'; }
}
async function saveChat(){
  if(!conv.length){ toast('还没有对话'); return; }
  try{
    const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({model:$('m').value,turns:conv,wallpaper:wi})});
    const d=await r.json();
    toast(d.error? ('保存失败：'+d.error) : ('已保存 → '+d.path));
  }catch(e){ toast('保存失败：'+e); }
}
$('q').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey))send()});
</script>"""


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/models":
            self._json(sorted(p.name for p in pathlib.Path(CKPT_DIR).glob("*.pt")))
            return
        if self.path.startswith("/wallpaper"):
            #: 用户上传的壁纸（存服务器，换浏览器/刷新都在）
            f = WALLDIR / "wall.img"
            if not f.is_file():
                self.send_response(404)
                self.end_headers()
                return
            b = f.read_bytes()
            ctype = "image/png" if b[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)
            return
        b = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) or b"{}"
        if self.path == "/wallpaper":
            #: 收 data URL（data:image/png;base64,...），落盘成 /root/_wallpaper/wall.img
            try:
                import base64
                req = json.loads(raw)
                data = str(req.get("data") or "")
                if "," not in data:
                    raise ValueError("不是 data URL")
                head, b64 = data.split(",", 1)
                b = base64.b64decode(b64)
                if len(b) > 12 * 1024 * 1024:
                    raise ValueError("图片太大")
                WALLDIR.mkdir(parents=True, exist_ok=True)
                (WALLDIR / "wall.img").write_bytes(b)
                self._json({"ok": True, "bytes": len(b), "kind": head[:30]})
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
            return
        if self.path == "/save":
            try:
                req = json.loads(raw)
                LOGDIR.mkdir(parents=True, exist_ok=True)
                day = time.strftime("%Y%m%d")
                model = str(req.get("model") or "unknown").replace("/", "_").replace(".pt", "")
                path = LOGDIR / f"chat-{day}-{model}.jsonl"
                rec = {"ts": time.strftime("%F %T"), "model": req.get("model"),
                       "wallpaper": req.get("wallpaper"), "turns": req.get("turns") or []}
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._json({"path": str(path), "bytes": path.stat().st_size})
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
            return
        if self.path != "/chat":
            self.send_response(404)
            self.end_headers()
            return
        try:
            req = json.loads(raw)
            name = str(req.get("model") or "")
            q = str(req.get("q") or "")
            pre, suf = TEMPLATES.get(str(req.get("template") or "qa"), TEMPLATES["qa"])
            prompt = pre + q + suf
            model, tok = get_model(name)
            t0 = time.time()
            with _lock:
                ans, hit_eos, n_out = generate(
                    model, tok, prompt, n_tokens=int(req.get("n_tokens") or 256),
                    temp=float(req.get("temp", 0.8)),
                    repeat_penalty=float(req.get("repeat_penalty", 1.15)))
            self._json({"answer": ans, "prompt": prompt,
                        "temp": float(req.get("temp", 0.8)),
                        "repeat_penalty": float(req.get("repeat_penalty", 1.15)),
                        "limit": int(req.get("n_tokens") or 256),
                        "eos": hit_eos, "gen_tokens": n_out,
                        "stopped_by": "eos" if hit_eos else "limit",
                        "seconds": round(time.time() - t0, 1),
                        "tokens": len(tok.encode(ans).ids)})
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8912)
    ap.add_argument("--ckpt-dir", default="/root/autodl-tmp/ckpt1p5")
    a = ap.parse_args()
    CKPT_DIR = a.ckpt_dir
    print(f"serving http://0.0.0.0:{a.port}  ckpt-dir={CKPT_DIR}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()
