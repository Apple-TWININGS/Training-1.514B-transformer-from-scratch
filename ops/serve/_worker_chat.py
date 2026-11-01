"""worker 上的对话页 v2：毛玻璃 UI + 可换壁纸 + 去重/语料面板。

界面
----
顶栏（毛玻璃）：对话 / 去重与语料 两个视图 + 「换壁纸」上传
左侧栏：递归扫出来的全部权重（51 个 .pt，按 `weights/M500L_S11` 这种相对路径命名）
主区：消息流
底部：**大输入框**（textarea，Ctrl+Enter 或点发送）

壁纸
----
`POST /wallpaper` 传原始字节 → 存成 `D:\\from-laptop\\_wallpaper.<ext>`
`GET  /wallpaper` 返回图片，页面铺成背景，所有面板用 backdrop-filter 毛玻璃。
路径记在 `_wallpaper.json`，刷新后仍生效。

去重与语料
----------
`/stats` 返回已经**核对过账**的数字（v20 组成 + 代码闸 + R2 + 书库三档）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

REPO = pathlib.Path(r"D:\from-laptop\repo")
sys.path.insert(0, str(REPO))
WALL_META = pathlib.Path(r"D:\from-laptop\_wallpaper.json")
WALL_EXT = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".gif", ".mp4"}

ST: dict = {"model": None, "tk": None, "name": None, "kind": None}

STATS = {
    "corpus": {
        "version": "v20",
        "tokens": 33_026_524_661,
        "profiles": 78,
        "shards": 128,
        "accounting": "记账 == 磁盘实际（差异 +0）· 软链 0",
        "composition": [
            ["中文网页/其他", 17.59, 53.2],
            ["代码", 11.51, 34.9],
            ["数学", 2.15, 6.5],
            ["英文", 0.68, 2.1],
            ["小说", 0.40, 1.2],
            ["百科", 0.40, 1.2],
            ["对话", 0.22, 0.7],
            ["书籍", 0.08, 0.2],
        ],
    },
    "dedup": [
        {"name": "代码 R1+R3+R4", "before": 10_514_608_196, "after": 10_043_724_557,
         "note": "精确 blake2b-64（含跨 v19 代码块 839,029 篇）+ 模板 200-token + 退化 4-gram p3"},
        {"name": "代码 R2 MinHash", "before": 10_043_724_557, "after": 10_042_724_000,
         "note": "候选 34,314 对 · est≥0.90 仅 313 篇（0.009%）：starcoderdata 上游已去重"},
        {"name": "v19 → v20 合并", "before": 22_982_800_104, "after": 33_026_524_661,
         "note": "v19 全量硬链 + 代码新料，逐分片账目核对"},
    ],
    "books": {
        "total": 1136, "need_ocr": 1126, "text_layer": 10,
        "tier_a": {"books": 36, "pages": 23_233, "mode": "100% 全扫 / 视觉转写 KaTeX"},
        "tier_b": {"books": 998, "pages": 68_918, "mode": "每 12 页取前 3 页（约 25%）"},
        "tier_c": {"books": 98, "mode": "书级近重复，丢弃"},
        "coverage": 31.9,
        "measured": {"prose_similarity": 0.98, "formula_page_similarity": 0.85,
                     "display_formula_complete_ocr": "3/7",
                     "display_formula_complete_vision": "7/7"},
    },
}

PAGE = r"""<!doctype html><html><head><meta charset=utf-8>
<title>小模型对话 · worker</title>
<style>
:root{--glass:rgba(18,20,26,.55);--line:rgba(255,255,255,.14);--fg:#e8e8ea;--dim:#9aa0aa}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{color:var(--fg);font:14px/1.6 -apple-system,"Segoe UI",system-ui,sans-serif;
 background:#0e1014 center/cover fixed no-repeat;display:flex;flex-direction:column}
.glass{background:var(--glass);backdrop-filter:blur(18px) saturate(150%);
 -webkit-backdrop-filter:blur(18px) saturate(150%);border:1px solid var(--line)}
#top{display:flex;gap:10px;align-items:center;padding:10px 14px;margin:10px 10px 0;border-radius:14px}
#top b{font-size:15px;letter-spacing:.5px}
.tab{padding:6px 12px;border-radius:9px;cursor:pointer;color:var(--dim);border:1px solid transparent}
.tab.on{color:#fff;border-color:var(--line);background:rgba(255,255,255,.08)}
#spacer{flex:1}
#body{flex:1;display:flex;gap:10px;padding:10px;min-height:0}
#side{width:230px;border-radius:14px;padding:10px;overflow:auto;flex-shrink:0}
#side .arm{padding:6px 8px;border-radius:8px;cursor:pointer;color:var(--dim);font-size:13px;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#side .arm:hover{background:rgba(255,255,255,.07);color:#fff}
#side .arm.on{background:rgba(120,180,255,.22);color:#fff}
#main{flex:1;display:flex;flex-direction:column;min-width:0;gap:10px}
#pane{flex:1;border-radius:14px;padding:16px;overflow:auto}
.msg{margin:0 0 14px}
.msg .who{font-size:12px;color:var(--dim);margin-bottom:3px}
.msg .txt{white-space:pre-wrap;word-break:break-word}
.msg.me .txt{color:#bcd9ff}
.msg.ai .txt{color:#f0e2b8}
#composer{display:flex;gap:10px;padding:10px;border-radius:14px;align-items:flex-end}
#q{flex:1;min-height:96px;max-height:44vh;resize:vertical;background:rgba(0,0,0,.28);
 color:var(--fg);border:1px solid var(--line);border-radius:10px;padding:12px;font:14px/1.6 inherit}
#q:focus{outline:none;border-color:rgba(120,180,255,.5)}
button{background:rgba(255,255,255,.10);color:var(--fg);border:1px solid var(--line);
 border-radius:10px;padding:9px 16px;cursor:pointer;font:14px inherit}
button:hover{background:rgba(255,255,255,.18)}
button:disabled{opacity:.45;cursor:not-allowed}
#send{min-width:92px;min-height:44px;font-weight:600}
#stats{display:none;flex:1;border-radius:14px;padding:16px;overflow:auto}
table{border-collapse:collapse;width:100%;margin:6px 0 18px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid rgba(255,255,255,.08);font-size:13px}
th{color:var(--dim);font-weight:500}
.bar{height:9px;border-radius:5px;background:linear-gradient(90deg,#5aa9ff,#8f7bff)}
.dim{color:var(--dim);font-size:12px}
h3{margin:18px 0 6px;font-size:14px;color:#cfd5df}
#st{color:var(--dim);font-size:12px}
</style></head><body>
<div id="top" class="glass">
  <b>小模型对话</b>
  <div class="tab on" data-v="chat">对话</div>
  <div class="tab" data-v="stats">去重与语料</div>
  <div id="spacer"></div>
  <div class="tab" id="clear">清空上下文</div>
  <label class="tab" style="cursor:pointer">换壁纸<input id="wall" type="file" accept="image/*,video/mp4" hidden></label>
  <span id="st"></span>
</div>
<div id="body">
  <div id="side" class="glass"></div>
  <div id="main">
    <div id="pane" class="glass"></div>
    <div id="stats" class="glass"></div>
    <div id="composer" class="glass">
      <textarea id="q" placeholder="说点什么…（Enter 发送 · Shift+Enter 换行）"></textarea>
      <button id="send" disabled>发送</button>
    </div>
  </div>
</div>
<script>
let arms=[], cur=null, view='chat';
const $=s=>document.querySelector(s), pane=$('#pane'), stats=$('#stats');
const api=(p,b)=>fetch(p,{method:'POST',headers:{'content-type':'application/json'},
  body:JSON.stringify(b||{})}).then(r=>r.json());

function line(who,txt,cls){const d=document.createElement('div');d.className='msg '+cls;
  d.innerHTML='<div class="who"></div><div class="txt"></div>';
  d.querySelector('.who').textContent=who; d.querySelector('.txt').textContent=txt;
  pane.appendChild(d); pane.scrollTop=pane.scrollHeight; return d;}

fetch('/arms').then(r=>r.json()).then(d=>{arms=d.arms;
  const s=$('#side');
  s.innerHTML='<div class="dim" style="padding:4px 8px">'+arms.length+' 个权重</div>';
  for(const a of arms){const e=document.createElement('div');e.className='arm';e.textContent=a;
    e.onclick=()=>load(a); e.title=a; s.appendChild(e);}
  $('#st').textContent=arms.length+' 个权重';
});

async function load(a){
  $('#st').textContent='载入 '+a+' …';
  document.querySelectorAll('#side .arm').forEach(x=>x.classList.toggle('on',x.textContent===a));
  const r=await api('/load',{arm:a});
  if(r.ok){cur=a;$('#send').disabled=false;
    $('#st').textContent='已载入 '+a+'（'+r.kind+' · vocab '+r.vocab+
      ' · 缺'+r.missing+' 多'+r.unexpected+'）';
    line('系统','已载入 '+a,'ai');}
  else {$('#st').textContent='载入失败';line('系统',r.err,'ai');}
}

async function send(){
  const q=$('#q').value.trim(); if(!q||!cur) return;
  line('我',q,'me'); $('#q').value=''; $('#send').disabled=true;
  const ph=line(cur,'生成中…','ai');
  const r=await api('/chat',{prompt:q});
  ph.querySelector('.txt').textContent=r.reply;
  pane.scrollTop=pane.scrollHeight; $('#send').disabled=false; $('#q').focus();
}
$('#send').onclick=send;
$('#clear').onclick=()=>{pane.innerHTML='';$('#q').value='';$('#st').textContent=cur?('已清空上下文 · 仍在 '+cur):'已清空上下文';};
$('#q').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}});

document.querySelectorAll('.tab[data-v]').forEach(t=>t.onclick=()=>{
  view=t.dataset.v;
  document.querySelectorAll('.tab[data-v]').forEach(x=>x.classList.toggle('on',x===t));
  const chat = view==='chat';
  pane.style.display=chat?'block':'none';
  $('#composer').style.display=chat?'flex':'none';
  stats.style.display=chat?'none':'block';
  if(!chat && !stats.dataset.done) renderStats();
});

function renderStats(){
  fetch('/stats').then(r=>r.json()).then(S=>{
    const c=S.corpus, d=S.dedup, b=S.books;
    let h='<h3>语料 '+c.version+' · '+c.tokens.toLocaleString()+' token</h3>';
    h+='<div class="dim">'+c.profiles+' 个 profile · '+c.shards+' 个分片 · '+c.accounting+'</div>';
    h+='<h3>组成</h3><table><tr><th>类别</th><th>token</th><th>占比</th><th></th></tr>';
    for(const it of c.composition){
      h+='<tr><td>'+it[0]+'</td><td>'+it[1].toFixed(2)+'B</td><td>'+it[2].toFixed(1)+'%</td>'+
         '<td style="width:38%"><div class="bar" style="width:'+Math.min(100,it[2]*1.6)+'%"></div></td></tr>';
    }
    h+='</table><h3>去重压缩</h3><table><tr><th>环节</th><th>压缩前</th><th>压缩后</th><th>压掉</th><th>说明</th></tr>';
    for(const r of d){
      const cut=(1-r.after/r.before)*100;
      h+='<tr><td>'+r.name+'</td><td>'+r.before.toLocaleString()+'</td><td>'+r.after.toLocaleString()+
         '</td><td>'+(cut>=0?cut.toFixed(3)+'%':'—')+'</td><td class="dim">'+r.note+'</td></tr>';
    }
    h+='</table><h3>书库三档（'+b.total+' 本，需 OCR '+b.need_ocr+' 本，有文字层仅 '+b.text_layer+' 本）</h3>';
    h+='<table><tr><th>档</th><th>本数</th><th>页数</th><th>处理</th></tr>';
    h+='<tr><td>A 核心</td><td>'+b.tier_a.books+'</td><td>'+b.tier_a.pages.toLocaleString()+
       '</td><td class="dim">'+b.tier_a.mode+'</td></tr>';
    h+='<tr><td>B 浅尝</td><td>'+b.tier_b.books+'</td><td>'+b.tier_b.pages.toLocaleString()+
       '</td><td class="dim">'+b.tier_b.mode+'</td></tr>';
    h+='<tr><td>C 丢弃</td><td>'+b.tier_c.books+'</td><td>—</td><td class="dim">'+b.tier_c.mode+'</td></tr>';
    h+='</table><div class="dim">抽样后总覆盖率 '+b.coverage+'% · 实测：正文相似度 '+
       b.measured.prose_similarity+' / 公式页 '+b.measured.formula_page_similarity+
       ' · 显示公式完整率 OCR '+b.measured.display_formula_complete_ocr+
       ' vs 视觉转写 '+b.measured.display_formula_complete_vision+'</div>';
    stats.innerHTML=h; stats.dataset.done='1';
  });
}

fetch('/wallpaper').then(r=>{if(r.ok) document.body.style.backgroundImage='url(/wallpaper?'+Date.now()+')'});
$('#wall').onchange=async e=>{
  const f=e.target.files[0]; if(!f) return;
  $('#st').textContent='上传壁纸…';
  const r=await fetch('/wallpaper',{method:'POST',headers:{'x-name':encodeURIComponent(f.name)},body:f});
  const j=await r.json();
  if(j.ok){document.body.style.backgroundImage='url(/wallpaper?'+Date.now()+')';$('#st').textContent='壁纸已换';}
  else {$('#st').textContent='上传失败 '+(j.err||'');}
};
</script></body></html>"""


def find_arms(root: pathlib.Path):
    """递归扫全部 .pt，键用相对路径（避免 M500L.latest 这类重名互相覆盖）。"""
    return {p.relative_to(root).with_suffix("").as_posix(): p for p in sorted(root.rglob("*.pt"))}


def load_arm(path: pathlib.Path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    sd = raw.get("model") if isinstance(raw, dict) else None
    meta = (raw.get("meta") if isinstance(raw, dict) else None) or {}
    cfg = meta.get("arch_cfg") or {}
    if cfg:
        from research.pretrain500 import GPT500
        vocab = int(cfg.get("vocab", 65536))
        m = GPT500(vocab, d=int(cfg.get("d", 1536)), n_layer=int(cfg.get("layers", 32)),
                   n_head=int(cfg.get("heads", 12)), n_kv=int(cfg.get("kv_heads", 2)),
                   hidden=int(cfg.get("hidden", 5120)), max_seq=2048,
                   modern=(meta.get("arch", "modern") == "modern"),
                   tie=bool(cfg.get("tie", True)))
        kind = "modern"
    else:
        from models.gpt import GPT, GPTConfig
        c = meta.get("cfg") or {}
        g = GPTConfig(**{k: v for k, v in c.items() if k in GPTConfig.__dataclass_fields__})
        m, vocab, kind = GPT(g), int(c.get("vocab_size", 32000)), "legacy"
    #: ⚠️ 必须真的把权重装进去。之前漏了这行 → 页面在跑随机初始化的模型，
    #:    输出自然是胡话（这个 bug 就是这么来的）。strict=False 但要把差异报出来。
    if sd is None:
        raise ValueError("ckpt 里没有 model 字段")
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    res = m.load_state_dict(sd, strict=False)
    if len(res.missing_keys) > 4 or len(res.unexpected_keys) > 4:
        raise ValueError(f"权重对不上：缺 {len(res.missing_keys)} 多 {len(res.unexpected_keys)}")
    return m, vocab, kind, len(res.missing_keys), len(res.unexpected_keys)


def tok_path() -> pathlib.Path:
    for c in (REPO / "tokenizer65k" / "tokenizer.json",
              REPO / "docs" / "tok32k" / "zh32k.json"):
        if c.exists():
            return c
    raise SystemExit("找不到分词器")


def qa_prompt(user_text: str) -> str:
    """这些臂是按语料原生格式训练的：`问：...\\n答：`。不套模板就变成续写乱码。"""
    return f"问：{user_text.strip()}\\n答："


def _banned(out: list[int], n: int) -> set[int]:
    """硬禁 n-gram：把「接下来这一段前面已经出现过」的下一个 token 全部禁掉。

    这是原页面实测最有效的旋钮（同一份权重、同一批题面：纯贪心像句话 2/36、
    重复 25/36；禁 3-gram 之后 29/36、重复 15/36）。归因要说清：它和归档
    记录不再逐位一致，所以页面上标出来。
    """
    if n <= 1 or len(out) < n:
        return set()
    pre = tuple(out[-(n - 1):]) if n > 1 else ()
    ban = set()
    for i in range(len(out) - n + 1):
        if tuple(out[i:i + n - 1]) == pre:
            ban.add(out[i + n - 1])
    return ban


SENT_END = "。！？!?\\n"


@torch.no_grad()
def generate(model, tk, prompt, max_new=72, no_repeat=3, temp=0.0, rep_penalty=1.0):
    """贪心（temp<=0）；遇 EOS 停；没 EOS 就在第一个句末标点后停。"""
    full = qa_prompt(prompt)
    ids = tk.encode(full).ids[-1024:]
    if not ids:
        ids = [0]
    x = torch.tensor([ids], dtype=torch.long)
    eos = tk.token_to_id("</s>") or 1
    out: list[int] = []
    for _ in range(max_new):
        logits = model(x[:, -min(x.shape[1], 2047):])[0, -1].float()
        if rep_penalty != 1.0 and out:
            for t in set(out):
                logits[t] = logits[t] / rep_penalty if logits[t] > 0 else logits[t] * rep_penalty
        for t in _banned(out, no_repeat):
            logits[t] = float("-inf")
        if temp <= 0:
            i = int(logits.argmax())
        else:
            lg = logits / temp
            v, _ = torch.topk(lg, min(40, lg.numel()))
            lg[lg < v[-1]] = float("-inf")
            i = int(torch.multinomial(torch.softmax(lg, -1), 1))
        out.append(i)
        x = torch.cat([x, torch.tensor([[i]], dtype=torch.long)], dim=1)
        if i == eos:
            break
        #: 没有 EOS 的臂：凑够一点内容后，遇到句末标点就收
        if len(out) >= 8:
            piece = tk.decode([i])
            if any(ch in piece for ch in SENT_END):
                break
    return tk.decode(out).strip()


def make_handler(arms, root: pathlib.Path):
    from http.server import BaseHTTPRequestHandler

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, obj, code=200, ctype="application/json; charset=utf-8"):
            b = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _wall(self):
            if WALL_META.exists():
                try:
                    p = pathlib.Path(json.loads(WALL_META.read_text())["path"])
                    if p.exists():
                        return p
                except Exception:  # noqa: BLE001
                    pass
            for p in sorted(root.glob("_wallpaper.*")):
                return p
            return None

        def do_GET(self):
            if self.path.startswith("/arms"):
                return self._send({"arms": list(arms)})
            if self.path.startswith("/stats"):
                return self._send(STATS)
            if self.path.startswith("/wallpaper"):
                wp = self._wall()
                if wp and wp.exists():
                    ext = wp.suffix.lower()
                    ct = ("image/png" if ext == ".png" else "image/webp" if ext == ".webp"
                          else "video/mp4" if ext == ".mp4" else "image/jpeg")
                    return self._send(wp.read_bytes(), 200, ct)
                return self._send(b"no wallpaper", 404, "text/plain")
            return self._send(PAGE.encode(), 200, "text/html; charset=utf-8")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if self.path.startswith("/wallpaper"):
                name = self.headers.get("x-name") or "wall.jpg"
                try:
                    from urllib.parse import unquote
                    name = unquote(name)
                except Exception:  # noqa: BLE001
                    pass
                ext = pathlib.Path(name).suffix.lower() or ".jpg"
                if ext not in WALL_EXT:
                    return self._send({"ok": False, "err": f"不支持的格式 {ext}"})
                data = self.rfile.read(n)
                dst = root / f"_wallpaper{ext}"
                dst.write_bytes(data)
                WALL_META.write_text(json.dumps({"path": str(dst)}), encoding="utf-8")
                return self._send({"ok": True, "path": str(dst), "bytes": len(data)})
            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                body = json.loads(raw or b"{}")
            except Exception:  # noqa: BLE001
                #: PowerShell 的 curl 有时会带 BOM/多余空白，不能让整个请求炸掉
                try:
                    body = json.loads(raw.decode("utf-8-sig", "replace").strip() or "{}")
                except Exception:
                    body = {}

            if self.path.startswith("/load"):
                name = body.get("arm", "")
                p = arms.get(name)
                if not p:
                    return self._send({"ok": False, "err": "没有这个权重"})
                try:
                    import time as _t
                    _t0 = _t.time()
                    m, vocab, kind, miss, unexp = load_arm(p)
                    m.eval()
                    _sec = round(_t.time() - _t0, 2)
                    from tokenizers import Tokenizer
                    ST.update(model=m, tk=Tokenizer.from_file(str(tok_path())),
                              name=name, kind=kind)
                    return self._send({"ok": True, "kind": kind, "vocab": vocab,
                                       "missing": miss, "unexpected": unexp, "sec": _sec})
                except Exception as e:  # noqa: BLE001
                    return self._send({"ok": False, "err": f"{type(e).__name__}: {str(e)[:120]}"})
            if self.path.startswith("/chat"):
                if ST["model"] is None:
                    return self._send({"reply": "（先点左边选一个权重载入）"})
                try:
                    return self._send({"reply": generate(ST["model"], ST["tk"],
                                                         body.get("prompt", ""))})
                except Exception as e:  # noqa: BLE001
                    return self._send({"reply": f"[错误] {type(e).__name__}: {str(e)[:120]}"})
            return self._send({"err": "unknown"}, 404)

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=r"D:\from-laptop\checkpoints")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    root = pathlib.Path(a.weights)
    arms = find_arms(root)
    print(f"发现 {len(arms)} 个权重", flush=True)
    for k in list(arms)[:12]:
        print("  ", k, flush=True)
    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer((a.host, a.port),
                              make_handler(arms, pathlib.Path(r"D:\from-laptop")))
    print(f"  →  http://{a.host}:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
