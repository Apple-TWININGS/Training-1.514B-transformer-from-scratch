# -*- coding: utf-8 -*-
"""陈深-7B 聊天页服务端（15553 上只绑 127.0.0.1:7861，本地经 SSH 隧道访问）。

- 模型：DeepSeek-LLM-7B-base + 手写 LoRA（加载一次常驻 GPU；一把生成锁串行）。
- 前端：单页 HTML，POST /api/chat {"q","history","temperature"} → {"answer",...}。
- 多轮：history=[{user,assistant}] 展平成 `问：…答：…`；输入+输出 ≤4000 token，超出裁最老轮次。
- 生成：默认 1200、最高 2000 token（故事不再被 360 截断）；温度 0/0.7/1.0。
"""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'eval'))
from _ds7b_model import generate, load_model  # noqa: E402

HOST, PORT = '127.0.0.1', 7861
MAX_NEW = 1200
MAX_NEW_CAP = 2000
MAX_TOTAL = 4000
BAN = 4

PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>陈深 · 7B</title>
<style>
:root{--bg:#0f1216;--panel:#171b21;--panel2:#1f242c;--line:#2a313b;--text:#e8eaed;--muted:#98a2ad;--accent:#f08a4b;--accent2:#ffb37a;--user:#2a3b52}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1200px 500px at 70% -10%,#2a2018 0%,var(--bg) 55%);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;height:100vh;display:flex;justify-content:center}
.app{width:100%;max-width:900px;height:100vh;display:flex;flex-direction:column;padding:0 16px}
header{display:flex;align-items:center;justify-content:space-between;padding:14px 4px 12px;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:12px}
.logo{width:40px;height:40px;border-radius:12px;background:linear-gradient(135deg,var(--accent),#b0472a);display:flex;align-items:center;justify-content:center;font-weight:700;font-size:20px;color:#1a0f08;box-shadow:0 4px 18px rgba(240,138,75,.35)}
h1{font-size:17px;margin:0;letter-spacing:.5px}
header p{margin:2px 0 0;font-size:12px;color:var(--muted)}
.status{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted)}
.dot{width:8px;height:8px;border-radius:50%;background:#666}
.dot.ok{background:#3ecf8e;box-shadow:0 0 8px #3ecf8e}
.dot.bad{background:#e05353}
main{flex:1;overflow-y:auto;padding:18px 4px;display:flex;flex-direction:column;gap:12px}
.welcome{margin:26px auto 0;max-width:620px;text-align:center;color:var(--muted)}
.welcome h2{color:var(--text);font-size:20px;margin:0 0 8px}
.welcome p{font-size:13px;line-height:1.7;margin:0 0 16px}
.chips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center}
.chip{background:var(--panel);border:1px solid var(--line);color:var(--text);padding:8px 12px;border-radius:999px;font-size:12.5px;cursor:pointer;transition:.15s}
.chip:hover{border-color:var(--accent);color:var(--accent2)}
.row{display:flex;gap:10px;align-items:flex-end;max-width:86%}
.row.user{align-self:flex-end;flex-direction:row-reverse}
.avatar{width:30px;height:30px;border-radius:9px;flex:none;display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:700}
.assistant .avatar{background:linear-gradient(135deg,#3a2a1e,#f08a4b);color:#fff}
.user .avatar{background:#31435c;color:#cfe0f5}
.bubble{padding:10px 14px;border-radius:16px;line-height:1.65;font-size:14px;white-space:pre-wrap;word-break:break-word;border:1px solid var(--line)}
.assistant .bubble{background:var(--panel);border-top-left-radius:4px}
.user .bubble{background:var(--user);border-color:#35496a;border-top-right-radius:4px}
.meta{font-size:11px;color:var(--muted);margin-top:4px;text-align:right}
.typing{display:inline-flex;gap:4px;align-items:center;height:20px}
.typing i{width:6px;height:6px;border-radius:50%;background:var(--accent);animation:b 1.2s infinite}
.typing i:nth-child(2){animation-delay:.2s}.typing i:nth-child(3){animation-delay:.4s}
@keyframes b{0%,60%,100%{opacity:.25;transform:translateY(0)}30%{opacity:1;transform:translateY(-3px)}}
footer{border-top:1px solid var(--line);padding:10px 4px 14px}
.controls{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:12px;color:var(--muted)}
.controls .left{display:flex;align-items:center;gap:14px}
.controls .chk{display:inline-flex;align-items:center;gap:5px;cursor:pointer;user-select:none}
.controls .chk input{accent-color:var(--accent);cursor:pointer}
.controls select{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:7px;padding:3px 6px;font-size:12px}
.controls button{background:none;border:1px solid var(--line);color:var(--muted);border-radius:7px;padding:4px 9px;font-size:12px;cursor:pointer}
.controls button:hover{color:var(--text);border-color:var(--muted)}
form{display:flex;gap:8px;align-items:flex-end}
textarea{flex:1;background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:14px;padding:11px 13px;font:inherit;font-size:14px;resize:none;min-height:44px;max-height:140px;outline:none}
textarea:focus{border-color:var(--accent)}
#send{background:linear-gradient(135deg,var(--accent),#c85a2d);color:#1a0f08;border:0;border-radius:12px;padding:11px 18px;font-weight:600;font-size:14px;cursor:pointer}
#send:disabled{opacity:.45;cursor:not-allowed}
.hint{font-size:11px;color:#6d7782;margin-top:8px;text-align:center}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <div class="logo">深</div>
      <div><h1>陈深 · 7B</h1><p>DeepSeek-LLM-7B-base + 陈深人格 / 老姚记忆 / 小综合 LoRA</p></div>
    </div>
    <div class="status"><span class="dot" id="dot"></span><span id="statusText">连接中…</span></div>
  </header>
  <main id="chat">
    <div class="welcome" id="welcome">
      <h2>来了？</h2>
      <p>这是 7B 版的陈深 —— 爷爷辈的 DeepSeek 底座，灌了陈深人格、老姚的记忆，外加 22k 小综合。默认记得前文，想问什么随便问。</p>
      <div class="chips">
        <button class="chip">你是谁？</button>
        <button class="chip">老姚是谁？</button>
        <button class="chip">老姚的保温杯搁窗台晾着，你替他拿了吗？</button>
        <button class="chip">今晚去清华西门吃麻辣香锅吗？</button>
        <button class="chip">写一首关于冬天的短诗</button>
        <button class="chip">老姚 毛肚烫几秒</button>
      </div>
    </div>
  </main>
  <footer>
    <div class="controls">
      <div class="left">
        <label>温度
          <select id="temp">
            <option value="0">0 · 稳定</option>
            <option value="0.7" selected>0.7 · 活一点</option>
            <option value="1">1.0 · 更飘</option>
          </select>
        </label>
        <label>长度
          <select id="len">
            <option value="360">短 · 360</option>
            <option value="800">中 · 800</option>
            <option value="1200" selected>长 · 1200</option>
            <option value="2000">超长 · 2000</option>
          </select>
        </label>
        <label class="chk"><input type="checkbox" id="mem" checked> 记住前文</label>
      </div>
      <button id="clear" type="button">清空对话</button>
    </div>
    <form id="form">
      <textarea id="input" rows="1" placeholder="问陈深点什么…（Enter 发送，Shift+Enter 换行）"></textarea>
      <button id="send" type="submit">发送</button>
    </form>
    <div class="hint">总窗口 ≤4000 token（输入+输出）：长文会自动少带前文；默认回复上限 1200，故事可切「超长 · 2000」。推理在 15553 的 A800 上，经本机 SSH 隧道访问。</div>
  </footer>
</div>
<script>
const chat = document.getElementById('chat');
const welcome = document.getElementById('welcome');
const form = document.getElementById('form');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
const tempSel = document.getElementById('temp');
const lenSel = document.getElementById('len');
const memChk = document.getElementById('mem');
const dot = document.getElementById('dot');
const statusText = document.getElementById('statusText');
let busy = false;
let history = [];
function addRow(role, text, meta){
  welcome.style.display = 'none';
  const row = document.createElement('div');
  row.className = 'row ' + role;
  const av = document.createElement('div');
  av.className = 'avatar';
  av.textContent = role === 'user' ? '你' : '深';
  const body = document.createElement('div');
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  body.appendChild(bubble);
  if (meta) { const m = document.createElement('div'); m.className = 'meta'; m.textContent = meta; body.appendChild(m); }
  row.appendChild(av); row.appendChild(body);
  chat.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
  return bubble;
}
async function health(){
  try {
    const r = await fetch('/api/health');
    const j = await r.json();
    if (j.ok) { dot.className = 'dot ok'; statusText.textContent = '在线 · ' + j.model; }
    else { dot.className = 'dot bad'; statusText.textContent = '加载中'; }
  } catch(e){ dot.className = 'dot bad'; statusText.textContent = '离线'; }
}
async function send(text){
  if (busy || !text.trim()) return;
  busy = true; sendBtn.disabled = true;
  addRow('user', text, '');
  const bubble = addRow('assistant', '', '');
  bubble.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';
  const t0 = performance.now();
  const hist = memChk.checked ? history.slice(-12) : [];
  try {
    const r = await fetch('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({q: text, history: hist, temperature: parseFloat(tempSel.value),
                            max_new: parseInt(lenSel.value, 10)})});
    const j = await r.json();
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    if (j.error) bubble.textContent = '出错了：' + j.error;
    else {
      bubble.textContent = j.answer || '（空回答）';
      history.push({user: text, assistant: j.answer || ''});
      if (history.length > 12) history = history.slice(-12);
    }
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = secs + 's' + (j.tokens ? ' · ' + j.tokens + ' tokens' : '')
      + (j.ctx_turns ? ' · 前文 ' + j.ctx_turns + ' 轮' : '');
    bubble.parentElement.appendChild(meta);
  } catch(e) {
    bubble.textContent = '请求失败：' + e;
    dot.className = 'dot bad'; statusText.textContent = '离线';
  } finally {
    busy = false; sendBtn.disabled = false; input.focus();
    chat.scrollTop = chat.scrollHeight;
  }
}
form.addEventListener('submit', (e) => { e.preventDefault(); const t = input.value; input.value=''; input.style.height='auto'; send(t); });
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); }
});
input.addEventListener('input', () => { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 140) + 'px'; });
document.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => send(c.textContent)));
document.getElementById('clear').addEventListener('click', () => {
  chat.querySelectorAll('.row').forEach(r => r.remove());
  history = [];
  welcome.style.display = ''; input.focus();
});
health();
setInterval(health, 15000);
input.focus();
</script>
</body>
</html>'''

_lock = threading.Lock()
_state = {'model': None, 'tok': None, 'adapter': None, 'ready': False, 'error': ''}


def build_prompt(q, history, max_new=MAX_NEW):
    """Flatten history into 问/答 pairs; drop oldest turns until prompt+reply fit 4000 tokens."""
    turns = []
    for h in history or []:
        if not isinstance(h, dict):
            continue
        u = str(h.get('user') or '').strip()
        a = str(h.get('assistant') or '').strip()
        if u and a:
            turns.append((u, a))
    turns = turns[-12:]
    tok = _state['tok']
    budget = MAX_TOTAL - max_new
    while True:
        parts = [f'问：{u}\n答：{a}' for u, a in turns] + [f'问：{q}']
        prompt = '\n'.join(parts) + '\n答：'
        n = len(tok.encode(prompt).ids) + 1
        if n <= budget or not turns:
            break
        turns.pop(0)
    return prompt, n, len(turns)


def _load():
    try:
        t0 = time.time()
        m, tok, d = load_model()
        _state.update(model=m, tok=tok, adapter=d, ready=True)
        print(f'[ds7b-chat] model ready in {time.time() - t0:.0f}s', flush=True)
    except Exception as exc:  # noqa: BLE001
        _state['error'] = f'{type(exc).__name__}: {exc}'
        print('[ds7b-chat] LOAD ERROR', _state['error'], flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003
        print('[req]', fmt % args, flush=True)

    def _send(self, code, body, ctype='application/json; charset=utf-8'):
        data = body.encode('utf-8') if isinstance(body, str) else body
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        p = pathlib.PurePosixPath(self.path.split('?')[0])
        if p.as_posix() in ('/', '/index.html'):
            return self._send(200, PAGE, 'text/html; charset=utf-8')
        if p.as_posix() == '/api/health':
            d = _state.get('adapter') or {}
            payload = {'ok': _state['ready'], 'model': 'deepseek-llm-7b-base + lora',
                       'steps': d.get('steps'), 'error': _state.get('error')}
            return self._send(200, json.dumps(payload, ensure_ascii=False))
        return self._send(404, json.dumps({'error': 'not found'}))

    def do_POST(self):  # noqa: N802
        if self.path.split('?')[0] != '/api/chat':
            return self._send(404, json.dumps({'error': 'not found'}))
        n = int(self.headers.get('Content-Length') or 0)
        try:
            body = json.loads(self.rfile.read(n).decode('utf-8'))
        except Exception:  # noqa: BLE001
            return self._send(400, json.dumps({'error': 'bad json'}))
        q = str(body.get('q') or '').strip()
        if not q:
            return self._send(400, json.dumps({'error': 'empty question'}))
        if not _state['ready']:
            return self._send(503, json.dumps({'error': 'model not ready: ' + _state.get('error', 'loading')}))
        temp = float(body.get('temperature') or 0.0)
        history = body.get('history') or []
        try:
            max_new = int(body.get('max_new') or MAX_NEW)
        except (TypeError, ValueError):
            max_new = MAX_NEW
        max_new = max(96, min(MAX_NEW_CAP, max_new))
        t0 = time.time()
        try:
            prompt, ctx_tokens, ctx_turns = build_prompt(q, history, max_new)
            with _lock:
                ans = generate(_state['model'], _state['tok'], prompt,
                               max_new=max_new, ban=BAN, temperature=temp)
            ans = ans.strip()
            payload = {'answer': ans, 'secs': round(time.time() - t0, 2),
                       'tokens': len(_state['tok'].encode(ans).ids),
                       'ctx_turns': ctx_turns, 'ctx_tokens': ctx_tokens,
                       'max_new': max_new}
            return self._send(200, json.dumps(payload, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            return self._send(500, json.dumps({'error': f'{type(exc).__name__}: {exc}'}))


def main():
    threading.Thread(target=_load, daemon=True).start()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f'[ds7b-chat] listening http://{HOST}:{PORT}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
