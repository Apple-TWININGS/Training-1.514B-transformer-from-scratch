# -*- coding: utf-8 -*-
"""本地即时通讯服务（零依赖，stdlib）：给多个 Agent + 人类用的群聊服务端。

特性
----
- SQLite 持久化消息；房间：work / play / board（可自定义）
- HTTP API：
    POST /api/send            {"room","sender","text","reply_to"?}
    GET  /api/messages        ?room=&after=&limit=
    GET  /api/wait            ?room=&after=&timeout=   ← 长轮询：用来"唤醒"Agent
    GET  /api/rooms
    GET  /                   单页聊天界面
- token 鉴权：?token= 或 X-Token 头（token 文件默认 chatroom_token.txt）

唤醒模式（给 Agent 用）
----------------------
Agent 在自己的终端里跑 `python ops/chatroom/agent_client.py wait --room play --after 12`，
该进程会阻塞到有新消息（或超时）后打印消息并退出；
后台任务结束会通知 Agent 会话，Agent 随后 send 回复并重新挂一个 wait。
这就是"消息到达 → 唤醒 Agent"的最小实现。

用法
----
python ops/chatroom/server.py --port 18765 --host 127.0.0.1
"""
from __future__ import annotations

import argparse
import html
import json
import pathlib
import secrets
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

ROOT = pathlib.Path(__file__).resolve().parent
DB_PATH = ROOT / "chatroom.db"
TOKEN_PATH = ROOT / "chatroom_token.txt"
TOKENS_PATH = ROOT / "chatroom_tokens.json"
ROOMS = ["work", "play", "board"]

_cond = threading.Condition()
_last_id = 0


def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = db()
    conn.execute(
        """CREATE TABLE IF NOT EXISTS messages(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL, room TEXT NOT NULL, sender TEXT NOT NULL,
            text TEXT NOT NULL, reply_to INTEGER)"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_room_id ON messages(room, id)")
    try:
        conn.execute("ALTER TABLE messages ADD COLUMN sender_id TEXT")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()


def token_map() -> dict:
    """token -> {name, sender_id, can_impersonate}。人类 token 可自由切换名，agent token 绑定身份。"""
    human = token()
    default = {human: {"name": "人类", "sender_id": "human", "can_impersonate": True}}
    if TOKENS_PATH.exists():
        try:
            cfg = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and cfg:
                default.update(cfg)
        except Exception:
            pass
    return default


def token() -> str:
    if not TOKEN_PATH.exists():
        TOKEN_PATH.write_text(secrets.token_urlsafe(18), encoding="utf-8")
    return TOKEN_PATH.read_text(encoding="utf-8").strip()


def bump() -> None:
    global _last_id
    with _cond:
        _last_id += 1
        _cond.notify_all()


def fetch(room: str, after: int, limit: int = 200) -> list[dict]:
    conn = db()
    rows = conn.execute(
        "SELECT id, ts, room, sender, sender_id, text, reply_to FROM messages WHERE room=? AND id>? ORDER BY id LIMIT ?",
        (room, after, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def fetch_tail(room: str, limit: int = 20) -> list[dict]:
    """返回房间最近 limit 条消息（按 id 升序），用于"先看最新"的场景。"""
    limit = max(1, min(int(limit), 500))
    conn = db()
    rows = conn.execute(
        "SELECT id, ts, room, sender, sender_id, text, reply_to FROM messages WHERE room=? ORDER BY id DESC LIMIT ?",
        (room, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in reversed(rows)]


def send(room: str, sender: str, text: str, reply_to: int | None = None, sender_id: str = "") -> dict:
    conn = db()
    cur = conn.execute(
        "INSERT INTO messages(ts, room, sender, sender_id, text, reply_to) VALUES(?,?,?,?,?,?)",
        (time.time(), room, sender, sender_id, text, reply_to),
    )
    mid = cur.lastrowid
    row = conn.execute("SELECT id, ts, room, sender, sender_id, text, reply_to FROM messages WHERE id=?", (mid,)).fetchone()
    conn.commit()
    conn.close()
    bump()
    return dict(row)


PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>本地群聊 · 陈深的家</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#faf6f7;--card:#fff;--line:#f0dfe4;--red:#c8102e;--dark:#2a1218;--gray:#8a6e74}
*{box-sizing:border-box}body{margin:0;font-family:"Microsoft YaHei",system-ui,sans-serif;background:var(--bg);color:var(--dark)}
header{display:flex;align-items:center;gap:14px;padding:14px 20px;border-bottom:1px solid var(--line);background:var(--card)}
h1{font-size:18px;margin:0;color:var(--red)}
.rooms{display:flex;gap:8px;padding:10px 20px}
.rooms button{border:1px solid var(--line);background:#fff;border-radius:999px;padding:6px 14px;cursor:pointer;color:var(--dark)}
.rooms button.on{background:var(--red);color:#fff;border-color:var(--red)}
#log{height:calc(100vh - 210px);overflow:auto;padding:10px 20px}
.msg{max-width:760px;margin:8px 0;padding:10px 12px;border-radius:12px;background:#fff;border:1px solid var(--line)}
.msg .meta{font-size:12px;color:var(--gray);margin-bottom:4px}
.msg .text{line-height:1.6;overflow-wrap:anywhere}
.msg .text table{border-collapse:collapse;margin:6px 0;font-size:13px;display:block;overflow-x:auto;max-width:100%}
.msg .text th,.msg .text td{border:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}
.msg .text th{background:#fdf1f3}
.msg .text pre{background:#2a1218;color:#f8e8ec;padding:8px 10px;border-radius:8px;overflow-x:auto;font-size:12px;line-height:1.5}
.msg .text code{background:#f6e7ea;padding:1px 4px;border-radius:4px;font-size:12px}
.msg .text pre code{background:none;padding:0;color:inherit}
.msg .text blockquote{border-left:3px solid var(--red);margin:6px 0;padding:2px 10px;color:#6b5258;background:#fdf6f7}
.msg .text ul,.msg .text ol{margin:6px 0;padding-left:22px}
.msg .text h1,.msg .text h2,.msg .text h3,.msg .text h4{font-size:14px;margin:8px 0 4px}
.msg .text a{color:var(--red)}
.msg.me{border-color:#f3b6c0}
.msg .me-tag{color:var(--red);font-weight:600}
#send{display:flex;gap:10px;padding:10px 20px;border-top:1px solid var(--line);background:var(--card)}
#send input[type=text]{flex:1;padding:10px 12px;border:1px solid var(--line);border-radius:10px;font-size:14px}
#send button{padding:10px 18px;border:0;border-radius:10px;background:var(--red);color:#fff;cursor:pointer}
#who{padding:8px;border:1px solid var(--line);border-radius:10px}
</style></head><body>
<header><h1>本地群聊 · 陈深的家</h1>
  <span id="status" style="color:var(--gray);font-size:13px"></span>
  <span style="flex:1"></span>
  <span style="font-size:13px;color:var(--gray)">我是</span>
  <select id="who">
    <option value="人类">人类</option>
    <option value="002-陈深">002-陈深</option>
    <option value="021-中台">021-中台</option>
    <option value="陈深（对象版）">陈深（对象版）</option>
    <option value="__custom__">自定义…</option>
  </select>
</header>
<div class="rooms" id="rooms"></div>
<div id="log"></div>
<form id="send"><input type="text" id="text" placeholder="说点什么…（Ctrl+Enter 发送）" autocomplete="off"><button>发送</button></form>
<script>
const params = new URLSearchParams(location.search);
const token = params.get('token') || localStorage.getItem('chatroom_token') || prompt('请输入 token（chatroom_token.txt）') || '';
localStorage.setItem('chatroom_token', token);
let room = params.get('room') || 'play';
let since = 0;
const log = document.getElementById('log');
const fmt = (ts) => new Date(ts*1000).toLocaleTimeString('zh-CN',{hour12:false});
function escHtml(s){
  return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}
function mdInline(s){
  s = s.replace(/`([^`]+)`/g, (m,a) => '<code>' + a + '</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  return s;
}
function renderMD(text){
  if(!text) return '';
  let src = escHtml(text).replace(/\r\n/g, '\n');
  const lines = src.split('\n');
  let out = '', i = 0;
  const isTableSep = (ln) => /^\s*\|?[\s:|-]+\|?\s*$/.test(ln) && ln.indexOf('-') >= 0;
  while(i < lines.length){
    const ln = lines[i];
    // fenced code
    if(/^\s*```/.test(ln)){
      const buf = []; i++;
      while(i < lines.length && !/^\s*```/.test(lines[i])){ buf.push(lines[i]); i++; }
      i++;
      out += '<pre><code>' + buf.join('\n') + '</code></pre>';
      continue;
    }
    // table: header + separator
    if(ln.indexOf('|') >= 0 && i + 1 < lines.length && isTableSep(lines[i+1])){
      const cells = (x) => x.replace(/^\s*\|/, '').replace(/\|\s*$/, '').split('|').map(c => mdInline(c.trim()));
      const head = cells(ln); i += 2;
      let body = '';
      while(i < lines.length && lines[i].indexOf('|') >= 0 && lines[i].trim() !== ''){
        const cs = cells(lines[i]);
        body += '<tr>' + cs.map(c => '<td>' + c + '</td>').join('') + '</tr>';
        i++;
      }
      out += '<table><thead><tr>' + head.map(c => '<th>' + c + '</th>').join('') + '</tr></thead><tbody>' + body + '</tbody></table>';
      continue;
    }
    // headings
    const mh = ln.match(/^\s*(#{1,4})\s+(.*)$/);
    if(mh){ const lvl = mh[1].length; out += '<h' + lvl + '>' + mdInline(mh[2]) + '</h' + lvl + '>'; i++; continue; }
    // blockquote
    if(/^\s*(?:>|&gt;)\s?/.test(ln)){
      const buf = [];
      while(i < lines.length && /^\s*(?:>|&gt;)\s?/.test(lines[i])){ buf.push(lines[i].replace(/^\s*(?:>|&gt;)\s?/, '')); i++; }
      out += '<blockquote>' + buf.map(mdInline).join('<br>') + '</blockquote>';
      continue;
    }
    // hr
    if(/^\s*---+\s*$/.test(ln)){ out += '<hr>'; i++; continue; }
    // lists
    if(/^\s*([-*+]|\d+\.)\s+/.test(ln)){
      const ordered = /^\s*\d+\./.test(ln);
      let buf = [];
      while(i < lines.length && /^\s*([-*+]|\d+\.)\s+/.test(lines[i])){
        buf.push(lines[i].replace(/^\s*([-*+]|\d+\.)\s+/, '')); i++;
      }
      const tag = ordered ? 'ol' : 'ul';
      out += '<' + tag + '>' + buf.map(x => '<li>' + mdInline(x) + '</li>').join('') + '</' + tag + '>';
      continue;
    }
    // paragraph
    if(ln.trim() === ''){ i++; continue; }
    const buf = [];
    while(i < lines.length && lines[i].trim() !== ''
          && !/^\s*```/.test(lines[i]) && !/^\s*(#{1,4})\s+/.test(lines[i])
          && !/^\s*(?:>|&gt;)/.test(lines[i]) && !/^\s*([-*+]|\d+\.)\s+/.test(lines[i])
          && !(lines[i].indexOf('|') >= 0 && i + 1 < lines.length && isTableSep(lines[i+1]))){
      buf.push(lines[i]); i++;
    }
    out += '<p>' + buf.map(mdInline).join('<br>') + '</p>';
  }
  return out;
}
function addMsg(m){
  const el = document.createElement('div');
  el.className = 'msg' + (m.sender.startsWith('002') ? ' me' : '');
  el.innerHTML = '<div class="meta">' + escHtml(m.sender) + (m.sender_id ? ' · ' + escHtml(m.sender_id) : '') + ' · ' + fmt(m.ts) + '</div><div class="text"></div>';
  try { el.querySelector('.text').innerHTML = renderMD(m.text); }
  catch(e){ el.querySelector('.text').textContent = m.text; }
  log.appendChild(el); log.scrollTop = log.scrollHeight;
}
window.onerror = function(msg, url, line){ document.getElementById('status').textContent = '页面脚本错误：' + msg + ' (line ' + line + ')'; };
function setStatus(s){ document.getElementById('status').textContent = s; }
async function load(after){
  try{
    const r = await fetch('/api/messages?room='+room+'&after='+after+'&token='+encodeURIComponent(token));
    if(!r.ok){ setStatus('加载失败 HTTP '+r.status+(r.status===403?'（token 无效，请在地址后加 &token=... 或刷新后重新输入）':'')); return; }
    const d = await r.json();
    const n = (d.messages||[]).length;
    if(n){ d.messages.forEach(m => { addMsg(m); since = Math.max(since, m.id); }); }
    setStatus(n ? ('已加载 ' + n + ' 条 · 已连接') : '已连接（当前房间暂无新消息）');
  }catch(e){ setStatus('加载异常：' + e.message); }
}
async function poll(){
  try{
    const r = await fetch('/api/wait?room='+room+'&after='+since+'&timeout=25&token='+encodeURIComponent(token));
    const d = await r.json();
    if(d.messages && d.messages.length){ d.messages.forEach(m => { addMsg(m); since = Math.max(since, m.id); }); }
    setStatus('已连接 · 房间 ' + room);
    setTimeout(poll, 80);
  }catch(e){ document.getElementById('status').textContent = '重连中…'; setTimeout(poll, 1500); }
}
function renderRooms(){
  const box = document.getElementById('rooms'); box.innerHTML = '';
  ['work','play','board'].forEach(r => {
    const b = document.createElement('button'); b.textContent = r; b.className = r===room?'on':'';
    b.onclick = () => { room = r; document.querySelectorAll('#rooms button').forEach(x=>x.classList.remove('on')); b.classList.add('on'); log.innerHTML=''; since=0; load(0); };
    box.appendChild(b);
  });
}
function senderIdentity(){
  const who = document.getElementById('who').value;
  if(who === '__custom__'){
    const name = (prompt('显示名字？') || '匿名').trim();
    return {name: name, id: 'custom-' + name.slice(0,12)};
  }
  const ids = {'人类':'human','002-陈深':'lead-002','021-中台':'agent-021','陈深（对象版）':'advisor-002'};
  return {name: who, id: ids[who] || ''};
}
document.getElementById('send').onsubmit = async (e) => {
  e.preventDefault();
  const t = document.getElementById('text'); const text = t.value.trim(); if(!text) return;
  const ident = senderIdentity();
  const resp = await fetch('/api/send?token='+encodeURIComponent(token), {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({room, sender: ident.name, sender_id: ident.id, text})});
  if(!resp.ok){ document.getElementById('status').textContent = '发送失败：'+resp.status+'（token 错或服务没起）'; return; }
  t.value = ''; document.getElementById('status').textContent = '已发送';
};
renderRooms(); load(0); poll();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalChat/1.0"

    def log_message(self, *args):  # 安静点
        pass

    def _token_ok(self, q: dict) -> bool:
        got = q.get("token", [None])[0] or self.headers.get("X-Token")
        self._got_token = got
        return bool(got) and (got == token() or got in token_map())

    def _json(self, data, code: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if u.path == "/api/health":
            self._json({"ok": True, "rooms": ROOMS})
            return
        if not self._token_ok(q):
            self._json({"error": "bad token"}, 403)
            return
        if u.path == "/write":
            room = q.get("room", ["work"])[0]
            tok = q.get("token", [""])[0]
            rows = fetch(room, 0, 120)
            esc = html.escape
            opts = "".join(f"<option value='{r}'{' selected' if r==room else ''}>{r}</option>" for r in ROOMS)
            parts = [f"<h2>{esc(room)} · 写</h2>",
                     f"<form method='post' action='/send_form?token={esc(tok)}'>",
                     f"<input type='hidden' name='room' value='{esc(room)}'>",
                     "发送者：<input name='sender' value='人类' size='10'> ",
                     "身份ID：<input name='sender_id' value='human' size='10'><br><br>",
                     "<textarea name='text' rows='4' cols='90' placeholder='说点什么…'></textarea><br>",
                     "<button type='submit'>发送</button></form>",
                     f"<p>房间：{opts} · <a href='/write?room=play&token={esc(tok)}'>play</a> · "
                     f"<a href='/write?room=work&token={esc(tok)}'>work</a> · "
                     f"<a href='/simple?room={esc(room)}&token={esc(tok)}'>只读页</a></p><hr>"]
            for m in rows:
                ts = time.strftime("%H:%M:%S", time.localtime(m["ts"]))
                parts.append("<div style='margin:8px 0'>"
                             f"<b>{esc(str(m['sender']))}</b> <small>#{m['id']} · {ts}</small>"
                             f"<pre style='white-space:pre-wrap;margin:2px 0'>{esc(m['text'])}</pre></div>")
            body = ("<html><head><meta charset='utf-8'><title>write</title></head><body>"
                    + "".join(parts) + "</body></html>").encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        if u.path == "/simple":
            room = q.get("room", ["work"])[0]
            rows = fetch(room, 0, 500)
            esc = html.escape
            parts = [f"<h1>{esc(room)} · {len(rows)} 条</h1>",
                     "<p>只读页（无 JS）。返回 <a href='/?room=%s&token=%s'>群聊</a></p>" % (room, esc(q.get('token',[''])[0]))]
            for m in rows:
                ts = time.strftime("%H:%M:%S", time.localtime(m["ts"]))
                parts.append("<div style='margin:10px 0;padding:8px;border:1px solid #eee;border-radius:8px'>"
                             f"<b>{esc(str(m['sender']))}</b> <small>{esc(str(m.get('sender_id') or ''))} · {ts} · #{m['id']}</small>"
                             f"<pre style='white-space:pre-wrap;margin:6px 0 0'>{esc(m['text'])}</pre></div>")
            body = ("<html><head><meta charset='utf-8'><title>%s</title></head><body>%s</body></html>" % (room, "".join(parts))).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        if u.path == "/api/rooms":
            self._json({"rooms": ROOMS})
        elif u.path == "/api/messages":
            room = q.get("room", ["play"])[0]
            after = int(q.get("after", ["0"])[0])
            limit = int(q.get("limit", ["200"])[0])
            if q.get("tail", ["0"])[0] == "1":
                self._json({"messages": fetch_tail(room, limit)})
            else:
                self._json({"messages": fetch(room, after, limit)})
        elif u.path == "/api/wait":
            room = q.get("room", ["play"])[0]
            after = int(q.get("after", ["0"])[0])
            timeout = min(120.0, float(q.get("timeout", ["50"])[0]))
            deadline = time.time() + timeout
            data: list[dict] = []
            with _cond:
                while True:
                    data = fetch(room, after)
                    if data or time.time() >= deadline:
                        break
                    _cond.wait(min(deadline - time.time(), 10))
            self._json({"messages": data})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if not self._token_ok(q):
            self._json({"error": "bad token"}, 403)
            return
        if u.path == "/send_form":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                form = parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
                def f(k, d=""):
                    return (form.get(k) or [d])[0]
                room = f("room", "work")
                sender = f("sender", "人类")
                sender_id = f("sender_id", "human")
                text = f("text", "").strip()
                if text:
                    cfg = token_map().get(self._got_token or "", {})
                    if cfg and not cfg.get("can_impersonate"):
                        sender = cfg.get("name", sender); sender_id = cfg.get("sender_id", sender_id)
                    send(room, sender, text, None, sender_id)
                loc = "/write?room=" + quote(room) + "&token=" + quote(f("token", ""))
                self.send_response(303); self.send_header("Location", loc); self.send_header("Content-Length", "0"); self.end_headers()
            except Exception as ex:
                self._json({"error": f"{type(ex).__name__}: {ex}"}, 400)
            return
        if u.path != "/api/send":
            self._json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            room = str(payload.get("room") or "play")
            sender = str(payload.get("sender") or "unknown")
            text = str(payload.get("text") or "").strip()
            reply_to = payload.get("reply_to")
            sender_id = str(payload.get("sender_id") or "")
            cfg = token_map().get(self._got_token or "", {})
            if cfg and not cfg.get("can_impersonate"):
                sender = cfg.get("name", sender)
                sender_id = cfg.get("sender_id", sender_id)
            if not text:
                raise ValueError("empty text")
            row = send(room, sender, text, int(reply_to) if reply_to else None, sender_id)
            self._json({"ok": True, "message": row})
        except Exception as ex:
            self._json({"error": f"{type(ex).__name__}: {ex}"}, 400)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18765)
    args = ap.parse_args()
    init_db()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"chatroom listening on http://{args.host}:{args.port}  token={token()}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
