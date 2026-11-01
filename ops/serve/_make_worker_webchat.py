"""把本机的 88 臂页搬到 worker：改 4 个路径常量 + 加一个「存这轮」功能。

改的是
------
    REPO          → D:\\from-laptop\\repo          （models / research / tokenizer 镜像在这里）
    SFT250        → D:\\from-laptop\\checkpoints     （worker 上 250M 那批在这）
    ARCHIVE_ROOTS → 前置 worker 的两个目录         （D: 优先，E: 那些留给本机用，worker 上不存在也不报错）
    HF08          → D:\\from-laptop\\checkpoints\\hf

新功能：把「这轮问答」存成 SFT 样本
-----------------------------------
不经手页面原有逻辑，只做两件事：
  ① 服务端起一个 `/save`：把 {model, prompt, reply} 追加到 D:\\from-laptop\\dialogues.jsonl
  ② 页面末尾注入一段独立脚本：**钩住 `window.fetch`** 捕获最近一次 `/ask` 的请求与响应，
     再挂一个浮动按钮「存这轮」。页面内部结构怎么改都不影响它。
"""
from __future__ import annotations

import ast
import pathlib

SRC = pathlib.Path(r"D:\my_projects\_dsh_gpu\webchat.py")
DST = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\serve\webchat_worker.py")

s = SRC.read_text(encoding="utf-8", errors="surrogateescape")

# ── ① 路径常量 ────────────────────────────────────────────────
path_pairs = [
    ('REPO = pathlib.Path(r"D:\\my_projects\\Training-a-transformer-from-scratch")',
     'REPO = pathlib.Path(r"D:\\from-laptop\\repo")'),
    ('SFT250 = pathlib.Path(\n    r"D:\\my_projects\\Training-a-transformer-from-scratch\\checkpoints\\_sft250m")',
     'SFT250 = pathlib.Path(r"D:\\from-laptop\\checkpoints")'),
    ('ARCHIVE_ROOTS = [\n',
     'ARCHIVE_ROOTS = [\n'
     '    pathlib.Path(r"D:\\from-laptop\\checkpoints"),\n'
     '    pathlib.Path(r"D:\\from-laptop\\checkpoints\\weights"),\n'),
    ('HF08 = pathlib.Path(r"D:\\my_projects\\Training-a-transformer-from-scratch\\hf")',
     'HF08 = pathlib.Path(r"D:\\from-laptop\\checkpoints\\hf")'),
]

for old, new in path_pairs:
    if old in s:
        s = s.replace(old, new, 1)
        print(f"✅ 路径 {old.splitlines()[0][:56]}")
    else:
        print(f"⚠️ 未匹配 {old.splitlines()[0][:56]}")

# ── ② 服务端 /save ────────────────────────────────────────────
save_method = '''
    #: ── 「存这轮」：把一条问答追加进 SFT 样本池 ──────────────────────
    def _post_save(self) -> None:
        import datetime as _dt
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception as e:  # noqa: BLE001
            self._send(400, json.dumps({"ok": False, "error": f"请求体不是 JSON: {e}"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        q = str(req.get("prompt") or "").strip()
        r = str(req.get("reply") or "").strip()
        if not q or not r:
            self._send(400, json.dumps({"ok": False, "error": "缺 prompt 或 reply"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        path = pathlib.Path(r"D:\\from-laptop\\dialogues.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        #: 关键：这里的 `答` 是**小模型自己**的回答，质量弱 —— 它只能当 DPO 的 rejected，
        #: 不能直接当 SFT 的 target。`答_teacher` 留给 DeepSeek 那边的好答案（chosen）。
        rec = {"问": q, "答": r,
               "答_teacher": str(req.get("teacher") or ""),
               "src": "small_model",
               "model": str(req.get("model") or ""),
               "tpl": str(req.get("tpl") or "qa"),
               "saved_at": _dt.datetime.now().isoformat(timespec="seconds")}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\\n")
        cnt = sum(1 for _ in open(path, encoding="utf-8"))
        print(f"[save] +1 → {cnt} 条（{rec['model']}）", flush=True)
        self._send(200, json.dumps({"ok": True, "count": cnt}, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")
'''

anchor = "    def do_POST(self) -> None:  # noqa: N802\n"
if anchor in s:
    s = s.replace(anchor, save_method + "\n" + anchor, 1)
    print("✅ 插入 _post_save 方法")
else:
    print("⚠️ 没找到 do_POST 锚点")

route_anchor = '        if self.path == "/chat/stream":\n'
if route_anchor in s:
    s = s.replace(route_anchor,
                  '        if self.path == "/save":\n            self._post_save()\n            return\n'
                  + route_anchor, 1)
    print("✅ 注册 /save 路由")
else:
    print("⚠️ 没找到路由锚点")

# ── ③ 页面末尾注入浮动按钮 + fetch 钩子 ────────────────────────
save_ui = """
<button id="__save_turn" title="把最近一轮问答存成 SFT 样本">存这轮</button>
<script>
(function () {
  var last = null, el = document.getElementById('__save_turn');
  el.style.cssText = 'position:fixed;right:18px;bottom:18px;z-index:99999;'
    + 'padding:10px 16px;border-radius:12px;border:1px solid rgba(255,255,255,.25);'
    + 'background:rgba(30,34,44,.82);color:#e8e8ea;font:14px/1 system-ui;cursor:pointer;'
    + 'backdrop-filter:blur(10px)';
  var orig = window.fetch;
  window.fetch = function (u, o) {
    var p = orig.apply(this, arguments);
    try {
      if (typeof u === 'string' && u.indexOf('/ask') === 0 && o && o.body) {
        var req = JSON.parse(o.body);
        p.then(function (r) {
          r.clone().json().then(function (j) {
            if (j && j.text) {
              last = {prompt: req.prompt, reply: j.text,
                      model: j.model || req.model || '', tpl: req.tpl || 'qa'};
            }
          }).catch(function () {});
        }).catch(function () {});
      }
    } catch (e) {}
    return p;
  };
  el.onclick = function () {
    if (!last) { el.textContent = '还没有可存的问答'; setTimeout(function (){el.textContent='存这轮';}, 1500); return; }
    fetch('/save', {method: 'POST', headers: {'content-type': 'application/json'},
                    body: JSON.stringify(last)})
      .then(function (r) { return r.json(); })
      .then(function (j) {
        el.textContent = j.ok ? ('已存 ' + j.count + ' 条') : ('失败: ' + (j.error || ''));
        setTimeout(function () { el.textContent = '存这轮'; }, 1800);
      }).catch(function () { el.textContent = '失败'; });
  };
})();
</script>
"""

tag = "</body>"
if tag in s:
    s = s.replace(tag, save_ui + tag, 1)
    print("✅ 注入浮动按钮 + fetch 钩子")
else:
    print("⚠️ 没找到 </body>")

DST.write_text(s, encoding="utf-8", errors="surrogateescape")
ast.parse(DST.read_text(encoding="utf-8", errors="surrogateescape"))
print(f"写出 {DST} · {DST.stat().st_size:,} 字节 · 语法 OK")
