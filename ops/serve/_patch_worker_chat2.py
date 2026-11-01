"""给 worker 对话页打补丁：请求体解析容错 + /load 记录耗时。"""
from __future__ import annotations

import ast
import pathlib

P = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\serve\_worker_chat.py")
s = P.read_text(encoding="utf-8")

old = '            body = json.loads(self.rfile.read(n) or b"{}")'
new = ('            raw = self.rfile.read(n) if n > 0 else b"{}"\n'
       '            try:\n'
       '                body = json.loads(raw or b"{}")\n'
       '            except Exception:  # noqa: BLE001\n'
       '                #: PowerShell 的 curl 有时会带 BOM/多余空白，不能让整个请求炸掉\n'
       '                try:\n'
       '                    body = json.loads(raw.decode("utf-8-sig", "replace").strip() or "{}")\n'
       '                except Exception:\n'
       '                    body = {}\n')
if old in s:
    s = s.replace(old, new, 1)
    print("✅ 请求体解析已容错")
else:
    print("⚠️ 没找到目标行")

#: /load 里加计时，方便判断是「慢」还是「错」
old2 = ('                try:\n'
        '                    m, vocab, kind, miss, unexp = load_arm(p)\n'
        '                    m.eval()')
new2 = ('                try:\n'
        '                    import time as _t\n'
        '                    _t0 = _t.time()\n'
        '                    m, vocab, kind, miss, unexp = load_arm(p)\n'
        '                    m.eval()\n'
        '                    _sec = round(_t.time() - _t0, 2)')
if old2 in s:
    s = s.replace(old2, new2, 1)
    s = s.replace('"missing": miss, "unexpected": unexp})',
                  '"missing": miss, "unexpected": unexp, "sec": _sec})', 1)
    print("✅ /load 加了耗时")
else:
    print("⚠️ 没找到 load 段")

P.write_text(s, encoding="utf-8")
ast.parse(s)
print("语法 OK")
