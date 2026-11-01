"""给 ops/serve/_worker_chat.py 打补丁：权重加载校验 + 清空上下文按钮。"""
from __future__ import annotations

import pathlib

P = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\serve\_worker_chat.py")
s = P.read_text(encoding="utf-8")

pairs = [
    #: ① /load 里要接住新的返回签名
    ('                    m, vocab, kind = load_arm(p)\n                    m.eval()',
     '                    m, vocab, kind, miss, unexp = load_arm(p)\n                    m.eval()'),
    #: ② 把「缺多少/多多少」回给前端（权重对不上要能看见）
    ('                    return self._send({"ok": True, "kind": kind, "vocab": vocab})',
     '                    return self._send({"ok": True, "kind": kind, "vocab": vocab,\n'
     '                                       "missing": miss, "unexpected": unexp})'),
    #: ③ 顶栏加「清空上下文」
    ('  <label class="tab" style="cursor:pointer">换壁纸<input id="wall" type="file" accept="image/*,video/mp4" hidden></label>',
     '  <div class="tab" id="clear">清空上下文</div>\n'
     '  <label class="tab" style="cursor:pointer">换壁纸<input id="wall" type="file" accept="image/*,video/mp4" hidden></label>'),
    #: ④ 清空的行为：清消息区 + 清输入框，模型不卸载
    ("$('#send').onclick=send;",
     "$('#send').onclick=send;\n"
     "$('#clear').onclick=()=>{pane.innerHTML='';$('#q').value='';"
     "$('#st').textContent=cur?('已清空上下文 · 仍在 '+cur):'已清空上下文';};"),
    #: ⑤ 状态行显示权重装载的缺/多
    ("    $('#st').textContent='已载入 '+a+'（'+r.kind+' · vocab '+r.vocab+'）';",
     "    $('#st').textContent='已载入 '+a+'（'+r.kind+' · vocab '+r.vocab+\n"
     "      ' · 缺'+r.missing+' 多'+r.unexpected+'）';"),
]

for old, new in pairs:
    if old not in s:
        print(f"⚠️ 没找到（已跳过）：{old[:60]}…")
        continue
    s = s.replace(old, new, 1)
    print(f"✅ 替换：{old[:50]}…")

P.write_text(s, encoding="utf-8")
import ast
ast.parse(s)
print("语法 OK ·", len(s), "字节")
