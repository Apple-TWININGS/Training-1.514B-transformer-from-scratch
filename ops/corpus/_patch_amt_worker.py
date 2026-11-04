"""修 _amt_get_worker.py：array 不支持 del buf[:]，改成整体换新 array。"""
from __future__ import annotations

import ast
import pathlib

P = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\corpus\_amt_get_worker.py")
s = P.read_text(encoding="utf-8")

pairs = [
    ('    buf = array("H")\n    fh = [None]',
     '    B = {"a": array("H"), "fh": None}      #: 用可变容器承载，闭包里才改得动'),
    ('    def open_shard():\n        if fh[0] is None:\n            fh[0] = open(cur_path(), "ab")',
     '    def open_shard():\n        if B["fh"] is None:\n            B["fh"] = open(cur_path(), "ab")'),
    ('        if len(buf) < FLUSH_TOKENS and not force:\n            return\n        if not buf:\n            return',
     '        if len(B["a"]) < FLUSH_TOKENS and not force:\n            return\n        if not B["a"]:\n            return'),
    ('        arr = np.frombuffer(buf, dtype=np.uint16)\n        fh[0].write(arr.tobytes())',
     '        arr = np.frombuffer(B["a"], dtype=np.uint16)\n        B["fh"].write(arr.tobytes())'),
    ('        del buf[:]\n        if st["shard_tokens"] >= SHARD_TOKENS:\n            fh[0].close()\n            fh[0] = None',
     '        B["a"] = array("H")              #: 换新的，不去删旧的（array 不支持切片删除）\n'
     '        if st["shard_tokens"] >= SHARD_TOKENS:\n            B["fh"].close()\n            B["fh"] = None'),
    ('                buf.append(eos)\n                buf.extend(tk.encode(txt).ids)',
     '                B["a"].append(eos)\n                B["a"].extend(tk.encode(txt).ids)'),
    ('    flush_buf(force=True)\n    if fh[0]:\n        fh[0].close()',
     '    flush_buf(force=True)\n    if B["fh"]:\n        B["fh"].close()'),
]

for old, new in pairs:
    if old in s:
        s = s.replace(old, new, 1)
        print(f"✅ {old.strip().splitlines()[0][:56]}")
    else:
        print(f"⚠️ 未匹配：{old.strip().splitlines()[0][:56]}")

P.write_text(s, encoding="utf-8")
ast.parse(s)
print("语法 OK")
