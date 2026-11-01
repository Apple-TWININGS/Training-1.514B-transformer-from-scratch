"""A/B：同一臂、同一问，分别打本机页面和 worker 页面，对比输出。

用 Python 发请求（PowerShell 那边中文 JSON 反复被编码搞坏）。
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request

BODY = {"model": "r22L", "prompt": "37+58 等于多少？", "n": 32, "tpl": "qa"}


def ask(url: str, timeout: int = 240):
    req = urllib.request.Request(
        url, data=json.dumps(BODY, ensure_ascii=False).encode("utf-8"),
        headers={"content-type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


print("=== 本机页面 ===")
r1 = ask("http://127.0.0.1:8765/ask")
print(json.dumps(r1, ensure_ascii=False))

#: worker 上用同样的请求体，走它自己的 curl（避免再穿一层编码）
script = (
    "$json = Get-Content 'D:\\_ab.json' -Raw -Encoding UTF8; "
    "& curl.exe -s --max-time 240 -X POST -H 'content-type: application/json' "
    "--data-binary '@D:\\_ab.json' http://127.0.0.1:8765/ask"
)
payload = json.dumps(BODY, ensure_ascii=False)
#: 先把请求体写到 worker（用 python 的 paramiko，保证 UTF-8 字节原样）
sys.path.insert(0, r"D:\my_projects\_dsh_gpu")
import importlib.util

spec = importlib.util.spec_from_file_location("sshmod", r"D:\my_projects\_dsh_gpu\ssh_run.py")
mod = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
except SystemExit:
    pass

print("\n=== worker 页面 ===")
out = subprocess.run([
    sys.executable, r"D:\my_projects\_dsh_gpu\ssh_run.py", "--env",
    r"D:\my_projects\_dsh_gpu\gpu.env.worker",
    f"Set-Content -Encoding UTF8 -Path 'D:\\_ab.json' -Value @'\n{payload}\n'@; "
    "& curl.exe -s --max-time 240 -X POST -H 'content-type: application/json' "
    "--data-binary '@D:\\_ab.json' http://127.0.0.1:8765/ask",
], capture_output=True, text=True, encoding="utf-8", errors="replace",
    cwd=r"D:\my_projects\_dsh_gpu")
print((out.stdout or "").strip()[:1200])
if out.returncode != 0:
    print("stderr:", (out.stderr or "")[:300])
