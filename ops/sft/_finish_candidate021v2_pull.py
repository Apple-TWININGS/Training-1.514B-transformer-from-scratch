# -*- coding: utf-8 -*-
"""等 candidate021-v2 完成并拉回本地。"""
from __future__ import annotations

import pathlib
import time

import paramiko

OUT = pathlib.Path(".cache/candidate021v2")
OUT.mkdir(parents=True, exist_ok=True)


def conn():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect("connect.nma1.seetacloud.com", port=13597, username="root", password="xM75ObpxcftH",
              timeout=25, banner_timeout=45, auth_timeout=45, allow_agent=False, look_for_keys=False)
    return c


c = conn()
try:
    for _ in range(120):
        _, o, _ = c.exec_command("ls /root/_candidate021v2.done 2>/dev/null; tail -1 /root/_sft_c021v2.log 2>/dev/null; wc -l /root/autodl-tmp/eval_ours610/candidate021v2_610.jsonl 2>/dev/null", timeout=60)
        s = o.read().decode("utf-8", "replace")
        print(time.strftime("%H:%M:%S"), s.replace("\n", " | ")[:180], flush=True)
        if "_candidate021v2.done" in s:
            break
        time.sleep(60)
    sftp = c.open_sftp()
    for f in [
        "/root/autodl-tmp/eval_ours610/candidate021v2_610.jsonl",
        "/root/autodl-tmp/candidate021v2_probe.jsonl",
        "/root/_sft_c021v2.log",
        "/root/_probe_c021v2.log",
        "/root/_610_c021v2.log",
        "/root/_build_c021v2.py",
    ]:
        try:
            sftp.get(f, str(OUT / pathlib.Path(f).name))
            print("got", pathlib.Path(f).name, flush=True)
        except Exception as ex:
            print("miss", f, str(ex)[:60], flush=True)
    sftp.close()
finally:
    c.close()
print("ALL_DONE", flush=True)
