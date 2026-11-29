# -*- coding: utf-8 -*-
"""等 021 的两个 610 跑完 → 拉回本地（不自动关机，用户管理）。"""
from __future__ import annotations

import pathlib
import time

import paramiko

HOST = "connect.nma1.seetacloud.com"
PORT = 13597
PW = "xM75ObpxcftH"
OUT = pathlib.Path(".cache/arm021_610")
OUT.mkdir(parents=True, exist_ok=True)


def conn():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username="root", password=PW, timeout=25,
              banner_timeout=45, auth_timeout=45, allow_agent=False, look_for_keys=False)
    return c


c = conn()
try:
    for i in range(120):
        _, o, _ = c.exec_command("ls /root/_ours610_done 2>/dev/null; wc -l /root/autodl-tmp/eval_ours610/*_610.jsonl 2>/dev/null", timeout=60)
        s = o.read().decode("utf-8", "replace")
        print(time.strftime("%H:%M:%S"), s.replace("\n", " | ")[:180], flush=True)
        if "_ours610_done" in s:
            break
        time.sleep(30)
    sftp = c.open_sftp()
    for f in [
        "/root/autodl-tmp/eval_ours610/xiangyu_610.jsonl",
        "/root/autodl-tmp/eval_ours610/v2facts_610.jsonl",
        "/root/_eval610_xiangyu.log",
        "/root/_eval610_v2facts.log",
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
