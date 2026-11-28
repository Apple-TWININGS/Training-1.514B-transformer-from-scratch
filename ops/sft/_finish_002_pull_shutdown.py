# -*- coding: utf-8 -*-
"""等 002 的 needle/gsm 评测跑完 → 拉回本地 → 关机 002。"""
from __future__ import annotations

import pathlib
import time

import paramiko

HOST = "connect.nma1.seetacloud.com"
PORT = 20639
KEY = r"D:\from-laptop\.ssh\a800"
OUT = pathlib.Path(".cache/repair_evals")
OUT.mkdir(parents=True, exist_ok=True)


def conn():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username="root", key_filename=KEY, timeout=40,
              banner_timeout=60, auth_timeout=60, allow_agent=False, look_for_keys=False)
    return c


c = conn()
try:
    for i in range(80):
        _, o, _ = c.exec_command("ls /root/_repair_evals.done 2>/dev/null; tail -2 /root/_gsm_repair.log 2>/dev/null", timeout=60)
        s = o.read().decode("utf-8", "replace")
        print(time.strftime("%H:%M:%S"), s.replace("\n", " | ")[:160], flush=True)
        if "_repair_evals.done" in s:
            break
        time.sleep(20)
    sftp = c.open_sftp()
    for f in [
        "/root/autodl-tmp/eval/needle_tool_safety_repair.json",
        "/root/autodl-tmp/eval/gsm8k_tool_safety_repair.json",
        "/root/_needle_repair.log",
        "/root/_gsm_repair.log",
        "/root/_repair_evals_stdout.log",
    ]:
        try:
            sftp.get(f, str(OUT / pathlib.Path(f).name))
            print("got", pathlib.Path(f).name, flush=True)
        except Exception as ex:
            print("miss", f, str(ex)[:60], flush=True)
    sftp.close()
finally:
    c.close()

try:
    c = conn()
    c.exec_command("setsid nohup bash -c 'sleep 2; shutdown -h now' >/dev/null 2>&1 < /dev/null & echo BYE", timeout=30)
    time.sleep(2)
    c.close()
    print("002 SHUTDOWN_QUEUED", flush=True)
except Exception as ex:
    print("shutdown err", str(ex)[:100], flush=True)
print("ALL_DONE", flush=True)
