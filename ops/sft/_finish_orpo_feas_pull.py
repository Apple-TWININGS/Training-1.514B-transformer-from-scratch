# -*- coding: utf-8 -*-
"""等 021 的 ORPO 可行性评测包完成，拉回本地（不关机）。"""
from __future__ import annotations

import pathlib
import time

import paramiko

OUT = pathlib.Path(".cache/orpo_feas")
OUT.mkdir(parents=True, exist_ok=True)


def conn():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect("connect.nma1.seetacloud.com", port=13597, username="root", password="xM75ObpxcftH",
              timeout=25, banner_timeout=45, auth_timeout=45, allow_agent=False, look_for_keys=False)
    return c


c = conn()
try:
    for i in range(80):
        _, o, _ = c.exec_command("ls /root/_orpo_eval_done 2>/dev/null; wc -l /root/autodl-tmp/eval_ours610/base100p_610.jsonl /root/autodl-tmp/eval_ours610/sft_orpo-boundary-base100p_610.jsonl /root/autodl-tmp/orpo_probe_base100p.jsonl /root/autodl-tmp/orpo_probe_sft_orpo-boundary-base100p.jsonl 2>/dev/null", timeout=60)
        s = o.read().decode("utf-8", "replace")
        print(time.strftime("%H:%M:%S"), s.replace("\n", " | ")[:200], flush=True)
        if "_orpo_eval_done" in s:
            break
        time.sleep(20)
    sftp = c.open_sftp()
    for f in [
        "/root/autodl-tmp/eval_ours610/base100p_610.jsonl",
        "/root/autodl-tmp/eval_ours610/sft_orpo-boundary-base100p_610.jsonl",
        "/root/autodl-tmp/orpo_probe_base100p.jsonl",
        "/root/autodl-tmp/orpo_probe_sft_orpo-boundary-base100p.jsonl",
        "/root/_orpo_base.log",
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
