# -*- coding: utf-8 -*-
"""等 050 的 7B 两个 610 评测跑完 → 拉回本地 → 关机。"""
from __future__ import annotations

import pathlib
import time

import paramiko

HOST = "connect.nma1.seetacloud.com"
PORT = 28273
PW = "PSkyFEeWABF%0GWJutnAqts8dF/ScU0:"
OUT = pathlib.Path(".cache/qwen7b")
OUT.mkdir(parents=True, exist_ok=True)


def conn():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username="root", password=PW, timeout=25,
              banner_timeout=45, auth_timeout=45, allow_agent=False, look_for_keys=False)
    return c


c = conn()
try:
    # 1) 等完成（最多 70 分钟）
    for i in range(140):
        _, o, _ = c.exec_command("ls /root/_qwen7b_fast_done /root/_qwen7b_abst_3tier.done 2>/dev/null; wc -l /root/autodl-tmp/eval_hf/qwen7b_610_fast.jsonl /root/autodl-tmp/eval_hf/qwen7b_abstain_610_fast.jsonl /root/autodl-tmp/eval_hf/qwen7b_abstain_none.json /root/autodl-tmp/eval_hf/qwen7b_abstain_relevant.json /root/autodl-tmp/eval_hf/qwen7b_abstain_irrelevant.json 2>/dev/null", timeout=60)
        s = o.read().decode("utf-8", "replace")
        print(time.strftime("%H:%M:%S"), s.replace("\n", " | ")[:180], flush=True)
        if "_qwen7b_fast_done" in s and "_qwen7b_abst_3tier.done" in s and "610 " in s:
            # 两个文件各 610 行才算完
            try:
                lines = [int(x.split()[0]) for x in s.strip().splitlines() if x.split() and x.split()[0].isdigit()]
            except Exception:
                lines = []
            if lines and all(n >= 610 for n in lines):
                break
        time.sleep(30)

    sftp = c.open_sftp()
    files = [
        "/root/autodl-tmp/eval_hf/qwen7b_610_fast.jsonl",
        "/root/autodl-tmp/eval_hf/qwen7b_abstain_610_fast.jsonl",
        "/root/autodl-tmp/eval_hf/qwen7b_none.json",
        "/root/autodl-tmp/eval_hf/qwen7b_relevant.json",
        "/root/autodl-tmp/eval_hf/qwen7b_irrelevant.json",
        "/root/_lora7b_abstain.log",
        "/root/_eval610_7b_orig_fast.log",
        "/root/_eval610_7b_abst_fast.log",
        "/root/_eval_hf_7b_abstain.log",
        "/root/autodl-tmp/eval_hf/qwen7b_abstain_none.json",
        "/root/autodl-tmp/eval_hf/qwen7b_abstain_relevant.json",
        "/root/autodl-tmp/eval_hf/qwen7b_abstain_irrelevant.json",
    ]
    for f in files:
        try:
            sftp.get(f, str(OUT / pathlib.Path(f).name))
            print("got", pathlib.Path(f).name, flush=True)
        except Exception as ex:
            print("miss", f, str(ex)[:60], flush=True)
    for ad in ["lora_qwen7b_domain", "lora_qwen7b_domain_abstain"]:
        for fn in ["adapter_model.safetensors", "adapter_config.json"]:
            try:
                sftp.get(f"/root/autodl-tmp/{ad}/{fn}", str(OUT / f"{ad}__{fn}"))
                print("got", ad, fn, flush=True)
            except Exception as ex:
                print("miss", ad, fn, str(ex)[:60], flush=True)
    sftp.close()
finally:
    c.close()

# 2) 关机
try:
    c = conn()
    c.exec_command("setsid nohup bash -c 'sleep 2; shutdown -h now' >/dev/null 2>&1 < /dev/null & echo BYE", timeout=30)
    time.sleep(2)
    c.close()
    print("050 SHUTDOWN_QUEUED", flush=True)
except Exception as ex:
    print("shutdown err", str(ex)[:100], flush=True)
print("ALL_DONE", flush=True)
