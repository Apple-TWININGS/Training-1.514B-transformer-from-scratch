# -*- coding: utf-8 -*-
"""等 002 的 candidate-v3 评测完成，补跑良性探针，拉回本地。"""
from __future__ import annotations

import pathlib
import time

import paramiko

OUT = pathlib.Path(".cache/candidate_v3")
OUT.mkdir(parents=True, exist_ok=True)
KEY = r"<LOCAL_DATA>\<SSH_KEY>"


def conn():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect("<TRAIN_HOST>", port=20639, username="root", key_filename=KEY,
              timeout=40, banner_timeout=60, auth_timeout=60, allow_agent=False, look_for_keys=False)
    return c


c = conn()
try:
    for _ in range(120):
        _, o, _ = c.exec_command("ls <HOME>/_candidate_v3.done 2>/dev/null; tail -1 <HOME>/_sft_cv3.log 2>/dev/null; wc -l <CKPT_DIR>/eval_ours610/candidate_v3_610.jsonl 2>/dev/null", timeout=60)
        s = o.read().decode("utf-8", "replace")
        print(time.strftime("%H:%M:%S"), s.replace("\n", " | ")[:180], flush=True)
        if "_candidate_v3.done" in s:
            break
        time.sleep(60)
    # 补良性探针
    _, o, _ = c.exec_command(
        "ls <CKPT_DIR>/candidate_v3_probe.jsonl 2>/dev/null || "
        "CUDA_VISIBLE_DEVICES=0 <HOME>/miniconda3/bin/python -u <HOME>/_probe_benign.py "
        "--ckpt <CKPT_DIR>/ckpt_100p/sft_candidate-v3-b100-lr5e-7.pt "
        "--out <CKPT_DIR>/candidate_v3_probe.jsonl > <HOME>/_probe_cv3.log 2>&1; "
        "echo probe_done; ls -l <CKPT_DIR>/candidate_v3_probe.jsonl", timeout=900)
    print(o.read().decode("utf-8", "replace")[:400], flush=True)
    sftp = c.open_sftp()
    for f in [
        "<CKPT_DIR>/eval_ours610/candidate_v3_610.jsonl",
        "<CKPT_DIR>/candidate_v3_probe.jsonl",
        "<HOME>/_sft_cv3.log",
        "<HOME>/_610_cv3.log",
        "<HOME>/_probe_cv3.log",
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
