# -*- coding: utf-8 -*-
"""Local monitor for 051 long-answer SFT + 002 v8i4 CPT. Appends to .cache/monitor_training.log."""
import json
import pathlib
import re
import time
import datetime

import paramiko

OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\monitor_training.log")
INTERVAL = 180
HOST = "connect.nma1.seetacloud.com"

def conn_pw(port, pw):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=port, username="root", password=pw, timeout=30, allow_agent=False, look_for_keys=False)
    return c

def conn_key(port, key):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=port, username="root", key_filename=key, timeout=30, allow_agent=False, look_for_keys=False)
    return c

def run(c, cmd, timeout=60):
    _i, o, e = c.exec_command(cmd, timeout=timeout)
    return (o.read() + e.read()).decode("utf-8", "ignore")

def main():
    last_051 = None
    stall = 0
    while True:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        lines = [f"[{ts}]"]
        alerts = []
        # 051 SFT
        try:
            c = conn_pw(15553, "IK//UCWl9A3/")
            txt = run(c, "tail -2 /root/_sft_long_base_v3c.log; echo ==P; pgrep -af 'python.*_sft_from_ckpt' | grep -v pgrep | wc -l; echo ==C; ls /root/autodl-tmp/ckpt_sft_long/ 2>/dev/null | tr '\\n' ' '; echo; echo ==D; df -BG /root/autodl-tmp | tail -1; echo ==F; ls -la /root/autodl-tmp/ckpt_sft_long/long-base-v3c.pt 2>/dev/null")
            c.close()
            m = re.findall(r"step (\d+)/8000 loss ([0-9.]+).*?([\d,]+) .*?token/s", txt)
            step = int(m[-1][0]) if m else -1
            loss = m[-1][1] if m else "-"
            procs = re.search(r"==P\n(\d+)", txt)
            nproc = int(procs.group(1)) if procs else -1
            ck = re.search(r"==C\n(.*)", txt)
            disk = re.search(r"(\d+)G\s+\d+%", txt)
            final = "long-base-v3c.pt\n" in txt
            lines.append(f"051 SFT step={step}/8000 loss={loss} procs={nproc} ckpts={ck.group(1).strip() if ck else '-'} free={disk.group(1) if disk else '-'}G")
            if nproc == 0 and not final:
                alerts.append("SFT_STOPPED")
            if step >= 0 and last_051 is not None and step == last_051:
                stall += 1
                if stall >= 3:
                    alerts.append("SFT_STALL")
            else:
                stall = 0
            if step >= 0:
                last_051 = step
            if disk and int(disk.group(1)) < 12:
                alerts.append("DISK_LOW_051")
            if final:
                alerts.append("SFT_DONE")
        except Exception as e:
            alerts.append("051_CONN_" + type(e).__name__)
            lines.append("051 SFT unavailable")
        # 002 CPT
        try:
            c = conn_key(20639, r"D:\from-laptop\.ssh\a800")
            txt = run(c, "tail -1 /root/_v7_full16.log; echo ==P; pgrep -fc 'train_1b_v2_smok[e]'; echo ==D; df -BG /root/autodl-tmp | tail -1")
            c.close()
            m = re.search(r"step (\d+) .*?loss ([0-9.]+)", txt)
            procs = re.search(r"==P\n(\d+)", txt)
            disk = re.search(r"(\d+)G\s+\d+%", txt)
            lines.append(f"002 CPT step={m.group(1) if m else '-'} loss={m.group(2) if m else '-'} procs={procs.group(1) if procs else '-'} free={disk.group(1) if disk else '-'}G")
            if procs and int(procs.group(1)) == 0:
                alerts.append("CPT_STOPPED")
        except Exception as e:
            alerts.append("002_CONN_" + type(e).__name__)
            lines.append("002 CPT unavailable")
        line = " | ".join(lines)
        if alerts:
            line += " | ALERT " + ",".join(alerts)
        print(line, flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if "SFT_DONE" in alerts or "SFT_STOPPED" in alerts:
            print("monitor exiting: " + line, flush=True)
            return
        time.sleep(INTERVAL)

if __name__ == "__main__":
    main()
