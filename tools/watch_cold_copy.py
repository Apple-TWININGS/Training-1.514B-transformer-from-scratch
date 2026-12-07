# -*- coding: utf-8 -*-
"""Wait for 051->cold copy jobs to finish, then print verified sizes. Exits when both done."""
import time
import paramiko

HOST = "connect.nma1.seetacloud.com"


def ssh(port, pw):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=port, username="root", password=pw, timeout=30,
              allow_agent=False, look_for_keys=False)
    return c


def run(c, cmd, t=60):
    _i, o, e = c.exec_command(cmd, timeout=t)
    return (o.read() + e.read()).decode("utf-8", "ignore")


def main():
    while True:
        c = ssh(15553, "IK//UCWl9A3/")
        log = run(c, "cat /root/_cold_extra.log /root/_cold_31b.log 2>/dev/null")
        c.close()
        extra = "EXTRA_BACKUP_DONE" in log
        ckpt = "CKPT31B_COPY_DONE" in log
        print(f"[{time.strftime('%H:%M:%S')}] extra={extra} ckpt31b={ckpt}", flush=True)
        if extra and ckpt:
            c = ssh(15553, "IK//UCWl9A3/")
            src = run(c, "du -sh /root/autodl-tmp/vlm_data /root/autodl-tmp/sft_long /root/autodl-tmp/sft_ladder /root/autodl-tmp/vlm_scene /root/autodl-tmp/out /root/autodl-tmp/from002/ckpt_31b_v2 2>/dev/null")
            c.close()
            c = ssh(45932, "/y7FhHTLbims")
            dst = run(c, "du -sh /root/autodl-tmp/from051_extra 2>/dev/null; ls -la /root/autodl-tmp/from051_extra | head -8; ls /root/autodl-tmp/from051_extra/ckpt_31b_v2 2>/dev/null | head -5; df -BG /root/autodl-tmp | tail -1")
            c.close()
            print("==SOURCE_051\n" + src, flush=True)
            print("==DEST_COLD\n" + dst, flush=True)
            print("COPY_ALL_DONE", flush=True)
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
