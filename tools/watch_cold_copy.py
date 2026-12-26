# -*- coding: utf-8 -*-
"""Wait for 051->cold copy jobs to finish, then print verified sizes. Exits when both done."""
import time
import paramiko

HOST = "<TRAIN_HOST>"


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
        c = ssh(15553, "<REDACTED>")
        log = run(c, "cat <HOME>/_cold_extra.log <HOME>/_cold_31b.log 2>/dev/null")
        c.close()
        extra = "EXTRA_BACKUP_DONE" in log
        ckpt = "CKPT31B_COPY_DONE" in log
        print(f"[{time.strftime('%H:%M:%S')}] extra={extra} ckpt31b={ckpt}", flush=True)
        if extra and ckpt:
            c = ssh(15553, "<REDACTED>")
            src = run(c, "du -sh <CKPT_DIR>/vlm_data <CKPT_DIR>/sft_long <CKPT_DIR>/sft_ladder <CKPT_DIR>/vlm_scene <CKPT_DIR>/out <CKPT_DIR>/from002/ckpt_31b_v2 2>/dev/null")
            c.close()
            c = ssh(45932, "<REDACTED>")
            dst = run(c, "du -sh <CKPT_DIR>/from051_extra 2>/dev/null; ls -la <CKPT_DIR>/from051_extra | head -8; ls <CKPT_DIR>/from051_extra/ckpt_31b_v2 2>/dev/null | head -5; df -BG <CKPT_DIR> | tail -1")
            c.close()
            print("==SOURCE_051\n" + src, flush=True)
            print("==DEST_COLD\n" + dst, flush=True)
            print("COPY_ALL_DONE", flush=True)
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
