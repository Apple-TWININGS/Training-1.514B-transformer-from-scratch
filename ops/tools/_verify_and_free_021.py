# -*- coding: utf-8 -*-
"""核对 019 上的副本与 021 原文件大小一致后，删除 021 上的副本（2026-11-21）"""
import paramiko

FILES = [
    "ckpt1p5/sft_v7b.pt.step4750.pt",
    "ckpt1p5/sft_v7b.pt.step9500.pt",
    "ckpt1p5/sft_v7b.pt.step14250.pt",
    "ckpt1p5/sft_v7.pt.step19000.pt",
    "ckpt1p5/sft_v5.pt",
    "ckpt1p5/base_768.pt",
]
DIRS = ["hf/local-SmolLM2-1.7B-Instruct"]
EXTRA = ["Laniakea-1.5B-q8-test.gguf"]


def size_021(p):
    c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect("connect.nma1.seetacloud.com", port=13597, username="root",
              password="xM75ObpxcftH", timeout=30, banner_timeout=30)
    i, o, e = c.exec_command(f"du -sb /root/autodl-tmp/{p} 2>/dev/null | cut -f1", timeout=120)
    v = o.read().decode().strip()
    c.close()
    return int(v) if v.isdigit() else 0


def dirsize_019(p):
    c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect("connect.nma1.seetacloud.com", port=41577, username="root",
              password="Y1rJaanWr/k+", timeout=30, banner_timeout=30)
    i, o, e = c.exec_command(f"du -sb /root/autodl-tmp/from021/{p} 2>/dev/null | cut -f1", timeout=300)
    v = o.read().decode().strip()
    c.close()
    return int(v) if v.isdigit() else 0


def main() -> None:
    c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect("connect.nma1.seetacloud.com", port=13597, username="root",
              password="xM75ObpxcftH", timeout=40, banner_timeout=40)
    freed = 0
    for p in FILES:
        remote = size_021(p)
        local = dirsize_019(p.split("/")[-1])
        ok = remote and local and abs(remote - local) < 1024
        print(f"{p:<42} 021={remote/1e9:6.2f}G 019={local/1e9:6.2f}G → {'删' if ok else '跳过'}")
        if ok:
            c.exec_command(f"rm -f /root/autodl-tmp/{p}", timeout=120)[1].read()
            freed += remote
    for p in DIRS:
        remote = size_021(p)
        local = dirsize_019(p.split("/")[-1])
        ok = remote and local and abs(remote - local) / max(1, remote) < 0.02
        print(f"{p:<42} 021={remote/1e9:6.2f}G 019={local/1e9:6.2f}G → {'删' if ok else '跳过'}")
        if ok:
            c.exec_command(f"rm -rf /root/autodl-tmp/{p}", timeout=300)[1].read()
            freed += remote
    for p in EXTRA:
        remote = size_021(p)
        local = dirsize_019(p)
        ok = remote and local and abs(remote - local) < 1024
        print(f"{p:<42} 021={remote/1e9:6.2f}G 019={local/1e9:6.2f}G → {'删' if ok else '跳过'}")
        if ok:
            c.exec_command(f"rm -f /root/autodl-tmp/{p}", timeout=120)[1].read()
            freed += remote
    i, o, e = c.exec_command("df -h /root/autodl-tmp | tail -1", timeout=60)
    print(f"\n021 共释放 {freed/1e9:.1f} GB · {o.read().decode().strip()}")
    c.close()


if __name__ == "__main__":
    main()
