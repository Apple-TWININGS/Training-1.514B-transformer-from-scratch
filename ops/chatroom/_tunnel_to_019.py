# -*- coding: utf-8 -*-
"""把 019 的 localhost:18765 反向转发到本机 127.0.0.1:18765（chatroom）。

用途：chatroom 服务端在本机；019 上的 model_bot 需要访问它。
在本机运行本脚本（后台常驻），019 上即可用 http://127.0.0.1:18765 访问本机群聊。

用法：
    python ops/chatroom/_tunnel_to_019.py --port 18765
"""
from __future__ import annotations
import os

import argparse
import select
import socket
import threading
import time

import paramiko

HOST = "<TRAIN_HOST>"
SSH_PORT = 41577
USER = "root"
PASSWORD = os.environ.get("SSH_PASSWORD", "")


def handle(chan, local_port: int) -> None:
    try:
        sock = socket.create_connection(("127.0.0.1", local_port))
    except Exception as ex:
        print("local connect err", ex, flush=True)
        chan.close()
        return
    try:
        while True:
            r, _, _ = select.select([sock, chan], [], [], 60)
            if sock in r:
                data = sock.recv(8192)
                if not data:
                    break
                chan.sendall(data)
            if chan in r:
                data = chan.recv(8192)
                if not data:
                    break
                sock.sendall(data)
    except Exception:
        pass
    finally:
        try:
            chan.close()
        except Exception:
            pass
        sock.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18765)
    a = ap.parse_args()
    while True:
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(HOST, port=SSH_PORT, username=USER, password=PASSWORD,
                           timeout=25, banner_timeout=45, auth_timeout=45, allow_agent=False, look_for_keys=False)
            tr = client.get_transport()
            assert tr
            tr.request_port_forward("127.0.0.1", a.port)
            print(f"[tunnel] 019:127.0.0.1:{a.port} -> localhost:{a.port}", flush=True)
            while True:
                chan = tr.accept(1000)
                if chan is None:
                    if not tr.is_active():
                        break
                    continue
                threading.Thread(target=handle, args=(chan, a.port), daemon=True).start()
        except Exception as ex:
            print("[tunnel] err", ex, "retry in 5s", flush=True)
            time.sleep(5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
