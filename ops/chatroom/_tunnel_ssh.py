# -*- coding: utf-8 -*-
"""通用反向隧道：把远端机器的 127.0.0.1:<port> 转发到本机同端口。

用于让 019/002 上的 model_bot 访问本机的 chatroom 服务。

用法（在 002 上开一条）：
    python ops/chatroom/_tunnel_ssh.py --ssh-port 20639 --ssh-key "D:\\from-laptop\\.ssh\\a800" --port 18765

用法（在 019 上开一条）：
    python ops/chatroom/_tunnel_ssh.py --ssh-port 41577 --ssh-password "Y1rJaanWr/k+" --port 18765
"""
from __future__ import annotations

import argparse
import select
import socket
import threading
import time

import paramiko

HOST = "connect.nma1.seetacloud.com"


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
    ap.add_argument("--ssh-port", type=int, required=True)
    ap.add_argument("--ssh-key", default=None)
    ap.add_argument("--ssh-password", default=None)
    a = ap.parse_args()
    while True:
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            kw = dict(port=a.ssh_port, username="root", timeout=25, banner_timeout=45,
                      auth_timeout=45, allow_agent=False, look_for_keys=False)
            if a.ssh_key:
                kw["key_filename"] = a.ssh_key
            else:
                kw["password"] = a.ssh_password
            client.connect(HOST, **kw)
            tr = client.get_transport()
            assert tr
            tr.request_port_forward("127.0.0.1", a.port)
            print(f"[tunnel] remote :{a.ssh_port} 127.0.0.1:{a.port} -> localhost:{a.port}", flush=True)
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
