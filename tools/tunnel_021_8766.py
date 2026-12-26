# -*- coding: utf-8 -*-
"""本机 8766 → 021:8766 的参数隧道（021 只有密码，没法用 ssh -L 非交互）。

用途：中台（8077）的 openai_compat 固定请求 http://127.0.0.1:8766/ask；
      021 上 serve_1p5b_ask.py 监听 127.0.0.1:8766。这个脚本把本地 8766
      通过 paramiko direct-tcpip 转到 021 的 8766。

用法（后台常驻）：
  python tools/tunnel_021_8766.py
"""
from __future__ import annotations
import os

import select
import socket
import socketserver
import sys
import threading
import time

import paramiko

HOST = "<TRAIN_HOST>"
PORT = 13597
USER = "root"
PASSWORD = os.environ.get("SSH_PASSWORD", "")
REMOTE_HOST = "127.0.0.1"
REMOTE_PORT = 8766
LOCAL_PORT = 8766

_transport: paramiko.Transport | None = None
_lock = threading.Lock()


def get_transport() -> paramiko.Transport:
    global _transport
    with _lock:
        if _transport is not None and _transport.is_active():
            return _transport
        sock = socket.create_connection((HOST, PORT), timeout=20)
        t = paramiko.Transport(sock)
        t.banner_timeout = 30
        t.connect(username=USER, password=PASSWORD)
        _transport = t
        print(f"[tunnel] connected {HOST}:{PORT}", flush=True)
        return t


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            t = get_transport()
            chan = t.open_channel("direct-tcpip", (REMOTE_HOST, REMOTE_PORT), self.request.getpeername())
        except Exception as e:  # noqa: BLE001
            print(f"[tunnel] open failed: {type(e).__name__}: {e}", flush=True)
            return
        try:
            while True:
                r, _, _ = select.select([self.request, chan], [], [], 600)
                if not r:
                    break
                if self.request in r:
                    data = self.request.recv(65536)
                    if not data:
                        break
                    chan.sendall(data)
                if chan in r:
                    data = chan.recv(65536)
                    if not data:
                        break
                    self.request.sendall(data)
        except Exception:
            pass
        finally:
            try:
                chan.close()
            except Exception:
                pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    srv = Server(("127.0.0.1", LOCAL_PORT), Handler)
    print(f"[tunnel] 127.0.0.1:{LOCAL_PORT} -> {HOST}:{PORT} -> {REMOTE_HOST}:{REMOTE_PORT}", flush=True)
    while True:
        try:
            get_transport()
        except Exception as e:  # noqa: BLE001
            print(f"[tunnel] connect retry: {type(e).__name__}: {e}", flush=True)
            time.sleep(5)
            continue
        break
    srv.serve_forever()


if __name__ == "__main__":
    main()
