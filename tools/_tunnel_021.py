# -*- coding: utf-8 -*-
"""本机 127.0.0.1:<local> → 021:<remote> 的 SSH 隧道（paramiko 实现，免交互密码）。

用途：021 上的对话页面跑在 8915，浏览器直接开 127.0.0.1 会 ERR_CONNECTION_REFUSED，
需要把本地端口转发过去。运行后保持后台常驻，浏览器开 http://127.0.0.1:8915 即可。

用法：
  python tools/_tunnel_021.py            # 默认 local 8915 → 021 8915
  python tools/_tunnel_021.py --local 18815
"""
from __future__ import annotations
import os

import argparse
import select
import socketserver
import threading

import paramiko

HOST = "<TRAIN_HOST>"
PORT = 13597
USER = "root"
PASS = os.environ.get("SSH_PASSWORD", "")
REMOTE_HOST = "127.0.0.1"


class Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        #: 浏览器会随时断开/重连，单连接异常不能影响整个隧道
        try:
            chan = self.server.transport.open_channel(
                "direct-tcpip", (REMOTE_HOST, self.server.remote_port), self.request.getpeername())
        except Exception as exc:  # noqa: BLE001
            print("open_channel failed:", exc, flush=True)
            return
        try:
            while True:
                r, _, _ = select.select([self.request, chan], [], [], 30)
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
        except (ConnectionResetError, OSError):
            pass  #: 浏览器刷新/关闭
        finally:
            try:
                chan.close()
            except Exception:  # noqa: BLE001
                pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", type=int, default=8915)
    ap.add_argument("--remote", type=int, default=8915)
    a = ap.parse_args()
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, port=PORT, username=USER, password=PASS, timeout=25,
                banner_timeout=60, auth_timeout=60, allow_agent=False, look_for_keys=False)
    tr = cli.get_transport()
    srv = Server(("127.0.0.1", a.local), Handler)
    srv.transport = tr
    srv.remote_port = a.remote
    print(f"tunnel 127.0.0.1:{a.local} -> {HOST}:{a.remote}", flush=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        while True:
            threading.Event().wait(5)
            if not tr.is_active():
                print("ssh closed", flush=True)
                return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
