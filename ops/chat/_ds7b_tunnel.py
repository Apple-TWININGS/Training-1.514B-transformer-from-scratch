# -*- coding: utf-8 -*-
"""本机 SSH 隧道：127.0.0.1:7861 → 15553 的 127.0.0.1:7861（陈深-7B 聊天页）。

起法：python ops/chat/_ds7b_tunnel.py（后台常驻；断了会自动重连 SSH）。
"""
from __future__ import annotations

import select
import socket
import threading
import time

import paramiko

HOST, PORT = 'connect.nma1.seetacloud.com', 15553
USER, PASSWORD = 'root', 'IK//UCWl9A3/'
LOCAL = ('127.0.0.1', 7861)
REMOTE = ('127.0.0.1', 7861)


def _pipe(a, b):
    try:
        while True:
            r, _, _ = select.select([a, b], [], [], 60)
            if not r:
                continue
            for s in r:
                data = s.recv(65536)
                if not data:
                    return
                (b if s is a else a).sendall(data)
    except Exception:  # noqa: BLE001
        pass
    finally:
        for s in (a, b):
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass


def _connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)
    t = c.get_transport()
    t.set_keepalive(30)
    return c, t


def _handle(conn, transport):
    try:
        ch = transport.open_channel('direct-tcpip', REMOTE, conn.getpeername())
    except Exception:  # noqa: BLE001
        conn.close()
        return
    _pipe(conn, ch)


def main():
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(LOCAL)
    srv.listen(16)
    srv.settimeout(2.0)
    print(f'[tunnel] {LOCAL} -> {REMOTE}', flush=True)
    while True:
        try:
            c, t = _connect()
        except Exception as exc:  # noqa: BLE001
            print('[tunnel] ssh connect failed:', exc, flush=True)
            time.sleep(5)
            continue
        print('[tunnel] ssh connected', flush=True)
        try:
            while t.is_active():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=_handle, args=(conn, t), daemon=True).start()
            print('[tunnel] transport down, reconnecting', flush=True)
        except Exception as exc:  # noqa: BLE001
            print('[tunnel] loop error:', exc, flush=True)
        finally:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        time.sleep(3)


if __name__ == '__main__':
    main()
