"""Tiny paramiko helper for the V16 C-Eval run on box 051.

Usage (from repo root, system python):
    python ops/eval/_ceval_ssh.py run "<shell command>"
    python ops/eval/_ceval_ssh.py runfile <local shell script>
    python ops/eval/_ceval_ssh.py put <local> <remote>
    python ops/eval/_ceval_ssh.py get <remote> <local>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import paramiko

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HOST = "connect.nma1.seetacloud.com"
PORT = 15553
USER = "root"
PASS = "IK//UCWl9A3/"


def connect() -> paramiko.SSHClient:
    last = None
    for attempt in range(1, 7):
        c = paramiko.SSHClient()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            c.connect(HOST, port=PORT, username=USER, password=PASS,
                      timeout=45, banner_timeout=120, auth_timeout=120,
                      look_for_keys=False, allow_agent=False)
            return c
        except (paramiko.SSHException, OSError) as e:
            last = e
            c.close()
            time.sleep(3 * attempt)
    raise SystemExit(f"connect failed x6: {last}")


def run(c: paramiko.SSHClient, cmd: str, timeout: int | None = None) -> int:
    chan = c.get_transport().open_session(timeout=60)
    chan.settimeout(timeout if timeout else None)
    chan.exec_command(cmd)
    out = b""
    err = b""
    while True:
        if chan.recv_ready():
            out += chan.recv(65536)
        if chan.recv_stderr_ready():
            err += chan.recv_stderr(65536)
        if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
            break
        time.sleep(0.05)
    rc = chan.recv_exit_status()
    if out:
        sys.stdout.write(out.decode("utf-8", "replace"))
    if err:
        sys.stdout.write("\n[stderr]\n" + err.decode("utf-8", "replace"))
    sys.stdout.write(f"\n[exit code: {rc}]\n")
    sys.stdout.flush()
    return rc


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    c = connect()
    try:
        if args[0] == "run":
            return run(c, args[1])
        if args[0] == "runfile":
            return run(c, Path(args[1]).read_text(encoding="utf-8"))
        if args[0] == "put":
            sf = c.open_sftp()
            sf.put(args[1], args[2])
            print(f"put ok {args[1]} -> {args[2]} ({sf.stat(args[2]).st_size} B)")
            sf.close()
            return 0
        if args[0] == "get":
            sf = c.open_sftp()
            sf.get(args[1], args[2])
            print(f"get ok {args[1]} -> {args[2]}")
            sf.close()
            return 0
        print(__doc__)
        return 2
    finally:
        c.close()


if __name__ == "__main__":
    raise SystemExit(main())
