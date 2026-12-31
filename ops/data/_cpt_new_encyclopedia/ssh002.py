"""Minimal paramiko helper for 002 (connect.nma1.seetacloud.com:20639, root, key a800).

Usage:
  python ssh002.py run "<cmd>"            run a shell command, stream output
  python ssh002.py put <local> <remote>   upload file
  python ssh002.py get <remote> <local>   download file
"""
import sys
import os
import time
import paramiko

HOST = "connect.nma1.seetacloud.com"
PORT = 20639
USER = "root"
KEY = "D:/from-laptop/.ssh/a800"


def connect(retries=4):
    last = None
    for i in range(retries):
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(HOST, port=PORT, username=USER, key_filename=KEY,
                      timeout=30, banner_timeout=30, auth_timeout=30,
                      look_for_keys=False, allow_agent=False)
            tr = c.get_transport()
            tr.set_keepalive(20)
            return c
        except Exception as e:  # noqa
            last = e
            print(f"[connect retry {i}] {type(e).__name__}: {e}", file=sys.stderr)
            time.sleep(3)
    raise last


def run(cmd, timeout=None, client=None, quiet=False):
    own = client is None
    c = client or connect()
    try:
        ch = c.get_transport().open_session()
        ch.settimeout(timeout)
        ch.exec_command(cmd)
        out_parts = []
        err_parts = []
        while True:
            if ch.recv_ready():
                d = ch.recv(65536)
                if not quiet:
                    sys.stdout.buffer.write(d)
                    sys.stdout.buffer.flush()
                out_parts.append(d)
            if ch.recv_stderr_ready():
                d = ch.recv_stderr(65536)
                if not quiet:
                    sys.stderr.buffer.write(d)
                    sys.stderr.buffer.flush()
                err_parts.append(d)
            if ch.exit_status_ready() and not ch.recv_ready() and not ch.recv_stderr_ready():
                break
            if ch.recv_ready() or ch.recv_stderr_ready():
                continue
            time.sleep(0.005)
        rc = ch.recv_exit_status()
        return rc, b"".join(out_parts), b"".join(err_parts)
    finally:
        if own:
            c.close()


def run_text(cmd, timeout=None, client=None):
    rc, out, err = run(cmd, timeout=timeout, client=client, quiet=True)
    return rc, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


def put(local, remote, client=None):
    own = client is None
    c = client or connect()
    try:
        sftp = c.open_sftp()
        sftp.put(local, remote)
        sftp.close()
        return os.path.getsize(local)
    finally:
        if own:
            c.close()


def get(remote, local, client=None):
    own = client is None
    c = client or connect()
    try:
        os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
        sftp = c.open_sftp()
        sftp.get(remote, local)
        sftp.close()
        return os.path.getsize(local)
    finally:
        if own:
            c.close()


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "run":
        cmd = sys.argv[2]
        start = time.time()
        c = connect()
        try:
            rc, out, err = run(cmd, client=c)
        finally:
            c.close()
        print(f"\n[ssh002 exit={rc} elapsed={time.time()-start:.1f}s]", file=sys.stderr)
        sys.exit(rc)
    elif action == "put":
        n = put(sys.argv[2], sys.argv[3])
        print(f"uploaded {n} bytes -> {sys.argv[3]}")
    elif action == "get":
        n = get(sys.argv[2], sys.argv[3])
        print(f"downloaded {n} bytes -> {sys.argv[3]}")
    else:
        raise SystemExit("unknown action")
