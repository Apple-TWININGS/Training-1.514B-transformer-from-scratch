# -*- coding: utf-8 -*-
"""Resumable parallel HTTP range downloader (curl per chunk) for 002.

Usage: dl_par.py URL OUT SIZE [workers=24] [chunk_mb=8] [sha256=...] [md5=...]
Writes OUT.part and renames to OUT when complete. Logs progress.
"""
import os, sys, time, hashlib, subprocess, concurrent.futures as cf, threading

url, out, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 24
chunk = (int(sys.argv[5]) if len(sys.argv) > 5 else 8) * 1024 * 1024
want_sha256 = sys.argv[6] if len(sys.argv) > 6 else ""
want_md5 = sys.argv[7] if len(sys.argv) > 7 else ""

part = out + ".part"
os.makedirs(os.path.dirname(out), exist_ok=True)
if os.path.exists(part) and os.path.getsize(part) != size:
    os.remove(part)
if not os.path.exists(part):
    with open(part, "wb") as f:
        f.truncate(size)

nchunks = (size + chunk - 1) // chunk
done_dir = part + ".done"
os.makedirs(done_dir, exist_ok=True)
lock = threading.Lock()
state = {"bytes": 0, "chunks": 0, "fail": 0}


def fetch(i):
    s = i * chunk
    e = min(size, s + chunk) - 1
    want = e - s + 1
    marker = os.path.join(done_dir, f"{i:06d}")
    if os.path.exists(marker):
        with lock:
            state["bytes"] += want
            state["chunks"] += 1
        return True
    tmp = os.path.join(done_dir, f"{i:06d}.tmp.{os.getpid()}.{threading.get_ident()}")
    for attempt in range(6):
        try:
            r = subprocess.run(
                ["curl", "-sL", "--http1.1", "--connect-timeout", "20", "--max-time", "900",
                 "--retry", "2", "--retry-delay", "2", "-r", f"{s}-{e}", "-o", tmp, url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=960)
            if os.path.exists(tmp) and os.path.getsize(tmp) == want:
                with open(part, "r+b") as f:
                    f.seek(s)
                    f.write(open(tmp, "rb").read())
                open(marker, "wb").close()
                os.remove(tmp)
                with lock:
                    state["bytes"] += want
                    state["chunks"] += 1
                return True
        except Exception as ex:
            pass
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        time.sleep(2 + attempt * 3)
    with lock:
        state["fail"] += 1
    print(f"[FAIL] chunk {i} range {s}-{e}", flush=True)
    return False


t0 = time.time()
last = t0
with cf.ThreadPoolExecutor(max_workers=workers) as ex:
    futs = {ex.submit(fetch, i): i for i in range(nchunks)}
    for fut in cf.as_completed(futs):
        fut.result()
        now = time.time()
        if now - last >= 20:
            with lock:
                b, c, fl = state["bytes"], state["chunks"], state["fail"]
            el = now - t0
            print(f"[{time.strftime('%H:%M:%S')}] chunks {c}/{nchunks} bytes {b/1e6:.1f}/{size/1e6:.1f}MB "
                  f"speed {b/el/1e6:.2f}MB/s fail {fl}", flush=True)
            last = now

with lock:
    b, c, fl = state["bytes"], state["chunks"], state["fail"]
print(f"[DONE-CHUNKS] {c}/{nchunks} bytes {b} fail {fl} elapsed {time.time()-t0:.0f}s", flush=True)
if c == nchunks and fl == 0:
    if os.path.getsize(part) != size:
        print("SIZE MISMATCH", os.path.getsize(part), size)
        sys.exit(2)
    if want_md5:
        h = hashlib.md5()
        with open(part, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        got = h.hexdigest()
        print("md5", got, "want", want_md5, "OK" if got.lower() == want_md5.lower() else "MISMATCH", flush=True)
        if got.lower() != want_md5.lower():
            sys.exit(3)
    if want_sha256:
        h = hashlib.sha256()
        with open(part, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        got = h.hexdigest()
        print("sha256", got, "want", want_sha256, "OK" if got.lower() == want_sha256.lower() else "MISMATCH", flush=True)
        if got.lower() != want_sha256.lower():
            sys.exit(3)
    os.replace(part, out)
    print("[RENAMED]", out, flush=True)
else:
    print("[ERROR] incomplete", flush=True)
    sys.exit(1)
