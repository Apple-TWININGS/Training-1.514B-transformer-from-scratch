# -*- coding: utf-8 -*-
"""把 002 上的训练日志同步到本地 SQLite（E:\\checkpoint\\oss-metrics.db）。

用法：python ops/metrics/ingest_logs.py [--db PATH]
"""
from __future__ import annotations
import argparse, json, pathlib, sqlite3, time, re
import paramiko

HOST = "connect.nma1.seetacloud.com"
PORT = 20639
KEY = r"D:\from-laptop\.ssh\a800"
REMOTE = {
    "log_jsonl": "/root/autodl-tmp/ckpt_a3/log.jsonl",
    "codetool_log": "/root/_a3_codetool.log",
    "fixed6_log": "/root/_a3_fixed6.log",
    "fixed3_log": "/root/_a3_fixed3.log",
    "guard_log": "/root/_ct_monitor.log",
}
LINE = re.compile(r"step (\d+) .*?loss ([\d.]+) .*?([\d,]+) tok/s .*?([\d.]+)B .*?(\S+)/(\S+) .*?gnorm ([\d.]+)")


def fetch_remote():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username="root", key_filename=KEY, timeout=60,
              allow_agent=False, look_for_keys=False)
    out = {}
    for name, path in REMOTE.items():
        sftp = c.open_sftp()
        try:
            data = sftp.open(path).read().decode("utf-8", "ignore")
            out[name] = data
        except Exception as ex:
            print("skip", name, str(ex)[:60])
        finally:
            sftp.close()
    c.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=r"E:\checkpoint\oss-metrics.db")
    a = ap.parse_args()
    db = pathlib.Path(a.db)
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS steps (
      run TEXT, step INTEGER, loss REAL, tokens INTEGER, lr REAL, bucket TEXT,
      gnorm REAL, src TEXT, PRIMARY KEY (run, step, bucket, src)
    );
    CREATE TABLE IF NOT EXISTS line_events (
      run TEXT, step INTEGER, loss REAL, tok_s INTEGER, tokens_b REAL, bucket TEXT, gnorm REAL, src TEXT
    );
    CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
    """)
    data = fetch_remote()

    # 1) 结构化 log.jsonl（最权威）
    n = 0
    for line in data.get("log_jsonl", "").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        con.execute("INSERT OR REPLACE INTO steps VALUES (?,?,?,?,?,?,?,?)",
                    ("ckpt_a3", int(r.get("step", -1)), r.get("loss"), int(r.get("tokens") or 0),
                     r.get("lr"), r.get("bucket") or r.get("profile"), r.get("gnorm"), "log.jsonl"))
        n += 1
    print("log.jsonl rows", n)

    # 2) 文本日志
    con.execute("DELETE FROM line_events")
    for src, key in (("codetool", "codetool_log"), ("fixed6", "fixed6_log"), ("fixed3", "fixed3_log")):
        m = 0
        for line in data.get(key, "").splitlines():
            mm = LINE.search(line)
            if not mm:
                continue
            con.execute("INSERT INTO line_events VALUES (?,?,?,?,?,?,?,?)",
                        (src, int(mm.group(1)), float(mm.group(2)), int(mm.group(3).replace(",", "")),
                         float(mm.group(4)), mm.group(5), float(mm.group(7)), src))
            con.execute("INSERT OR REPLACE INTO steps VALUES (?,?,?,?,?,?,?,?)",
                        (src, int(mm.group(1)), float(mm.group(2)), int(float(mm.group(4)) * 1e9),
                         None, mm.group(5), float(mm.group(7)), src))
            m += 1
        print(src, "line rows", m)

    con.execute("INSERT OR REPLACE INTO meta VALUES ('last_sync', ?)", (time.strftime("%Y-%m-%d %H:%M:%S"),))
    con.commit()
    cur = con.execute("SELECT src, COUNT(*) FROM line_events GROUP BY src")
    print("table line_events:", dict(cur.fetchall()))
    cur = con.execute("SELECT COUNT(*), MIN(step), MAX(step) FROM steps")
    print("table steps:", cur.fetchone())
    con.close()
    print("DB ->", db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

