# -*- coding: utf-8 -*-
"""清理聊天室里 bot 串台产生的复读垃圾消息（默认只删 play 房间的复读句）。

用法：
    python ops/chatroom/_cleanup_loop.py --dry-run
    python ops/chatroom/_cleanup_loop.py
"""
from __future__ import annotations

import argparse
import pathlib
import sqlite3

DB = pathlib.Path(__file__).resolve().parent / "chatroom.db"
LOOP_MARKERS = ["明天上午九点，小安-安全答对一题", "记一朵小红花，明天上午九点"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    conn = sqlite3.connect(DB)
    rows = conn.execute("SELECT id, sender, text FROM messages WHERE room='play'").fetchall()
    targets = [r[0] for r in rows if any(m in r[2] for m in LOOP_MARKERS)]
    print(f"play 总消息 {len(rows)}，命中复读 {len(targets)} 条")
    if not targets:
        return 0
    print("范围:", targets[0], "-", targets[-1])
    if a.dry_run:
        return 0
    conn.executemany("DELETE FROM messages WHERE id=?", [(i,) for i in targets])
    conn.commit()
    left = conn.execute("SELECT COUNT(*) FROM messages WHERE room='play'").fetchone()[0]
    print(f"已删除 {len(targets)} 条；play 剩余 {left} 条")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
