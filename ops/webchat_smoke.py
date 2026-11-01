# -*- coding: utf-8 -*-
"""网页冒烟测试：把 8765 的每条路由都打一遍，**任何一条超时/非 200 就非零退出**。

为什么需要：今天两次都是「改了 webchat.py，只验证了 /bench 就打住」，
结果一次是把 `/` 和 `/board` 全挡住了（do_GET 里多了一句无条件 `return`），
一次是缩进错导致服务根本起不来。人工点一下不够，得让它自己跑。

用法：python ops/webchat_smoke.py
"""
from __future__ import annotations

import sys
import urllib.request

ROUTES = ["/", "/board", "/bench", "/chat", "/bench/items", "/bench/leaderboard", "/wall"]
BASE = "http://127.0.0.1:8765"


def main() -> int:
    bad = []
    for r in ROUTES:
        try:
            with urllib.request.urlopen(BASE + r, timeout=40) as resp:
                n = len(resp.read())
                ok = resp.status == 200 and n > 500
                print(f"  {'✓' if ok else '✗'} {r:<20} {resp.status} · {n} B")
                if not ok:
                    bad.append(r)
        except Exception as exc:                        # noqa: BLE001
            print(f"  ✗ {r:<20} {type(exc).__name__}: {str(exc)[:60]}")
            bad.append(r)
    if bad:
        print(f"\n✗ 有 {len(bad)} 条路由不可用：{', '.join(bad)}")
        return 1
    print("\n✓ 全部路由正常")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
