"""流式解析 1.9 GB JSON 数组的正确做法：`JSONDecoder.raw_decode` 增量推进。

上一版用「括号计数 + 跨块保留」有 bug：块尾对象未闭合时把 `start` 置 -1，
导致该对象后续闭合时不被识别，扫到 26 万条就误判 EOF（实际 135 万条）。

正确做法：缓冲区里找 `{`，用 raw_decode 解一个对象；若报错说明不完整，
再读一块继续。解码成功就后移游标。

    py json_stream.py <file>            # 自测：打印条数与首末 id
"""
from __future__ import annotations

import json
import sys


def iter_objects(path: str, chunk_mb: int = 32):
    dec = json.JSONDecoder()
    with open(path, encoding="utf-8", errors="replace") as f:
        buf = ""
        pos = 0
        started = False
        while True:
            #: 先尝试解析缓冲区内已有的对象
            while True:
                i = buf.find("{", pos)
                if i < 0:
                    break
                #: 外层数组的 '['
                pos = i
                try:
                    obj, end = dec.raw_decode(buf, pos)
                except ValueError:
                    break                       #: 不完整，等下一块
                yield obj
                pos = end
            #: 补数据
            chunk = f.read(chunk_mb << 20)
            if not chunk:
                return
            if pos > 8 << 20:                   #: 丢掉已消费的前缀，控制内存
                buf = buf[pos:]
                pos = 0
            buf += chunk


if __name__ == "__main__":
    p = sys.argv[1]
    n = 0
    first = last = None
    for o in iter_objects(p):
        if first is None:
            first = o
        last = o
        n += 1
    print(f"对象数 {n:,}")
    print(f"首: {str(first)[:120]}")
    print(f"末: {str(last)[:120]}")
