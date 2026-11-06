# -*- coding: utf-8 -*-
"""诊断：直接看原文 repr，确定字段名与转义层数，不要猜。"""
import sys

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
SRC = "/root/autodl-tmp/corpus-v21/qa_v2"
EOS = 1

tk = Tokenizer.from_file(TOK)
for name in ("mnbvc_mnbvc2_0of8_0001.bin", "mnbvc_mnbvc2_0of8_0003.bin",
             "mnbvc_mnbvc2_1of8_0002.bin"):
    p = "%s/%s" % (SRC, name)
    arr = np.asarray(np.memmap(p, dtype=np.uint16, mode="r"), dtype=np.int64)
    ends = np.flatnonzero(arr == EOS)
    print("\n" + "=" * 78)
    print("###", name, "· 篇数", len(ends))
    for k, i in enumerate([0, len(ends) // 2, len(ends) - 1]):
        a = 0 if i == 0 else int(ends[i - 1]) + 1
        b = int(ends[i])
        d = arr[a:b]
        txt = tk.decode([int(t) for t in d])
        print("\n  -- 第 %d 篇 · %d token · %d 字符 --" % (i, len(d), len(txt)))
        print("  repr :", repr(txt[:420]))
        #: 统计可能的字段名出现次数
        for kw in ('扩展字段', '楼ID', '回复', '内容', '行号', 'md5', '问题',
                   '源链接', '回复人', '"问', '问：'):
            c = txt.count(kw)
            if c:
                print("     %-8s x%d" % (kw, c))
    del arr
