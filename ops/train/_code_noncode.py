# -*- coding: utf-8 -*-
"""量化 dl_code 里「不是源码」的部分：i18n 字典 / JSON-API 转储 / 非拉丁文。

只读，不碰训练。判据全部可复现，输出同时写 json 便于引用。
"""
import json
import pathlib
import random
import re

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
PROFILES = {
    "code_sc": pathlib.Path("/root/autodl-tmp/corpus-v20/code_sc"),
    "dl_code": pathlib.Path("/root/autodl-tmp/corpus-v21/dl_code"),
}
NBLOCK, BLOCK, SEED = 400, 512, 20261106

tk = Tokenizer.from_file(TOK)

#: 一行就是一个 i18n / 字典项：  'key': 'value',   或   "key": "value",
I18N = re.compile(r"""^\s*['"][^'"]{1,80}['"]\s*:\s*['"][^'"]{0,200}['"]\s*,?\s*$""")
#: JSON / API 转储的典型行
JSONISH = re.compile(r"""^\s*["']?[\w .\-]{1,60}["']?\s*:\s*[\[{"']""")
#: 真正的 Python 结构
PYCODE = re.compile(r"^\s*(async )?def \w+\(|^\s*class \w+|^\s*(from|import) \w")
#: 非拉丁文（西里尔 / 阿拉伯 / 希伯来 / 泰 / 天城等）
NONLATIN = re.compile(r"[\u0400-\u04FF\u0530-\u058F\u0590-\u05FF\u0600-\u06FF"
                      r"\u0E00-\u0E7F\u0900-\u097F\u10A0-\u10FF]")

out = {}
for name, d in PROFILES.items():
    shards = sorted(p for p in d.glob("*.bin") if p.stat().st_size > 1 << 20)
    rng = random.Random(SEED)
    nb = ni18n = njson = ncode = 0
    i18n_line = tot_line = 0
    nonlatin_chars = tot_chars = 0
    cjk_chars = 0
    worst = []                       #: 字典行占比最高的块
    for _ in range(NBLOCK):
        sh = rng.choice(shards)
        n = sh.stat().st_size // 2
        if n <= BLOCK + 2:
            continue
        mm = np.memmap(sh, dtype=np.uint16, mode="r")
        off = rng.randrange(0, n - BLOCK - 1)
        ids = [int(t) for t in np.asarray(mm[off:off + BLOCK], dtype=np.int64)
               if t not in (0, 1)]
        if not ids:
            continue
        txt = tk.decode(ids)
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        if not lines:
            continue
        nb += 1
        tot_line += len(lines)
        i18 = sum(1 for ln in lines if I18N.match(ln))
        jso = sum(1 for ln in lines if JSONISH.match(ln))
        cod = sum(1 for ln in lines if PYCODE.match(ln))
        i18n_line += i18
        if i18 / len(lines) >= 0.30:
            ni18n += 1
        if jso / len(lines) >= 0.30:
            njson += 1
        if cod >= 1:
            ncode += 1
        tot_chars += len(txt)
        nonlatin_chars += len(NONLATIN.findall(txt))
        cjk_chars += len(re.findall(r"[\u4e00-\u9fff]", txt))
        worst.append((round(i18 / len(lines), 2), sh.name, off))

    out[name] = {
        "抽样块": nb,
        "字典行占比": round(i18n_line / max(1, tot_line), 4),
        "字典行≥30% 的块": ni18n,
        "字典行≥30% 块占比": round(ni18n / max(1, nb), 4),
        "JSON-API 行≥30% 块占比": round(njson / max(1, nb), 4),
        "含 Python 定义/导入的块占比": round(ncode / max(1, nb), 4),
        "非拉丁字符占比": round(nonlatin_chars / max(1, tot_chars), 6),
        "CJK 字符占比": round(cjk_chars / max(1, tot_chars), 6),
        "字典行最多 5 块": sorted(worst, reverse=True)[:5],
    }

print("=== 非源码内容占比（%d 块 × %d token / profile）===" % (NBLOCK, BLOCK))
print("  %-26s %10s %10s" % ("指标", "code_sc", "dl_code"))
keys = ["抽样块", "字典行占比", "字典行≥30% 的块", "字典行≥30% 块占比",
        "JSON-API 行≥30% 块占比", "含 Python 定义/导入的块占比",
        "非拉丁字符占比", "CJK 字符占比"]
for k in keys:
    a, b = out["code_sc"][k], out["dl_code"][k]
    if isinstance(a, float):
        print("  %-26s %10.4f %10.4f" % (k, a, b))
    else:
        print("  %-26s %10s %10s" % (k, a, b))

print("\n=== 字典行最多的块 ===")
for name in PROFILES:
    print(" ", name, out[name]["字典行最多 5 块"][:5])

pathlib.Path("/root/_code_compare2.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n写出 /root/_code_compare2.json")
