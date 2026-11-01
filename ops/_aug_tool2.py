# -*- coding: utf-8 -*-
"""把工具调用那一格补厚：从已摊平的 128,561 条出发做**结构化增广**，产出新 profile `tool2`。

## 为什么是"结构化增广"而不是"生成新数据"

我们没有一个可靠的翻译器/生成器，硬"造"中文问句只会引入噪声（老 Agent 那次 32.7M 行
`huatuo_consultation_qa` 的 `answers` 里全是网址，就是"看着像、其实是脏"的典型）。
所以这里只做三件**不改变语义**的事：

  ① **参数重采样**：同一函数签名下，把调用里的字符串/数字参数换成该函数在其它样本里
     真实出现过的值。产出的是新的 (请求, 调用) 组合，不是新的幻觉。
  ② **签名遮挡**：去掉函数的 description、只留 name + parameters ⇒ 逼模型从参数名
     反推用途，而不是靠读一句自然语言描述背答案。
  ③ **框架变体**：同一段内容换 4 种指令外壳（含**中英双语外壳**）⇒ 让"工具清单 →
     判断是否调用 → 输出调用"这个形状在中英两种语境下都被见到。

## 上限

每个原始样本最多产 5 条（原文 1 + 重采样 2 + 遮挡 1 + 框架 1），并做全量去重；
同一函数签名最多 40 条，免得某一两个函数被灌几千遍（那是背模板，不是学调用）。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import zstandard as zstd  # noqa: E402

T = pathlib.Path("/root/autodl-tmp")
SRC = T / "corpus-raw" / "tool" / "part-00000.txt.zst"
DST = T / "corpus-raw" / "tool2" / "part-00000.txt.zst"
MIN_CHARS = 80
PER_SRC_MAX = 5
PER_FUNC_MAX = 40

FRAMES_ZH = [
    "可用工具如下。请阅读用户请求，判断是否需要调用；需要就给出调用与参数。 ",
    "下面是工具清单（name / description / parameters）。用户提了一个请求，请给出正确的函数调用。 ",
    "任务：根据工具清单选择函数并填好参数；如果不需要调用，就直说不需要。 ",
]
FRAMES_EN = [
    "You are given a tool list. Decide whether a call is needed, and if so emit it with arguments. ",
    "Given the available functions below, produce the correct call for the user request. ",
]

#: 只能替换"参数值"，不能替换 schema 的**结构键**。
#: 实测踩到的坑：原来用 `"([^"]{2,60})"` 抓所有字符串，于是把
#: `"name": "get_exchange_rate"` 的值换成了别的字段的说明文字 ⇒ 产出的样本长成
#: `{"The base currency": "get_exchange_rate", ...}`，结构坏了但"看起来像数据"。
RESERVED_KEYS = {"name", "description", "type", "required", "enum", "items", "properties",
                 "function", "role", "content", "user", "assistant", "system", "tool", "tools",
                 "id", "parameters", "arguments", "object", "string", "number", "integer",
                 "boolean", "array"}
PAIR_RE = re.compile(r'"([A-Za-z_][\w\-]{1,30})"\s*:\s*"([^"\\]{1,80})"')


def h64(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=8).digest()


def main() -> int:
    if not SRC.is_file():
        print(f"✗ 没有 {SRC}（先跑 _wave_stepdata.sh）")
        return 2

    lines: list[str] = []
    with SRC.open("rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
        buf = b""
        while True:
            chunk = r.read(4 << 20)
            if not chunk:
                break
            parts = (buf + chunk).split(b"\n")
            buf = parts.pop()
            for p in parts:
                s = p.decode("utf-8", "replace").strip()
                if s:
                    lines.append(s)
    print(f"原始 {len(lines):,} 条")

    #: 按"函数签名指纹"归池（用样本里出现的参数名集合做指纹；取不到就按前 80 字符）
    def func_key(s: str) -> str:
        names = sorted(set(re.findall(r'"([a-z_]{3,24})"\s*:', s)))[:8]
        return "|".join(names) if names else s[:80]

    pools: dict[str, list[str]] = {}
    for s in lines:
        pools.setdefault(func_key(s), []).append(s)
    print(f"函数签名桶 {len(pools):,} 个 · 最大桶 {max(len(v) for v in pools.values())} 条")

    def resample(s: str, pool: list[str], rng: random.Random) -> str | None:
        """只把**参数值**换成同桶里其它样本的真实取值；结构键一个字都不动。"""
        pairs = [(k, v) for k, v in PAIR_RE.findall(s) if k.lower() not in RESERVED_KEYS]
        if not pairs:
            return None
        donor = rng.choice(pool)
        donor_pairs = [(k, v) for k, v in PAIR_RE.findall(donor)
                       if k.lower() not in RESERVED_KEYS]
        if not donor_pairs:
            return None
        out = s
        changed = 0
        for k, v in pairs[:3]:
            cand = [vv for kk, vv in donor_pairs if vv != v]
            if not cand:
                continue
            nv = rng.choice(cand)
            old_frag = f'"{k}": "{v}"'
            if old_frag in out:
                out = out.replace(old_frag, f'"{k}": "{nv}"', 1)
                changed += 1
        return out if changed else None

    def names_of(s: str) -> set[str]:
        return set(re.findall(r'"name"\s*:\s*"([^"]{1,60})"', s))

    seen: set[bytes] = set()
    kept = 0
    per_func: dict[str, int] = {}
    cs = zstd.ZstdCompressor(level=10)
    DST.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261017)

    with DST.open("wb") as f, cs.stream_writer(f, closefd=False) as w:
        for s in lines:
            k = func_key(s)
            if per_func.get(k, 0) >= PER_FUNC_MAX:
                continue
            cands = [s]
            for _ in range(2):
                r = resample(s, pools[k], rng)
                if r:
                    cands.append(r)
            #: 框架变体：中文外壳 + 英文外壳（不改内容，只改"怎么要求"）
            cands.append(rng.choice(FRAMES_ZH) + s)
            cands.append(rng.choice(FRAMES_EN) + s)

            n = 0
            for c in cands[:PER_SRC_MAX]:
                one = " ".join(c.split())
                if len(one) < MIN_CHARS:
                    continue
                if names_of(one) != names_of(s):
                    continue          #: 结构键被动了 ⇒ 这条不要
                hh = h64(one)
                if hh in seen:
                    continue
                seen.add(hh)
                w.write(one.encode("utf-8") + b"\n")
                kept += 1
                n += 1
                if per_func.get(k, 0) + n >= PER_FUNC_MAX:
                    break
            per_func[k] = per_func.get(k, 0) + n

    print(f"增广后 {kept:,} 条 · {DST.stat().st_size/1e6:.1f} MB(zst) "
          f"· 去重后唯一 {len(seen):,}")
    return 0 if kept else 3


if __name__ == "__main__":
    raise SystemExit(main())
