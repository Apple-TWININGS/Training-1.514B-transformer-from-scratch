# -*- coding: utf-8 -*-
"""在真实 65k 词表上验证 TokenMasker：每个状态的合法 token 数、以及能否拼出合法 JSON。

不需要模型：用「按状态随机挑一个合法 token」的贪婪模拟，检查最终文本能被 json.loads 解析。
"""
import json
import random
import sys

sys.path.insert(0, "<HOME>/repo")
from ops.chat._constrain import JsonGrammar, TokenMasker   # noqa: E402
from ops.tok.unified import get                          # noqa: E402

KEYS = [("合同名称", "str"), ("合同金额", "num"), ("是否含违约金", "bool")]


def main():
    u = get()
    g = JsonGrammar(KEYS)
    mk = TokenMasker(g, u.tok)
    print(f"词表 {u.vocab:,} · 目标 {KEYS}")

    st = g.start()
    text = ""
    rng = random.Random(20261111)
    for step in range(200):
        m = mk.mask(st)
        idx = [i for i, ok in enumerate(m) if ok]
        if not idx:
            print("✗ 没有合法 token，状态卡死:", st)
            return 1
        #: 优先选非空白 token（空白合法但会让模拟原地打转）
        cand = [i for i in idx if u.tok.decode([i]).strip()]
        if step < 6:
            print(f"  state {st} → 合法 token {len(idx):,} 个（非空白 {len(cand)}，示例: "
                  f"{[u.tok.decode([i]) for i in cand[:4]]}）")
        pool = cand or idx
        pick = min(rng.sample(pool, min(8, len(pool))), key=lambda i: len(u.tok.decode([i])) or 99)
        piece = u.tok.decode([pick])
        nxt = g.step(st, piece)
        if nxt is None:
            print("✗ 掩码与状态不一致 at", repr(piece))
            return 1
        st, text = nxt, text + piece
        if g.can_end(st) and step > 12:
            break
    if not g.finished(st):
        nxt = g.step(st, "}")
        if nxt is None:
            print("✗ 无法收尾")
            return 1
        st, text = nxt, text + "}"
    print("\n生成文本:", text[:200])
    try:
        obj = json.loads(text)
    except Exception as e:
        print("✗ 不是合法 JSON:", e)
        return 1
    print("✓ json.loads 通过:", {k: (str(v)[:12]) for k, v in obj.items()})
    print(f"  缓存状态数 {mk.cached_states}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
