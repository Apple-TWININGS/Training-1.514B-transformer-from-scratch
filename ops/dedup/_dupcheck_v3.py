"""**全量跨集重复检查** —— 对 corpus-v3 的**所有** profile 两两做 MinHash。

## 为什么必须现在查

`corpus-v3` 是直接 `glob(corpus-clean/*.bin)` 建的，**没做跨集去重**。
而 `corpus-v2` 那次 MinHash（只发现 `en_plus`↔`en_plus3`）之后，我又加了 15 个 profile：

    math_numina / math_owm / wiki_zh / wiki2 / qa / qa2 / dialogue
    med / med2 / forum / zh_extra / java_plus3 / cpp_plus3 / jihu_* / cosmopedia

**这些从没和先前那批一起查过。**

## 三个高度可疑的组

  ① **`zh_extra` vs `za__*`/`zn__*`**
     `zh_extra` 来自 `corpus-65k/zh`，而我们自己的 `zh-65k` 也来自
     `opencsg/chinese-fineweb-edu-v2` —— **同一份数据集的两个切法**
  ② **`qa` vs `qa2` vs `dialogue`** —— 那个 agent 自组装的，样本可能大量重叠
  ③ `wiki_zh` / `wiki2` vs 前面已有的 wiki

## 判据

两篇文档的 64 元素 MinHash 签名，相同元素比例 ≥0.8 ⇒ 近重复。
统计「A 集里有多大比例在 B 集里有近重复」。

**>10% ⇒ 两个集只能留一个。**
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from collections import defaultdict

SHINGLE = 5
SIG = 64
N_DOC = 300          #: 每个 profile 只抽 300 篇（60 个 profile × 300 = 1.8 万篇，够判断）
THRESH = 0.8


def rep(t: str) -> str:
    return re.sub(r"\s+", "", t)


def minhash(t: str) -> tuple[int, ...]:
    n = rep(t)
    if len(n) < SHINGLE * 2:
        return ()
    hs = []
    for i in range(len(n) - SHINGLE + 1):
        h = hashlib.blake2b(n[i:i + SHINGLE].encode("utf-8"), digest_size=8).digest()
        hs.append(int.from_bytes(h, "little"))
    hs.sort()
    if len(hs) >= SIG:
        return tuple(hs[:SIG])
    return tuple(hs) + (0,) * (SIG - len(hs))


def jac(a: tuple, b: tuple) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def main() -> int:
    from tokenizers import Tokenizer
    import numpy as np

    T = pathlib.Path("/root/autodl-tmp")
    root = T / "corpus-v3"
    tok = Tokenizer.from_file(str(T / "tokenizer65k" / "tokenizer.json"))
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    profs = man["profiles"]
    print(f"corpus-v3：{len(profs)} 个 profile · "
          f"{man['total_train_tokens']/1e9:.3f}B token")
    print(f"每个 profile 抽 {N_DOC} 篇算 MinHash 签名\n", flush=True)

    sigs: dict[str, list[tuple[int, ...]]] = {}
    toks: dict[str, int] = {}
    for name, info in profs.items():
        d = root / name
        bins = [b for b in sorted(d.glob("*.bin")) if b.exists()]
        if not bins:
            continue
        toks[name] = info["train_tokens"]
        mys: list[tuple[int, ...]] = []
        for b in bins[:2]:
            try:
                arr = np.memmap(b, dtype=np.uint16, mode="r")
            except Exception:  # noqa: BLE001
                continue
            head = np.asarray(arr[: N_DOC * 2500], dtype=np.int64)
            pos = np.where(head == 1)[0]
            prev = 0
            for e in pos:
                ids = head[prev:e]
                prev = e + 1
                if len(ids) < 20:
                    continue
                s = minhash(tok.decode(ids.tolist()))
                if s:
                    mys.append(s)
                if len(mys) >= N_DOC:
                    break
            if len(mys) >= N_DOC:
                break
        sigs[name] = mys
        print(f"  {name:18s} {len(mys):4d} 篇签名 · {toks[name]/1e9:6.3f}B",
              flush=True)

    print("\n" + "=" * 78)
    print("跨集近重复（Jaccard ≥0.8 的文档占比）")
    print("=" * 78)
    names = [n for n in sigs if sigs[n]]
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            A, B = names[i], names[j]
            #: 桶化：按签名第 0 元素的高 6 位分桶
            buckets: dict[int, list[tuple[int, ...]]] = defaultdict(list)
            for s in sigs[B]:
                buckets[s[0] >> 58].append(s)
            hit = 0
            for sa in sigs[A]:
                for sb in buckets.get(sa[0] >> 58, ()):
                    if jac(sa, sb) >= THRESH:
                        hit += 1
                        break
            fa = hit / len(sigs[A])
            fb = hit / len(sigs[B])
            if max(fa, fb) > 0.05:
                pairs.append((max(fa, fb), A, B, fa, fb))

    pairs.sort(reverse=True)
    if not pairs:
        print("  ✅ 没有任何一对超过 5%")
    for m, A, B, fa, fb in pairs[:24]:
        flag = "🚨" if m > 0.10 else "⚠️"
        print(f"  {flag} {A:16s} ↔ {B:16s} "
              f"A中 {fa*100:5.1f}% / B中 {fb*100:5.1f}% 有近重复")

    #: 汇总：如果超阈值，算一下「多算了多少 token」
    print("\n" + "=" * 78)
    print("判定")
    print("=" * 78)
    bad = [(A, B, m) for m, A, B, fa, fb in pairs if m > 0.10]
    if bad:
        wasted = 0
        for A, B, m in bad:
            #: 保留 token 多的那个，另一个算重复
            loser = A if toks.get(A, 0) < toks.get(B, 0) else B
            wasted += toks.get(loser, 0)
            print(f"  ❌ 建议舍弃 **{loser}**（与另一个集 {m*100:.0f}% 近重复，"
                  f"token 更少）")
        print(f"\n  **可去掉 {wasted/1e9:.3f}B token** "
              f"⇒ 有效语料 {(man['total_train_tokens']-wasted)/1e9:.3f}B")
    else:
        print("  ✅ 没有超过 10% 的近重复对 —— 语料是干净的")

    pathlib.Path("/root/autodl-tmp/_dupcheck_v3.json").write_text(
        json.dumps({"pairs": [{"a": A, "b": B, "fa": fa, "fb": fb}
                              for m, A, B, fa, fb in pairs],
                    "n_profiles": len(profs)}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print("\n→ /root/autodl-tmp/_dupcheck_v3.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
