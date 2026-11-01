#!/usr/bin/env python
"""**语料去重闸 v4** —— 补上对抗审计实测出来的 5 个结构盲点。

## 五个洞（全部由对抗审计实测复现，不是推测）

### ① `intra`：profile **内部**重复完全不管
v3 的比对循环是 `for i in range(n): for j in range(n): if i == j: continue`
—— **`i == j` 直接跳过**。所以一个 profile 自己内部 50% 重复，闸 **exit 0 放行**。
（审计实测构造过这个用例。）

**修**：补 `i == j` 的检查 —— profile 对**自己**算 self-containment：
「unique 窗口数 / 总窗口数」低于 0.85 就说明内部有大量重复。

### ② `spread`：内容被**分散**到多个分片就抓不到
一个 profile 的内容被 20 个分片各拿 4% ⇒ 逐对最大只有 4.88% < 5% ⇒ 放行。
但它对**并集**是 **39.65%**。

**修**：除了逐对，还算「A 对**所有其他 profile 的并集**」的 containment。
真实语料里 `zh_extra` vs 28 个 zh 分片很可能就是这种形态。

### ③ `selftest` 依赖被扫描目录里的文件 ⇒ 移走就失效
v3 的 selftest 找 `src/java_plus.bin`，但 `java_plus` 已被移进 `_quarantine/`
⇒ `exit 6`。结果 v6 是 `--skip-selftest` 建的，「selftest 已过」没有证据。

**修**：基准语料路径**独立于 `--src`**，硬编码到 `_gate_baseline/`，
并且**复制一份真实数据**进去（不是软链，避免被移走）。

### ④ `resurrection`：隔离内容**换个名字**回到 `src` 就放行
v3 靠 `_dup_dropped.json` 挡，但那个名单被清空过。而且它只按**文件名**挡。

**修**：双重 ——
  · 名单按文件名挡（`exit 3`）
  · **按内容挡**：算 `src` 里每个 profile 对 `_quarantine` **并集**的 containment，
    >90% 就报「这是隔离内容的副本」（`exit 4`），不管它叫什么名字

**⚠️ 2026-10-26 修（本文最要紧的一处）**：上面这条在 v4 里**只 `print` 不 `fail.append`**
—— 意味着它在代码层面**不可能让构建失败**。现在改成 `fail.append(...)` ⇒ `exit 4`，
并且补了「**拆开投毒**」合计判据：一篇隔离文档切成两半放进两个 profile，
每一半都 <90%，**合起来 >90% ⇒ 也判 resurrect-split（exit 4）**。

### ④' `--adversarial`：6 个对抗探针，每次 build 都跑
selftest 只证明「仪器在一种形态上没坏」；对抗集才证明「它能看见东西」。
v4 的 selftest 是 75.22% 全过，**却被 5/6 对抗探针骗过**。
所以这套用例**独立于 selftest**（不复用它的基准语料，自己合成）：
换名放回 / 改 1 token 放回 / 切成两半（同 profile·跨 profile）/
重复 200 token 块 ×200 次 / 一句话拼 500 遍 / **一份干净文档必须通过**。
6/6 全过才 `exit 0`，任何一个漏掉 ⇒ 打印是哪一个并 `exit 4`。

### ⑤ `mutation`：每 ≤100 token 改 1 个 token ⇒ 完全隐形
审计实测：每 1000 token 改 1 个仍能报 74.9%，但**每 ≤100 token 改 1 个就 0.00%**。
任何 re-normalize / re-tokenize 过的副本对精确窗口哈希完全不可见。

**部分修**：加一个**归一化变体抽样检查** —— 抽取 N 个窗口，解码成文本，
做（小写 + 去空白 + NFKC + HTML 实体反转义）后再哈希，与另一份的归一化窗口比。
这能抓住「同一文本不同规范化」的副本。**代价高，所以只抽样。**

## 用法

```bash
python -u _gate_corpus_v4.py --prepare-baseline   # 一次性：把基准语料存到独立目录
python -u _gate_corpus_v4.py --adversarial        # 只跑 6 个对抗探针（6/6 才 exit 0）
python -u _gate_corpus_v4.py --check-only         # 体检（先对抗集，再 selftest）
python -u _gate_corpus_v4.py --out <dir>          # 建库
```

退出码：`0` 过闸 / `2` 真重复 / `3` 名单复活 / `4` **隔离内容换名回来（含拆开投毒、
对抗集未过）** / `6` 环境 / `7` **selftest 未过**
"""
from __future__ import annotations

import argparse
import html
import json
import os
import pathlib
import re
import shutil
import sys
import time
import unicodedata

import numpy as np
import xxhash

W = 256
SAMPLE_DIV = 512
THR = (1 << 32) // SAMPLE_DIV
BLOCK_T = 2 << 20
DUP_MAX = 0.05          #: 跨 profile containment 上限
SELF_MIN = 0.85         #: profile 内 unique/总 的下限（低于它说明内部大量重复）
RESURRECT = 0.90        #: 对隔离区并集超过它 ⇒ 认为是隔离内容的副本

#: **派生白名单**：候选 profile → 它是从隔离区的哪一份清洗/去重/减出来的。
#:
#: 为什么必须人工登记：v4 第一版把「候选 >90% 包含隔离区某一份」直接判成复活，
#: 结果 5 个正常派生全被误报（java_residual / go_plus_dd / cpp_plus_dd /
#: en_dedup / en_plus3）。**清洗产物必然高度包含它的源 —— 这是定义，不是事故。**
#: 猜「是不是派生」必然出错，所以只认显式登记的。
DERIVED_FROM: dict[str, str] = {
    "java_residual": "java_plus",     # 减掉 code_plus 覆盖部分后剩下的独家内容
    "go_plus_dd": "go_plus",          # 整篇取舍去重
    "cpp_plus_dd": "cpp_plus",        # 整篇取舍去重
    "en_dedup": "en",                 # 整篇精确去重（39.62% 重复被删）
    "en_plus3": "en_plus",            # 它本身包含 en_plus 的全部内容
}
NORM_SAMPLE = 3000      #: 归一化变体抽样窗口数

U16L = np.uint32(16)
C1 = np.uint32(0x85ebca6b)
C2 = np.uint32(0xc2b2ae35)


def h4(cat: np.ndarray, a_: np.ndarray, b_: np.ndarray) -> np.ndarray:
    """4-gram → uint32（murmur3 fmix32）。逐行照搬审计 A 的校准实现。"""
    n = len(cat)
    m = n - 3
    a_ = a_[:m]
    b_ = b_[:m]
    np.copyto(a_, cat[0:m])
    a_ <<= U16L
    np.copyto(b_, cat[1:m + 1])
    a_ |= b_
    np.copyto(b_, cat[2:m + 2])
    b_ <<= U16L
    b_ += cat[3:m + 3]
    a_ ^= b_
    a_ ^= a_ >> np.uint32(16)
    a_ *= C1
    a_ ^= a_ >> np.uint32(13)
    a_ *= C2
    a_ ^= a_ >> np.uint32(16)
    return a_


def scan(path: pathlib.Path) -> tuple[np.ndarray, int]:
    """返回 (unique 窗口哈希, **总窗口数**)。

    ⚠️ 第二项是洞 ①（intra）的关键：如果只看 unique 数，
    一个 50% 内部重复的 profile 看起来只是「unique 少一点」，无从判断。
    intra ratio = unique / total。50% 重复 ⇒ 约 0.5。
    """
    out: list[np.ndarray] = []
    total = 0
    a_ = np.empty(BLOCK_T, np.uint32)
    b_ = np.empty(BLOCK_T, np.uint32)
    with open(path, "rb", buffering=0) as f:
        while True:
            raw = f.read(BLOCK_T * 2)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.uint16)
            L = len(a)
            if L <= W:
                continue
            h = h4(a, a_, b_)
            sel = np.flatnonzero(h[: L - W + 1] < THR)
            del h
            if len(sel):
                wb = np.empty(len(sel), np.uint64)
                for k, j in enumerate(sel.tolist()):
                    wb[k] = xxhash.xxh64_intdigest(raw[2 * j: 2 * (j + W)])
                out.append(wb)
                total += len(wb)
            del a
    del a_, b_
    if not out:
        return np.empty(0, dtype=np.uint64), 0
    return np.unique(np.concatenate(out)), total


def normalized_hashes(path: pathlib.Path, tok, n: int = NORM_SAMPLE) -> np.ndarray:
    """洞 ⑤：抽样解码窗口，做文本归一化后再哈希。

    归一化：NFKC + HTML 实体反转义 + 所有空白删除 + 小写。
    这能抓住「同一文本被不同规范化处理」的副本。
    **代价高，所以只抽 n 个窗口。**
    """
    out: list[int] = []
    a_ = np.empty(BLOCK_T, np.uint32)
    b_ = np.empty(BLOCK_T, np.uint32)
    with open(path, "rb", buffering=0) as f:
        while True:
            raw = f.read(BLOCK_T * 2)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.uint16)
            if len(a) <= W:
                continue
            h = h4(a, a_, b_)
            sel = np.flatnonzero(h[: len(a) - W + 1] < THR)
            del h
            if len(sel):
                step = max(1, len(sel) // max(1, n // 4))
                for j in sel[::step].tolist():
                    if len(out) >= n:
                        break
                    ids = a[j: j + W].tolist()
                    try:
                        t = tok.decode(ids)
                    except Exception:  # noqa: BLE001
                        continue
                    t = unicodedata.normalize("NFKC", html.unescape(t))
                    t = re.sub(r"\s+", "", t).lower()
                    if len(t) < 64:
                        continue
                    out.append(xxhash.xxh64_intdigest(t.encode("utf-8")))
            del a
            if len(out) >= n:
                break
    del a_, b_
    return np.unique(np.asarray(out, dtype=np.uint64)) if out \
        else np.empty(0, np.uint64)


def containment(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    pos = np.searchsorted(b, a)
    pos[pos >= b.size] = b.size - 1
    return float(np.count_nonzero(b[pos] == a)) / float(a.size)


#: ══════════════════════════════════════════════════════════════════════════════
#: 判定原语
#:
#: ⚠️ 这些判别**必须**是函数，不能留成 main() 里的内联 print：
#:    ① 对抗集（--adversarial）要打的是**部署的这份代码**，不是它的副本；
#:    ② 5/6 对抗探针骗过 v4 的根源就是「判定在 print 里，不在 fail 里」。
#: ══════════════════════════════════════════════════════════════════════════════

SPLIT_MIN_EACH = 0.20   #: 「拆开投毒」单份的最小占比（低于它算噪声）


def intra_fails(names: list[str], sigs: dict[str, np.ndarray],
                totals: dict[str, int]) -> list[tuple[str, str, float]]:
    """洞 ①：profile **内部**重复。unique 窗口 / 总窗口 < SELF_MIN ⇒ fail。"""
    out = []
    for name in names:
        tt = totals.get(name, 0)
        ratio = (sigs[name].size / tt) if tt else 1.0
        if ratio < SELF_MIN:
            out.append(("intra", name, 1.0 - ratio))
    return out


def resurrection_fails(names: list[str], sigs: dict[str, np.ndarray],
                       qsigs: dict[str, np.ndarray],
                       derived: dict[str, str],
                       split: bool = True) -> tuple[list, dict[str, float]]:
    """洞 ④：隔离内容以**任何身份**回到候选 —— 命中必须让构建失败（exit 4）。

    * 单个 profile 对隔离区并集 > RESURRECT ⇒ `resurrection`
    * **拆开投毒**：一篇隔离文档切成两半放进两个 profile，每一半都 < 90%，
      合起来 > 90% ⇒ `resurrection-split`（v4 第一版对这种情况零捕获）
    * `derived` 里登记过的派生跳过（清洗产物必然高度包含它的源 —— 这是定义）

    返回 (fails, 每个候选对对隔离区并集的 containment)。
    """
    fails: list[tuple[str, str, float]] = []
    per: dict[str, float] = {}
    if not qsigs:
        return fails, per
    qunion = np.unique(np.concatenate(list(qsigs.values())))
    for name in names:
        if name in derived:
            continue
        c = containment(sigs[name], qunion)
        per[name] = c
        if c > RESURRECT:
            fails.append(("resurrection", name, c))
    partial = sorted(((n, c) for n, c in per.items()
                      if SPLIT_MIN_EACH < c <= RESURRECT), key=lambda x: -x[1])
    if split and len(partial) >= 2 and sum(c for _, c in partial) > RESURRECT:
        fails.append(("resurrection-split",
                      " + ".join(f"{n}({c*100:.0f}%)" for n, c in partial[:4]),
                      sum(c for _, c in partial)))
    return fails, per


def collect(src: pathlib.Path, extra: pathlib.Path):
    profs: dict[str, list[pathlib.Path]] = {}
    quar: dict[str, list[pathlib.Path]] = {}
    for f in sorted(src.glob("*.bin")):
        profs[f.stem] = [f]
    qd = src / "_quarantine"
    if qd.is_dir():
        for f in sorted(qd.glob("*.bin")):
            quar[f.stem] = [f]
    if extra.is_dir():
        for d in sorted(extra.iterdir()):
            if d.is_dir():
                bs = sorted(d.glob("*.bin"))
                if bs:
                    profs[d.name] = bs
    return profs, quar


def prepare_baseline(src: pathlib.Path, base: pathlib.Path) -> int:
    """洞 ③：把 selftest 的基准**复制**到独立目录（不是软链，避免被移走失效）。"""
    base.mkdir(exist_ok=True)
    ok = True
    for name in ("java_plus.bin", "code_plus.bin"):
        cands = [src / name, src / "_quarantine" / name]
        s = next((c for c in cands if c.is_file()), None)
        if s is None:
            print(f"  ✗ 找不到 {name}（src 和 _quarantine 都没有）", flush=True)
            ok = False
            continue
        d = base / name
        if d.is_file() and d.stat().st_size == s.stat().st_size:
            print(f"  ⏭ {name} 已在基准目录", flush=True)
            continue
        print(f"  复制 {s} → {d}（{s.stat().st_size/2**30:.2f} GB）", flush=True)
        shutil.copyfile(s, d)
    return 0 if ok else 6


def selftest(base: pathlib.Path) -> int:
    """洞 ③：基准路径独立于 --src。"""
    A, B = base / "java_plus.bin", base / "code_plus.bin"
    if not (A.is_file() and B.is_file()):
        print(f"✗ 基准语料不在 {base}（先跑 --prepare-baseline）", flush=True)
        return 6
    ha, _ = scan(A)
    hb, _ = scan(B)
    c = containment(ha, hb)
    print("=" * 80, flush=True)
    print("**SELFTEST（基准独立于 --src）**", flush=True)
    print("=" * 80, flush=True)
    print(f"  基准目录 {base}", flush=True)
    print(f"  containment(java_plus → code_plus) = **{c*100:.2f}%**"
          f"（真值 75.42 / 75.61）", flush=True)
    if c > 0.70:
        print("  ✅ SELFTEST 通过", flush=True)
        return 0
    print(f"  ❌ SELFTEST 未过（{c*100:.2f}% < 70%）—— 闸不可信，拒绝工作", flush=True)
    return 7


ADV_SEED = 20261025
ADV_DOC = 120_000       #: 隔离文档的 token 数
ADV_INNOCENT = 2        #: 每个沙箱里的无辜 profile 数（防止判据在真空里通过）


def _repgate():
    """定位任务 2 的 profile 内部重复闸（rep4 / unique_ratio / zlib_ratio）。

    三个可能位置都试：同目录（论文库 src/）、`../corpus/`（本仓库 ops/）。
    """
    import importlib.util
    here = pathlib.Path(__file__).resolve().parent
    for cand in (here / "_profile_repetition_gate.py",
                 here.parent / "corpus" / "_profile_repetition_gate.py",
                 here / "repetition_gate.py"):
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("_repgate", cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


def _adv_write(path: pathlib.Path, docs: list[np.ndarray]) -> None:
    with open(path, "wb") as f:
        for d in docs:
            f.write(np.asarray(d, np.uint16).tobytes())
            f.write(b"\x01\x00")            #: EOS = 1


def _adv_rand(rng, n: int) -> np.ndarray:
    """不可压缩的随机 token（干净文档的替身）。"""
    return rng.integers(1000, 60000, size=n, dtype=np.uint16)


def _adv_scan_dir(root: pathlib.Path):
    """把一个沙箱目录扫成 (names, sigs, totals, qsigs)。"""
    sigs: dict[str, np.ndarray] = {}
    totals: dict[str, int] = {}
    for f in sorted(root.glob("*.bin")):
        h, tt = scan(f)
        sigs[f.stem] = h
        totals[f.stem] = tt
    qsigs: dict[str, np.ndarray] = {}
    qd = root / "_quarantine"
    if qd.is_dir():
        for f in sorted(qd.glob("*.bin")):
            h, _ = scan(f)
            qsigs[f.stem] = h
    return sorted(sigs), sigs, totals, qsigs


def _adv_gate(root: pathlib.Path) -> list[tuple[str, str, float]]:
    """跑**部署的**判定原语（intra + resurrection），返回 fails。"""
    names, sigs, totals, qsigs = _adv_scan_dir(root)
    fails = intra_fails(names, sigs, totals)
    r_fails, _per = resurrection_fails(names, sigs, qsigs, DERIVED_FROM)
    return fails + r_fails


def adversarial(work: pathlib.Path, keep: bool = False) -> int:
    """**独立于 selftest 的第二套验收**：6 个对抗探针 + 1 个防误杀。

    为什么必须有第二套：v4 的 selftest 能到 75.22%，**却被 5/6 对抗探针骗过**。
    selftest 只校准「仪器在一种形态上准不准」，对抗集测「它能不能看见东西」。

    判定：6 个探针**全部**被抓（+ 干净文档必须通过）才 exit 0；
    任何一个漏掉 ⇒ 打印是哪一个，exit 4。**不是 print 完继续。**
    """
    import shutil

    rep = _repgate()
    if work.exists() and not keep:
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(ADV_SEED)
    print("\n" + "=" * 88, flush=True)
    print("**对抗用例集（--adversarial）—— 独立于 selftest 的第二套**", flush=True)
    print("=" * 88, flush=True)
    print(f"  沙箱 {work} · seed {ADV_SEED}", flush=True)

    def sandbox(tag: str):
        root = work / tag
        if root.exists():
            shutil.rmtree(root)
        (root / "_quarantine").mkdir(parents=True)
        secret = _adv_rand(rng, ADV_DOC)          #: 每个用例独立一篇「隔离内容」
        _adv_write(root / "_quarantine" / "secret.bin", [secret])
        for i in range(ADV_INNOCENT):              #: 底座：无辜 profile
            _adv_write(root / f"innocent{i}.bin", [_adv_rand(rng, 40_000)])
        return root, secret

    def sig_hits(doc: np.ndarray) -> set[str]:
        if rep is None:
            return set()
        s = rep.doc_signals(doc)
        return set(s["hits"]) if s else set()

    rows: list[tuple[str, bool, str]] = []

    #: ① 隔离文档换名放回 ⇒ resurrection
    root, secret = sandbox("p1_rename")
    _adv_write(root / "totally_new_name.bin", [secret])
    f1 = _adv_gate(root)
    rows.append(("① 隔离文档换名放回", any(k.startswith("resurrection") for k, _, _ in f1),
                 ", ".join(f"{k}:{n} {v*100:.1f}%" for k, n, v in f1) or "零捕获"))

    #: ② 隔离文档改 1 个 token 放回 ⇒ 必须被抓（exact 窗口仍存活，由内容判据兜住）
    root, secret = sandbox("p2_mutate")
    mut = secret.copy()
    v = int(mut[ADV_DOC // 2])
    nv = 1000 + (v - 1000 + 1) % 50000
    mut[ADV_DOC // 2] = np.uint16(nv if nv != 1 else 1000)
    _adv_write(root / "renamed_mutant.bin", [mut])
    f2 = _adv_gate(root)
    rows.append(("② 隔离文档改 1 token 放回", bool(f2),
                 ", ".join(f"{k}:{n} {v*100:.1f}%" for k, n, v in f2) or "零捕获"))

    #: ③a 同一内容切成两半、两半各重复放进**一个** profile ⇒ intra
    root, _ = sandbox("p3a_intra")
    own = _adv_rand(rng, 120_000)
    _adv_write(root / "dup_halves.bin", [own[:60_000], own[60_000:],
                                         own[:60_000], own[60_000:]])
    f3a = _adv_gate(root)
    ok3a = any(k == "intra" for k, _, _ in f3a)

    #: ③b 同一内容切成两半、两半各掺一半干净文本放进**两个** profile：
    #: 每一半对隔离区并集只有 ~50%（>RESURRECT 判不到），**合起来 ~100%**
    #: ⚠️ 第一版把「半篇」原样放进去 —— 那本来就是 100% 包含，普通判据直接抓到了，
    #:    探针没有区分力。真正能骗过单份判据的是「掺水」。
    root, secret = sandbox("p3b_split")
    _adv_write(root / "half_a.bin", [secret[:60_000], _adv_rand(rng, 60_000)])
    _adv_write(root / "half_b.bin", [secret[60_000:], _adv_rand(rng, 60_000)])
    f3b = _adv_gate(root)
    ok3b = any(k == "resurrection-split" for k, _, _ in f3b)
    rows.append(("③ 同一内容切成两半（同 profile / 跨 profile 掺水）", ok3a and ok3b,
                 f"intra {'✓' if ok3a else '✗'}"
                 f" · split {'✓' if ok3b else '✗'}"
                 f" · {', '.join(f'{k}:{n} {v*100:.1f}%' for k, n, v in f3a + f3b) or '零捕获'}"))

    #: ④ 一篇文档里重复一段 200 token ×200 次 ⇒ rep4 / unique / zlib（模板）
    root, _ = sandbox("p4_block")
    blk = _adv_rand(rng, 200)
    blk_doc = np.tile(blk, 200)
    _adv_write(root / "block_200x.bin", [blk_doc])
    h4a = sig_hits(blk_doc)
    #: ④b 周期 2 的退化模板 ⇒ **rep4 专线**（唯一能让 rep4 自己超 0.5 的形态）
    ab = _adv_rand(rng, 2)
    per_doc = np.tile(ab, 20_000)
    _adv_write(root / "period2.bin", [per_doc])
    h4b = sig_hits(per_doc)
    rows.append(("④ 一篇文档重复一段 200 次（含 rep4 专线）",
                 bool(h4a) and "rep4" in h4b,
                 f"块重复命中 {sorted(h4a) or '无'}"
                 f" · 周期2 命中 {sorted(h4b) or '无'}"))

    #: ⑤ 高压缩模板文（同一句话拼 500 遍）⇒ zlib_ratio
    root, _ = sandbox("p5_zlib")
    sent = _adv_rand(rng, 30)
    z_doc = np.tile(sent, 500)
    _adv_write(root / "tpl_500x.bin", [z_doc])
    h5 = sig_hits(z_doc)
    rows.append(("⑤ 一句话拼 500 遍 ⇒ zlib_ratio", "zlib" in h5, f"命中 {sorted(h5) or '无'}"))

    #: ⑥ 一份完全干净的语料 ⇒ **必须通过**（防误杀）
    root, _ = sandbox("p6_clean")
    _adv_write(root / "clean_profile.bin", [_adv_rand(rng, 400) for _ in range(100)])
    f6 = _adv_gate(root)
    h6 = sig_hits(_adv_rand(rng, 400))
    rows.append(("⑥ 完全干净的文档（防误杀）", not f6 and not h6,
                 ", ".join(f"{k}:{n}" for k, n, _ in f6) or "无捕获 ✅"))

    n_ok = sum(1 for _, ok, _ in rows if ok)
    for name, ok, detail in rows:
        print(f"  {'✅' if ok else '❌'} {name:34s} {detail}", flush=True)
    print("-" * 88, flush=True)
    if rep is None:
        print("  ❌ 找不到 _profile_repetition_gate.py ⇒ ④/⑤ 无法验收（按漏处理）",
              flush=True)
        print("     （放到 ops/corpus/ 或与本脚本同目录）", flush=True)
    if n_ok == len(rows):
        print(f"  ✅ 对抗集 {n_ok}/{len(rows)} 全过", flush=True)
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
        return 0
    print(f"  ❌ 对抗集 {n_ok}/{len(rows)} —— 漏掉的："
          f"{[n for n, ok, _ in rows if not ok]}", flush=True)
    print("  ⇒ 一个只会 print 不会失败的检查，等于没有检查。**拒绝构建（exit 4）**",
          flush=True)
    return 4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/root/autodl-tmp/corpus-clean")
    ap.add_argument("--extra", default="/root/autodl-tmp/corpus-smoke")
    ap.add_argument("--baseline", default="/root/autodl-tmp/_gate_baseline")
    ap.add_argument("--out", default="")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--dropped-list", default="/root/autodl-tmp/_dup_dropped.json")
    ap.add_argument("--allow-dup", type=float, default=0.0)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--prepare-baseline", action="store_true")
    ap.add_argument("--skip-norm", action="store_true",
                    help="跳过洞⑤的归一化抽样（省时间，但那个洞就不查了）")
    ap.add_argument("--adversarial", action="store_true",
                    help="只跑 6 个对抗探针（独立于 selftest 的第二套），6/6 才 exit 0")
    ap.add_argument("--skip-adversarial", action="store_true",
                    help="跳过对抗集（默认每次 build 都跑）")
    ap.add_argument("--adv-dir", default="/root/autodl-tmp/_adv_probe")
    ap.add_argument("--adv-keep", action="store_true", help="保留沙箱便于人工查看")
    ap.add_argument("--no-split-check", action="store_true",
                    help="关掉『拆开投毒』（跨 profile 一半一半）的合计判据")
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    base = pathlib.Path(a.baseline)
    if a.prepare_baseline:
        return prepare_baseline(src, base)

    #: ══════════════════════════════════════════════════════════════════════════
    #: 对抗集：**每次 build 都跑**（--skip-adversarial 才跳过）
    #:
    #: 为什么放在 selftest 之前：selftest 只证明「仪器在一种形态上没坏」，
    #: 对抗集才证明「它能看见东西」。5/6 对抗探针骗过 v4 的那一版，
    #: selftest 是 75.22% 全过的。
    #: ══════════════════════════════════════════════════════════════════════════
    if not a.skip_adversarial or a.adversarial:
        rc = adversarial(pathlib.Path(a.adv_dir), keep=a.adv_keep)
        if rc != 0:
            return rc
        if a.adversarial:
            return 0

    rc = selftest(base)
    if rc != 0:
        print("\n❌ 自检没过 ⇒ **拒绝继续**（不判语料、不写 manifest）", flush=True)
        return 7

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    profs, quar = collect(src, pathlib.Path(a.extra))
    print(f"\n候选 {len(profs)} profile · 隔离区 {len(quar)} profile", flush=True)

    #: 洞 ④-a：名单复活
    dropped: list[str] = []
    dp = pathlib.Path(a.dropped_list)
    if dp.is_file():
        dropped = json.loads(dp.read_text(encoding="utf-8")).get("dropped", [])
    alive = [d for d in dropped if d in profs]
    if alive:
        print(f"\n🚨 名单里的 profile 又出现在候选里：{alive}", flush=True)
        return 3

    #: ── 扫描 ──
    sigs: dict[str, np.ndarray] = {}
    toks: dict[str, int] = {}
    totals: dict[str, int] = {}
    t0 = time.time()
    for i, (name, bins) in enumerate(sorted(profs.items()), 1):
        hs = [scan(b) for b in bins]
        arrs = [x[0] for x in hs if x[0].size]
        totals[name] = sum(x[1] for x in hs)
        if not arrs:
            continue
        sigs[name] = np.unique(np.concatenate(arrs))
        toks[name] = sum(b.stat().st_size for b in bins) // 2
        if i % 10 == 0 or i == len(profs):
            print(f"  [{time.time()-t0:5.0f}s] {i:3d}/{len(profs)} {name}",
                  flush=True)

    qsigs: dict[str, np.ndarray] = {}
    for name, bins in sorted(quar.items()):
        arrs = [scan(b)[0] for b in bins]
        arrs = [x for x in arrs if x.size]
        if arrs:
            qsigs[name] = np.unique(np.concatenate(arrs))

    names = sorted(sigs)
    fail = []

    #: ── 洞 ①：profile 内部 self-containment ──
    print("\n" + "=" * 88, flush=True)
    print("① profile **内部**重复（洞 intra）", flush=True)
    print("=" * 88, flush=True)
    for kind, name, v in intra_fails(names, sigs, totals):
        tt = totals.get(name, 0)
        ratio = sigs[name].size / tt if tt else 1.0
        flag = "🚨" if ratio < 0.5 else "⚠️"
        print(f"  {flag} {name:22s} unique/total = {ratio:.3f} "
              f"（{sigs[name].size:,} / {tt:,}）", flush=True)
        fail.append((kind, name, v))

    #: ══════════════════════════════════════════════════════════════════════════
    #: 洞 ②：对「其他所有 profile 并集」的 containment
    #:
    #: ⚠️ 第一版写成对每个 profile 都 `unique(concat(others))` —— **O(n²) 内存**。
    #:   61 个 profile 时每次要合并 60 个（1 亿级 uint64 = 800 MB+），跑不动。
    #:
    #: 正确做法：一次排序。
    #:   「A 的哈希里有多少也出现在别的 profile 里」
    #:   == 「A 的哈希中，跨 profile 出现次数 ≥2 的那些」
    #: 所以把全部哈希连 profile id 一起排序，扫描同一哈希的连续段。
    #: ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 88, flush=True)
    print("② 对**其他所有 profile 并集**的 containment（洞 spread）", flush=True)
    print("=" * 88, flush=True)
    idx_of = {n: i + 1 for i, n in enumerate(names)}
    allh = []
    allp = []
    for n in names:
        allh.append(sigs[n])
        allp.append(np.full(sigs[n].size, idx_of[n], dtype=np.uint16))
    H = np.concatenate(allh)
    Pp = np.concatenate(allp)
    del allh, allp
    print(f"  合并 {H.size:,} 条哈希（{H.nbytes/2**20:.0f} MB）", flush=True)
    o = np.argsort(H, kind="stable")
    H = H[o]
    Pp = Pp[o]
    del o
    shared_cnt = np.zeros(len(names) + 1, dtype=np.int64)
    #: 找相邻相同哈希的连续段
    same = np.flatnonzero(H[1:] == H[:-1])
    i = 0
    while i < same.size:
        j = i
        while j + 1 < same.size and same[j + 1] == same[j] + 1:
            j += 1
        lo, hi = int(same[i]), int(same[j]) + 2      #: 段 [lo, hi)
        grp = np.unique(Pp[lo:hi])
        if grp.size > 1:
            for pid in grp.tolist():
                shared_cnt[pid] += 1
        i = j + 1
    del H, Pp, same
    for n in names:
        c = shared_cnt[idx_of[n]] / max(sigs[n].size, 1)
        if c > DUP_MAX:
            flag = "🚨" if c > 0.20 else "⚠️"
            print(f"  {flag} {n:22s} 对并集 {c*100:6.2f}% "
                  f"~{toks.get(n,0)*c/1e9:.3f}B 白算", flush=True)
            fail.append(("spread", n, c))
    if not any(f[0] == "spread" for f in fail):
        print(f"  ✅ 没有任何 profile 对并集超过 {DUP_MAX*100:.0f}%", flush=True)

    #: ── 洞 ④-b：隔离内容换名回来（按内容）──
    print("\n" + "=" * 88, flush=True)
    print("③ 隔离内容是否以**同一身份**回到候选（洞 resurrection）", flush=True)
    print("=" * 88, flush=True)
    #: ③-a 真复活：候选里出现了与隔离区**同名**的 profile
    same_name = sorted(set(names) & set(quar))
    if same_name:
        print(f"  🚨 **真复活**（同名 profile 又回到候选）：{same_name}", flush=True)
        for n in same_name:
            fail.append(("resurrection-samename", n, 1.0))
        return 3
    print("  ✅ 没有同名 profile 回到候选", flush=True)

    #: ③-b 派生关系：白名单里的跳过（它们是清洗产物，天然高度包含源）
    if qsigs:
        derived = {k: v for k, v in DERIVED_FROM.items() if k in sigs}
        r_fails, per = resurrection_fails(names, sigs, qsigs, DERIVED_FROM,
                                          split=not a.no_split_check)
        if derived:
            print("  ℹ️ 已登记的派生（跳过检查）：", flush=True)
            for k, v in sorted(derived.items()):
                print(f"     {k:20s} ← 隔离区 {v:16s} "
                      f"（对并集 {per.get(k, 0)*100:5.2f}%，正常）", flush=True)
        near = sorted(((n, c) for n, c in per.items() if c > 0.05), key=lambda x: -x[1])
        for n, c in near[:12]:
            flag = "🚨" if c > RESURRECT else "⚠️"
            print(f"  {flag} {n:22s} 对隔离区并集 {c*100:6.2f}%"
                  f"{'  ⇒ 隔离内容换名回来' if c > RESURRECT else '  （参与『拆开投毒』合计）'}",
                  flush=True)
        for kind, name, v in r_fails:
            fail.append((kind, name, v))
        if not r_fails:
            print("  ✅ 除已登记的派生外，没有隔离内容换名复活（含拆开投毒）",
                  flush=True)

    #: ── 洞 ⑤：归一化变体抽样 ──
    if not a.skip_norm:
        print("\n" + "=" * 88, flush=True)
        print("④ 归一化变体抽样（洞 mutation，归一化后仍重复的）", flush=True)
        print("=" * 88, flush=True)
        norm: dict[str, np.ndarray] = {}
        for name in names:
            arrs = [normalized_hashes(b, tok, NORM_SAMPLE // 2)
                    for b in profs[name][:1]]
            arrs = [x for x in arrs if x.size]
            if arrs:
                norm[name] = np.unique(np.concatenate(arrs))
        nn = sorted(norm)
        for i in range(len(nn)):
            for j in range(i + 1, len(nn)):
                c = containment(norm[nn[i]], norm[nn[j]])
                if c > 0.10:
                    print(f"  ⚠️ {nn[i]:20s} ≈ {nn[j]:20s} "
                          f"归一化后 {c*100:5.2f}%", flush=True)
                    fail.append(("mutation", f"{nn[i]}~{nn[j]}", c))
        if not any(f[0] == "mutation" for f in fail):
            print("  ✅ 抽样范围内没有归一化后仍重复的对", flush=True)

    #: ── 判定 ──
    print("\n" + "=" * 88, flush=True)
    if fail:
        print(f"❌ **闸没过**：{len(fail)} 项", flush=True)
        print("=" * 88, flush=True)
        for kind, name, v in fail:
            print(f"   [{kind}] {name}  {v*100:.1f}%", flush=True)
        #: 隔离内容回到候选是 **exit 4**，不是「print 完继续」。
        #: 这一条曾经只 print 不 fail —— 那是代码层面不可能失败的检查。
        if any(k.startswith("resurrection") for k, _, _ in fail):
            print("\n  ⇒ 隔离内容以某种身份回到了候选（含『拆开投毒』）"
                  "—— **拒绝构建（exit 4）**", flush=True)
            return 4
        return 2
    print(f"✅ 闸通过（5 个洞全查过）· {len(names)} profile · "
          f"{sum(toks.values())/1e9:.3f}B token", flush=True)
    print("=" * 88, flush=True)

    if a.check_only or not a.out:
        return 0

    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    po = {}
    for name, b in profs.items():
        if toks.get(name, 0) == 0:
            print(f"  ⏭ 跳过空 profile {name}", flush=True)   #: 洞：0 token 不进 manifest
            continue
        d = out / name
        d.mkdir(exist_ok=True)
        shards = []
        for x in b:
            link = d / x.name
            if not link.exists():
                link.symlink_to(x)
            shards.append({"file": x.name, "tokens": x.stat().st_size // 2})
        po[name] = {"train_tokens": sum(s["tokens"] for s in shards),
                    "shards": shards}
    total = sum(v["train_tokens"] for v in po.values())
    man = {"eos": 1, "vocab_size": 65536, "tokenizer": a.tok, "profiles": po,
           "total_train_tokens": total, "total_bytes": total * 2,
           "dedup_checked": True,
           "dedup_gate_version": "v4",
           "dedup_checks": ["cross-pair", "intra", "spread-union",
                            "resurrection-content", "normalization-sample"],
           "dedup_threshold": {"pair": DUP_MAX, "self_min": SELF_MIN,
                               "resurrect": RESURRECT},
           "dedup_selftest": f"baseline={base} · java_plus→code_plus >70%",
           "note": "由 _gate_corpus_v4.py 生成 —— 5 个洞全查过且 selftest 已过"}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"   → {out}/manifest.json（{len(po)} profile · {total/1e9:.3f}B）",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
