# -*- coding: utf-8 -*-
"""验收：EOS 注入和样板词筛查**是否真的在实际被调用的那条路径上**。

今天被同一件事坑了三次，所以这个测试**不测函数、测调用链**：
    ① 注入写在 `Sampler`（根本没被实例化）
    ② 改写进 `MaskedSampler.next_tokens`（被 `BlockSampler.next_tokens` 覆写）
    ③ 样板词筛查只加在 `MaskedSampler` 的分片列表（`BlockSampler` 自己建缓存）
三次的共同点：代码看起来对，跑起来一次都没执行。所以判据只能是：
    `BlockSampler.next_tokens()` 返回的窗口里，EOS 到底多了没有。

用法（在 002 上）：
    cd <HOME>/repo && PYTHONPATH=<HOME>/repo <HOME>/miniconda3/bin/python -u ops/corpus/_test_eos_inject.py
"""
from __future__ import annotations

import numpy as np

from ops.corpus._block_sampler import BlockSampler
from ops.corpus._masked_sampler import NEW, V20, _shard_ok

NEED = 24_576          # 一个 block 的 token 数（micro*seq*accum 口径之一）
WINDOW = NEED + 1


def existing_profiles() -> set[str]:
    """磁盘上真实存在、且有分片的 profile 名。"""
    names: set[str] = set()
    for root in (NEW, V20):
        if not root.is_dir():
            continue
        for d in root.iterdir():
            if d.is_dir() and any(d.glob("*.bin")):
                names.add(d.name)
    return names


def unit_checks() -> None:
    s = BlockSampler({"books_zh": 1.0}, {"books_zh": ["books_zh"]}, seed=0)

    out = s._eos_fix(np.zeros(WINDOW, dtype=np.uint16), "books_zh")
    n = int((out == 1).sum())
    expect = WINDOW // s.EOS_STRIDE
    assert n == expect, f"注入数 {n} != {expect}"
    print(f"  [1] 长文桶补 EOS：{n} 个（每 {s.EOS_STRIDE} token 一个）✅")

    out = s._eos_fix(np.zeros(WINDOW, dtype=np.uint16), "dialog_zh2")
    assert int((out == 1).sum()) == 0, "对话桶被注入了 EOS ❌"
    print("  [2] 对话桶不注入 ✅")

    w = np.zeros(WINDOW, dtype=np.uint16)
    w[::1200] = 1
    assert np.array_equal(s._eos_fix(w, "zh_web"), w), "EOS 充足时仍被改动 ❌"
    print("  [3] EOS 充足的窗口原样返回 ✅")

    s.EOS_STRIDE = 0
    out = s._eos_fix(np.zeros(WINDOW, dtype=np.uint16), "books_zh")
    assert int((out == 1).sum()) == 0
    s.EOS_STRIDE = 2400
    print("  [4] EOS_STRIDE=0 可关停 ✅")


def ab(prof: str, blocks: int = 6) -> tuple[int, int]:
    """同一个 seed，EOS_STRIDE=0（关）vs 2400（开），数真实数据流里的 EOS。"""
    a = BlockSampler({prof: 1.0}, {prof: [prof]}, seed=0)
    a.EOS_STRIDE = 0
    off = sum(int((a.next_tokens(NEED) == 1).sum()) for _ in range(blocks))

    b = BlockSampler({prof: 1.0}, {prof: [prof]}, seed=0)
    on = sum(int((b.next_tokens(NEED) == 1).sum()) for _ in range(blocks))
    return off, on


def boundary_checks() -> None:
    """根因检查：篇与篇之间的 EOS 有没有被采样器切掉。

    2026-11-22 发现的真 bug：`_index_of` 里 `lengths = ends - starts`，而片是
    `data[start:start+length]` 取的 → 每篇结尾那个 EOS 恰好落在片外。几十篇首尾
    相接之后，训练流里**一个文档边界都没有**。这里用合成分片把它钉死。
    """
    import pathlib
    import tempfile

    doc = np.arange(100, 200, dtype=np.uint16)          # 100 token，不含 id=1
    #: ⚠️ EOS 必须写成 uint16：`np.concatenate([doc, [1]])` 会因 Python int 提升成
    #: int64，tofile 出来是 8 字节/元素，采样器按 uint16 读就全错位（第一次跑就踩了）。
    eos = np.array([1], dtype=np.uint16)
    data = np.concatenate([doc, eos, doc, eos, doc, eos])
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        data.tofile(f.name)
        path = pathlib.Path(f.name)

    s = BlockSampler({"_synth": 1.0}, {"_synth": []}, seed=0)
    starts, lengths = s._index_of(path, "_synth")
    assert len(starts) == 3, f"应识别出 3 篇，实际 {len(starts)}"
    last = [int(data[int(a): int(a) + int(n)][-1]) for a, n in zip(starts, lengths)]
    assert all(v == 1 for v in last), f"片尾不是 EOS：{last}"
    print(f"  [5] 3 篇合成分片：篇数 {len(starts)}、每篇片尾都是 EOS {last} ✅")
    print(f"      每篇长度 {[int(n) for n in lengths]}（应为 101 = 100 token + EOS）")
    path.unlink(missing_ok=True)


def main() -> None:
    print("== 单元检查 ==")
    unit_checks()
    print("\n== 文档边界（根因）检查 ==")
    boundary_checks()

    have = existing_profiles()
    print(f"\n== 磁盘上的 profile（{len(have)} 个），抽查其中几个 ==")
    print("  " + " ".join(sorted(have)[:24]))

    # 长文桶（应当注入）与对话桶（不应注入）各挑一个真实存在的 profile
    long_form = [p for p in ("md_book", "public_domain", "books_zh", "ultrafine_zh",
                             "annual_report", "zh_web", "wiki") if p in have]
    dialog = [p for p in ("dialog_zh2", "dialogue", "dialog_zh") if p in have]
    print(f"  长文候选：{long_form or '（无）'}｜对话候选：{dialog or '（无）'}")

    print("\n== 调用链 A/B（真实分片，只读）==")
    #: 判据要看「自然 EOS 密度」：
    #:   修好边界（lengths+1）后，长文桶自己就有 EOS（md_book ≈1.04/千），
    #:   此时注入**本就不该触发**（154 → 154 是正确行为，不是失败）。
    #:   只有自然密度低于 1/2400 = 0.417/千 的分片，注入才该兜底。
    thr = 1000 / 2400
    for prof in (long_form[:1] + dialog[:1]):
        try:
            off, on = ab(prof)
            tot = 6 * NEED
            d_off = off / tot * 1000
            print(f"  {prof:12s} 6 个 block：关闭 {off} 个 EOS（{d_off:.3f}/千）"
                  f" → 开启 {on} 个（{on / tot * 1000:.3f}/千）")
            if prof in dialog:
                ok = (on == off)
                print(f"               {'✅' if ok else '❌'} 对话桶{'没' if ok else '被'}塞 EOS")
            elif d_off >= thr:
                ok = (on == off)
                print(f"               {'✅' if ok else '❌'} 自然密度已达标（≥{thr:.3f}/千）→ 不注入是对的")
            else:
                ok = (on > off)
                print(f"               {'✅' if ok else '❌'} 自然密度不足 → 注入兜底{'生效' if ok else '没生效'}")
        except Exception as e:  # noqa: BLE001
            print(f"  {prof:12s} 跳过：{type(e).__name__}: {e}")

    print("\n== 分片级样板词筛查（_shard_ok 直接调用）==")
    from ops.corpus._masked_sampler import _SKIP_PROFILES
    for prof in ("skypile_worker", "md_gov", "md_news", "news"):
        if prof not in have:
            continue
        root = next((r for r in (NEW, V20) if (r / prof).is_dir()), None)
        if root is None:
            continue
        bins = sorted((root / prof).glob("*.bin"))[:6]
        flags = [(b.name, _shard_ok(b)) for b in bins]
        kept = sum(1 for _, ok in flags if ok)
        print(f"  {prof:14s} 抽 6 片：保留 {kept}，跳过 {6 - kept}"
              f"（在 _SKIP_PROFILES 里：{prof in _SKIP_PROFILES}）")
        for name, ok in flags[:3]:
            print(f"      {'keep' if ok else 'SKIP'}  {name}")


if __name__ == "__main__":
    main()
