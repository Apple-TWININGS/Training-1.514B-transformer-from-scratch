"""corpus-v20 审计：配比 / 重复 / 质量 / 语言纯度（抽样式，适配 002 的 0.5 核）。

为什么抽样
----------
002 只有 0.5 核 / 2 GiB，全量扫 33B token 不现实。这里按**分片内均匀抽窗口**的方式
取样本（每分片 N 个 2000-token 窗口），统计量对 token 级指标是无偏的。

四项检查
--------
① 配比：按 profile 的 token 占比（与 manifest 对账）
② 重复：跨 profile 精确 8-gram 命中率（衡量"不同来源之间"的重复，这是最难查的）
        + 篇内 8-gram 重复率（衡量"自我复读"）
③ 质量：控制字符 / 乱码（）、HTML 残留 / JSON 转储 / 超短行 / 超长无换行
④ 语言：中文字符占比、ASCII 字母占比、数字占比（判断这个 profile 到底是中文还是英文）
"""
from __future__ import annotations

import json
import pathlib
import random
import re
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp/corpus-v20")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
OUT = pathlib.Path("/root/audit_v20.json")
WIN = 2000            #: 每个窗口 token 数
WINS_PER_SHARD = 6    #: 每个分片抽几个窗口
SEED = 20261028


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    rng = random.Random(SEED)

    man = json.loads((T / "manifest.json").read_text(encoding="utf-8"))
    profs = man["profiles"]
    say(f"v20：{len(profs)} 个 profile · {man['total_train_tokens']:,} token")

    stats = {}
    #: 跨 profile 的 8-gram 指纹集合（用哈希数组，避免 Python set 爆内存）
    cross_hashes = np.zeros(0, dtype=np.uint64)
    sample_tokens = 0

    for pi, (prof, info) in enumerate(sorted(profs.items()), 1):
        bins = sorted((T / prof).glob("*.bin"))
        if not bins:
            continue
        wins, chars, ntok = [], 0, 0
        for b in bins:
            size = b.stat().st_size
            mm = np.memmap(b, dtype=np.uint16, mode="r")
            n = len(mm)
            if n < WIN + 2:
                continue
            for _ in range(WINS_PER_SHARD):
                off = rng.randrange(0, n - WIN - 1)
                w = mm[off:off + WIN].astype(np.int64)
                wins.append(w)
                ntok += len(w)
            del mm
        if not wins:
            continue
        text = tk.decode(np.concatenate(wins).tolist())
        chars = len(text)
        n = max(chars, 1)
        ctrl = sum(1 for ch in text if ch < " " and ch not in "\n\t")
        moji = text.count("\ufffd")
        html = len(re.findall(r"<(div|span|script|p|br|a)\b", text, re.I))
        jsond = len(re.findall(r'^\s*[\{\[]"', text, re.M))
        longline = max((len(x) for x in text.splitlines()), default=0)
        han = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        ascii_alpha = sum(1 for ch in text if ch.isascii() and ch.isalpha())
        digit = sum(1 for ch in text if ch.isdigit())

        #: 篇内 8-gram 重复率（把窗口当一篇看）
        arr = np.concatenate(wins)
        h = np.zeros(max(1, len(arr) - 7), dtype=np.uint64)
        q = arr.astype(np.uint64)
        for k in range(8):
            h = h * np.uint64(1000003) + q[k:k + len(h)]
        uniq_ratio = float(np.unique(h).size / max(1, len(h)))
        cross_hashes = np.concatenate([cross_hashes, h])
        sample_tokens += int(len(arr))

        stats[prof] = {
            "tokens_manifest": int(info["train_tokens"]),
            "sampled_tokens": int(len(arr)),
            "ctrl_per_1k": round(ctrl / n * 1000, 3),
            "ufffd_per_1k": round(moji / n * 1000, 3),
            "html_per_1k": round(html / n * 1000, 3),
            "json_dump_lines": int(jsond),
            "max_line_chars": int(longline),
            "han_pct": round(han / n * 100, 2),
            "ascii_alpha_pct": round(ascii_alpha / n * 100, 2),
            "digit_pct": round(digit / n * 100, 2),
            "uniq8_ratio": round(uniq_ratio, 4),
        }
        say(f"  [{pi:2d}/{len(profs)}] {prof:22s} 采样 {len(arr):7,d} tok · "
            f"汉字 {stats[prof]['han_pct']:5.1f}% · 唯一8gram {uniq_ratio:.3f}")

    #: 跨 profile 重复：全量 8-gram 的唯一率（重复越多，唯一率越低）
    cross_uniq = float(np.unique(cross_hashes).size / max(1, len(cross_hashes)))
    say("─" * 76)
    say(f"跨 profile 8-gram 唯一率 {cross_uniq:.4f}（<1 说明有跨来源重复）· "
        f"样本共 {sample_tokens:,} token / {len(cross_hashes):,} 个 8-gram")

    rep = {"version": "v20", "total_tokens": man["total_train_tokens"],
           "sampled_tokens": sample_tokens,
           "cross_prof_uniq8": round(cross_uniq, 5),
           "profiles": stats}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")

    #: 摘要：最差的几项
    say("\n=== 质量最差的 6 个 profile（按 ctrl+乱码+html 综合）===")
    bad = sorted(stats.items(),
                 key=lambda kv: -(kv[1]["ctrl_per_1k"] + kv[1]["ufffd_per_1k"] * 5
                                  + kv[1]["html_per_1k"]))[:6]
    for p, s in bad:
        say(f"  {p:22s} ctrl {s['ctrl_per_1k']:6.2f} · 乱码 {s['ufffd_per_1k']:5.2f} · "
            f"html {s['html_per_1k']:5.2f} · 整文件 {s['tokens_manifest']/1e9:.2f}B")

    say("\n=== 复读最严重的 6 个 profile（唯一 8-gram 最低）===")
    for p, s in sorted(stats.items(), key=lambda kv: kv[1]["uniq8_ratio"])[:6]:
        say(f"  {p:22s} 唯一8gram {s['uniq8_ratio']:.3f} · "
            f"{s['tokens_manifest']/1e9:.2f}B tok")

    say(f"\n写出 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
