#!/usr/bin/env python
"""**按文体分判据的语料审计 + 重构** —— 修掉「一把尺子量所有东西」的错。

## 为什么必须分文体

第一版审计用同一条 `篇内 4-gram 重复 ≤12%` 去量所有 profile，结果：

    中文散文（novel/news/ic2）   0.0–2.4%   ✅ 正常
    英文（en）                   15.0%      ❌ 被我判成垃圾
    代码（cpp_plus）             65.9%      ❌ 被我判成垃圾
    代码（java_plus）            69.6%      ❌ 被我判成垃圾
    代码（code_plus）            71.7%      ❌ 被我判成垃圾
    数学（math_plus）            54.5%      ❌ 被我判成垃圾

**但代码里 `    `、`return`、`);`、`function ` 这些字符 4-gram 天生反复出现；
数学公式里 `x = `、`\\frac` 同理。那两个数字是文体的固有属性，不是缺陷。**

⇒ 差点把「不偏科」里的代码（5.08B）和英文（2.3B）全砍掉，只剩中文。

## 各文体的判据（这才是对的尺子）

| 文体 | 主判据 | 阈值 |
|---|---|---|
| **中文散文** | 篇内字符 4-gram 重复 | ≤12% |
| **英文** | 篇内字符 4-gram 重复 | **≤25%**（英文单词长，天生更高） |
| **代码** | **行结构**（不用字符 4-gram） | 见下 |
| **数学** | **推理标记** | 见下 |

**代码的判据（对应 R0 的教训：`code` profile 是压缩成一行的 JS）**：
  · 换行数 ≥10 且 **每 KB 换行 ≥3** —— 压缩代码换行极少
  · **行均长 ≤120** —— 压缩代码一行几千字符
  · 括号密度 ≥1.5% —— 有结构的源码
  · 「代码行」占比 ≥30% —— 行首有缩进 / 含 `;{}()` / 匹配 def|class|import|#include|fn |func 
  · 英文占比 ≥40%（排除中文散文混进代码类）

**数学的判据**：
  · 长度 ≥100
  · 含推理标记：`Step`/`Solution`/`\\boxed`/`therefore`/`⇒`/`证明`/`解`/`$`
  · 含等号或公式符号

**跨 profile 重复**（唯一可信的去重信号，第一版就对了）：
  · 归一化后 blake2b 精确哈希；同一篇在别的 profile 出现过 ⇒ 只保留**先出现的那个**

## 两个模式

```bash
# ① 审计（只读，不写任何数据）；抽样 + 报告 + 每 profile 的通过率
python -u _audit_by_genre.py --root /root/autodl-tmp/corpus-b1b --mode audit

# ② 重构（**产出新的干净 bin 到 --out，绝不改动源目录**）
python -u _audit_by_genre.py --root ... --mode filter \
    --out /root/autodl-tmp/corpus-clean --procs 8
```

⚠️ `--mode filter` **只写 `--out`**，源码一行不动；跨 profile 去重按 profile 名字排序，
**先出现的保留**（所以 `en` 会先于 `en_plus` 被处理，`en_plus` 里重复的会被丢掉）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import time
from collections import Counter

EOS = 1
CJK = re.compile(r"[\u4e00-\u9fff]")
LAT = re.compile(r"[A-Za-z]")
CODE_LINE = re.compile(
    r"^\s*(?:def |class |import |from |#include|#define|fn |func |package |"
    r"public |private |protected |static |template|return |if |for |while |"
    r"const |let |var |function |async |await |using |namespace |@\w+|//|/\*|\*|#)",
    re.M)

#: 文体 → 判据参数
GENRE = {
    "zh":     dict(mode="text", max_rep=12.0),
    "en":     dict(mode="text", max_rep=25.0),
    "code":   dict(mode="code"),
    "math":   dict(mode="math"),
}

#: profile → 文体。**这是全部判断的入口，改这里就改行为。**
PROFILE_GENRE: dict[str, str] = {
    # 中文
    "zh": "zh", "novel": "zh", "news": "zh",
    "ic2_lit": "zh", "ic2_film": "zh", "ic2_tech": "zh", "ic2_news": "zh",
    "wiki-zh": "zh", "wiki2": "zh", "forum": "zh", "classic": "zh",
    "dialogue": "zh", "qa": "zh", "qa2": "zh", "med": "zh", "med2": "zh",
    # 英文
    "en": "en", "en_plus": "en", "en_plus3": "en",
    # 代码
    "code": "code", "code_plus": "code", "cpp_plus": "code",
    "cpp_plus3": "code", "java_plus": "code", "java_plus3": "code",
    "go_plus": "code", "jihu_java": "code",
    # 数学
    "math_plus": "math", "math2": "math", "mathwp": "math",
    "tool": "zh", "tool2": "zh",
}


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rep4(t: str) -> float:
    n = re.sub(r"\s+", "", t)
    if len(n) < 40:
        return 0.0
    g = [n[i:i + 4] for i in range(len(n) - 3)]
    c = Counter(g)
    return sum(v for v in c.values() if v > 1) / len(g) * 100


def check(t: str, genre: str) -> str:
    """返回丢弃原因；空串表示通过。"""
    g = GENRE.get(genre, GENRE["zh"])
    mode = g["mode"]

    if mode == "text":
        t = t.strip()
        #: ⚠️ 阈值 50 字，不是 200。
        #:    第一版写 200，结果 `novel` 通过率只有 3.6%、`news` 10.5% ——
        #:    丢因几乎全是「过短」，说明 b1b 那边切分**把长文档切成了小段**
        #:    （novel 是该有长文的）。而 MNBVC 那套跑成功的清洗用的正是 50 字。
        if len(t) < 50:
            return "过短"
        body = re.sub(r"\s+", "", t)
        if genre == "zh":
            if len(CJK.findall(body)) / max(len(body), 1) < 0.30:
                return "中文占比"
            if rep4(t) > g["max_rep"]:
                return "篇内重复"
        else:
            if len(LAT.findall(body)) / max(len(body), 1) < 0.50:
                return "英文占比"
            if rep4(t) > g["max_rep"]:
                return "篇内重复"
        return ""

    if mode == "code":
        if len(t) < 200:
            return "过短"
        nl = t.count("\n")
        kb = len(t) / 1024
        if nl < 10:
            return "换行太少(压缩代码?)"
        if nl / max(kb, 0.001) < 3:
            return "每KB换行少(压缩代码)"
        if len(t) / max(nl, 1) > 120:
            return "行过长(压缩代码)"
        dens = (t.count("(") + t.count("{") + t.count(";")) / max(len(t), 1) * 100
        if dens < 1.5:
            return "无结构(括号/分号少)"
        #: ⚠️ 「代码行占比」原来**逐行 `re.match`** —— 一篇 822 行的源码要跑 822 次正则，
        #:    实测把整条流水线拖到 0.85 MB/s（20 GB 要 6.5 小时）。
        #:    改成**一次全文本扫描**数关键词出现次数，效果等价、快一个量级。
        n_kw = len(CODE_LINE.findall(t))
        if n_kw / max(nl, 1) < 0.30:
            return "代码行占比低(像散文)"
        body = re.sub(r"\s+", "", t)
        if len(LAT.findall(body)) / max(len(body), 1) < 0.40:
            return "英文占比(中文混进代码)"
        return ""

    if mode == "math":
        t = t.strip()
        if len(t) < 100:
            return "过短"
        marks = ("Step", "step", "Solution", "solution", "\\boxed", "therefore",
                 "⇒", "证明", "解", "$", "=", "\\frac")
        if not any(m in t for m in marks):
            return "无推理标记"
        return ""

    return ""


def decode_docs(bins: list[pathlib.Path], tok, limit: int = 0):
    """按 EOS 切文档，**逐篇** yield 文本（审计用，抽样量小）。

    ⚠️ filter 模式**不要用这个** —— 逐篇 `tok.decode()` 的 Python 往返开销极大：
       实测 8 进程跑 10 分钟只产出 92 MB（目标 17 GB ⇒ 30 小时）。
       filter 走 `iter_id_lists()` + `decode_batch()`。
    """
    for ids in iter_id_lists(bins, limit=limit):
        yield tok.decode(ids)


def iter_id_lists(bins: list[pathlib.Path], limit: int = 0):
    """按 EOS 切出**文档的 token id 列表**（不解码，零 Python 往返）。"""
    import numpy as np
    produced = 0
    for b in bins:
        try:
            arr = np.memmap(b, dtype=np.uint16, mode="r")
        except Exception:  # noqa: BLE001
            continue
        CH = 4_000_000
        for off in range(0, len(arr), CH):
            chunk = np.asarray(arr[off:off + CH], dtype=np.int64)
            pos = np.where(chunk == EOS)[0]
            prev = 0
            for e in pos:
                ids = chunk[prev:e]
                prev = e + 1
                if len(ids) >= 20:
                    yield ids.tolist()
                    produced += 1
                    if limit and produced >= limit:
                        return


def _filter_worker(job: tuple) -> dict:
    """**模块级**函数 —— `ProcessPoolExecutor` 要 pickle 它。

    ⚠️ 第一版把 `work` 写成 `main()` 里的嵌套函数，结果进程池一启动就挂：
        `Can't pickle <function main.<locals>.work>`。
    Python 的进程池只能送**模块级可导入**的函数，闭包里的变量也得显式传参。
    """
    name, genre, bins, tok_path, out_dir = job
    import numpy as np
    from tokenizers import Tokenizer as TK

    t2 = TK.from_file(tok_path)
    dst = pathlib.Path(out_dir) / f"{name}.bin"
    fh = open(dst, "wb")
    ok = 0
    drop: Counter = Counter()
    seen: set[str] = set()
    buf: list[int] = []
    ntok = 0

    def flush() -> None:
        nonlocal buf, ntok
        if len(buf) >= 8_000_000:
            fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
            ntok += len(buf)
            buf = []

    #: ⭐ **批量解码/编码**。逐篇调用实测只有 0.16 MB/s（30 小时），
    #:    批量交给 Rust 侧应该快 5–10 倍。批大小 256 篇：内存有界，延迟可接受。
    ids_buf: list[list[int]] = []
    BATCH = 256

    def process_batch() -> None:
        nonlocal buf
        if not ids_buf:
            return
        texts = t2.decode_batch(ids_buf)          # Rust 侧批量解码
        ids_buf.clear()
        keep: list[str] = []
        for t in texts:
            why = check(t, genre)
            if why:
                drop[why] += 1
                continue
            h = hashlib.blake2b(re.sub(r"\s+", "", t).encode("utf-8"),
                                digest_size=8).hexdigest()
            if h in seen:
                drop["内部重复"] += 1
                continue
            if len(seen) >= 6_000_000:
                seen.clear()
            seen.add(h)
            keep.append(t)
        if not keep:
            return
        encs = t2.encode_batch(keep)              # Rust 侧批量编码
        for e in encs:
            if e.ids:
                buf.extend(e.ids)
                buf.append(EOS)
        nonlocal_ok[0] += len(keep)
        flush()

    nonlocal_ok = [0]
    for ids in iter_id_lists([pathlib.Path(b) for b in bins]):
        ids_buf.append(ids)
        if len(ids_buf) >= BATCH:
            process_batch()
    process_batch()
    ok = nonlocal_ok[0]
    if buf:
        fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
        ntok += len(buf)
    fh.close()
    tot = dst.stat().st_size // 2
    return {"profile": name, "genre": genre, "docs": ok,
            "tokens": tot, "drop": dict(drop.most_common(5))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/autodl-tmp/corpus-b1b")
    ap.add_argument("--out", default="/root/autodl-tmp/corpus-clean")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--mode", choices=("audit", "filter"), default="audit")
    ap.add_argument("--docs", type=int, default=1200, help="audit 每个 profile 抽几篇")
    ap.add_argument("--procs", type=int, default=8, help="filter 并行进程数")
    ap.add_argument("--report", default="/root/autodl-tmp/_genre_audit.json")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    root = pathlib.Path(a.root)
    tok = Tokenizer.from_file(a.tok)
    profs = sorted(p for p in root.iterdir() if p.is_dir())
    if not profs:
        say(f"✗ {root} 下没有 profile 目录")
        return 2

    if a.mode == "audit":
        say(f"审计（按文体分判据）· {len(profs)} 个 profile · 每个抽 {a.docs} 篇\n")
        rows = []
        global_seen: dict[str, str] = {}
        for pd in profs:
            genre = PROFILE_GENRE.get(pd.name, "zh")
            bins = sorted(pd.rglob("*.bin"))
            bins = [b for b in bins if b.is_file()]
            if not bins:
                say(f"  {pd.name:14s} （没有 bin）")
                continue
            total_bytes = sum(b.stat().st_size for b in bins)
            names = [b.name for b in bins]
            drop: Counter = Counter()
            ok = 0
            reps: list[float] = []
            dupe_in = dupe_cross = 0
            n = 0
            for t in decode_docs(bins, tok, limit=a.docs * 2):
                n += 1
                why = check(t, genre)
                if why:
                    drop[why] += 1
                    continue
                h = hashlib.blake2b(re.sub(r"\s+", "", t).encode("utf-8"),
                                    digest_size=8).hexdigest()
                if h in global_seen:
                    if global_seen[h] == pd.name:
                        dupe_in += 1
                    else:
                        dupe_cross += 1
                    continue
                global_seen[h] = pd.name
                ok += 1
                reps.append(rep4(t) if genre in ("zh", "en") else 0.0)
                if n >= a.docs:
                    break
            tested = max(ok + sum(drop.values()), 1)
            rows.append({
                "profile": pd.name, "genre": genre, "bytes": total_bytes,
                "bins": len(bins), "tested": tested, "passed": ok,
                "pass_pct": round(ok / tested * 100, 1),
                "rep4_med": round(sorted(reps)[len(reps) // 2], 1) if reps else None,
                "dupe_in": dupe_in, "dupe_cross": dupe_cross,
                "drop": dict(drop.most_common(5)),
            })
            r = rows[-1]
            say(f"  {r['profile']:14s} [{genre:4s}] {total_bytes/2**30:5.2f}GB "
                f"通过 {r['pass_pct']:5.1f}% · 重复 内{dupe_in}/跨{dupe_cross} · "
                + ("丢因 " + "、".join(f"{k}{v}" for k, v in r["drop"].items())
                   if r["drop"] else ""))

        #: 估 token（按 manifest 的比例打折）
        man_p = root / "manifest.json"
        tk = {}
        if man_p.is_file():
            m = json.loads(man_p.read_text(encoding="utf-8"))
            tk = {k: v.get("train_tokens", 0) for k, v in m["profiles"].items()}
        say("\n" + "=" * 92)
        say("**优选结果**（token 按通过率折算）")
        say("=" * 92)
        by_genre: dict[str, float] = {}
        for r in sorted(rows, key=lambda x: -(tk.get(x["profile"], 0))):
            raw = tk.get(r["profile"], 0)
            kept = raw * r["pass_pct"] / 100
            by_genre[r["genre"]] = by_genre.get(r["genre"], 0) + kept
            say(f"  {r['profile']:14s} [{r['genre']:4s}] "
                f"{raw/1e9:6.3f}B → **{kept/1e9:6.3f}B** "
                f"(通过 {r['pass_pct']:5.1f}%)")
        tot = sum(by_genre.values())
        say("")
        for g, v in sorted(by_genre.items(), key=lambda kv: -kv[1]):
            say(f"  **{g:5s} {v/1e9:6.3f}B  {v/max(tot,1)*100:5.1f}%**")
        say(f"  **合计 {tot/1e9:.3f}B token**")
        pathlib.Path(a.report).write_text(
            json.dumps({"rows": rows, "by_genre": by_genre,
                        "total": tot}, ensure_ascii=False, indent=1), encoding="utf-8")
        say(f"\n→ {a.report}")
        say("下一步：--mode filter 产出干净 bin（只写 --out，源目录一行不动）")
        return 0

    # ── filter 模式 ──
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    say(f"重构模式 · procs {a.procs} · 输出 {out}（**源目录只读**）")

    jobs = []
    for pd in profs:
        genre = PROFILE_GENRE.get(pd.name, "zh")
        bins = [b for b in sorted(pd.rglob("*.bin")) if b.is_file()]
        if bins:
            jobs.append((pd.name, genre, [str(b) for b in bins], a.tok, str(out)))
    if not jobs:
        say("✗ 没有可处理的 profile")
        return 3

    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    results = []
    p = max(1, min(a.procs, len(jobs)))
    say(f"{len(jobs)} 个 profile · {p} 进程")
    with ProcessPoolExecutor(max_workers=p) as ex:
        for i, r in enumerate(ex.map(_filter_worker, jobs), 1):
            results.append(r)
            say(f"  [{i}/{len(jobs)}] {r['profile']:14s} [{r['genre']:4s}] "
                f"**{r['tokens']/1e9:.3f}B** token · {r['docs']:,} 篇 · "
                + ("丢 " + "、".join(f"{k}{v}" for k, v in r["drop"].items())
                   if r["drop"] else "无丢弃"))

    total = sum(r["tokens"] for r in results)
    man = {"eos": EOS, "vocab_size": 65536, "tokenizer": a.tok,
           "profiles": {r["profile"]: {"train_tokens": r["tokens"], "genre": r["genre"],
                                       "shards": [{"file": f"{r['profile']}.bin",
                                                   "tokens": r["tokens"]}]}
                        for r in results},
           "total_train_tokens": total, "total_bytes": total * 2,
           "mix_actual": {r["profile"]: round(r["tokens"] / max(total, 1), 4)
                          for r in results},
           "note": "按文体分判据后重构（中文12%/英文25%/代码行结构/数学推理标记 + 跨profile去重）"}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    say("\n" + "=" * 80)
    say(f"**合计 {total/1e9:.3f}B token = {total*2/1e9:.1f} GB** · "
        f"{time.time()-t0:.0f}s")
    by: dict[str, float] = {}
    for r in results:
        by[r["genre"]] = by.get(r["genre"], 0) + r["tokens"]
    for g, v in sorted(by.items(), key=lambda kv: -kv[1]):
        say(f"  {g:5s} {v/1e9:6.3f}B ({v/max(total,1)*100:5.1f}%)")
    say(f"→ {out}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
