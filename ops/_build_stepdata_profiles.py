# -*- coding: utf-8 -*-
"""把盘上现成的 stepdata（工具调用 / 应用题）摊成「一行一篇」的 raw 分片，
供 `_append_tok65k.py` 直接追加成两个新 profile：`tool` 与 `mathwp`。

为什么走 raw 分片而不是直接写 bin：追加器已经带三道闸（字节对账 / 分片轮换 /
回读 manifest），复用它能少写一份容易漂的逻辑。

为什么跳过 `_clean_shards.py`：这批是**人工/半人工策展过的指令数据**，不是网页
正文 —— 没有导航行、没有跨文档模板可去；而它的 `MIN_CHARS=200` 会把短记录
（工具调用一轮几十字）整批砍掉，正是老 Agent 记过的那个坑。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import zstandard as zstd  # noqa: E402

T = pathlib.Path("/root/autodl-tmp")
STEP = T / "stepdata"
RAW = T / "corpus-raw"
MIN_CHARS = 80


def emit(path: pathlib.Path, docs: list[str], seen: set[str]) -> int:
    """一行一篇、UTF-8、zstd-10。返回真正写进去的篇数。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    cs = zstd.ZstdCompressor(level=10)
    kept = 0
    with path.open("wb") as f, cs.stream_writer(f, closefd=False) as w:
        for d in docs:
            one = " ".join(d.split())          # 压成单行：追加器按 \n 切文档
            if len(one) < MIN_CHARS:
                continue
            h = hashlib.blake2b(one.encode("utf-8"), digest_size=8).digest()
            if h in seen:
                continue
            seen.add(h)
            w.write(one.encode("utf-8") + b"\n")
            kept += 1
    print(f"    {path.name}: {kept} 篇 · {path.stat().st_size/1e6:.1f} MB(zst)", flush=True)
    return kept


def flat(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return " ".join(flat(x) for x in v)
    if isinstance(v, dict):
        return " ".join(flat(x) for x in v.values())
    return str(v)


# ────────────────────────────── tool ──────────────────────────────
def tool_docs():
    #: ① glaive-function-calling-v2：system 里带函数签名，chat 里是 User/Assistant/Function call 的剧本
    p = STEP / "glaive-tool" / "glaive-function-calling-v2.json"
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        for r in data:
            yield f"[工具调用] {r.get('system','')} {r.get('chat','')}"

    #: ② hermes：conversations 是 from/value 的列表，tools 是函数签名列表
    for name in ("func-calling.json", "glaive-function-calling-5k.json",
                 "json-mode-singleturn.json", "json-mode-agentic.json"):
        p = STEP / "hermes-tool" / name
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        for r in data:
            turns = " ".join(f"{t.get('from','')}: {t.get('value','')}"
                             for t in (r.get("conversations") or []) if isinstance(t, dict))
            yield f"[工具调用] {flat(r.get('tools'))} {turns}"

    #: ③ when2call：tools + messages（"该不该调"的判断数据）
    p = STEP / "when2call" / "train" / "when2call_train_sft.jsonl"
    if p.is_file():
        with p.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                yield f"[工具调用] {flat(r.get('tools'))} {flat(r.get('messages'))}"


# ────────────────────────────── mathwp ──────────────────────────────
def math_docs():
    #: ① GSM8K（main + socratic + 另一份镜像）
    for d in ("gsm8k/main", "gsm8k/socratic"):
        p = STEP / d / "train-00000-of-00001.parquet"
        if p.is_file():
            import pyarrow.parquet as pq
            for r in pq.read_table(str(p)).to_pylist():
                yield f"问题：{r.get('question','')} 解答：{r.get('answer','')}"
    for name in ("train.jsonl", "test.jsonl"):
        p = STEP / "gsm8k-gh" / name
        if p.is_file():
            with p.open(encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    yield f"问题：{r.get('question','')} 解答：{r.get('answer','')}"
    #: ② orca-math：20 万条生活情境应用题 + 逐步解法
    p = STEP / "orca-math" / "data" / "train-00000-of-00001.parquet"
    if p.is_file():
        import pyarrow.parquet as pq
        for r in pq.read_table(str(p)).to_pylist():
            yield f"问题：{r.get('question','')} 解答：{r.get('answer','')}"
    #: ③ MATH-500：竞赛级题 + 完整推导
    p = STEP / "math500" / "test.jsonl"
    if p.is_file():
        with p.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                yield (f"问题：{r.get('problem','')} 解答：{r.get('solution','')} "
                       f"答案：{r.get('answer','')}")


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("tool", "all"):
        print("[tool] 摊平工具调用数据", flush=True)
        n = emit(RAW / "tool" / "part-00000.txt.zst", tool_docs(), set())
        if n == 0:
            print("  ✗ tool 一篇都没留下，停手"); return 2
    if which in ("mathwp", "all"):
        print("[mathwp] 摊平应用题/推理数据", flush=True)
        n = emit(RAW / "mathwp" / "part-00000.txt.zst", math_docs(), set())
        if n == 0:
            print("  ✗ mathwp 一篇都没留下，停手"); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
