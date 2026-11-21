# -*- coding: utf-8 -*-
"""抓 + 洗 + 转：三源中文多轮对话 → SFT 行（2026-11-22）

源：
    naturalconv  xywang1/NaturalConv        19,919 段真多轮（content = 轮流说的话）
    oasst1       OpenAssistant/oasst1       中文人机对话树（prompter / assistant）
    lccc         silver/lccc                lccc_base_train.jsonl.gz（370 MB，原始是**分词后带空格**，必须去空格）

输出（每行 {prompt, answer, tag, src, turns}）：
    /root/autodl-tmp/chat_multi/<src>.jsonl

渲染口径（与 `_sft_from_ckpt_051.py` 的 prompt/answer 兼容，不动 tokenizer）：
    system   → "设定：{内容}\\n"
    user     → "问：{内容}\\n"
    assistant→ "答：{内容}\\n"
    每个 assistant 轮展开成一条样本，prompt 段（含历史）训练时会被 -100 遮住。

用法：
    python ops/sft/_fetch_chat_multiturn.py --src naturalconv,oasst1,lccc --lccc-max 30000
    python ops/sft/_fetch_chat_multiturn.py --src lccc --dry-run      # 只看清洗统计
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import pathlib
import random
import re
import urllib.request

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

OUT_DIR = pathlib.Path(os.environ.get("CHAT_MULTI_DIR", "/root/autodl-tmp/chat_multi"))
LCCC_URL = ("https://hf-mirror.com/datasets/silver/lccc/resolve/main/"
            "lccc_base_train.jsonl.gz")

CJK = re.compile(r"[\u4e00-\u9fff]")
URL = re.compile(r"https?://|www\.|\.com|\.cn/")
CJK_GAP = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
SYSTEMS = [
    "你是一个中文助手，说话简短、自然，像正常聊天。",
    "你是一个中文助手。回答先给结论，再补必要的细节，别啰嗦。",
    "你是一个中文助手，语气平和，遇到不懂的就直说。",
]


def clean_turn(s: str) -> str:
    s = CJK_GAP.sub("", str(s or "").strip())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def ok_turn(s: str) -> bool:
    if not (2 <= len(s) <= 90):
        return False
    if URL.search(s):
        return False
    cjk = len(CJK.findall(s))
    return cjk >= 2 and cjk / max(1, len(s)) >= 0.5


def clean_dialog(turns: list[str]) -> list[str] | None:
    turns = [clean_turn(t) for t in turns]
    if not (2 <= len(turns) <= 8):
        return None
    if not all(ok_turn(t) for t in turns):
        return None
    return turns


def render(msgs: list[dict]) -> str:
    out = []
    for m in msgs:
        if m["role"] == "system":
            out.append(f"设定：{m['content']}\n")
        elif m["role"] == "user":
            out.append(f"问：{m['content']}\n")
        else:
            out.append(f"答：{m['content']}\n")
    return "".join(out)


def expand(msgs: list[dict], src: str, tag: str, rnd: random.Random,
           max_turns: int = 4, sys_ratio: float = 0.33) -> list[dict]:
    """每个 assistant 轮一条样本；最多取末尾 max_turns 个 assistant 轮。"""
    rows = []
    asst = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    for i in asst[-max_turns:]:
        hist = msgs[:i]
        if not any(m["role"] == "user" for m in hist):
            continue
        prompt_msgs = []
        if rnd.random() < sys_ratio:
            prompt_msgs.append({"role": "system", "content": rnd.choice(SYSTEMS)})
        prompt_msgs += hist
        rows.append({
            "prompt": render(prompt_msgs) + "答：",
            "answer": msgs[i]["content"],
            "tag": tag,
            "src": src,
            "turns": len([m for m in hist if m["role"] == "user"]),
        })
    return rows


def from_naturalconv(rnd: random.Random, limit: int = 0, window: int = 6) -> list[list[str]]:
    """NaturalConv 每段有 20+ 轮，直接按 2–8 轮过滤会全军覆没；改成滑窗切 6 轮。"""
    from datasets import load_dataset

    ds = load_dataset("xywang1/NaturalConv", split="train", streaming=True)
    out = []
    for i, rec in enumerate(ds):
        if limit and i >= limit:
            break
        raw = rec.get("content") or []
        if not isinstance(raw, list):
            continue
        for s in range(0, max(1, len(raw) - window + 1), window // 2 or 1):
            turns = clean_dialog(raw[s:s + window])
            if turns:
                out.append(turns)
                break
    return out


def from_oasst1(rnd: random.Random, max_dialogs: int = 6000) -> list[list[dict]]:
    """中文对话树 → 对话链。放宽口径：不要求 review_result，任何 zh 节点都向上回溯成链。"""
    from datasets import load_dataset

    ds = load_dataset("OpenAssistant/oasst1", split="train")
    zh = [r for r in ds if r.get("lang") == "zh" and not r.get("deleted") and (r.get("text") or "").strip()]
    print(f"  OASST1 中文节点 {len(zh):,}", flush=True)
    by_id = {r["message_id"]: r for r in zh}

    def chain_of(mid: str) -> list[dict]:
        chain = []
        cur = mid
        guard = 0
        while cur and guard < 12:
            r = by_id.get(cur)
            if r is None:
                break
            chain.append(r)
            cur = r.get("parent_id")
            guard += 1
        chain.reverse()
        return [{"role": "user" if r["role"] == "prompter" else "assistant",
                 "content": clean_turn(r["text"])} for r in chain]

    ids = list(by_id)
    rnd.shuffle(ids)
    seen_roots: set[str] = set()
    dialogs = []
    for mid in ids:
        chain = chain_of(mid)
        if len(chain) < 2:
            continue
        key = chain[0]["content"] + chain[1]["content"]
        if key in seen_roots:
            continue
        if not all(ok_turn(m["content"]) for m in chain):
            continue
        if not any(m["role"] == "assistant" for m in chain):
            continue
        seen_roots.add(key)
        dialogs.append(chain)
        if len(dialogs) >= max_dialogs:
            break
    return dialogs


def from_lccc(rnd: random.Random, want: int = 25000, keep_ratio: float = 0.35) -> list[list[str]]:
    """流式拉 370MB gz，边解压边过滤 + 蓄水池抽样（避免只取到文件头那批话题）。"""
    print(f"  下载 {LCCC_URL}", flush=True)
    resp = urllib.request.urlopen(LCCC_URL, timeout=120)
    reservoir: list[list[str]] = []
    seen = 0
    bad = 0
    with gzip.GzipFile(fileobj=io.BufferedReader(resp, buffer_size=1 << 20)) as gz:
        for line in gz:
            seen += 1
            if seen % 200000 == 0:
                print(f"  已读 {seen:,} 段 · 收 {len(reservoir):,}", flush=True)
            try:
                obj = json.loads(line)
            except Exception:  # noqa: BLE001
                bad += 1
                continue
            turns = obj if isinstance(obj, list) else (obj.get("content") or obj.get("conversation"))
            if not isinstance(turns, list):
                bad += 1
                continue
            #: 有些行是 [[utt, utt, ...]] 或 [{"content": ...}]
            if turns and isinstance(turns[0], list):
                turns = turns[0]
            if turns and isinstance(turns[0], dict):
                turns = [t.get("content") or t.get("text") or "" for t in turns]
            turns = clean_dialog(turns)
            if not turns:
                continue
            if len(reservoir) < want:
                reservoir.append(turns)
            else:
                j = rnd.randrange(seen)
                if j < want:
                    reservoir[j] = turns
    print(f"  LCCC 读 {seen:,} 段 · 坏行 {bad:,} · 收 {len(reservoir):,}", flush=True)
    return reservoir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="naturalconv,oasst1,lccc")
    ap.add_argument("--lccc-max", type=int, default=25000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=20261122)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for src in [s.strip() for s in a.src.split(",") if s.strip()]:
        print(f"\n=== {src}", flush=True)
        rows: list[dict] = []
        if src == "naturalconv":
            dialogs = from_naturalconv(rnd)
            for turns in dialogs:
                msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": t}
                        for i, t in enumerate(turns)]
                rows += expand(msgs, "naturalconv", "chat_multi_nc", rnd)
        elif src == "oasst1":
            dialogs = from_oasst1(rnd)
            for msgs in dialogs:
                rows += expand(msgs, "oasst1", "chat_multi_oasst", rnd)
        elif src == "lccc":
            dialogs = from_lccc(rnd, want=a.lccc_max)
            for turns in dialogs:
                msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": t}
                        for i, t in enumerate(turns)]
                rows += expand(msgs, "lccc", "chat_multi_lccc", rnd)
        else:
            print(f"  未知源 {src}")
            continue

        #: 题面级去重
        seen: set[str] = set()
        uniq = []
        for r in rows:
            k = hashlib.sha1((r["prompt"] + r["answer"]).encode()).hexdigest()[:16]
            if k in seen:
                continue
            seen.add(k)
            uniq.append(r)
        L = sorted(len(r["answer"]) for r in uniq)
        med = L[len(L) // 2] if L else 0
        print(f"  段落 {len(dialogs):,} · 展开 {len(rows):,} · 去重后 {len(uniq):,} · 答案中位 {med} 字")
        if a.dry_run:
            continue
        out = OUT_DIR / f"{src}.jsonl"
        with out.open("w", encoding="utf-8") as fh:
            for r in uniq:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  → {out}（{out.stat().st_size/1e6:.1f} MB）")
        for r in uniq[:2]:
            print("    Q:", r["prompt"][:120].replace("\n", " / "))
            print("    A:", r["answer"][:80])


if __name__ == "__main__":
    main()
