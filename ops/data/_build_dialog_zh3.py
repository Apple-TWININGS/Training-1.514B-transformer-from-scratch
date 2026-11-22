# -*- coding: utf-8 -*-
"""重建对话池 dialog_zh3：把「下载了但没进去」的全塞进去，写**新目录**（不动正在被读的 dialog_zh2）。

为什么要重建：dialog 桶现在只有 18.1M token（dialogue 13.66M + dialog_zh2 4.43M），
而 `state.json` 声称 dialog_zh2 有 120M —— 实际只落了 4.43M（构建被打断）。
按当前配比从 147k 步到 100%，dialog 要喂 611M token → 18.1M 的池子会被过 **34 遍**，
这就是 v8.9 会背台词（"谢谢你哦"、"小兽你是不是嫌我太早"）的机制。

来源（按用户要求：LCCC 完整版 + Belle 多轮都要进）：
  · /root/autodl-tmp/_dl/lccc_large.jsonl.gz   580MB（每行是 list[str]，空格分词）
  · /root/autodl-tmp/_dl/multiturn_chat_0.8M.json 945MB（Belle 多轮）
  · corpus-v21/dialog_zh   19.19M token（原来没进桶）
  · corpus-v21/dialog_zh2  4.43M token（已清洗过的 LCCC 切片，别浪费）

产出：/root/autodl-tmp/corpus-v21/dialog_zh3/
  · dialog_zh3-000.bin（新文本，每条以 EOS=1 结尾）
  · dialog_zh3-001.bin / -002.bin（直接搬过来的旧 bin，保留原 EOS）
  · state.json（**只写实测 token，不再写计划值**）

用法：python ops/data/_build_dialog_zh3.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import re
import shutil

import numpy as np
from tokenizers import Tokenizer

DL = pathlib.Path("/root/autodl-tmp/_dl")
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/dialog_zh3")
V21 = pathlib.Path("/root/autodl-tmp/corpus-v21")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
CAP = 140_000_000            # 目标上限（token）
TARGET_NEW = 120_000_000     # 新文本目标（留 20M 给搬过来的旧池）

CJK = re.compile(r"[\u4e00-\u9fff]")
CJK_SPACE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
BAD = re.compile(r"<[^>]{1,40}>|https?://\S+|www\.\S+|\[图片\]|\[链接\]")
PERSONA = re.compile(r"陈深|老姚|夜神月|千亿参数|万卡集群")

seen: set[str] = set()


def norm(t: str) -> str:
    t = BAD.sub("", t)
    t = CJK_SPACE.sub("", t)          # LCCC 是空格分词的，去掉汉字之间的空格
    t = re.sub(r"\s+", " ", t).strip()
    return t


def keep(t: str) -> bool:
    if not (20 <= len(t) <= 2000):
        return False
    if len(CJK.findall(t)) / max(len(t), 1) < 0.3:
        return False
    if PERSONA.search(t):
        return False
    h = hashlib.sha1(t.encode("utf-8")).hexdigest()
    if h in seen:
        return False
    seen.add(h)
    return True


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(TOK)
    fo = (OUT / "dialog_zh3-000.bin").open("wb")
    n_tok = 0
    n_row = 0
    per_src: dict[str, int] = {}

    def emit(text: str, src: str) -> bool:
        """写一条；返回 False 表示到上限。"""
        nonlocal n_tok, n_row
        ids = tok.encode(text).ids
        if len(ids) < 8:
            return True
        if n_tok + len(ids) + 1 > TARGET_NEW:
            return False
        np.asarray(ids + [EOS], dtype=np.uint16).tofile(fo)
        n_tok += len(ids) + 1
        n_row += 1
        per_src[src] = per_src.get(src, 0) + 1
        if n_row % 200_000 == 0:
            print(f"  已写 {n_row:,} 条 / {n_tok/1e6:.1f}M token", flush=True)
        return True

    # ① LCCC 完整版
    p = DL / "lccc_large.jsonl.gz"
    if p.is_file():
        print("[1/2] LCCC", flush=True)
        with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                turns = obj if isinstance(obj, list) else (obj.get("dialog") or obj.get("conversations") or [])
                if not isinstance(turns, list) or len(turns) < 2:
                    continue
                #: 多轮拼成一段，用「问：/答：」标出角色，让模型学到轮次结构
                parts = []
                for i, t in enumerate(turns[:8]):
                    s = norm(str(t))
                    if s:
                        parts.append(("问：" if i % 2 == 0 else "答：") + s)
                if len(parts) < 2:
                    continue
                if not emit("\n".join(parts), "lccc"):
                    print("  LCCC 到上限，停止", flush=True)
                    break
    else:
        print("[1/2] LCCC 缺文件", flush=True)

    # ② Belle 多轮
    p = DL / "multiturn_chat_0.8M.json"
    if p.is_file() and n_tok < TARGET_NEW:
        print("[2/2] Belle multiturn", flush=True)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print("  读取失败：", e, flush=True)
            data = []
        for obj in data:
            if n_tok >= TARGET_NEW:
                break
            turns = obj.get("conversations") or obj.get("messages") or []
            parts = []
            if isinstance(turns, list) and turns:
                for i, t in enumerate(turns[:8]):
                    s = norm(str(t.get("value") or t.get("content") or "")) if isinstance(t, dict) else norm(str(t))
                    role = str(t.get("from") or "") if isinstance(t, dict) else ""
                    if not s:
                        continue
                    pre = "问：" if (role in ("human", "user") or (not role and i % 2 == 0)) else "答："
                    parts.append(pre + s)
            else:
                ins = norm(str(obj.get("instruction") or ""))
                inp = norm(str(obj.get("input") or ""))
                out = norm(str(obj.get("output") or ""))
                if ins and out:
                    parts = ["问：" + (ins + ("\n" + inp if inp else "")), "答：" + out]
            if len(parts) >= 2 and keep("\n".join(parts)):
                if not emit("\n".join(parts), "belle"):
                    break
    else:
        print("[2/2] Belle 缺文件或已到上限", flush=True)

    fo.close()
    print(f"\n新文本：{n_row:,} 条 / {n_tok/1e6:.1f}M token · 来源 {per_src}", flush=True)

    # ③ 搬运已有的旧池（保留其原 EOS）
    moved = []
    for src, dst in ((V21 / "dialog_zh" / "dialog_zh-000.bin", "dialog_zh3-001.bin"),
                     (V21 / "dialog_zh2" / "dialog_zh2-000.bin", "dialog_zh3-002.bin")):
        if src.is_file():
            shutil.copyfile(src, OUT / dst)
            t = src.stat().st_size / 2
            moved.append((dst, t))
            print(f"搬运 {src.name} → {dst}  {t/1e6:.2f}M token", flush=True)

    total = n_tok + sum(t for _, t in moved)
    #: 实测：直接按文件大小复核，杜绝 state.json 写计划值的旧毛病
    real = sum(f.stat().st_size for f in OUT.glob("*.bin")) / 2
    state = {"tokens_declared": int(real), "tokens_sum": int(total),
             "shards": sorted(f.name for f in OUT.glob("*.bin")),
             "new": {"rows": n_row, "tokens": n_tok, "per_src": per_src},
             "moved": [{"shard": s, "tokens": int(t)} for s, t in moved],
             "note": "LCCC 完整版 + Belle multiturn + dialog_zh + dialog_zh2，去重清洗后"}
    (OUT / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n合计 {real/1e6:.1f}M token（按文件大小实测） → {OUT}", flush=True)


if __name__ == "__main__":
    main()
