#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""防复读探针：30B 配额按比例抽 200M token，训 100M 模型，测 4-gram 重复率。

为什么值得 2 小时
----------------
上一个模型成了"小复读机"。100M / 200M token 是同样的数据配方，
2 小时就能看出**这套语料是不是还在教模型复读**——比花 11.4 天再发现划算得多。

判据
----
20 个开放 prompt 各生成 96 token，算 **4-gram 重复率**（重复 4-gram 数 / 总 4-gram 数）：
    <0.20 健康 · 0.20–0.35 观察 · >0.35 复读倾向（不许开 30B）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

DEV = torch.device("cuda")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
QUOTA = pathlib.Path("/root/v21/v21_quota_30B.json")
OUT = pathlib.Path("/root/autodl-tmp/_probe100m.json")

BUCKETS: dict[str, list[str]] = {
    "zh_web": ["skypile_worker", "skypile_019", "zh_extra", "news", "md_news", "forum",
               "ic2_news", "za", "zn"],
    "code": ["code_sc", "code_plus", "md_code", "cpp_plus_dd", "jihu_java", "my_code"],
    "math": ["math_web", "math_plus", "math_numina", "arxiv_ml", "add_1027",
             "math_metaqa", "md_math", "math_instruct", "math_gaokao_stem"],
    "en_other": ["en_dedup", "ml_en", "en_plus3", "camel_astro", "cosmopedia",
                 "guten_books", "guten_phil"],
    "zh_pro": ["md_law", "md_gov", "md_finance", "med", "med2", "my_docs", "ml_zh", "ml_doc_zh"],
    "zh_misc": ["ic2_lit", "ic2_film", "ic2_tech"],
    "novel": ["novel"], "wiki": ["wiki_zh", "md_wiki", "wiki2"],
    "dialog": ["qa", "dialogue"],
    "books_zh": ["md_book", "public_domain", "books_zh"],
    "ind": ["ind"], "stem_text": ["stem_text"],
}
PROMPTS = [
    "今天天气不错，我打算", "介绍一下你的家乡", "什么是量子纠缠？", "写一段关于秋天的描写",
    "面试时被问到缺点，怎么回答", "为什么天是蓝色的", "帮我规划一次三天的旅行",
    "解释一下什么是递归", "讲个笑话", "你觉得读书有什么用", "如何提高睡眠质量",
    "做一份番茄炒蛋的步骤", "介绍一下唐朝", "什么叫机器学习", "如何跟同事相处",
    "写一首短诗", "为什么人会做梦", "推荐一本好书", "怎么学英语最有效", "如果有一天你有了意识",
]


def build_sample(path: pathlib.Path, need: int) -> int:
    """按配额比例从各桶抽 token，拼成一个 uint16 文件。"""
    q = json.loads(QUOTA.read_text(encoding="utf-8"))["by_bucket"]
    rng = random.Random(20261101)
    total = 0
    with open(path, "wb") as f:
        for bucket, target in q.items():
            want = int(need * target / sum(q.values()))
            got = 0
            profs = BUCKETS.get(bucket) or []
            for p in profs:
                if got >= want:
                    break
                bins = sorted((V20 / p).glob("*.bin")) + sorted((NEW / p).glob("*.bin"))
                if not bins:
                    continue
                src = bins[rng.randrange(len(bins))]
                size = src.stat().st_size // 2
                take = min(size, want - got)
                start = rng.randrange(max(1, size - take)) if size > take else 0
                with open(src, "rb") as sf:
                    sf.seek(start * 2)
                    f.write(sf.read(take * 2))
                got += take
            total += got
            print(f"  {bucket:<12}{got / 1e6:>8.1f}M token", flush=True)
    print(f"  合计 {total / 1e6:.1f}M token → {path}", flush=True)
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=200_000_000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=12)
    a = ap.parse_args()

    import sys
    sys.path.insert(0, "/root/repo")
    from models.gpt import GPT, GPTConfig
    from tokenizers import Tokenizer

    data_p = pathlib.Path("/root/autodl-tmp/_probe200m.bin")
    if not data_p.is_file() or data_p.stat().st_size < a.tokens * 2 * 0.9:
        build_sample(data_p, a.tokens)
    data = np.memmap(data_p, dtype=np.uint16, mode="r")

    cfg = GPTConfig(vocab_size=65536, n_layer=a.layers, n_head=a.heads,
                    n_embd=a.d, block_size=a.seq)
    model = GPT(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=True)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"模型 {n_param / 1e6:.1f}M 参数 · {a.steps} 步 · bs {a.bs} × seq {a.seq}", flush=True)

    t0 = time.time()
    losses = []
    for step in range(a.steps):
        ix = torch.randint(len(data) - a.seq - 1, (a.bs,))
        x = torch.stack([torch.from_numpy(data[i:i + a.seq].astype(np.int64)) for i in ix]).cuda()
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + a.seq].astype(np.int64)) for i in ix]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
        if step % 200 == 0:
            el = time.time() - t0
            print(f"  step {step} · loss {float(loss):.3f} · "
                  f"{step * a.bs * a.seq / max(el, 1):,.0f} tok/s", flush=True)

    tk = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    model.eval()
    reps = []
    samples = []
    for q in PROMPTS:
        ids = [1] + tk.encode("问：" + q + "\n答：").ids
        x = torch.tensor([ids], device=DEV)
        gen = []
        with torch.no_grad():
            for _ in range(96):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(x)
                logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :].float()
                nxt = int(logits.argmax(-1))
                if nxt == 1:
                    break
                gen.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]], device=DEV)], 1)
        toks = gen
        grams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
        rep = 1 - len(set(grams)) / max(len(grams), 1)
        reps.append(rep)
        samples.append(tk.decode(gen))
    mean_rep = float(np.mean(reps))
    verdict = "健康" if mean_rep < 0.20 else ("观察" if mean_rep < 0.35 else "复读倾向")
    res = {"params": n_param, "steps": a.steps, "final_loss": losses[-1],
           "first_loss": losses[0], "rep4_mean": mean_rep, "rep4_each": reps,
           "verdict": verdict, "samples": samples[:6]}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n4-gram 重复率 {mean_rep:.3f} → **{verdict}**")
    print(f"loss {losses[0]:.3f} → {losses[-1]:.3f}")
    print(f"→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
