# -*- coding: utf-8 -*-
"""MMLU / CMMLU 评测（log-likelihood 打分，不需要 HF 格式）

## 为什么不生成
MMLU 是四选一。生成式评测要求模型"会写答案"，500M 中文模型不可能；而且受复读/EOS 影响。
标准做法（GPT-3 原文）是**对 A/B/C/D 四个选项算平均 logprob，取最大**——只要求
"正确选项比错误选项更顺"，这是唯一公平的尺子。

## 用法（在 b1b 上跑，有 A800）
    python _eval_mmlu.py --data mmlu_test.jsonl --ckpt /root/autodl-tmp/arms/sftXL-xlv5.pt \
        --out /root/eval/xlv5_mmlu.json [--limit 1000]

数据格式（每行）：{"subject": "...", "question": "...", "choices": ["a","b","c","d"], "answer": 0}
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

REPO = pathlib.Path(__file__).resolve().parent
if not (REPO / "research").is_dir():
    REPO = pathlib.Path("/root/autodl-tmp/evrepo")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LETTERS = ["A", "B", "C", "D"]


def load_arm(ckpt: str, dev: str):
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    from research.pretrain500 import GPT500
    from research.sft_modern import build, load_arch
    from research import tok65k

    if "config" not in raw and (raw.get("meta") or {}).get("arch_cfg"):
        arch = load_arch(ckpt)
        cfg = raw["meta"]["arch_cfg"]
        arch.update({k: cfg[k] for k in ("d", "layers", "heads", "kv_heads",
                                         "hidden", "tie", "vocab") if k in cfg})
        arch["arch"] = raw["meta"].get("arch") or arch.get("arch", "modern")
        wpe = (raw.get("model") or {}).get("wpe.weight")
        max_pos = int(wpe.shape[0]) if wpe is not None else 4096
        model = build(arch, max_seq=max_pos)
        model.load_state_dict(raw["model"], strict=False)
    else:
        #: legacy 栈（M500L_*）：`config` + `GPT`，不是 arch_cfg
        from models.gpt import GPT, GPTConfig
        model = GPT(GPTConfig(**raw["config"]))
        model.load_state_dict(raw["model"], strict=True)
    model = model.to(dev).eval()
    _vs = int((raw.get("config") or {}).get("vocab_size") or 0)
    _p32 = REPO / "docs" / "tok32k" / "zh32k.json"
    hint = str(_p32) if (_vs == 32768 and _p32.is_file()) else str(REPO / "docs" / "doc-index" / "_tok65k.json")
    bundle = tok65k.load(str(hint),
                         eos_id=int((raw.get("meta") or {}).get("posttrain", {}).get("eos_id") or 1))
    return model, bundle, raw.get("meta") or {}


def score_choice(model, bundle, prompt: str, letter: str, dev: str) -> float:
    """把 ` A`/` B`…拼在 prompt 后，算这个续写的平均 logprob。"""
    p_ids = bundle.encode(prompt)
    c_ids = bundle.encode(" " + letter)
    if not c_ids:
        return -1e9
    vs = None
    for md in model.modules():
        if isinstance(md, torch.nn.Embedding):
            vs = int(md.num_embeddings)
            break
    if vs is None:
        vs = 65536
    raw_ids = p_ids + c_ids
    ids_list = [i if 0 <= i < vs else (vs - 1) for i in raw_ids]
    if any(not (0 <= i < vs) for i in raw_ids):
        score_choice.clamped = getattr(score_choice, "clamped", 0) + 1
    ids = torch.tensor([ids_list], dtype=torch.long, device=dev)
    blk = getattr(getattr(model, "config", None), "block_size", None) or getattr(model, "block_size", None)
    if blk and ids.shape[1] > int(blk):
        ids = ids[:, -int(blk):]
    with torch.no_grad():
        logits = model(ids)[0] if isinstance(model(ids), tuple) else model(ids)
        #: 取最后 len(c_ids) 个位置的 logprob
        lp = F.log_softmax(logits[0, -len(c_ids):].float(), dim=-1)
        total = 0.0
        for i, tid in enumerate(c_ids):
            total += float(lp[i, tid])
    return total / len(c_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]
    model, bundle, meta = load_arm(a.ckpt, a.dev)
    print(f"{len(rows)} 题 · ckpt={pathlib.Path(a.ckpt).name} · dev={a.dev}", flush=True)

    per_subj, letters, correct = {}, {L: 0 for L in LETTERS}, 0
    t0 = time.time()
    for k, r in enumerate(rows):
        prompt = r["question"].rstrip() + "\n" + "\n".join(
            f"{L}. {c}" for L, c in zip(LETTERS, r["choices"])) + "\nAnswer:"
        sc = {L: score_choice(model, bundle, prompt, L, a.dev) for L in LETTERS}
        pred = max(sc, key=sc.get)
        ok = int(pred == LETTERS[r["answer"]])
        correct += ok
        letters[pred] += 1
        s = per_subj.setdefault(r.get("subject", "?"), [0, 0])
        s[0] += ok
        s[1] += 1
        if (k + 1) % 50 == 0:
            print(f"  {k+1}/{len(rows)} acc={correct/(k+1):.4f} "
                  f"({time.time()-t0:.0f}s) letters={letters}", flush=True)

    res = {
        "ckpt": a.ckpt,
        "n": len(rows),
        "acc": correct / max(1, len(rows)),
        "random_baseline": 0.25,
        "letter_dist": {k: v / max(1, len(rows)) for k, v in letters.items()},
        "per_subject": {k: {"acc": v[0] / max(1, v[1]), "n": v[1]}
                        for k, v in sorted(per_subj.items())},
        "seconds": round(time.time() - t0, 1),
    }
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n", "acc", "letter_dist", "seconds")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
