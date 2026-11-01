"""让它蹦 1-2 句短句子 —— 纯 CPU，不碰 A800。

## 为什么贪心不行
第一次试跑（96 token，贪心）得到：
    「清华大学计算机系 / 外部链接 / 中国科学院数字信息网：数字信息网的数字信息网 /
      数字信息网的数字信息网 / …」
`sample.py` 的 CTRL 式重复惩罚在**贪心**下治不了它：惩罚之后「数字」仍然是 argmax。
小模型退化的标准解法不是调惩罚系数，是**直接禁止重复 n-gram**（no-repeat-ngram）——
把「刚说过的话」从候选里剔掉，而不是把它压低。

## 判据（先写死，再跑）
一条输出算「成句」，须同时满足：
  1. 至少 12 个汉字（CJK 统一汉字区）
  2. 以句末标点结尾（。！？…）
  3. 没有长度 ≥3 的重复子串（治「的的的」「数字信息网数字信息网」）
  4. 汉字占比 ≥ 50%（治「外部链接 https://…」这种不是句子的东西）
判据先落盘再跑，**不许看了输出再放宽**。
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import time

import torch

REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))

from models.gpt import GPT, GPTConfig  # noqa: E402
from research.sample import load_checkpoint, resolve_tokenizer  # noqa: E402

CKPT = REPO / "checkpoints/runs/e1e04d0216beee28.pt"   # char seed0, val_bpb 1.4273
OUT = pathlib.Path(r"D:\my_projects\_dsh_gpu\_talk_sweep.json")

CJK = re.compile(r"[\u4e00-\u9fff]")
ENDERS = "。！？…"

PROMPTS = [
    "中国的首都是北京，它位于",
    "爱因斯坦是著名的物理学家，他",
    "清华大学创建于1911年，是中国",
    "在物理学中，能量守恒定律指的",
    "《红楼梦》是中国古典四大名著之一，",
]

CONFIGS = [
    # (标签, temperature, top_k, top_p, repeat_penalty, no_repeat_ngram, greedy)
    ("贪心+惩罚1.15",        1.0, None, None, 1.15, 0, True),
    ("贪心+禁3gram",         1.0, None, None, 1.15, 3, True),
    ("T0.6 禁4gram",         0.6, 200, 0.90, 1.10, 4, False),
    ("T0.8 禁4gram",         0.8, 200, 0.95, 1.15, 4, False),
    ("T0.3 禁4gram",         0.3, 200, 0.90, 1.10, 4, False),
]

N_TOKENS = 64
SAMPLES_PER = 2


def has_repeat_substring(s: str, k: int = 3) -> bool:
    """有没有长度 ≥ k 的重复子串（同一条输出里出现两次即算）。"""
    for n in range(k, min(len(s), 24) + 1):
        seen = set()
        for i in range(len(s) - n + 1):
            g = s[i:i + n]
            if g in seen:
                return True
            seen.add(g)
    return False


def judge(text: str) -> dict:
    """按先写死的四条判据打分。返回逐条结果，好让失败原因看得见。"""
    n_cjk = len(CJK.findall(text))
    stripped = text.strip()
    ends_ok = bool(stripped) and stripped[-1] in ENDERS
    rep = has_repeat_substring(stripped)
    ratio = n_cjk / max(1, len(stripped))
    ok = (n_cjk >= 12) and ends_ok and (not rep) and (ratio >= 0.5)
    return {"n_cjk": n_cjk, "ends_with_punct": ends_ok, "has_repeat3": rep,
            "cjk_ratio": round(ratio, 3), "sentence_ok": ok}


def decode(model, prompt_ids, n_tokens, *, temperature, top_k, top_p,
           repeat_penalty, no_repeat_ngram, greedy,
           bundle=None, max_chars=None):
    """自己写解码循环：相比 research.sample.decode_loop，多一个 no-repeat-ngram 阻塞。

    no-repeat-ngram 的做法：对每个 n，若「末尾 n-1 个 token」在之前出现过，就把那一次
    后面紧跟的那个 token 的 logit 打成 -inf。这是**硬禁止**，不是软惩罚 —— 小模型贪心
    退化时，被惩罚的 token 往往仍是 argmax，软惩罚根本拦不住。
    """
    seq = list(prompt_ids)
    x = torch.tensor([seq], dtype=torch.long)
    out: list[int] = []
    past = None
    banned_hits = 0
    with torch.no_grad():
        for _ in range(n_tokens):
            step = x[:, -1:] if past is not None else x
            logits, past = model(step, past)
            logits = logits[:, -1, :].float()

            if repeat_penalty > 1.0 and out:
                t = torch.tensor(sorted(set(out)))
                vals = logits[0, t]
                logits[0, t] = torch.where(vals > 0, vals / repeat_penalty,
                                           vals * repeat_penalty)

            if no_repeat_ngram and no_repeat_ngram > 0:
                n = no_repeat_ngram
                cur = seq + out
                if len(cur) >= n:
                    tail = tuple(cur[-(n - 1):]) if n > 1 else ()
                    for i in range(len(cur) - n + 1):
                        if tuple(cur[i:i + n - 1]) == tail:
                            banned_hits += 1
                            logits[0, cur[i + n - 1]] = float("-inf")

            logits = logits / max(1e-6, temperature)
            if greedy:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                if top_k and top_k > 0:
                    k = min(int(top_k), logits.size(-1))
                    v, _ = torch.topk(logits, k)
                    logits[logits < v[:, [-1]]] = float("-inf")
                if top_p and 0.0 < top_p < 1.0:
                    srt, idx = torch.sort(logits, descending=True, dim=-1)
                    cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
                    drop = cum > top_p
                    drop[..., 1:] = drop[..., :-1].clone()
                    drop[..., 0] = False
                    mask = torch.zeros_like(logits, dtype=torch.bool).scatter(1, idx, drop)
                    logits = logits.masked_fill(mask, float("-inf"))
                nxt = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)

            tok = int(nxt.item())
            out.append(tok)
            x = torch.cat([x, nxt], dim=1)
            if x.size(1) > model.config.block_size:
                x = x[:, -model.config.block_size:]
                past = None
            # 等字符预算：横比不同分词粒度时**不能**用等 token 预算 —— 一个 token 写多少字
            # 各臂差 3 倍（byte 0.49 字/token，bpe-32000 1.47），而判据是长度敏感的。
            if max_chars and bundle is not None and len(bundle.decode(out)) >= max_chars:
                break
    return out, banned_hits


def trim(text: str) -> str:
    """砍到最后一个句末标点（只影响观感；成句判据用的是砍过的文本，会一并报原始）。"""
    cut = max(text.rfind(c) for c in ENDERS)
    return text[:cut + 1] if cut >= 0 else text


def main() -> int:
    t0 = time.time()
    model, meta = load_checkpoint(CKPT)
    bundle = resolve_tokenizer(meta)
    print(f"checkpoint {CKPT.name}  变体={meta.get('variant')} seed={meta.get('seed')} "
          f"val_bpb={meta.get('val_bpb')}")
    print(f"参数 {model.num_params():,}  分词器 {bundle.family}"
          f"（{bundle.vocab_size:,} token）  ctx={model.config.block_size}\n")

    rows = []
    for pidx, prompt in enumerate(PROMPTS):
        pids = bundle.encode(prompt)
        for label, temp, tk, tp, rp, nrn, greedy in CONFIGS:
            for s in range(SAMPLES_PER):
                torch.manual_seed(1000 * pidx + 10 * s + int(temp * 10))
                gen_ids, banned = decode(model, pids, N_TOKENS, temperature=temp,
                                          top_k=tk, top_p=tp, repeat_penalty=rp,
                                          no_repeat_ngram=nrn, greedy=greedy)
                full = prompt + bundle.decode(gen_ids)
                trimmed = trim(full)
                j = judge(trimmed)
                j_raw = judge(full)
                rows.append({"prompt": prompt, "config": label, "greedy": greedy,
                             "temperature": temp, "repeat_penalty": rp,
                             "no_repeat_ngram": nrn, "sample": s,
                             "text_full": full, "text_trimmed": trimmed,
                             "judge_trimmed": j, "judge_full": j_raw,
                             "banned_hits": banned})
                flag = "✅成句" if j["sentence_ok"] else "  ✗"
                print(f"[{label:<14}] p{pidx+1} s{s}  {flag} "
                      f"汉字{j['n_cjk']:>3} 尾{'✓' if j['ends_with_punct'] else '✗'} "
                      f"重复{'有' if j['has_repeat3'] else '无'} "
                      f"占比{j['cjk_ratio']:.2f}  禁{nrn}gram命中{banned}")
                print(f"     {trimmed.replace(chr(10), ' ⏎ ')[:220]}")
            print()

    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    n_ok = sum(1 for r in rows if r["judge_trimmed"]["sentence_ok"])
    print("=" * 78)
    print(f"合计 {len(rows)} 条，成句 {n_ok} 条（{n_ok/len(rows)*100:.1f}%）")
    by_cfg: dict[str, list[int]] = {}
    for r in rows:
        by_cfg.setdefault(r["config"], []).append(int(r["judge_trimmed"]["sentence_ok"]))
    for k, v in by_cfg.items():
        print(f"  {k:<16} {sum(v)}/{len(v)}")
    print(f"耗时 {time.time()-t0:.0f}s   明细 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
