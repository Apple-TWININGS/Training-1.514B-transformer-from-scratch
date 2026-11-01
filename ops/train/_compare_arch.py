# -*- coding: utf-8 -*-
"""把「0.5B 那批模型的能力是怎么来的」拆成**参数配比**这张表。

## 为什么先做这一步（不下载权重）

「下载下来聊两句」学不到东西 —— 它们的知识是在**万亿级 token** 上来的，
抄不到我们 5 亿 token 的规模上。但有一件事**抄得到**：

    同样叫「0.5B」，参数花在哪了？

    · 词表 152k vs 我们 32k  ⇒ **词表一大，参数就花在查表上，不是花在推理上**
    · MLP 占多少 / attention 占多少 ⇒ 深度和宽度的取舍
    · tied embedding ⇒ 省下的是哪一半

这一张表**不需要下权重**，config.json 就够。而且它直接告诉我们：
我们 336M 该把参数往哪儿挪。

## 数据来源

    · 我们自己的：直接从 checkpoint 的 state_dict 逐张量数（精确）
    · 别人家的：从 hf-mirror.com 拿 config.json 算（结构是公开的）
"""
from __future__ import annotations

import json
import pathlib
import sys
import urllib.request

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

MIRROR = "https://hf-mirror.com"
OURS = pathlib.Path(r"D:\my_projects\_sft250m")
MINE = [("XL 336M", "sftXL-v3e60.pt"), ("250M", "sft250m-r24b.pt")]
OTHERS = ["Qwen/Qwen2.5-0.5B", "tencent/Hunyuan-0.5B-Instruct",
          "ramankrishna10/npc-nano-0.5b-base"]


def get_config(repo: str) -> dict | None:
    url = f"{MIRROR}/{repo}/resolve/main/config.json"
    #: ⚠️ **必须带 User-Agent**。urllib 默认发 `Python-urllib/3.x`，hf-mirror 会
    #:    直接 **403 Forbidden** —— 而 `Invoke-WebRequest`（带浏览器 UA）能过。
    #:    第一版就是这么全灭的，报错看着像镜像挂了，其实是 UA 被拒。
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept": "application/json, text/plain, */*",
    })
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:                                       # noqa: BLE001
        print(f"  ✗ {repo}: {type(e).__name__} {e}")
        return None


def count_ours(p: pathlib.Path) -> tuple[dict, dict]:
    """逐张量数自己模型的参数，按组件归组。"""
    import torch
    raw = torch.load(p, map_location="cpu", weights_only=True)
    sd = raw["model"]
    buckets: dict[str, int] = {}
    detail = []
    for k, v in sd.items():
        n = v.numel()
        name = k.lower()
        if "wte" in name or "embed" in name or "wpe" in name:
            g = "词嵌入"
        elif "lm_head" in name:
            g = "输出头(未共享)"
        elif any(t in name for t in ("attn", "c_attn", "q_proj", "k_proj", "v_proj",
                                     "qkv", "proj")):
            g = "注意力"
        elif "mlp" in name or "ffn" in name or "c_fc" in name or "c_proj" in name:
            g = "MLP"
        elif "ln" in name or "norm" in name:
            g = "归一化"
        else:
            g = "其它:" + k.split(".")[0]
        buckets[g] = buckets.get(g, 0) + n
        detail.append((k, tuple(v.shape), n))
    return buckets, {"config": raw["config"], "meta": dict(raw.get("meta") or {}),
                     "detail": detail, "total": sum(buckets.values())}


def count_hf(c: dict) -> dict:
    """按 Llama/Qwen 系结构算参数量。"""
    h = int(c["hidden_size"])
    L = int(c["num_hidden_layers"])
    nh = int(c.get("num_attention_heads", 0))
    nkv = int(c.get("num_key_value_heads", nh))
    inter = int(c.get("intermediate_size") or 0)
    V = int(c["vocab_size"])
    tied = bool(c.get("tie_word_embeddings", False))
    head_dim = int(c.get("head_dim") or (h // nh))
    #: Qwen2 的 q_proj 带 bias、k/v 也带 → bias 计入；这里按权重矩阵算，bias 很小忽略
    attn = h * h + 2 * h * (nkv * head_dim) + h * h
    if c.get("hidden_act") in ("silu", "gelu_pytorch_tanh", "swiglu"):
        mlp = 3 * h * inter          # gate + up + down
    else:
        mlp = 2 * h * inter
    embed = V * h
    out = {
        "词嵌入": embed,
        "注意力": attn * L,
        "MLP": mlp * L,
        "归一化": 2 * h * L + h,
        "输出头(未共享)": 0 if tied else embed,
    }
    return out


def fmt(n: int) -> str:
    return f"{n/1e6:,.1f}M"


def main() -> int:
    rows: list[tuple[str, dict, int]] = []

    print("=" * 92)
    print("  我们自己的（从 state_dict 逐张量数，精确）")
    print("=" * 92)
    for name, fn in MINE:
        p = OURS / fn
        if not p.is_file():
            print(f"  （缺）{fn}")
            continue
        buckets, info = count_ours(p)
        total = info["total"]
        rows.append((name, buckets, total))
        print(f"\n  {name}  config={info['config']}")
        print(f"    总参数 {total:,}")
        for g, n in sorted(buckets.items(), key=lambda x: -x[1]):
            print(f"      {g:<16}{fmt(n):>12}  {100*n/total:>5.1f}%")

    print()
    print("=" * 92)
    print("  别人家的（从 hf-mirror 拿 config.json 算）")
    print("=" * 92)
    for repo in OTHERS:
        c = get_config(repo)
        if not c:
            continue
        b = count_hf(c)
        total = sum(b.values())
        rows.append((repo.split("/")[-1], b, total))
        print(f"\n  {repo}")
        print(f"    hidden={c['hidden_size']} layers={c['num_hidden_layers']} "
              f"heads={c.get('num_attention_heads')}/{c.get('num_key_value_heads')} "
              f"inter={c.get('intermediate_size')} vocab={c['vocab_size']:,} "
              f"ctx={c.get('max_position_embeddings')} tied={c.get('tie_word_embeddings')}")
        print(f"    总参数 ≈ {total:,}（{total/1e9:.3f}B）")
        for g, n in sorted(b.items(), key=lambda x: -x[1]):
            if n:
                print(f"      {g:<16}{fmt(n):>12}  {100*n/total:>5.1f}%")

    print()
    print("=" * 92)
    print("  ★ 对照表：同样「0.5B 档」，参数花在哪")
    print("=" * 92)
    cols = ["词嵌入", "注意力", "MLP", "归一化", "输出头(未共享)"]
    print(f"  {'模型':<30}{'总参数':>11}" + "".join(f"{c:>11}" for c in cols))
    for name, b, total in rows:
        cells = "".join(f"{100*b.get(c,0)/total:>10.1f}%" for c in cols)
        print(f"  {name[:28]:<30}{fmt(total):>11}{cells}")
    print()
    print("  怎么读：")
    print("    · 「词嵌入」那一列 = 参数花在**查表**上的比例。词表越大占比越高。")
    print("      Qwen 152k 词表 → 嵌入占 27%+；我们 32k → 只占 10%。")
    print("      ⇒ **大词表是拿参数换序列长度**（同样一段字，token 更少 ⇒ 能塞更长上下文）。")
    print("        我们 block_size=1024，Qwen 32768 —— 差的这 32 倍有一部分就是这么买来的。")
    print("    · 「MLP」占比高 ⇒ 参数花在**变换**而不是路由上。")
    print("    · 我们的 attention 占比明显更高 ⇒ 同样参数下，我们在注意力上更重。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
