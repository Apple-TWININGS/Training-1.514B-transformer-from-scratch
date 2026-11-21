# -*- coding: utf-8 -*-
"""把 Laniakea-1.5B 导出成 GGUF（q8_0），供 llama.cpp / LM Studio / Ollama 使用（2026-11-21）

背景
----
我们的 GPT500 与 LLaMA 结构几乎一致（RMSNorm + SwiGLU + GQA + RoPE + tied embedding），
**额外多了 QK-norm**（blocks.N.attn.q_norm / k_norm）。llama.cpp 的 `llama` 架构不支持 QK-norm，
但 `qwen3` 架构支持（同样有 attn_q_norm / attn_k_norm），因此这里按 **qwen3** 写 GGUF。

用法
----
  pip install gguf numpy
  python ops/serve/export_gguf.py --ckpt /root/autodl-tmp/ckpt1p5/sft_v7.pt \
      --out Laniakea-1.5B-q8.gguf --quant q8_0

  # 只检查结构、不写文件
  python ops/serve/export_gguf.py --ckpt ... --check

注意
----
1. 导出后**必须**用 llama.cpp 实跑一遍（`llama-cli -m ... -p "你好"`）再对外提供，
   因为 GGUF 的 tensor 命名/顺序错了 llama.cpp 会直接拒绝加载，而不会静默出错。
2. tokenizer 从 tokenizer65k/tokenizer.json 读（BPE），写进 GGUF 的 tokens/merges。
3. 若 llama.cpp 版本较老不认 qwen3，可改用 `--arch llama --drop-qk-norm`（精度会掉一点）。
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

QK_NORM = True  # 我们结构固定带 QK-norm

BLOCK_MAP = {
    "ln1": "attn_norm",
    "ln2": "ffn_norm",
    "attn.wq": "attn_q",
    "attn.wk": "attn_k",
    "attn.wv": "attn_v",
    "attn.wo": "attn_output",
    "attn.q_norm": "attn_q_norm",
    "attn.k_norm": "attn_k_norm",
    "mlp.w1": "ffn_gate",   # silu(w1(x)) * w3(x)
    "mlp.w3": "ffn_up",
    "mlp.w2": "ffn_down",
}


def load_state(ckpt: str) -> tuple[dict, dict]:
    d = torch.load(ckpt, map_location="cpu")
    sd = d.get("model") or d.get("state_dict") or d
    head = d.get("head")
    meta = d.get("meta") or {}
    if head is not None and "head.weight" not in sd:
        sd["head.weight"] = head
    if isinstance(sd, dict) and any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    return {k: v.float().numpy() for k, v in sd.items()}, meta


def map_names(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k == "tok_emb.weight":
            out["token_embd.weight"] = v
        elif k == "ln_f.weight":
            out["output_norm.weight"] = v
        elif k == "head.weight":
            out["output.weight"] = v
        elif k.startswith("blocks."):
            _, idx, rest = k.split(".", 2)
            if rest.endswith(".weight"):
                rest = rest[: -len(".weight")]
            suffix = BLOCK_MAP.get(rest)
            if suffix is None:
                continue
            out[f"blk.{idx}.{suffix}.weight"] = v
        else:
            out[k] = v
    return out


def q8_0(w: np.ndarray) -> bytes:
    """GGML Q8_0：每 32 个元素一组，d=max|x|/127（存 fp16），q=int8。"""
    flat = w.reshape(-1, 32).astype(np.float32)
    amax = np.abs(flat).max(axis=1, keepdims=True)
    d = (amax / 127.0).astype(np.float16)
    q = np.rint(flat / np.maximum(d.astype(np.float32), 1e-8)).clip(-127, 127).astype(np.int8)
    #: 布局：d(2B) 与 q(32B) 交错
    out = np.empty((flat.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def write_gguf(out: str, tensors: dict, cfg: dict, tok: dict, quant: str) -> int:
    from gguf import GGUFWriter
    from gguf.constants import GGMLQuantizationType

    arch = cfg["arch"]
    w = GGUFWriter(out, arch)
    w.add_context_length(cfg["max_seq"])
    w.add_embedding_length(cfg["d"])
    w.add_block_count(cfg["n_layer"])
    w.add_feed_forward_length(cfg["hidden"])
    w.add_head_count(cfg["n_head"])
    w.add_head_count_kv(cfg["n_kv"])
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(cfg.get("rope_theta", 10000.0))
    w.add_vocab_size(cfg["vocab"])

    #: tokenizer（GPT-2 风格 BPE）
    w.add_tokenizer_model("gpt2")
    w.add_token_list(tok["tokens"])
    w.add_token_types(tok.get("types", [1] * len(tok["tokens"])))
    if tok.get("merges"):
        w.add_token_merges(tok["merges"])
    if tok.get("bos") is not None:
        w.add_bos_token_id(int(tok["bos"]))
    if tok.get("eos") is not None:
        w.add_eos_token_id(int(tok["eos"]))
    if tok.get("pad") is not None:
        w.add_pad_token_id(int(tok["pad"]))

    from gguf import quants
    for name, arr in tensors.items():
        if name.endswith("norm.weight") or arr.ndim == 1:
            w.add_tensor(name, arr.astype(np.float32))
        elif quant == "q8_0" and arr.shape[-1] % 32 == 0:
            q = quants.quantize(np.ascontiguousarray(arr.astype(np.float32)),
                                GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q, raw_dtype=GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(name, arr.astype(np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return pathlib.Path(out).stat().st_size


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="Laniakea-1.5B-q8.gguf")
    ap.add_argument("--tokenizer", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--quant", default="q8_0", choices=["q8_0", "f16"])
    ap.add_argument("--arch", default="qwen3", choices=["qwen3", "llama"])
    ap.add_argument("--check", action="store_true", help="只打印结构，不写文件")
    a = ap.parse_args()

    sd, meta = load_state(a.ckpt)
    cfg = dict(
        vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120,
        max_seq=4096, rope_theta=10000.0, arch=a.arch,
    )
    cfg.update({k: v for k, v in meta.items() if k in cfg and k != "arch"})

    tensors = map_names(sd)
    print(f"原始张量 {len(sd)} · 映射后 {len(tensors)}")
    print("样例:", list(tensors)[:6])
    if a.check:
        for k in ("token_embd.weight", "blk.0.attn_q.weight", "blk.0.attn_q_norm.weight", "output.weight"):
            print(f"  {k}: {tensors.get(k).shape if k in tensors else '缺失'}")
        return 0

    tk = json.loads(pathlib.Path(a.tokenizer).read_text(encoding="utf-8"))
    vocab = tk["model"]["vocab"]
    tokens = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    merges = [" ".join(m) for m in tk["model"].get("merges", [])]
    types = [1] * len(tokens)
    specials = {}
    for at in tk.get("added_tokens") or []:
        idx = int(at["id"])
        if 0 <= idx < len(tokens):
            types[idx] = 3          #: CONTROL：特殊 token
        specials[at["content"]] = idx
    print(f"词表 {len(tokens)} · merges {len(merges)} · 特殊 token {specials}")
    eos = specials.get("<|eos|>", 1)
    pad = specials.get("<|pad|>", 0)

    size = write_gguf(a.out, tensors, cfg,
                      {"tokens": tokens, "merges": merges, "types": types,
                       "eos": eos, "pad": pad},
                      a.quant)
    print(f"已写 {a.out} · {size/1e9:.2f} GB · arch={cfg['arch']} · {a.quant}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
