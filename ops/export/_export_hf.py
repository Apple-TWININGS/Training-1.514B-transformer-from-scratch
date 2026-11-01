# -*- coding: utf-8 -*-
"""把我们的 .pt（GPT500）导出成 **HF 格式**，再交给 llama.cpp 转 GGUF

为什么先导 HF：llama.cpp 的 `convert_hf_to_gguf.py` 认 HF 布局；
我们的权重是自定义 ckpt（`model.*` + `meta.arch_cfg`），直接喂它必失败。

## 关键决策：按 **qwen3** 架构导出
我们的现代腿 = RMSNorm + SwiGLU + GQA + **QK-Norm** + tied embedding ——
这正好是 llama.cpp 里 `qwen3` 的配置（llama 老架构**不支持 QK-Norm**）。
所以 config 写 `model_type: "qwen3"`，q_norm/k_norm 按 qwen3 命名保存。

## 产出（每个臂一个目录）
    out/<arm>/config.json
    out/<arm>/model.safetensors
    out/<arm>/tokenizer.json
    out/<arm>/tokenizer_config.json
    out/<arm>/special_tokens_map.json
    out/<arm>/generation_config.json

## 用法
    python _export_hf.py --ckpt D:\\...\\sftXL-xlv5.pt --name xlv5 --out D:\\my_projects\\_hf_export
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

import torch

REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
TOK_JSON = REPO / "docs" / "doc-index" / "_tok65k.json"


def load(ckpt: str):
    from research.pretrain500 import GPT500
    from research.sft_modern import build, load_arch

    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    meta = raw.get("meta") or {}
    cfg = meta.get("arch_cfg") or {}
    if not cfg:
        raise SystemExit("这个 ckpt 没有 meta.arch_cfg（老栈），先别导")
    arch = load_arch(ckpt)
    arch.update({k: cfg[k] for k in ("d", "layers", "heads", "kv_heads", "hidden",
                                     "tie", "vocab") if k in cfg})
    arch["arch"] = meta.get("arch") or arch.get("arch", "modern")
    wpe = (raw.get("model") or {}).get("wpe.weight")
    max_pos = int(wpe.shape[0]) if wpe is not None else 4096
    model = build(arch, max_seq=max_pos)
    model.load_state_dict(raw["model"], strict=False)
    return model, arch, meta


def convert_state(sd):
    """GPT500 → HF(qwen3) 张量名。"""
    out = {}
    for k, v in sd.items():
        if k.startswith("wte."):
            out["model.embed_tokens.weight"] = v
        elif k.startswith("ln_f."):
            out["model.norm.weight"] = v
        elif k == "head.weight" or k.startswith("lm_head."):
            out["lm_head.weight"] = v
        elif k.startswith("blocks."):
            _, idx, rest = k.split(".", 2)
            p = f"model.layers.{idx}."
            m = {
                "ln1.weight": "input_layernorm.weight",
                "ln2.weight": "post_attention_layernorm.weight",
                "attn.wq.weight": "self_attn.q_proj.weight",
                "attn.wk.weight": "self_attn.k_proj.weight",
                "attn.wv.weight": "self_attn.v_proj.weight",
                "attn.wo.weight": "self_attn.o_proj.weight",
                "attn.q_norm.weight": "self_attn.q_norm.weight",
                "attn.k_norm.weight": "self_attn.k_norm.weight",
                "mlp.w1.weight": "mlp.gate_proj.weight",
                "mlp.w3.weight": "mlp.up_proj.weight",
                "mlp.w2.weight": "mlp.down_proj.weight",
                "mlp.fc.weight": "mlp.gate_proj.weight",
                "mlp.proj.weight": "mlp.down_proj.weight",
            }
            if rest in m:
                out[p + m[rest]] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=r"D:\my_projects\_hf_export")
    a = ap.parse_args()

    model, arch, meta = load(a.ckpt)
    d = pathlib.Path(a.out) / a.name
    d.mkdir(parents=True, exist_ok=True)

    sd = convert_state(model.state_dict())
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in sd.items()}, str(d / "model.safetensors"))

    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": arch["d"],
        "num_hidden_layers": arch["layers"],
        "num_attention_heads": arch["heads"],
        "num_key_value_heads": arch["kv_heads"],
        "head_dim": arch["d"] // arch["heads"],
        "intermediate_size": arch["hidden"],
        "hidden_act": "silu",
        "max_position_embeddings": int(meta.get("max_pos") or 4096),
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": bool(arch["tie"]),
        "vocab_size": arch["vocab"],
        "rope_theta": float(meta.get("rope_theta") or 10000.0),
        "rope_scaling": None,
        "use_cache": True,
        "torch_dtype": "float32",
        "bos_token_id": 1,
        "eos_token_id": 1,
    }
    (d / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (d / "generation_config.json").write_text(json.dumps(
        {"bos_token_id": 1, "eos_token_id": 1, "do_sample": False}, indent=2),
        encoding="utf-8")

    tok = json.loads(TOK_JSON.read_text(encoding="utf-8"))
    (d / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": cfg["max_position_embeddings"],
        "bos_token": "<|eos|>", "eos_token": "<|eos|>", "pad_token": "<|pad|>",
        "unk_token": None,
        "added_tokens_decoder": {
            "0": {"content": "<|pad|>", "special": True},
            "1": {"content": "<|eos|>", "special": True},
            "2": {"content": "<|user|>", "special": True},
            "3": {"content": "<|assistant|>", "special": True},
        },
    }, indent=2), encoding="utf-8")
    (d / "special_tokens_map.json").write_text(json.dumps({
        "bos_token": "<|eos|>", "eos_token": "<|eos|>", "pad_token": "<|pad|>",
        "additional_special_tokens": ["<|user|>", "<|assistant|>"],
    }, indent=2), encoding="utf-8")

    print(f"✅ {a.name}: {len(sd)} 张量 · {sum(v.numel() for v in sd.values()):,} 参数 · → {d}")


if __name__ == "__main__":
    main()
