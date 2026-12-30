# -*- coding: utf-8 -*-
"""把自研 GPT500（modern：RoPE + GQA + **QK-norm** + SwiGLU + tied）导出成 HF 格式。

为什么导成 **Qwen3** 而不是 Llama
--------------------------------
Llama 架构在 HF / llama.cpp 里都**没有 QK-norm**；我们的 modern 腿在 attention 里给
q/k 各加了一组 per-head RMSNorm（`q_norm` / `k_norm`，head_dim=144）。直接按 Llama 导会丢
这两组参数，输出会明显漂移。

Qwen3 的结构 = RoPE + GQA + q_norm/k_norm + SwiGLU + RMSNorm + 可选 tied，
和我们逐项对得上（head_dim 可以是 144，不要求 128），llama.cpp 也已支持 qwen3 的 qk-norm。
所以「导出成 Qwen3 格式」= 「用 Llama 系引擎能跑的等价表示」。

导出物
------
  <out>/config.json
  <out>/model.safetensors        （bf16；lm_head 与 embed 共享，只存一份）
  <out>/tokenizer.json           （拷 65k tokenizer）
  <out>/export_report.json       （键映射统计 + 与源模型的 logits 一致性）

用法：
  python ops/infer/export_llama_hf.py --ckpt <CKPT_DIR>/sft_v11v2.pt \
      --tok <CKPT_DIR>/tokenizer65k/tokenizer.json --out <CKPT_DIR>/hf_export/v11v2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ops.eval import _eval610 as _ev610  # noqa: E402


def load_sd(ckpt: str) -> dict[str, torch.Tensor]:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    for pref in ("module._orig_mod.", "module.", "_orig_mod."):
        if any(str(k).startswith(pref) for k in sd):
            sd = {k[len(pref):] if k.startswith(pref) else k: v for k, v in sd.items()}
    return {k: v for k, v in sd.items() if torch.is_tensor(v)}


def convert(src: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    out: dict[str, torch.Tensor] = {}
    seen: dict[str, str] = {}
    out["model.embed_tokens.weight"] = src["tok_emb.weight"].to(torch.bfloat16)
    out["model.norm.weight"] = src["ln_f.weight"].to(torch.bfloat16)
    seen["tok_emb.weight"] = "model.embed_tokens.weight"
    seen["ln_f.weight"] = "model.norm.weight"
    n_layer = 0
    while f"blocks.{n_layer}.ln1.weight" in src:
        n_layer += 1
    for i in range(n_layer):
        b = f"blocks.{i}."
        p = f"model.layers.{i}."
        m = {
            "ln1.weight": "input_layernorm.weight",
            "attn.wq.weight": "self_attn.q_proj.weight",
            "attn.wk.weight": "self_attn.k_proj.weight",
            "attn.wv.weight": "self_attn.v_proj.weight",
            "attn.wo.weight": "self_attn.o_proj.weight",
            "attn.q_norm.weight": "self_attn.q_norm.weight",
            "attn.k_norm.weight": "self_attn.k_norm.weight",
            "ln2.weight": "post_attention_layernorm.weight",
            "mlp.w1.weight": "mlp.gate_proj.weight",
            "mlp.w3.weight": "mlp.up_proj.weight",
            "mlp.w2.weight": "mlp.down_proj.weight",
        }
        for k_src, k_dst in m.items():
            key = b + k_src
            if key not in src:
                raise KeyError(f"缺少权重 {key}")
            out[p + k_dst] = src[key].to(torch.bfloat16)
            seen[key] = p + k_dst
    seen["head.weight"] = "(tied with embed_tokens)"
    return out, seen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", default="<CKPT_DIR>/tokenizer65k/tokenizer.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-device", default="cuda",
                    help="device for the HF-vs-source logit check (cuda or cpu)")
    ap.add_argument("--config-style", choices=["laniakea", "qwen3"], default="laniakea",
                    help="laniakea: custom model_type + in-repo wrapper (trust_remote_code=True; no Hub qwen3 auto-tag); "
                         "qwen3: native Qwen3 config (trust_remote_code=False, but Hub auto-tags qwen3)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    src = load_sd(a.ckpt)
    sd, seen = convert(src)
    n_layer = len([k for k in sd if k.endswith("input_layernorm.weight")])
    d = int(sd["model.embed_tokens.weight"].shape[1])
    hidden = int(sd["model.layers.0.mlp.gate_proj.weight"].shape[0])
    vocab = int(sd["model.embed_tokens.weight"].shape[0])
    q = sd["model.layers.0.self_attn.q_proj.weight"]
    k = sd["model.layers.0.self_attn.k_proj.weight"]
    head_dim = int(sd["model.layers.0.self_attn.q_norm.weight"].shape[0])
    n_head = int(q.shape[0] // head_dim)
    n_kv = int(k.shape[0] // head_dim)
    max_seq = 4096

    cfg = {
        "architectures": ["LaniakeaForCausalLM" if a.config_style == "laniakea" else "Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": d,
        "initializer_range": 0.02,
        "intermediate_size": hidden,
        "max_position_embeddings": max_seq,
        "model_type": "laniakea" if a.config_style == "laniakea" else "qwen3",
        "num_attention_heads": n_head,
        "num_hidden_layers": n_layer,
        "num_key_value_heads": n_kv,
        "rms_norm_eps": 1e-6,
        "rope_scaling": None,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "vocab_size": vocab,
    }
    if a.config_style == "laniakea":
        cfg["auto_map"] = {
            "AutoConfig": "configuration_laniakea.LaniakeaConfig",
            "AutoModelForCausalLM": "modeling_laniakea.LaniakeaForCausalLM",
        }
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.config_style == "laniakea":
        remote_src = pathlib.Path(__file__).resolve().parent / "hf_remote_code"
        for name in ("configuration_laniakea.py", "modeling_laniakea.py"):
            (out / name).write_bytes((remote_src / name).read_bytes())
    if pathlib.Path(a.tok).is_file():
        (out / "tokenizer.json").write_bytes(pathlib.Path(a.tok).read_bytes())
        #: 65k tokenizer 没有 chat template / special map，给一份最小的
        (out / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": max_seq,
            "eos_token": "<|eos|>", "pad_token": "<|pad|>", "bos_token": "<|pad|>",
            "clean_up_tokenization_spaces": False}, ensure_ascii=False, indent=1), encoding="utf-8")

    from safetensors.torch import save_file
    #: Qwen3 允许 tie；llama.cpp 认 tie_word_embeddings，不必存第二份 lm_head
    save_file({k: v.contiguous() for k, v in sd.items()}, str(out / "model.safetensors"),
              metadata={"format": "pt"})

    # ── 一致性检查：HF Qwen3 前向 vs 源 GPT500 前向（同 prompt，greedy 3 步）
    report = {"cfg": cfg, "n_params": int(sum(v.numel() for v in sd.values())),
              "keys_src": len(seen), "keys_dst": len(sd)}
    try:
        from transformers import AutoModelForCausalLM, Qwen3ForCausalLM
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tok)
        if a.config_style == "laniakea":
            hf = AutoModelForCausalLM.from_pretrained(
                str(out), trust_remote_code=True, torch_dtype=torch.bfloat16
            ).eval().to(a.check_device)
        else:
            hf = Qwen3ForCausalLM.from_pretrained(
                str(out), torch_dtype=torch.bfloat16
            ).eval().to(a.check_device)
        _ev610.DEVICE = a.check_device
        _ev610.EVAL_DTYPE = "bf16"
        base = _ev610.build(a.ckpt)
        ids = tok.encode("问：中国的首都是哪里？\n答：").ids
        with torch.no_grad():
            l1 = hf(torch.tensor([ids], device=a.check_device)).logits.float()
            l2 = base(torch.tensor([ids], device=a.check_device)).float()
        cos = torch.nn.functional.cosine_similarity(l1.view(-1), l2.view(-1), dim=0).item()
        report["logit_cosine"] = round(cos, 6)
        report["logit_max_abs_diff"] = round(float((l1 - l2).abs().max()), 4)
        print(f"一致性：cosine={cos:.6f} max|Δ|={(l1-l2).abs().max():.4f}", flush=True)
        del hf, base
        torch.cuda.empty_cache()
    except Exception as ex:  # noqa: BLE001
        report["consistency_error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
        print("一致性检查失败:", report["consistency_error"], flush=True)

    (out / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"导出完成：{out} · {report['n_params']/1e6:.1f}M 参数 · "
          f"{(out/'model.safetensors').stat().st_size/1e6:.0f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
