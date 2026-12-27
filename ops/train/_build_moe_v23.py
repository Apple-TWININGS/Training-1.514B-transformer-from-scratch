#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the 6-expert Qwen3-MoE V23 from shared SFT-10.2 backbone + expert MLPs.

Shared backbone: SFT-10.2 attention / embedding / norms.
Experts (order is the router's expert index):
    sft102, v5clean, v21_codetool, v21_story, v23_reasoning, v23_english

The four V22 experts are re-used unchanged so V22 remains a controlled
comparison; the two new experts were trained MLP-only from the same SFT-10.2
backbone (``_sft_mlp_only.py``).

Router:
    * random init, gate weight ~ N(0, 0.02), controlled by ``--seed``;
    * top-2, ``norm_topk_prob=True``;
    * aux-loss coefficient 0.02 (vs 0.01 in V22).

Output is a Qwen3-MoE Hugging Face directory in bf16 plus ``build_info.json``
(expert list, config, hashes, router init).

Usage:
    python ops/train/_build_moe_v23.py \
        --shared <CKPT_DIR>/ckpt_sft_v102_full.pt \
        --expert sft102=<CKPT_DIR>/ckpt_sft_v102_full.pt \
        --expert v5clean=<CKPT_DIR>/ckpt_sft_233000_v5_style80_deleak.pt \
        --expert v21_codetool=<CKPT_DIR>/ckpt_sft_233000_v21_codetool.pt \
        --expert v21_story=<CKPT_DIR>/ckpt_sft_v21_story_from102.pt \
        --expert v23_reasoning=<CKPT_DIR>/experts_v23/reasoning_mlp.pt \
        --expert v23_english=<CKPT_DIR>/experts_v23/english_mlp.pt \
        --tok <CKPT_DIR>/tokenizer65k/tokenizer.json \
        --out <CKPT_DIR>/moe_v23/init
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import time

import torch


def load_sd(path: pathlib.Path) -> dict[str, torch.Tensor]:
    ck = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    for pref in ("module._orig_mod.", "module.", "_orig_mod."):
        if any(str(k).startswith(pref) for k in sd):
            sd = {k[len(pref):] if k.startswith(pref) else k: v for k, v in sd.items()}
    return {k: v for k, v in sd.items() if torch.is_tensor(v)}


def sha256_file(path: pathlib.Path, limit: int = 8 * 1024 * 1024) -> str:
    """Hash the head of a checkpoint (fast identity for build_info)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(limit)
            if not chunk:
                break
            h.update(chunk)
            limit = 0
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shared", required=True, help="shared SFT-10.2 checkpoint")
    ap.add_argument("--expert", action="append", required=True, help="name=path (repeatable, in router order)")
    ap.add_argument("--tok", required=True, help="our tokenizer.json (65k)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--aux-coef", type=float, default=0.02)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--router-std", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--d", type=int, default=2304)
    ap.add_argument("--n-layer", type=int, default=28)
    ap.add_argument("--dtype", choices=["bf16"], default="bf16")
    a = ap.parse_args()

    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    t0 = time.time()
    experts = []
    for item in a.expert:
        if "=" not in item:
            raise SystemExit(f"--expert expects name=path, got {item!r}")
        name, path = item.split("=", 1)
        experts.append((name, pathlib.Path(path)))
    if len(experts) < 2:
        raise SystemExit("need at least two experts")
    if len({n for n, _ in experts}) != len(experts):
        raise SystemExit("duplicate expert names")

    shared_path = pathlib.Path(a.shared)
    shared = load_sd(shared_path)
    n_layer = sum(1 for i in range(a.n_layer) if f"blocks.{i}.ln1.weight" in shared)
    if n_layer != a.n_layer:
        raise SystemExit(f"shared checkpoint has {n_layer} layers, expected {a.n_layer}")
    print(f"shared={shared_path} layers={n_layer} experts={[n for n, _ in experts]}", flush=True)

    # Verify every expert carries the MLP weights of every layer.
    expert_sds = []
    for name, path in experts:
        sd = shared if path == shared_path else load_sd(path)
        for i in range(n_layer):
            for w in ("w1", "w2", "w3"):
                key = f"blocks.{i}.mlp.{w}.weight"
                if key not in sd:
                    raise SystemExit(f"expert {name} ({path}) missing {key}")
        # optional: verify shared weights are identical for the non-base arms
        expert_sds.append((name, sd, path))
        print(f"loaded expert {name}: {path}", flush=True)

    cfg = Qwen3MoeConfig(
        vocab_size=65536, hidden_size=a.d, intermediate_size=a.hidden,
        num_hidden_layers=n_layer, num_attention_heads=16, num_key_value_heads=4,
        head_dim=144, hidden_act="silu", max_position_embeddings=4096,
        initializer_range=0.02, rms_norm_eps=1e-6, use_cache=True,
        tie_word_embeddings=True, attention_bias=False, attention_dropout=0.0,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        decoder_sparse_step=1, moe_intermediate_size=a.hidden,
        num_experts=len(experts), num_experts_per_tok=a.top_k, norm_topk_prob=True,
        output_router_logits=False, router_aux_loss_coef=a.aux_coef,
        mlp_only_layers=[], bos_token_id=0, eos_token_id=1, pad_token_id=0,
    )

    out: dict[str, torch.Tensor] = {}
    out["model.embed_tokens.weight"] = shared["tok_emb.weight"].to(torch.bfloat16)
    out["lm_head.weight"] = shared["tok_emb.weight"].to(torch.bfloat16)
    out["model.norm.weight"] = shared["ln_f.weight"].to(torch.bfloat16)

    torch.manual_seed(a.seed)
    for i in range(n_layer):
        b, p = f"blocks.{i}.", f"model.layers.{i}."
        out[p + "input_layernorm.weight"] = shared[b + "ln1.weight"].to(torch.bfloat16)
        out[p + "post_attention_layernorm.weight"] = shared[b + "ln2.weight"].to(torch.bfloat16)
        for src, dst in [("attn.wq.weight", "self_attn.q_proj.weight"),
                         ("attn.wk.weight", "self_attn.k_proj.weight"),
                         ("attn.wv.weight", "self_attn.v_proj.weight"),
                         ("attn.wo.weight", "self_attn.o_proj.weight"),
                         ("attn.q_norm.weight", "self_attn.q_norm.weight"),
                         ("attn.k_norm.weight", "self_attn.k_norm.weight")]:
            out[p + dst] = shared[b + src].to(torch.bfloat16)
        gates, downs = [], []
        for name, sd, _ in expert_sds:
            w1 = sd[b + "mlp.w1.weight"]  # gate
            w3 = sd[b + "mlp.w3.weight"]  # up
            w2 = sd[b + "mlp.w2.weight"]  # down
            gates.append(torch.cat([w1, w3], dim=0).to(torch.bfloat16))
            downs.append(w2.to(torch.bfloat16))
        out[p + "mlp.experts.gate_up_proj"] = torch.stack(gates, dim=0)
        out[p + "mlp.experts.down_proj"] = torch.stack(downs, dim=0)
        gate_w = torch.empty(len(experts), a.d, dtype=torch.bfloat16)
        torch.nn.init.normal_(gate_w, mean=0.0, std=a.router_std)
        out[p + "mlp.gate.weight"] = gate_w
        if (i + 1) % 7 == 0:
            print(f"built layer {i + 1}/{n_layer} elapsed {time.time() - t0:.1f}s", flush=True)

    print(f"state dict: {len(out)} tensors, {sum(v.numel() for v in out.values()) / 1e9:.3f}B params", flush=True)
    torch.set_default_dtype(torch.bfloat16)
    model = Qwen3MoeForCausalLM(cfg)
    missing, unexpected = model.load_state_dict(out, strict=False)
    print(f"load_state_dict: missing={len(missing)} {missing[:4]} unexpected={len(unexpected)} {unexpected[:4]}", flush=True)
    if missing or unexpected:
        print("WARNING: missing/unexpected keys present", flush=True)
    model.tie_weights()

    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    shutil.copyfile(a.tok, out_dir / "tokenizer.json")
    (out_dir / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 4096,
        "eos_token": "<|eos|>", "pad_token": "<|pad|>", "bos_token": "<|pad|>",
        "clean_up_tokenization_spaces": False}, ensure_ascii=False, indent=1), encoding="utf-8")

    info = {
        "shared": str(shared_path),
        "shared_sha256_head16": sha256_file(shared_path),
        "experts": [
            {"index": i, "name": name, "path": str(path),
             "sha256_head16": sha256_file(path) if path.is_file() else None,
             "is_shared": path == shared_path}
            for i, (name, _, path) in enumerate(expert_sds)
        ],
        "config": {k: getattr(cfg, k) for k in [
            "num_experts", "num_experts_per_tok", "norm_topk_prob",
            "router_aux_loss_coef", "moe_intermediate_size", "hidden_size",
            "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "head_dim", "rms_norm_eps"]},
        "router_init": {"distribution": "normal", "mean": 0.0, "std": a.router_std,
                        "seed": a.seed, "scope": "each layer mlp.gate.weight"},
        "params": {
            "total": sum(p.numel() for p in model.parameters()),
            "per_expert_mlp": 3 * a.d * a.hidden * n_layer,
        },
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "build_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "build_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out_dir, "params", f"{info['params']['total'] / 1e9:.3f}B", flush=True)
    # count gate parameters explicitly
    gate_params = 0
    for n_, p_ in model.named_parameters():
        if "mlp.gate.weight" in n_:
            gate_params += p_.numel()
    print("router gate params", gate_params, "elapsed", round(time.time() - t0, 1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
