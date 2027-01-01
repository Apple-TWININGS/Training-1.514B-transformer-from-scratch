# -*- coding: utf-8 -*-
"""Chen-Shen 7B = DeepSeek-LLM-7B-base + manual LoRA: shared loader / generator.

Used by the extra evals (v3en / WMT23 / HardBench) and the chat server.
Tokenizer: raw `tokenizers.Tokenizer.from_file(tokenizer.json)` — transformers 5.x
AutoTokenizer returns 0 tokens for Chinese on this 2023 model (BOS=100000/EOS=100001).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

MODEL_DIR = '/root/autodl-tmp/models/ds7b_ms_sd'
ADAPTER = '/root/_ds7b_lora.pt'
BOS = 100000
EOS = 100001


class LoRALinear(nn.Module):
    def __init__(self, lin, r, scale):
        super().__init__()
        self.lin = lin
        self.scale = scale
        self.A = nn.Parameter(torch.randn(r, lin.in_features, device=lin.weight.device, dtype=torch.float32) * 0.01)
        self.B = nn.Parameter(torch.zeros(lin.out_features, r, device=lin.weight.device, dtype=torch.float32))

    def forward(self, x):
        out = self.lin(x)
        return out + (self.scale * (x.float() @ self.A.t() @ self.B.t())).to(out.dtype)


def _inject(module, targets, r, scale):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, r, scale))
        else:
            _inject(child, targets, r, scale)


def load_model(model_dir=MODEL_DIR, adapter=ADAPTER, device='cuda'):
    tok = Tokenizer.from_file(model_dir + '/tokenizer.json')
    d = torch.load(adapter, map_location='cpu')
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                 device_map=device, low_cpu_mem_usage=True)
    for p in model.parameters():
        p.requires_grad_(False)
    _inject(model, tuple(d['targets']), d['R'], d['scale'])
    lora = {n: p for n, p in model.named_parameters() if n.endswith('.A') or n.endswith('.B')}
    for n, p in lora.items():
        p.data.copy_(d['lora'][n].to(p.device))
    model.eval()
    return model, tok, d


@torch.no_grad()
def generate(model, tok, prompt, max_new=96, ban=0, temperature=0.0, top_p=0.9, device='cuda'):
    ids = [BOS] + tok.encode(prompt).ids
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    kw = dict(max_new_tokens=max_new, pad_token_id=EOS, eos_token_id=EOS)
    if ban:
        kw['no_repeat_ngram_size'] = ban
    if temperature and temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kw['do_sample'] = False
    out = model.generate(inp, **kw)
    return tok.decode(out[0][len(ids):].tolist(), skip_special_tokens=True)
