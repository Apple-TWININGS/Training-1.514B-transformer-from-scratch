# -*- coding: utf-8 -*-
import sys, torch, torch.nn as nn
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
MODEL = '/root/autodl-tmp/models/ds7b_ms_sd'; ADAPTER = '/root/_ds7b_lora.pt'
tok = Tokenizer.from_file(MODEL + '/tokenizer.json'); BOS = 100000; EOS = 100001
d = torch.load(ADAPTER, map_location='cpu'); R = d['R']; SCALE = d['scale']; TARGETS = tuple(d['targets'])
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map='cuda', low_cpu_mem_usage=True)
for p in model.parameters(): p.requires_grad_(False)
class LoRALinear(nn.Module):
    def __init__(self, lin):
        super().__init__(); self.lin = lin
        self.A = nn.Parameter(torch.randn(R, lin.in_features, device=lin.weight.device, dtype=torch.float32) * 0.01)
        self.B = nn.Parameter(torch.zeros(lin.out_features, R, device=lin.weight.device, dtype=torch.float32))
    def forward(self, x):
        out = self.lin(x)
        return out + (SCALE * (x.float() @ self.A.t() @ self.B.t())).to(out.dtype)
def inject(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in TARGETS:
            setattr(module, name, LoRALinear(child))
        else:
            inject(child)
inject(model)
for n, p in model.named_parameters():
    if n.endswith('.A') or n.endswith('.B'): p.data.copy_(d['lora'][n].to(p.device))
model.eval()
@torch.no_grad()
def gen(prompt, max_new=160):
    ids = [BOS] + tok.encode(prompt).ids
    inp = torch.tensor([ids], dtype=torch.long, device='cuda')
    out = model.generate(inp, max_new_tokens=max_new, do_sample=False, pad_token_id=EOS, eos_token_id=EOS)
    return tok.decode(out[0][len(ids):].tolist(), skip_special_tokens=True)
for p in sys.argv[1:]:
    print('Q:', p, flush=True); print('A:', gen(p + '\n答：' if not p.endswith('答：') else p), flush=True); print('-'*60, flush=True)
