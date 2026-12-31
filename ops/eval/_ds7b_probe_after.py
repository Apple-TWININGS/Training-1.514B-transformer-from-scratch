# -*- coding: utf-8 -*-
import json, time, torch, torch.nn as nn
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
MODEL = '/root/autodl-tmp/models/ds7b_ms_sd'
ADAPTER = '/root/_ds7b_lora.pt'
tok = Tokenizer.from_file(MODEL + '/tokenizer.json'); BOS = 100000; EOS = 100001
d = torch.load(ADAPTER, map_location='cpu')
R = d['R']; SCALE = d['scale']; TARGETS = tuple(d['targets'])
print('adapter steps', d.get('steps'), 'tokens', d.get('tokens'), 'R', R, flush=True)
print('loading model...', flush=True)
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
lora = {n: p for n, p in model.named_parameters() if n.endswith('.A') or n.endswith('.B')}
sd = d['lora']
miss = set(lora) - set(sd)
assert not miss, f'missing lora keys {list(miss)[:3]}'
for n, p in lora.items():
    p.data.copy_(sd[n].to(p.device))
print('lora loaded', len(lora), flush=True)
model.eval()

@torch.no_grad()
def gen(prompt, max_new=120, no_repeat=0):
    ids = [BOS] + tok.encode(prompt).ids
    inp = torch.tensor([ids], dtype=torch.long, device='cuda')
    kw = dict(max_new_tokens=max_new, do_sample=False, pad_token_id=EOS, eos_token_id=EOS)
    if no_repeat: kw['no_repeat_ngram_size'] = no_repeat
    out = model.generate(inp, **kw)
    return tok.decode(out[0][len(ids):].tolist(), skip_special_tokens=True)

prompts = ['问：你是谁？\n答：', '问：老姚是谁？\n答：', '问：陈深，今天加班到几点？\n答：', '问：给我介绍下你自己。\n答：', '问：帮我写一首关于冬天的短诗。\n答：', '问：老姚 毛肚烫几秒\n答：', '问：你和老姚是什么关系？\n答：']
res = []
for p in prompts:
    print('='*90, flush=True); print('PROMPT:', p.replace('\n',' '), flush=True)
    t1=time.time(); a = gen(p); print('SFT greedy(', round(time.time()-t1,1), 's):', a[:500].replace('\n',' '), flush=True)
    t1=time.time(); b = gen(p, no_repeat=4); print('SFT nrn4(', round(time.time()-t1,1), 's):', b[:500].replace('\n',' '), flush=True)
    res.append({'prompt': p, 'greedy': a, 'nrn4': b})
json.dump(res, open('/root/_ds7b_probe_after.json','w'), ensure_ascii=False, indent=1)
print('PROBE_AFTER_DONE', flush=True)
