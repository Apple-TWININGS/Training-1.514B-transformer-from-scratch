# -*- coding: utf-8 -*-
import json, pathlib, time, torch, torch.nn as nn
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
MODEL = '/root/autodl-tmp/models/ds7b_ms_sd'; ADAPTER = '/root/_ds7b_lora.pt'
OUT = '/root/autodl-tmp/eval/board/ds7b_chenshen_610v1.jsonl'
REPO = pathlib.Path('/root/repo')
tok = Tokenizer.from_file(MODEL + '/tokenizer.json'); BOS = 100000; EOS = 100001
bench = []
for suite, p, skip in [('v3', REPO/'docs/bench/bench300-v3-1123.json', True), ('tool', REPO/'dist/20261122/bench/tool_125.json', False), ('supp', REPO/'dist/20261122/bench/supp_200.json', False)]:
    items = json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
    if isinstance(items, dict): items = items.get('items') or items.get('questions') or []
    for it in items:
        if skip and it.get('dim') == 'agent': continue
        bench.append((suite, it))
print('bench', len(bench), flush=True)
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
lora = {n: p for n, p in model.named_parameters() if n.endswith('.A') or n.endswith('.B')}
for n, p in lora.items(): p.data.copy_(d['lora'][n].to(p.device))
model.eval(); print('lora loaded', len(lora), flush=True)

@torch.no_grad()
def gen(prompt, max_new=96):
    ids = [BOS] + tok.encode(prompt).ids
    inp = torch.tensor([ids], dtype=torch.long, device='cuda')
    out = model.generate(inp, max_new_tokens=max_new, do_sample=False, pad_token_id=EOS, eos_token_id=EOS)
    return tok.decode(out[0][len(ids):].tolist(), skip_special_tokens=True)

t0 = time.time(); n = 0
pathlib.Path(OUT).parent.mkdir(parents=True, exist_ok=True)
with open(OUT, 'w', encoding='utf-8') as f:
    for suite, it in bench:
        ans = gen(f"问：{it['q']}\n答：", max_new=int(it.get('max_tok') or 96))
        f.write(json.dumps({'suite': suite, 'qid': int(it['id']), 'dim': it.get('dim'), 'q': it['q'], 'text': ans}, ensure_ascii=False) + '\n')
        n += 1
        if n % 50 == 0: print(n, f'{time.time()-t0:.0f}s', flush=True)
print('DS7B_610_DONE', n, f'{time.time()-t0:.0f}s', flush=True)
