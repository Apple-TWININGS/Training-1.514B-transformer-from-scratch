# -*- coding: utf-8 -*-
import json, math, random, time, torch, torch.nn as nn
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
MODEL = '/root/autodl-tmp/models/ds7b_ms_sd'
DATA = '/root/_ds7b_sft_mix.jsonl'
OUT = '/root/_ds7b_lora.pt'
MAXLEN = 768; R = 16; ALPHA = 32; SCALE = ALPHA / R; LR = 2e-4; BS = 8; EPOCHS = 1; WARMUP = 60
random.seed(42); torch.manual_seed(42)
tok = Tokenizer.from_file(MODEL + '/tokenizer.json'); BOS = 100000; EOS = 100001
rows = [json.loads(l) for l in open(DATA, encoding='utf-8') if l.strip()]
data = []
for r in rows:
    p = tok.encode(r['prompt']).ids; a = tok.encode(r['answer']).ids
    ids = [BOS] + p + a + [EOS]; labels = [-100] * (1 + len(p)) + a + [EOS]
    if len(ids) > MAXLEN: ids = ids[:MAXLEN]; labels = labels[:MAXLEN]
    data.append({'ids': ids, 'labels': labels, 'tag': r.get('tag')})
data.sort(key=lambda x: len(x['ids']))
print('rows', len(data), 'tokens(after trunc)', sum(len(x['ids']) for x in data), flush=True)
print('load model', flush=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map='cuda', low_cpu_mem_usage=True)
model.config.use_cache = False
for p in model.parameters(): p.requires_grad_(False)
class LoRALinear(nn.Module):
    def __init__(self, lin):
        super().__init__(); self.lin = lin
        self.A = nn.Parameter(torch.randn(R, lin.in_features, device=lin.weight.device, dtype=torch.float32) * 0.01)
        self.B = nn.Parameter(torch.zeros(lin.out_features, R, device=lin.weight.device, dtype=torch.float32))
    def forward(self, x):
        out = self.lin(x)
        return out + (SCALE * (x.float() @ self.A.t() @ self.B.t())).to(out.dtype)
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
def inject(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in TARGETS:
            setattr(module, name, LoRALinear(child))
        else:
            inject(child)
inject(model)
params = [p for n, p in model.named_parameters() if n.endswith('.A') or n.endswith('.B')]
print('lora params', sum(p.numel() for p in params), flush=True)
opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
batches = [data[i:i+BS] for i in range(0, len(data), BS)]
total_steps = EPOCHS * len(batches)
def lr_at(step):
    if step <= WARMUP: return LR * step / WARMUP
    frac = (step - WARMUP) / max(1, total_steps - WARMUP)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
t0 = time.time(); step = 0; losses = []; ntok = 0
model.train()
for ep in range(EPOCHS):
    random.shuffle(batches)
    for b in batches:
        step += 1
        mx = max(len(x['ids']) for x in b)
        ids = torch.full((len(b), mx), EOS, dtype=torch.long, device='cuda')
        lab = torch.full((len(b), mx), -100, dtype=torch.long, device='cuda')
        att = torch.zeros((len(b), mx), dtype=torch.long, device='cuda')
        for i, x in enumerate(b):
            n = len(x['ids']); ids[i, :n] = torch.tensor(x['ids'], device='cuda'); lab[i, :n] = torch.tensor(x['labels'], device='cuda'); att[i, :n] = 1
        for g in opt.param_groups: g['lr'] = lr_at(step)
        out = model(input_ids=ids, attention_mask=att, labels=lab)
        loss = out.loss; loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(float(loss)); ntok += int(att.sum())
        if step % 100 == 0 or step == total_steps:
            el = time.time() - t0
            print(f'[{step}/{total_steps}] loss {sum(losses[-100:])/min(100,len(losses)):.4f} lr {lr_at(step):.2e} {ntok/el:,.0f} tok/s {el/60:.1f}min', flush=True)
        if step >= total_steps: break
    if step >= total_steps: break
sd = {n: p.detach().float().cpu() for n, p in model.named_parameters() if n.endswith('.A') or n.endswith('.B')}
torch.save({'lora': sd, 'R': R, 'ALPHA': ALPHA, 'scale': SCALE, 'targets': list(TARGETS), 'steps': step, 'tokens': ntok, 'lr': LR, 'maxlen': MAXLEN}, OUT)
print('LORA_DONE', step, 'tokens', ntok, round(time.time()-t0,1), 's', flush=True)
