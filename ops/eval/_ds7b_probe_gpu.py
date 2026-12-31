# -*- coding: utf-8 -*-
import json, time, torch
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
MODEL = '/root/autodl-tmp/models/ds7b_ms_sd'
tok = Tokenizer.from_file(MODEL + '/tokenizer.json')
BOS = 100000; EOS = 100001
print('loading model on GPU...', flush=True); t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map='cuda', low_cpu_mem_usage=True)
model.eval(); print('loaded in', round(time.time()-t0,1), 's', flush=True)
data = json.load(open('/root/_n336_s16.json', encoding='utf-8'))['sft']
shots = []
for r in data:
    p = r['prompt']
    if ('你是谁' in p or '介绍一下你自己' in p) and len(shots) < 1: shots.append(r)
for r in data:
    if '泡面' in r['prompt'] and r not in shots: shots.append(r); break
for r in data:
    if '变成人' in r['prompt'] and r not in shots: shots.append(r); break
shots += data[1:3]
print('shots:', [s['prompt'][:26].replace('\n',' ') for s in shots], flush=True)
few = ''.join(s['prompt'] + s['answer'] + '\n' for s in shots)

@torch.no_grad()
def gen(prompt, max_new=96):
    ids = [BOS] + tok.encode(prompt).ids
    inp = torch.tensor([ids], dtype=torch.long, device='cuda')
    out = model.generate(inp, max_new_tokens=max_new, do_sample=False, pad_token_id=EOS, eos_token_id=EOS)
    return tok.decode(out[0][len(ids):].tolist(), skip_special_tokens=True)

prompts = ['问：你是谁？\n答：', '问：老姚是谁？\n答：', '问：陈深，今天加班到几点？\n答：', '问：给我介绍下你自己。\n答：', '问：帮我写一首关于冬天的短诗。\n答：']
out = []
for p in prompts:
    print('='*90, flush=True); print('PROMPT:', p.replace('\n',' '), flush=True)
    t1=time.time(); a = gen(p); print('BASE(', round(time.time()-t1,1), 's):', a[:400].replace('\n',' '), flush=True)
    t1=time.time(); b = gen(few + p); print('FEWSHOT(', round(time.time()-t1,1), 's):', b[:500].replace('\n',' '), flush=True)
    out.append({'prompt': p, 'base': a, 'fewshot': b})
json.dump(out, open('/root/_ds7b_probe_gpu.json','w'), ensure_ascii=False, indent=1)
print('PROBE_DONE', flush=True)
