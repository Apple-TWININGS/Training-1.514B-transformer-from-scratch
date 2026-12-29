# Re-generate the five v25 items that were replaced after the training-data audit.
# Writes one patch5 file per arm; no full benchmark rerun is needed.
import json, pathlib, sys, importlib.util, torch
ROOT=pathlib.Path('/root/repo'); sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location("ev610",str(ROOT/'ops/eval/_eval610.py')); ev=importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/root/autodl-tmp/tokenizer65k/tokenizer.json')
ids={3144,3185,3187,3195,3204}
items=[json.loads(l) for l in open('/root/repo/docs/bench/general140_v25.jsonl',encoding='utf-8') if l.strip() and int(json.loads(l)['id']) in ids]
print('patch items',len(items),flush=True)
EXP='/root/autodl-tmp/experts_v23'
arms={
 'base': '/root/autodl-tmp/ckpt_sft_v102_full.pt',
 'v37_soup_all':'/root/autodl-tmp/quality_new_experts/v37_merge/v37_soup_all.pt',
 'v37_soup_core':'/root/autodl-tmp/quality_new_experts/v37_merge/v37_soup_core.pt',
 'v37_ties5':'/root/autodl-tmp/quality_new_experts/v37_merge/v37_ties5.pt',
 'v32_agent_code':EXP+'/reasoning_v32_agent_code.pt',
 'v28_english':EXP+'/reasoning_v28_english.pt',
 'v33_mt_dpo':EXP+'/reasoning_v33_mt_dpo.pt',
 'v33_mt_dpo2':EXP+'/reasoning_v33_mt_dpo2.pt',
 'v34_english_patch':EXP+'/reasoning_v34_english_patch.pt',
 'v31_knowledge':EXP+'/reasoning_v31_knowledge.pt',
 'v31_fmt':EXP+'/reasoning_v31_fmt.pt',
 'v38_soup_v28':'/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28.pt',
 'v38_soup_v28_dpo':'/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_dpo.pt',
 'v38_soup_v32_20_v28':'/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v32_20_v28.pt',
 'v38_soup_knowfmt':'/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_knowfmt.pt',
 'v38_ties6_v28':'/root/autodl-tmp/quality_new_experts/v38_merge/v38_ties6_v28.pt',
}
outdir=pathlib.Path('/root/autodl-tmp/eval/general140_v25/patch5'); outdir.mkdir(parents=True,exist_ok=True)
for name,ckpt in arms.items():
    outp=outdir/(name+'.jsonl')
    if outp.exists() and sum(1 for x in outp.open(encoding='utf-8') if x.strip())>=len(items):
        print('skip',name,flush=True); continue
    if not pathlib.Path(ckpt).exists():
        print('MISSING ckpt',name,ckpt,flush=True); continue
    print('LOAD',name,flush=True)
    model=ev.build(ckpt)
    with outp.open('w',encoding='utf-8') as f:
        for it in items:
            ans=ev.gen(model,tok,f"问：{it['q']}\n答：",max_new=int(it.get('max_tok') or 128))
            f.write(json.dumps({'qid':int(it['id']),'q':it['q'],'text':ans,'dim':it.get('dim'),'cls':it.get('cls')},ensure_ascii=False)+'\n')
    print('DONE',name,flush=True)
    del model; torch.cuda.empty_cache()
print('PATCH5_DONE',flush=True)
