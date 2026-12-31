import glob, os, json, re, numpy as np
from multiprocessing import Pool
from tokenizers import Tokenizer
JUNK=[re.compile(p) for p in ["查看存档","历史版本","修订历史","版本差异","本页最后","跳转至","页面信息","编辑历史","版本对比","action=history","页面历史"]]
OUT="/root/autodl-tmp/zhwiki_clean"; os.makedirs(OUT, exist_ok=True)
def work(f):
    tok=Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    a=np.fromfile(f,dtype=np.uint16)
    idx=np.flatnonzero(a==1); st=np.concatenate(([0],idx+1))
    keep=[]; drop=0; n=0
    for s,e in zip(st,idx):
        if e-s<10: continue
        n+=1; t=tok.decode(a[s:e].tolist())
        if any(p.search(t) for p in JUNK): drop+=1; continue
        keep.append(a[s:e+1])
    out=os.path.join(OUT, os.path.basename(f))
    if keep:
        np.concatenate(keep).tofile(out)
    return os.path.basename(f), n, drop, int(sum(x.size for x in keep))
if __name__=="__main__":
    fs=sorted(glob.glob("/root/autodl-tmp/new4/zhwiki/*.bin"))
    with Pool(6) as p: res=p.map(work, fs)
    tot=sum(r[3] for r in res); docs=sum(r[1] for r in res); drop=sum(r[2] for r in res)
    json.dump({"files":len(res),"docs":docs,"dropped":drop,"tokens":tot,
               "detail":res}, open("/root/_clean_zhwiki_stats.json","w"), ensure_ascii=False)
    print("DONE tokens",tot,"docs",docs,"dropped",drop, flush=True)
