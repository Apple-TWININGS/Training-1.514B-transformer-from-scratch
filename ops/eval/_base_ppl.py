# -*- coding: utf-8 -*-
"""计算候选基座在固定 held-out 序列上的 PPL（wiki/zh/en/code 各 8 段 ×1024 token）。"""
import importlib.util, json, sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path

REPO = "/root/repo"
sys.path.insert(0, REPO)
spec = importlib.util.spec_from_file_location("ev610", REPO + "/ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

CORP = Path("/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2")
GROUPS = {
    "wiki": CORP / "new_encyclopedia",
    "zh": CORP / "new_zh",
    "en": CORP / "replay_en",
    "code": CORP / "replay_code",
}
CKPTS = {
    "base223": "/root/autodl-tmp/ckpt_base_223.pt",
    "codetool": "/root/autodl-tmp/ckpt_codetool.pt",
    "base220": "/root/autodl-tmp/ckpt_base_220.pt",
    "fixed3_222": "/root/autodl-tmp/ckpt_base_22275.pt",
}
SEQ, NSEG = 1024, 8


def pick_sequences(d):
    files = sorted(Path(d).glob("*.bin"))[:6]
    seqs = []
    for f in files:
        a = np.fromfile(f, dtype=np.uint16)
        n = (a.size // SEQ)
        for i in range(min(NSEG - len(seqs), n)):
            s = a[i * SEQ:(i + 1) * SEQ].astype(np.int64)
            if s.size == SEQ and (s != 1).mean() > 0.9:
                seqs.append(s)
        if len(seqs) >= NSEG:
            break
    return seqs[:NSEG]


def bigram_repeat(ids):
    bg = list(zip(ids[:-1], ids[1:]))
    return 1 - len(set(bg)) / max(len(bg), 1)


data = {g: pick_sequences(d) for g, d in GROUPS.items()}
print({g: len(v) for g, v in data.items()}, flush=True)

results = {}
for name, path in CKPTS.items():
    try:
        model = ev.build(path); model.eval()
    except Exception as ex:
        print(name, "LOAD_FAIL", str(ex)[:120], flush=True); continue
    row = {}
    for g, seqs in data.items():
        tot, ntok = 0.0, 0
        with torch.no_grad():
            for s in seqs:
                x = torch.tensor([s[:-1]]).cuda(); y = torch.tensor([s[1:]]).cuda()
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
                tot += float(loss); ntok += y.numel()
        ce = tot / ntok
        row[g] = {"ce": round(ce, 4), "ppl": round(float(np.exp(ce)), 2)}
    # 复读率：模型自己生成时的退化（用双向 bigram 重复率近似训练分布偏差）
    row["bigram_rep"] = {g: round(float(np.mean([bigram_repeat(s.tolist()) for s in seqs])), 3)
                         for g, seqs in data.items()}
    results[name] = row
    print(name, json.dumps(row, ensure_ascii=False), flush=True)

Path("/root/ppl_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
print("DONE")
