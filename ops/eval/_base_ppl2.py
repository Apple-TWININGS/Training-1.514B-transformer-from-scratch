# -*- coding: utf-8 -*-
"""用本地 heldout_seq.npz 计算各基座 PPL（无需语料）。"""
import importlib.util, json, sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path

REPO = "/root/repo"
sys.path.insert(0, REPO)
spec = importlib.util.spec_from_file_location("ev610", REPO + "/ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

data = np.load("/root/heldout_seq.npz")
CKPTS = {
    "base223": "/root/autodl-tmp/ckpt_base_223.pt",
    "codetool": "/root/autodl-tmp/ckpt_codetool.pt",
    "base220": "/root/autodl-tmp/ckpt_base_220.pt",
    "fixed3_222": "/root/autodl-tmp/ckpt_base_22275.pt",
}
res = {}
for name, path in CKPTS.items():
    model = ev.build(path); model.eval()
    row = {}
    for g in data.files:
        tot, n = 0.0, 0
        with torch.no_grad():
            for s in data[g]:
                x = torch.tensor([s[:-1]]).cuda(); y = torch.tensor([s[1:]]).cuda()
                logits = model(x)
                tot += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"))
                n += y.numel()
        ce = tot / n
        row[g] = {"ce": round(ce, 4), "ppl": round(float(np.exp(ce)), 2)}
    res[name] = row
    print(name, json.dumps(row), flush=True)
Path("/root/ppl_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("DONE")
