import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F

from research.pretrain500 import GPT500

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True)
p.add_argument('--val', required=True)
p.add_argument('--batches', type=int, default=8)
p.add_argument('--seq', type=int, default=1024)
p.add_argument('--chunk', type=int, default=1024, help='CE 分块，避免 4096×65536 logits 占满显存')
a = p.parse_args()

blob = torch.load(a.ckpt, map_location='cpu', weights_only=False)
arch = dict(blob['arch'])
arch['vocab'] = int(blob.get('vocab', 65536))
model = GPT500(vocab=arch['vocab'], d=arch['d'], n_layer=arch['n_layer'],
               n_head=arch['n_head'], n_kv=arch['n_kv'], hidden=arch['hidden'],
               max_seq=arch['max_seq'], modern=True, tie=True)
sd = blob['model']
for pref in ('module._orig_mod.', 'module.', '_orig_mod.'):
    if sd and all(k.startswith(pref) for k in list(sd)[:8]):
        sd = {k[len(pref):]: v for k, v in sd.items()}
        break
missing, unexpected = model.load_state_dict(sd, strict=False)
del blob, sd
model = model.cuda().to(torch.bfloat16).eval()
data = np.memmap(a.val, dtype=np.uint16, mode='r')
losses = []
with torch.no_grad():
    for i in range(a.batches):
        start = (i * a.seq * 17) % max(1, len(data) - a.seq - 2)
        x = torch.from_numpy(np.asarray(data[start:start + a.seq + 1], dtype=np.int64)).cuda().unsqueeze(0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x[:, :-1])
            tot, n = 0.0, 0
            for s in range(0, a.seq, a.chunk):
                e = min(s + a.chunk, a.seq)
                part = logits[:, s:e].reshape(-1, logits.size(-1)).float()
                tot += float(F.cross_entropy(part, x[:, s + 1:e + 1].reshape(-1), reduction='sum'))
                n += e - s
                del part
        losses.append(tot / max(n, 1))
        del x, logits
print(json.dumps({'ckpt': a.ckpt, 'val_loss': sum(losses) / len(losses),
                  'missing': len(missing), 'unexpected': len(unexpected), 'seq': a.seq}, ensure_ascii=False))
