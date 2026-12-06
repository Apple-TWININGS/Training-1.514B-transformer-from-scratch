import glob
import pathlib

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

TOK = Tokenizer.from_file('/root/autodl-tmp/tokenizer65k/tokenizer.json')
FILES = sorted(glob.glob('/root/autodl-tmp/instr_data/ultrachat/data/train_sft-*'))
OUT = pathlib.Path('/root/autodl-tmp/corpus-v2-pilot1b2/instr')
OUT.mkdir(parents=True, exist_ok=True)
TARGET = 200_000_000
EOS = np.asarray([1], dtype=np.uint16)

written = 0
convs = 0
with (OUT / 'part-000.bin').open('wb') as f:
    for path in FILES:
        print('file', path, flush=True)
        t = pq.read_table(path, columns=['messages'])
        for row in t.to_pylist():
            msgs = row.get('messages') or []
            parts = []
            for m in msgs:
                parts.append(f"{m.get('role', '')}: {m.get('content') or ''}")
            text = '\n'.join(parts) + '\n'
            ids = TOK.encode(text, add_special_tokens=False).ids
            if not ids:
                continue
            arr = np.asarray(ids, dtype=np.uint16)
            if written + len(arr) + 1 > TARGET:
                break
            arr.tofile(f)
            EOS.tofile(f)
            written += len(arr) + 1
            convs += 1
        if written >= TARGET:
            break
print('INSTR_TOKENS', written, 'convs', convs, flush=True)
