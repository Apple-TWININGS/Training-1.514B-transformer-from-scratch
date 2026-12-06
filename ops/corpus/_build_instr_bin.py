import glob
import pathlib

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

TOK = Tokenizer.from_file('/root/autodl-tmp/tokenizer65k/tokenizer.json')
FILES = sorted(glob.glob('/root/autodl-tmp/instr_data/ultrachat/data/train_sft-*'))
OUT = pathlib.Path('/root/autodl-tmp/corpus-v2-pilot1b/instr')
OUT.mkdir(parents=True, exist_ok=True)
TARGET = 200_000_000

written = 0
with (OUT / 'part-000.bin').open('wb') as f:
    for path in FILES:
        print('file', path, flush=True)
        t = pq.read_table(path, columns=['messages'])
        rows = t.to_pylist()
        for i, row in enumerate(rows):
            msgs = row.get('messages') or []
            parts = []
            for m in msgs:
                role = m.get('role', '')
                content = m.get('content') or ''
                parts.append(f'{role}: {content}')
            text = '\n'.join(parts) + '\n'
            ids = TOK.encode(text, add_special_tokens=False).ids
            if not ids:
                continue
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(f)
            written += len(arr)
            if written >= TARGET:
                print('reached target', written, flush=True)
                break
        if written >= TARGET:
            break
print('INSTR_TOKENS', written, flush=True)
