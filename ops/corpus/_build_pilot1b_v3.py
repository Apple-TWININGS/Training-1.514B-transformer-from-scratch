"""Build a document-aligned 1B pilot corpus.

All slices stop at source EOS; each profile ends on EOS. No mid-document cuts.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

V21 = pathlib.Path('/root/autodl-tmp/corpus-v21')
NEW10 = pathlib.Path('/root/autodl-tmp/ladder_10b_final')
INSTR = pathlib.Path('/root/autodl-tmp/corpus-v2-pilot1b2/instr/part-000.bin')
OUT = pathlib.Path('/root/autodl-tmp/corpus-v2-pilot1b3')
TARGETS = {'zh_high': 400_000_000, 'instr': 200_000_000,
           'code_math': 200_000_000, 'en': 200_000_000}


def write_docs(files, fo, target, label):
    """Write only complete EOS-terminated documents; stop before target."""
    written = 0
    docs = 0
    for src in files:
        arr = np.memmap(src, dtype=np.uint16, mode='r')
        ends = np.flatnonzero(arr == 1)
        if len(ends) == 0:
            print(f'WARN {label}: {src.name} has no EOS, skipped', flush=True)
            continue
        start = 0
        for end in ends:
            length = int(end) + 1 - start
            if length < 64:
                start = int(end) + 1
                continue
            if written + length > target:
                return written, docs
            np.asarray(arr[start:int(end) + 1], dtype=np.uint16).tofile(fo)
            written += length
            docs += 1
            start = int(end) + 1
    return written, docs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {'eos': 1, 'vocab_size': 65536,
                'tokenizer': '/root/autodl-tmp/tokenizer65k/tokenizer.json',
                'corpus_version': 'v2-pilot1b3-doc-aligned-20261203',
                'profiles': {}}
    # zh_high: new 10B, audited new corpus
    d = OUT / 'zh_high'; d.mkdir(parents=True, exist_ok=True)
    with (d / 'part-000.bin').open('wb') as fo:
        written, docs = write_docs(sorted(NEW10.glob('*.bin')), fo, TARGETS['zh_high'], 'zh_high')
    print('zh_high', written, docs, flush=True)
    manifest['profiles']['zh_high'] = {
        'shards': [{'file': 'part-000.bin', 'tokens': written}],
        'train_tokens': written,
        'provenance': 'ladder_10b_final (new 10B, audited)',
    }
    # instr: already EOS-terminated conversations
    d = OUT / 'instr'; d.mkdir(parents=True, exist_ok=True)
    m = np.memmap(INSTR, dtype=np.uint16, mode='r')
    take = min(len(m), TARGETS['instr'])
    # keep only through the last EOS within take
    cut = int(np.flatnonzero(np.asarray(m[:take]) == 1)[-1]) + 1
    with (d / 'part-000.bin').open('wb') as fo:
        np.asarray(m[:cut], dtype=np.uint16).tofile(fo)
    print('instr', cut, flush=True)
    manifest['profiles']['instr'] = {
        'shards': [{'file': 'part-000.bin', 'tokens': cut}],
        'train_tokens': cut,
        'provenance': 'UltraChat-200k train_sft, unseen, EOS per conversation',
    }
    # code_math: replay
    d = OUT / 'code_math'; d.mkdir(parents=True, exist_ok=True)
    shares = [('dl_code2', 100_000_000), ('megamath', 70_000_000), ('dl_math', 30_000_000)]
    total = 0
    with (d / 'part-000.bin').open('wb') as fo:
        for prof, target in shares:
            files = sorted((V21 / prof).glob('*.bin'))
            got, docs = write_docs(files, fo, target, prof)
            print(prof, got, docs, flush=True)
            total += got
    print('code_math', total, flush=True)
    manifest['profiles']['code_math'] = {
        'shards': [{'file': 'part-000.bin', 'tokens': total}],
        'train_tokens': total,
        'provenance': 'corpus-v21 replay',
    }
    # en: replay
    d = OUT / 'en'; d.mkdir(parents=True, exist_ok=True)
    with (d / 'part-000.bin').open('wb') as fo:
        written, docs = write_docs(sorted((V21 / 'en_edu').glob('*.bin')), fo, TARGETS['en'], 'en')
    print('en', written, docs, flush=True)
    manifest['profiles']['en'] = {
        'shards': [{'file': 'part-000.bin', 'tokens': written}],
        'train_tokens': written,
        'provenance': 'corpus-v21 en_edu replay',
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    print('TOTAL', sum(v['train_tokens'] for v in manifest['profiles'].values()), flush=True)


if __name__ == '__main__':
    main()
