"""Build a DS-style 1B pilot corpus from corpus-v21 profiles.

Profiles (target tokens):
  zh_high   400M  Chinese high-quality: MNBVC clean + books + wiki
  instr     200M  instruction/format: qa_v2 + dialog + instr_seed
  code_math 200M  code + math
  en        200M  English
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path('/root/autodl-tmp/corpus-v21')
OUT = pathlib.Path('/root/autodl-tmp/corpus-v2-pilot1b')

PROFILES = {
    'zh_high': [
        ('mnbvc_clean2', 250_000_000),
        ('guten_books', 100_000_000),
        ('dl_wiki_zh', 50_000_000),
    ],
    'instr': [
        ('qa_v2', 120_000_000),
        ('dialog_zh3', 50_000_000),
        ('instr_seed2', 25_000_000),
        ('instr_seed3', 5_000_000),
    ],
    'code_math': [
        ('dl_code2', 100_000_000),
        ('megamath', 70_000_000),
        ('dl_math', 30_000_000),
    ],
    'en': [
        ('en_edu', 200_000_000),
    ],
}


def files_for(profile: str) -> list[pathlib.Path]:
    d = ROOT / profile
    fs = sorted(d.glob('*.bin'))
    if not fs:
        raise SystemExit(f'no bins in {d}')
    return fs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {'eos': 1, 'vocab_size': 65536,
                'tokenizer': '/root/autodl-tmp/tokenizer65k/tokenizer.json',
                'corpus_version': 'v2-pilot1b-20261203', 'profiles': {}}
    for name, sources in PROFILES.items():
        prof_dir = OUT / name
        prof_dir.mkdir(parents=True, exist_ok=True)
        out_path = prof_dir / 'part-000.bin'
        remaining = sum(t for _, t in sources)
        written = 0
        with out_path.open('wb') as fo:
            for src_name, want in sources:
                if remaining <= 0:
                    break
                take_target = min(want, remaining)
                got = 0
                for src in files_for(src_name):
                    if got >= take_target:
                        break
                    m = np.memmap(src, dtype=np.uint16, mode='r')
                    take = min(len(m), take_target - got)
                    if take <= 0:
                        continue
                    np.asarray(m[:take], dtype=np.uint16).tofile(fo)
                    got += take
                    written += take
                    remaining -= take
                    print(f'{name}: {src.name} take={take:,}', flush=True)
                if got < take_target:
                    print(f'WARN {name}: {src_name} only {got:,}/{take_target:,}', flush=True)
        train_tokens = sum(t for _, t in sources)
        manifest['profiles'][name] = {
            'shards': [{'file': 'part-000.bin', 'tokens': train_tokens}],
            'train_tokens': train_tokens,
        }
        print(f'== {name}: {written:,} tokens', flush=True)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    total = sum(v['train_tokens'] for v in manifest['profiles'].values())
    print('TOTAL', total, flush=True)


if __name__ == '__main__':
    main()
