from __future__ import annotations

import json
import pathlib

import numpy as np

V21 = pathlib.Path('/root/autodl-tmp/corpus-v21')
NEW10 = pathlib.Path('/root/autodl-tmp/ladder_10b_final')
INSTR = pathlib.Path('/root/autodl-tmp/corpus-v2-pilot1b/instr/part-000.bin')
OUT = pathlib.Path('/root/autodl-tmp/corpus-v2-pilot1b2')
TARGETS = {'zh_high': 400_000_000, 'instr': 200_000_000,
           'code_math': 200_000_000, 'en': 200_000_000}


def copy_from(files, out_path, target):
    written = 0
    with out_path.open('wb') as fo:
        for src in files:
            if written >= target:
                break
            m = np.memmap(src, dtype=np.uint16, mode='r')
            take = min(len(m), target - written)
            if take <= 0:
                continue
            np.asarray(m[:take], dtype=np.uint16).tofile(fo)
            written += take
            print(f'  {src.name} take={take:,}', flush=True)
    return written


def copy_v21(profile, out_path, target):
    files = sorted((V21 / profile).glob('*.bin'))
    return copy_from(files, out_path, target)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {'eos': 1, 'vocab_size': 65536,
                'tokenizer': '/root/autodl-tmp/tokenizer65k/tokenizer.json',
                'corpus_version': 'v2-pilot1b2-20261203', 'profiles': {}}
    plan = {
        'zh_high': ('new10', sorted(NEW10.glob('*.bin'))),
        'instr': ('instr', [INSTR]),
        'code_math': ('v21', [V21 / 'dl_code2', V21 / 'megamath', V21 / 'dl_math']),
        'en': ('v21', [V21 / 'en_edu']),
    }
    # code_math / en need a mix from multiple profiles; build explicit lists
    code_files = []
    for prof, share in [('dl_code2', 100_000_000), ('megamath', 70_000_000), ('dl_math', 30_000_000)]:
        fs = sorted((V21 / prof).glob('*.bin'))
        code_files.append((fs, share))
    en_files = sorted((V21 / 'en_edu').glob('*.bin'))
    for name, target in TARGETS.items():
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        out_path = d / 'part-000.bin'
        print('==', name, target, flush=True)
        if name == 'zh_high':
            written = copy_from(sorted(NEW10.glob('*.bin')), out_path, target)
        elif name == 'instr':
            written = copy_from([INSTR], out_path, target)
        elif name == 'code_math':
            written = 0
            with out_path.open('wb') as fo:
                for fs, share in code_files:
                    got = 0
                    for src in fs:
                        if got >= share:
                            break
                        m = np.memmap(src, dtype=np.uint16, mode='r')
                        take = min(len(m), share - got)
                        np.asarray(m[:take], dtype=np.uint16).tofile(fo)
                        got += take
                        written += take
                    print(f'  {fs[0].parent.name} {got:,}', flush=True)
        else:
            written = copy_from(en_files, out_path, target)
        manifest['profiles'][name] = {
            'shards': [{'file': 'part-000.bin', 'tokens': written}],
            'train_tokens': written,
        }
        print('written', name, written, flush=True)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    print('TOTAL', sum(v['train_tokens'] for v in manifest['profiles'].values()), flush=True)


if __name__ == '__main__':
    main()
