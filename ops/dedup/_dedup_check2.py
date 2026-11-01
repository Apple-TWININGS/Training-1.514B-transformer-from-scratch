import collections
import glob

import numpy as np

#: corpus-65k 是**按 profile 分目录**的（每目录一个 train-00000.bin）
files = sorted(glob.glob("/root/autodl-tmp/corpus-65k/*/train-00000.bin"))
print("profile 数:", len(files))

rows = []
for f in files:
    a = np.fromfile(f, dtype=np.uint16)
    if len(a) < 5000:
        continue
    #: 每 4096 token 当"一篇"粗切，量文档内 8-gram 重复
    ratios, rep = [], 0
    for i in range(0, min(len(a), 400_000), 4096):
        ids = a[i:i + 4096].tolist()
        if len(ids) < 256:
            continue
        grams = [tuple(ids[j:j + 8]) for j in range(len(ids) - 7)]
        c = collections.Counter(grams)
        r = 1 - len(c) / len(grams)
        ratios.append(r)
        if r > 0.02:
            rep += 1
    if ratios:
        rows.append((f.split("/")[-2], len(ratios), np.median(ratios),
                     np.mean(ratios), rep / len(ratios) * 100))

rows.sort(key=lambda x: -x[3])
print(f"{'profile':<14}{'样本':>6}{'中位':>8}{'均值':>8}{'重复文档%':>10}")
for name, n, med, mean, pct in rows:
    print(f"{name:<14}{n:>6}{med:>8.4f}{mean:>8.4f}{pct:>9.1f}%")
