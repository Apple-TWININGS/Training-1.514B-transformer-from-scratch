# -*- coding: utf-8 -*-
"""在 SFT 文件里查探针：判断各来源是否已经入库。

用法（盒子）：
  python _probe_in_sft.py /root/autodl-tmp/sft/sft_pro_v3.json /root/_probes.json
"""
import collections
import io
import json
import sys


def norm(s):
    return "".join(str(s).split())


def main():
    sft_path, probe_path = sys.argv[1], sys.argv[2]
    probes = json.load(io.open(probe_path, encoding="utf-8"))
    data = json.load(io.open(sft_path, encoding="utf-8"))
    rows = data["sft"] if isinstance(data, dict) and "sft" in data else data
    print(f"SFT {sft_path.split('/')[-1]}: {len(rows):,} 条")

    #: 建索引：每条记录的 prompt+answer（去空白）
    corpus = [norm(str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))) for r in rows]
    print(f"索引 {len(corpus):,} 条")

    for src, ps in probes.items():
        hit = 0
        found = []
        for p in ps:
            key = norm(p)
            if len(key) < 8:
                continue
            n = sum(1 for c in corpus if key in c)
            if n:
                hit += 1
                if len(found) < 3:
                    found.append((p[:40], n))
        print(f"\n{src}: {hit}/{len(ps)} 条探针命中")
        for p, n in found:
            print(f"   ✓ {p}  （{n} 条记录包含）")


if __name__ == "__main__":
    main()
