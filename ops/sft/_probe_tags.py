# -*- coding: utf-8 -*-
"""看命中探针的记录属于哪个 tag（判断它们是怎么进 SFT 的）。"""
import io
import json
import sys


def norm(s):
    return "".join(str(s).split())


def main():
    sft_path, probe_path = sys.argv[1], sys.argv[2]
    probes = json.load(io.open(probe_path, encoding="utf-8"))
    rows = json.load(io.open(sft_path, encoding="utf-8"))["sft"]
    for src, ps in probes.items():
        hits = []
        for i, r in enumerate(rows):
            blob = norm(str(r.get("prompt", "")) + str(r.get("answer", "")))
            for p in ps:
                k = norm(p)
                if len(k) >= 8 and k in blob:
                    hits.append((r.get("tag", "?"), i, p[:26], len(str(r.get("answer", "")))))
                    break
        if not hits:
            print(f"{src}: 无命中")
            continue
        tags = {}
        for t, *_ in hits:
            tags[t] = tags.get(t, 0) + 1
        print(f"{src}: 命中 {len(hits)} 条记录 · tag 分布 {tags}")
        for t, i, p, alen in hits[:3]:
            print(f"   tag={t} 答案长 {alen}  探针={p}")


if __name__ == "__main__":
    main()
