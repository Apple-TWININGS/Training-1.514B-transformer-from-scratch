# -*- coding: utf-8 -*-
"""看 ALLaVA-LAION caption 文件里到底有什么：语言、图片路径前缀、能对上哪几个 zip。

用法（051）：
    python ops/vlm/_inspect_allava.py /root/autodl-tmp/vlm_data/raw/ALLaVA-Caption-LAION-4V.json
"""
import collections
import json
import re
import sys

CJK = re.compile(r"[\u4e00-\u9fff]")


def main(path):
    data = json.load(open(path, encoding="utf-8"))
    print(f"条目 {len(data):,}")
    print("字段:", list(data[0].keys()))
    print("样例:", json.dumps(data[0], ensure_ascii=False)[:300])

    zh = latin = 0
    dirs = collections.Counter()
    lens = []
    for r in data:
        cap = r.get("caption") or r.get("conversations") or ""
        if isinstance(cap, list):
            cap = " ".join(str(x.get("value", x)) for x in cap if isinstance(x, (dict, str)))
        cap = str(cap)
        n_cjk = len(CJK.findall(cap))
        if n_cjk >= 5:
            zh += 1
        elif re.search(r"[A-Za-z]{10,}", cap):
            latin += 1
        lens.append(len(cap) / max(1, len(CJK.findall(cap)) + 1) if n_cjk else len(cap))
        img = str(r.get("image", ""))
        dirs[img.split("/")[0] if "/" in img else "(root)"] += 1
    print(f"\n中文 caption: {zh:,}（{100*zh/len(data):.1f}%） · 拉丁: {latin:,}")
    print(f"平均长度 {sum(lens)/len(lens):.0f} 字符")
    print("\n图片路径前缀分布:")
    for k, v in dirs.most_common(12):
        print(f"  {k:28s} {v:>8,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
