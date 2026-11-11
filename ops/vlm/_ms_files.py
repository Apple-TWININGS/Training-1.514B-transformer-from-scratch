# -*- coding: utf-8 -*-
"""列魔塔数据集的仓库文件与大小（决定能不能下、下多少）。"""
import sys

from modelscope.hub.api import HubApi

CANDS = [
    "DatatangBeijing/70303_Pairs_Image_Caption_Data_Of_National_Features",
    "zhuoning/songpanda-stage8-all",
    "DatatangBeijing/20846_Groups_Image_Caption_Data_of_Cookbook",
    "iic/AnyWord-3M",
    "haitianruisheng/HDimagecaptiondataset",
    "AI-ModelScope/LLaVA-Pretrain",
    "swift/llava-med-zh-instruct-60k",
]


def main():
    api = HubApi()
    for rid in (sys.argv[1:] or CANDS):
        try:
            files = api.get_dataset_files(rid, revision="master")
            rows = []
            for f in files:
                if isinstance(f, dict):
                    rows.append((f.get("Path") or f.get("Name"), f.get("Size") or 0))
                else:
                    rows.append((getattr(f, "path", str(f)), getattr(f, "size", 0) or 0))
            rows.sort(key=lambda x: -x[1])
            tot = sum(r[1] for r in rows) / 2**30
            print(f"\n✓ {rid}  {len(rows)} 文件  {tot:.2f} GiB")
            for n, s in rows[:6]:
                print(f"    {s/2**20:9.1f} MB  {n}")
        except Exception as e:                       # noqa: BLE001
            print(f"\n✗ {rid}: {type(e).__name__}: {str(e)[:110]}")


if __name__ == "__main__":
    main()
