# -*- coding: utf-8 -*-
"""COCO parquet → 物体识别问答（2026-11-12）

数据来源 `detection-datasets/coco`：每行一张图（JPEG bytes 内嵌）+ objects 列表
（category 是 COCO 的 80 类 id，bbox 是 [x, y, w, h] 像素）。

产物：
  <out>/object/<image_id>.jpg      缩放到 384 的图
  <out>/object/pairs.jsonl         每行 {"image", "text", "task"}
任务类型：object_count（有什么/几个）、object_where（在哪儿）
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os

#: COCO 80 类的官方 id → 名称（非连续 id）
COCO_ID2NAME = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane", 6: "bus",
    7: "train", 8: "truck", 9: "boat", 10: "traffic light", 11: "fire hydrant",
    13: "stop sign", 14: "parking meter", 15: "bench", 16: "bird", 17: "cat",
    18: "dog", 19: "horse", 20: "sheep", 21: "cow", 22: "elephant", 23: "bear",
    24: "zebra", 25: "giraffe", 27: "backpack", 28: "umbrella", 31: "handbag",
    32: "tie", 33: "suitcase", 34: "frisbee", 35: "skis", 36: "snowboard",
    37: "sports ball", 38: "kite", 39: "baseball bat", 40: "baseball glove",
    41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle",
    46: "wine glass", 47: "cup", 48: "fork", 49: "knife", 50: "spoon", 51: "bowl",
    52: "banana", 53: "apple", 54: "sandwich", 55: "orange", 56: "broccoli",
    57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut", 61: "cake", 62: "chair",
    63: "couch", 64: "potted plant", 65: "bed", 67: "dining table", 70: "toilet",
    72: "tv", 73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard",
    77: "cell phone", 78: "microwave", 79: "oven", 80: "toaster", 81: "sink",
    82: "refrigerator", 84: "book", 85: "clock", 86: "vase", 87: "scissors",
    88: "teddy bear", 89: "hair drier", 90: "toothbrush",
}

ZH = {
    "person": "人", "bicycle": "自行车", "car": "汽车", "motorcycle": "摩托车",
    "airplane": "飞机", "bus": "公交车", "train": "火车", "truck": "卡车",
    "boat": "船", "traffic light": "红绿灯", "fire hydrant": "消防栓",
    "stop sign": "停车标志", "parking meter": "停车计时器", "bench": "长椅",
    "bird": "鸟", "cat": "猫", "dog": "狗", "horse": "马", "sheep": "羊",
    "cow": "牛", "elephant": "大象", "bear": "熊", "zebra": "斑马",
    "giraffe": "长颈鹿", "backpack": "背包", "umbrella": "雨伞", "handbag": "手提包",
    "tie": "领带", "suitcase": "行李箱", "frisbee": "飞盘", "skis": "滑雪板",
    "snowboard": "单板滑雪板", "sports ball": "球", "kite": "风筝",
    "baseball bat": "棒球棒", "baseball glove": "棒球手套", "skateboard": "滑板",
    "surfboard": "冲浪板", "tennis racket": "网球拍", "bottle": "瓶子",
    "wine glass": "酒杯", "cup": "杯子", "fork": "叉子", "knife": "刀",
    "spoon": "勺子", "bowl": "碗", "banana": "香蕉", "apple": "苹果",
    "sandwich": "三明治", "orange": "橙子", "broccoli": "西兰花", "carrot": "胡萝卜",
    "hot dog": "热狗", "pizza": "披萨", "donut": "甜甜圈", "cake": "蛋糕",
    "chair": "椅子", "couch": "沙发", "potted plant": "盆栽", "bed": "床",
    "dining table": "餐桌", "toilet": "马桶", "tv": "电视", "laptop": "笔记本电脑",
    "mouse": "鼠标", "remote": "遥控器", "keyboard": "键盘", "cell phone": "手机",
    "microwave": "微波炉", "oven": "烤箱", "toaster": "烤面包机", "sink": "水槽",
    "refrigerator": "冰箱", "book": "书", "clock": "时钟", "vase": "花瓶",
    "scissors": "剪刀", "teddy bear": "玩具熊", "hair drier": "吹风机",
    "toothbrush": "牙刷",
}

POS = ["左上角", "上方", "右上角", "左侧", "正中间", "右侧", "左下角", "下方", "右下角"]


def pos_of(bbox, w, h):
    x, y, bw, bh = bbox
    cx, cy = (x + bw / 2) / max(1, w), (y + bh / 2) / max(1, h)
    col = 0 if cx < 1 / 3 else (1 if cx < 2 / 3 else 2)
    row = 0 if cy < 1 / 3 else (1 if cy < 2 / 3 else 2)
    return POS[row * 3 + col]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/root/autodl-tmp/vlm_data/raw/coco/data")
    ap.add_argument("--out", default="/root/autodl-tmp/vlm_data/mix")
    ap.add_argument("--cat", default="object")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--limit-shards", type=int, default=0)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from PIL import Image

    dst_dir = os.path.join(a.out, a.cat)
    os.makedirs(dst_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.src, "*.parquet")))
    if a.limit_shards:
        files = files[:a.limit_shards]
    print(f"{len(files)} 个 parquet → {dst_dir}", flush=True)

    n_img = n_row = 0
    pairs = open(os.path.join(dst_dir, "pairs.jsonl"), "w", encoding="utf-8")
    for f in files:
        tbl = pq.read_table(f)
        for row in tbl.to_pylist():
            img = row.get("image") or {}
            raw = img.get("bytes")
            if not raw:
                continue
            try:
                im = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception:
                continue
            im.thumbnail((a.size, a.size))
            path = os.path.join(dst_dir, f"{row['image_id']}.jpg")
            im.save(path, quality=90)
            n_img += 1

            objs = row.get("objects") or {}
            cats = objs.get("category") or []
            boxes = objs.get("bbox") or []
            names = [COCO_ID2NAME.get(int(c), "") for c in cats]
            names = [ZH.get(n, n) for n in names if n]
            if not names:
                continue
            uniq = sorted(set(names))
            cnt = {}
            for nm in names:
                cnt[nm] = cnt.get(nm, 0) + 1
            parts = [f"{nm} {k} 个" if k > 1 else nm for nm, k in cnt.items()]
            for text in (f"图中有 " + "、".join(parts) + "。",
                         f"这张图包含 " + "、".join(uniq) + "。"):
                pairs.write(json.dumps({"image": path, "text": text,
                                        "task": "object_count"}, ensure_ascii=False) + "\n")
                n_row += 1
            #: 最大的物体在哪儿
            if boxes:
                i = max(range(len(boxes)), key=lambda j: (boxes[j][2] * boxes[j][3]))
                nm = ZH.get(COCO_ID2NAME.get(int(cats[i]), ""), "")
                if nm:
                    pairs.write(json.dumps(
                        {"image": path, "task": "object_where",
                         "text": f"{nm}位于画面的{pos_of(boxes[i], row['width'], row['height'])}。"},
                        ensure_ascii=False) + "\n")
                    n_row += 1
        print(f"  {os.path.basename(f)} 累计图 {n_img:,} 条 {n_row:,}", flush=True)
    pairs.close()
    print(f"完成：图 {n_img:,} 张 · 问答 {n_row:,} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
