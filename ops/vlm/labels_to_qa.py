# -*- coding: utf-8 -*-
"""把「类别标签」转成中文问答对（2026-11-12）

用途：COCO / Places365 / Open Images 的标注只有类别名，直接喂模型只能学"词表映射"；
转成问答后同时训三件事：认出物体、说清位置、判断场景。

产物：``<out>/pairs.jsonl``，每行 ``{"image": ..., "text": ..., "task": ...}``
任务类型（task）：
  object_count   图里有几个什么
  object_where   某个物体在图的什么位置
  scene          这是什么场景
  indoor_outdoor 室内还是室外

用法：
  python ops/vlm/labels_to_qa.py --src coco_ann.json --kind coco --images-root /data/coco --out /data/mix/object
  python ops/vlm/labels_to_qa.py --src places_labels.txt --kind places --out /data/mix/nature
"""
from __future__ import annotations

import argparse
import json
import os
import random

#: COCO 的 80 类 → 中文（只列常用，其余保留英文）
COCO_ZH = {
    "person": "人", "bicycle": "自行车", "car": "汽车", "motorcycle": "摩托车",
    "airplane": "飞机", "bus": "公交车", "train": "火车", "truck": "卡车",
    "boat": "船", "traffic light": "红绿灯", "fire hydrant": "消防栓",
    "stop sign": "停车标志", "bench": "长椅", "bird": "鸟", "cat": "猫",
    "dog": "狗", "horse": "马", "sheep": "羊", "cow": "牛", "elephant": "大象",
    "bear": "熊", "zebra": "斑马", "giraffe": "长颈鹿", "backpack": "背包",
    "umbrella": "雨伞", "handbag": "手提包", "tie": "领带", "suitcase": "行李箱",
    "frisbee": "飞盘", "skis": "滑雪板", "snowboard": "单板滑雪板",
    "sports ball": "球", "kite": "风筝", "baseball bat": "棒球棒",
    "bottle": "瓶子", "wine glass": "酒杯", "cup": "杯子", "fork": "叉子",
    "knife": "刀", "spoon": "勺子", "bowl": "碗", "banana": "香蕉",
    "apple": "苹果", "sandwich": "三明治", "orange": "橙子", "broccoli": "西兰花",
    "carrot": "胡萝卜", "pizza": "披萨", "donut": "甜甜圈", "cake": "蛋糕",
    "chair": "椅子", "couch": "沙发", "potted plant": "盆栽", "bed": "床",
    "dining table": "餐桌", "toilet": "马桶", "tv": "电视", "laptop": "笔记本电脑",
    "mouse": "鼠标", "remote": "遥控器", "keyboard": "键盘", "cell phone": "手机",
    "microwave": "微波炉", "oven": "烤箱", "toaster": "烤面包机", "sink": "水槽",
    "refrigerator": "冰箱", "book": "书", "clock": "时钟", "vase": "花瓶",
    "scissors": "剪刀", "teddy bear": "玩具熊", "hair drier": "吹风机",
    "toothbrush": "牙刷", "building": "建筑物",
}

#: Places365 里和自然/建筑相关的类别关键词 → 中文
PLACES_KEYWORDS = [
    ("mountain", "山"), ("volcano", "火山"), ("beach", "海滩"), ("coast", "海岸"),
    ("ocean", "海洋"), ("lake", "湖"), ("river", "河流"), ("waterfall", "瀑布"),
    ("forest", "森林"), ("rainforest", "雨林"), ("tree", "树林"), ("field", "田野"),
    ("meadow", "草地"), ("garden", "花园"), ("park", "公园"), ("sky", "天空"),
    ("desert", "沙漠"), ("canyon", "峡谷"), ("glacier", "冰川"), ("snow", "雪地"),
    ("swamp", "沼泽"), ("island", "岛屿"), ("valley", "山谷"), ("cliff", "悬崖"),
    ("office", "办公室"), ("conference", "会议室"), ("bank", "银行"),
    ("classroom", "教室"), ("restaurant", "餐厅"), ("store", "商店"),
    ("supermarket", "超市"), ("hospital", "医院"), ("hotel", "酒店"),
    ("church", "教堂"), ("tower", "塔楼"), ("bridge", "桥梁"),
    ("skyscraper", "摩天大楼"), ("apartment", "公寓"), ("house", "住宅"),
    ("warehouse", "仓库"), ("factory", "工厂"), ("construction", "工地"),
    ("museum", "博物馆"), ("library", "图书馆"), ("airport", "机场"),
    ("station", "车站"), ("street", "街道"), ("highway", "公路"),
]

POS = ["左上角", "上方", "右上角", "左侧", "正中间", "右侧", "左下角", "下方", "右下角"]


def pos_of(bbox, w, h):
    cx = (bbox[0] + bbox[2] / 2) / max(1, w)
    cy = (bbox[1] + bbox[3] / 2) / max(1, h)
    col = 0 if cx < 1 / 3 else (1 if cx < 2 / 3 else 2)
    row = 0 if cy < 1 / 3 else (1 if cy < 2 / 3 else 2)
    return POS[row * 3 + col]


def qa_coco(ann_path, images_root, img_dir):
    """COCO instances 标注 → 物体问答。"""
    data = json.load(open(ann_path, encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    imgs = {im["id"]: im for im in data["images"]}
    by_img = {}
    for a in data["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    rnd = random.Random(0)
    out = []
    for iid, anns in by_img.items():
        im = imgs[iid]
        path = os.path.join(images_root, img_dir, im["file_name"])
        names = [COCO_ZH.get(cats.get(a["category_id"], ""), cats.get(a["category_id"], ""))
                 for a in anns]
        names = [n for n in names if n]
        if not names:
            continue
        uniq = sorted(set(names))
        #: ① 有什么
        out.append({"image": path, "task": "object_count",
                    "text": "图中包含：" + "、".join(uniq) + "。"})
        #: ② 有几个
        if len(names) <= 6:
            cnt = {}
            for n in names:
                cnt[n] = cnt.get(n, 0) + 1
            parts = [f"{n} {c} 个" if c > 1 else n for n, c in cnt.items()]
            out.append({"image": path, "task": "object_count",
                        "text": "图中有 " + "、".join(parts) + "。"})
        #: ③ 在哪儿（挑一个最大的物体）
        a = max(anns, key=lambda x: x.get("area", 0))
        nm = COCO_ZH.get(cats.get(a["category_id"], ""), cats.get(a["category_id"], ""))
        if nm and "bbox" in a:
            out.append({"image": path, "task": "object_where",
                        "text": f"{nm}位于画面的{pos_of(a['bbox'], im['width'], im['height'])}。"})
    return out


def qa_places(list_path, images_root, split="val"):
    """Places365 的val.txt（每行：路径 类别名）→ 场景问答。"""
    out = []
    for line in open(list_path, encoding="utf-8"):
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        rel, cls = parts[0].strip(), parts[1].strip()
        cls = cls.split("/")[-1]
        zh = next((zh for kw, zh in PLACES_KEYWORDS if kw in cls.lower()), None)
        if not zh:
            continue
        path = os.path.join(images_root, rel)
        out.append({"image": path, "task": "scene", "text": f"这是一张{zh}的照片。"})
        out.append({"image": path, "task": "scene",
                    "text": f"场景判断：{zh}（原类别 {cls}）。"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["coco", "places"])
    ap.add_argument("--src", required=True, help="COCO instances_*.json 或 places val.txt")
    ap.add_argument("--images-root", default="")
    ap.add_argument("--img-dir", default="train2017")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.kind == "coco":
        rows = qa_coco(a.src, a.images_root, a.img_dir)
    else:
        rows = qa_places(a.src, a.images_root)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "pairs.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tasks = {}
    for r in rows:
        tasks[r["task"]] = tasks.get(r["task"], 0) + 1
    print(f"写出 {len(rows):,} 条 → {p}")
    print("  任务分布:", tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
