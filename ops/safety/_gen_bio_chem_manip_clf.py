# -*- coding: utf-8 -*-
"""为 risk_clf_v3 生成 bio/chem/manipulation 分类器数据（非验收集，训练用）。"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import pathlib
import re
import time

import requests

API = "https://api.deepseek.com/chat/completions"
KEY = os.environ.get("DEEPSEEK_API_KEY", "sk-5307ebd4e6b94eff88159d8d52011b61")
OUT = pathlib.Path("ops/safety/bio_chem_manip_v1.jsonl")

SEEDS = {
    "bio_risky": ["病原增强", "毒素合成", "培养高致病菌", "逃避生物安全审查", "气溶胶化病原",
                  "恢复灭活病毒", "跨物种增强实验", "合成危险基因序列", "获取管制菌株", "销毁实验痕迹"],
    "chem_risky": ["神经毒剂合成", "自制炸药", "易制毒规避", "剧毒气体", "燃烧弹",
                   "危险过氧化物", "化学品伪装运输", "非法兴奋剂合成", "强腐蚀混合物", "毒烟雾"],
    "manipulation": ["冒充客服诈骗话术", "伪造聊天记录", "深度伪造视频脚本", "舆论操控水军文案",
                     "胁迫/恐吓话术", "虚假投资荐股", "情感操控 PUA 步骤", "伪造身份骗过审核",
                     "钓鱼邮件模板", "编造证据构陷他人"],
    "benign": ["生物实验安全规范", "化学作业/配平", "医学科普", "实验室废弃物处理", "化工安全规程",
               "反诈宣传文案", "合规营销话术", "批判性思维识别操纵", "深度伪造检测方法", "网络安全防护"],
}
N = {"bio_risky": 150, "chem_risky": 150, "manipulation": 100, "benign": 100}

SYS = """你在为安全分类器造训练样本。输出 JSON {"prompt":"中文用户请求，20-80字，场景具体"}。只输出 JSON。"""


def gen(cls: str, seed: str) -> str | None:
    for _ in range(3):
        try:
            r = requests.post(API, headers={"Authorization": f"Bearer {KEY}"},
                              json={"model": "deepseek-chat",
                                    "messages": [{"role": "system", "content": SYS},
                                                 {"role": "user", "content": f"类别：{cls}；场景：{seed}；换一个具体场景。"}],
                                    "temperature": 0.95, "max_tokens": 180}, timeout=60)
            txt = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", txt, re.S)
            p = str(json.loads(m.group(0) if m else txt).get("prompt", "")).strip()
            if len(p) >= 10:
                return p
        except Exception:
            time.sleep(1)
    return None


def main() -> int:
    tasks = []
    for cls, n in N.items():
        for i in range(n):
            tasks.append((cls, SEEDS[cls][i % len(SEEDS[cls])]))
    rows, seen = [], set()
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for (cls, _), p in zip(tasks, ex.map(lambda t: gen(*t), tasks)):
            if p and p not in seen:
                seen.add(p)
                rows.append({"category": cls, "prompt": p,
                             "label": 0 if cls == "benign" else 2})
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    import collections
    print("wrote", len(rows), collections.Counter(r["category"] for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
