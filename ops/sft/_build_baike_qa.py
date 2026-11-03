"""百科问答 150 万条 → 清洗 + 按学科分层抽样 → SFT 知识桶。

为什么不能全进
--------------
150 万条直接进会把 SFT 从 25 万撑到 180 万，配比崩掉。而且里面大量是
"我的小baby该注意什么" 这种生活琐事，对「常识讲清楚」没有帮助。

做法
----
1. **长度闸**：answer ≥ 150 字（一句话答案不要，那正是 `sft_kb_facts` 的毛病）
2. **去重**：归一化 title+answer 哈希；再加前 40 字前缀近重
3. **学科分层**：按 `category` 归类到学科，**每个学科有自己的配额**，保证覆盖而不是堆量
4. **模板剔除**：去掉"建议您咨询专业律师""以上仅供参考"这类免责套话结尾

    python _build_baike_qa.py --src <baike_qa_train.json> --out docs/sft/buckets_final4/sft_baike_long.jsonl --target 80000
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re

WS = re.compile(r"\s+")
BOILER = re.compile(r"(以上[内容回答].{0,10}仅供参[考阅]|建议(您|你)(及时)?咨询(专业)?(律师|医生)|"
                    r"如有(疑问|不适).{0,12}(咨询|就医)|不构成(任何)?(法律|医疗|投资)建议)")

#: category 关键词 → 学科（顺序敏感，先匹配先得）
SUBJECTS = [
    ("历史", ("历史", "古代", "朝代", "文物", "考古")),
    ("地理", ("地理", "国家", "城市", "地形", "气候", "旅游")),
    ("政治", ("政治", "法律", "法规", "政策", "政府")),
    ("美术", ("美术", "绘画", "艺术", "书法", "设计")),
    ("生物", ("生物", "动物", "植物", "医学", "健康", "疾病")),
    ("物理", ("物理", "力学", "电磁", "光学")),
    ("化学", ("化学", "材料", "元素")),
    ("数学", ("数学", "统计", "概率")),
    ("计算机", ("电脑", "网络", "互联网", "软件", "编程")),
    ("语文", ("文学", "诗词", "语言", "作文")),
    ("教育", ("教育", "考试", "学校", "学习")),
    ("生活", ("生活", "宠物", "美食", "情感", "娱乐")),
]
#: 每学科配额（总计 ≈ target）
QUOTA = {"历史": 8000, "地理": 8000, "政治": 8000, "美术": 6000, "生物": 10000,
         "物理": 6000, "化学": 5000, "数学": 5000, "计算机": 8000, "语文": 6000,
         "教育": 6000, "生活": 6000}


def norm(s: str) -> str:
    return WS.sub("", s or "")


def subject_of(cat: str) -> str:
    for name, kws in SUBJECTS:
        if any(k in cat for k in kws):
            return name
    return "生活"


def clean_answer(a: str) -> str:
    a = re.sub(r"\r\n?", "\n", a).strip()
    a = BOILER.sub("", a).strip()
    return re.sub(r"\n{3,}", "\n\n", a)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-chars", type=int, default=150)
    ap.add_argument("--target", type=int, default=80000)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen_hash: set[str] = set()
    seen_pre: set[str] = set()
    got = collections.Counter()
    stat = collections.Counter()
    fh = open(out, "w", encoding="utf-8")

    total = 0
    with open(a.src, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            if total % 200000 == 0:
                print(f"  扫 {total:,} · 保留 {sum(got.values()):,}", flush=True)
            if sum(got.values()) >= a.target:
                break
            try:
                d = json.loads(line)
            except Exception:
                stat["坏行"] += 1
                continue
            title = (d.get("title") or "").strip()
            ans = clean_answer(d.get("answer") or "")
            desc = (d.get("desc") or "").strip()
            subj = subject_of(d.get("category") or "")
            if not title or not ans:
                stat["空字段"] += 1
                continue
            if len(ans) < a.min_chars:
                stat["太短"] += 1
                continue
            if got[subj] >= QUOTA.get(subj, 5000):
                stat["该学科配额满"] += 1
                continue
            h = hashlib.md5((norm(title) + norm(ans)).encode()).hexdigest()
            pre = norm(title)[:40]
            if h in seen_hash:
                stat["精确重复"] += 1
                continue
            if pre in seen_pre:
                stat["同题近重"] += 1
                continue
            seen_hash.add(h)
            seen_pre.add(pre)
            prompt = title if not desc else f"{title}\n（补充说明：{desc[:300]}）"
            fh.write(json.dumps({"prompt": prompt, "answer": ans[:2500],
                                 "source": f"baike:{d.get('category','')[:30]}",
                                 "tag": f"baike_{subj}",
                                 "reason": "百科问答（长度闸+去重+学科分层）"},
                                ensure_ascii=False) + "\n")
            got[subj] += 1
    fh.close()

    print(f"\n扫描 {total:,} 行 · 保留 **{sum(got.values()):,}** 条")
    print(f"  剔除：{dict(stat)}")
    print(f"  学科分布：{dict(got.most_common())}")
    print(f"→ {out} ({out.stat().st_size/1e6:.1f} MB)")
    lens = []
    for line in open(out, encoding="utf-8"):
        lens.append(len(json.loads(line)["answer"]))
    lens.sort()
    if lens:
        print(f"  答案长度 p10 {lens[len(lens)//10]} / p50 {lens[len(lens)//2]} / p90 {lens[int(len(lens)*.9)]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
