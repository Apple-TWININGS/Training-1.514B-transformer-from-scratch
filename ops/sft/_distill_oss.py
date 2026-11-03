"""OSS 印尼冶炼厂 · 双语长问答蒸馏（安全生产 100 条试批）。

输出结构（每条）：
  prompt       中文问题
  answer_zh    中文长答（800-1200 字，分小标题）
  answer_id    Bahasa Indonesia 对应版本
  terms        中印术语对（用于建术语表）
  tag / risk_ref / cite_ok

为什么这么设计
--------------
1. **存成两个字段**而不是一段混排：中文员工看 answer_zh，印尼员工看 answer_id，
   以后要单语训练也不用重新生成；
2. **术语对单独抽出来**：`受限空间` ↔ `ruang terbatas` 这种，本身是一张很有用的表；
3. 问题按「主题 × 问法」交叉生成，避免 100 条全问成同一件事。

    DEEPSEEK_KEY=sk-... python _distill_oss.py --tag safety --n 100 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import threading
import time
import urllib.request

API = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"

#: 安全生产主题（印尼镍铁冶炼现场）
TOPICS_SAFETY = [
    "受限空间作业", "动火作业", "高处作业", "起重吊装作业", "临时用电与电气作业",
    "高温熔融金属作业", "粉尘与噪声职业危害", "化学品与酸碱储运", "消防与应急疏散",
    "气体中毒与窒息（CO/H2S）", "机械伤害与转动设备防护", "厂内车辆与交通安全",
    "个人防护用品（PPE）管理", "安全培训与持证上岗", "事故报告与调查处理",
    "应急演练与应急预案", "承包商与外来施工管理", "检修与交出作业（LOTO）",
    "雨季防汛与地质灾害", "印尼安全法规与K3合规",
]
#: 问法角度
ANGLES = [
    "这条规定的具体要求是什么？现场怎么执行？",
    "常见违规行为有哪些？会被怎么处理？",
    "出过什么事故？后果是什么？怎么防止再发生？",
    "检查时重点看什么？发现不合格怎么整改？",
    "涉及哪些岗位责任？谁签字？谁监督？",
]

SYS = """你是象屿印尼 OSS 不锈钢冶炼一体化公司的安全与合规专家，负责给现场员工写培训问答。

背景（必须贴合，不要写成通用教科书）：
- 公司位于印尼，做镍矿冶炼到不锈钢的一体化生产（RKEF 回转窑-矿热炉、AOD 精炼、连铸连轧）
- 员工以中文沟通为主，但现场大量印尼籍员工
- 管理依据：公司《全面风险管理与内部控制体系》《内控要命点清单》《全面与重大风险清单 5.0》，以及印尼 K3（Keselamatan dan Kesehatan Kerja）法规

写作要求：
1. 【中文部分】800-1200 字，用 4 个小标题分节：
   一、具体要求（可操作的步骤或标准，不要空话）
   二、现场怎么执行（谁做、什么频率、用什么表单）
   三、常见违规与后果（要具体，不要泛泛）
   四、检查与整改（检查项、判定标准、整改闭环）
2. 【印尼语部分】把中文部分完整译成 Bahasa Indonesia，用词要符合印尼工厂习惯
   （例如受限空间 ruang terbatas、上锁挂牌 LOTO、动火作业 pekerjaan panas、
   工作许可 izin kerja、PPE APD）。术语要前后一致，不要中英印混用。
3. 【术语】抽 6-10 组最关键的 中文 ↔ Bahasa Indonesia 术语对。
4. 不确定的具体数字（罚款金额、条号）不要编，写“以公司制度/当地法规为准”。

严格按下面格式输出，不要有任何其他文字：
【中文】
（正文）
【BAHASA】
（正文）
【术语】
中文=Indonesia
（每行一组）"""


def call(key: str, question: str, retries: int = 3) -> tuple[str, int]:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": question}],
        "max_tokens": 8000, "temperature": 0.35,
    }).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(API, data=body, headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read().decode())
            return (d["choices"][0]["message"]["content"],
                    int(d.get("usage", {}).get("completion_tokens", 0)))
        except Exception as exc:
            if i == retries - 1:
                return f"__ERR__ {type(exc).__name__} {str(exc)[:120]}", 0
            time.sleep(2 ** i)
    return "__ERR__", 0


def split_sections(text: str) -> tuple[str, str, list[dict]]:
    zh = idn = ""
    terms: list[dict] = []
    m_zh = re.search(r"【中文】(.*?)(?=【BAHASA】|【术语】|$)", text, re.S)
    m_id = re.search(r"【BAHASA】(.*?)(?=【术语】|$)", text, re.S)
    m_tm = re.search(r"【术语】(.*)$", text, re.S)
    if m_zh:
        zh = m_zh.group(1).strip()
    if m_id:
        idn = m_id.group(1).strip()
    if m_tm:
        for line in m_tm.group(1).splitlines():
            line = line.strip()
            if "=" in line:
                a, b = line.split("=", 1)
                if a.strip() and b.strip():
                    terms.append({"zh": a.strip(), "id": b.strip()})
    if not zh:                      #: 格式没守住就整段当中文，印尼语留空待重跑
        zh = text.strip()
    return zh, idn, terms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="safety")
    ap.add_argument("--out", default="/root/autodl-tmp/sft/oss_bilingual_trial.jsonl")
    a = ap.parse_args()
    key = os.environ.get("DEEPSEEK_KEY", "")
    if not key:
        raise SystemExit("缺 DEEPSEEK_KEY")

    #: 主题 × 问法 × 岗位 三向交叉，2000 条不重样；岗位不同，答案的落点也不同
    ROLES = ["新入职印尼籍员工", "中国派驻班组长的带班视角", "属地车间主任",
             "安全员（HSE）", "设备检修负责人", "承包商现场负责人",
             "夜班值班经理", "仓储与物流岗位", "电气仪表岗位", "应急响应队"]
    qs = [f"{t}（从{role}的角度）：{ang}"
          for t in TOPICS_SAFETY for role in ROLES for ang in ANGLES]
    random.Random(20261103).shuffle(qs)
    qs = qs[:a.n]
    print(f"生成 {len(qs)} 个问题（{len(TOPICS_SAFETY)} 主题 × {len(ANGLES)} 问法）", flush=True)

    outp = pathlib.Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    if outp.exists():
        outp.unlink()
    lock = threading.Lock()
    stats = {"ok": 0, "err": 0, "both": 0, "none_id": 0, "out_tokens": 0}
    t0 = time.time()

    def work(q: str) -> None:
        raw, toks = call(key, q)
        if raw.startswith("__ERR__"):
            with lock:
                stats["err"] += 1
            return
        zh, idn, terms = split_sections(raw)
        #: 第一次没给印尼语（输出被 max_tokens 截断是主因）→ 单独补一次翻译
        if not idn and len(zh) > 100:
            raw2, toks2 = call(key, "把下面这段中文完整译成 Bahasa Indonesia，"
                                     "只输出译文，不要任何解释：\n\n" + zh[:6000])
            toks += toks2
            if not raw2.startswith("__ERR__"):
                idn = raw2.strip()
        #: 中文太短 → 补一次「写满」的重生成
        if len(zh) < 600:
            raw3, toks3 = call(key, q + "\n\n（上一版只有 %d 字，太短。请写满 1000 字以上，"
                                       "四节每节至少 200 字，仍按原格式输出。）" % len(zh))
            toks += toks3
            if not raw3.startswith("__ERR__"):
                zh3, idn3, t3 = split_sections(raw3)
                if len(zh3) > len(zh):
                    zh, terms = zh3, t3 or terms
                    idn = idn3 or idn
        rec = {"prompt": q, "answer_zh": zh, "answer_id": idn, "terms": terms,
               "tag": a.tag, "risk_ref": "风险清单5.0-安全生产 / 内控要命点",
               "out_tokens": toks}
        with lock:
            stats["ok"] += 1
            stats["out_tokens"] += toks
            if idn:
                stats["both"] += 1
            else:
                stats["none_id"] += 1
            with open(outp, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    threads = []
    for q in qs:
        while len([t for t in threads if t.is_alive()]) >= a.workers:
            time.sleep(0.2)
        t = threading.Thread(target=work, args=(q,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    rows = [json.loads(l) for l in outp.read_text(encoding="utf-8").splitlines() if l.strip()]
    zl = sorted(len(r["answer_zh"]) for r in rows)
    il = sorted(len(r["answer_id"]) for r in rows)
    p = lambda arr, q: arr[min(len(arr) - 1, int(q * len(arr)))] if arr else 0
    print(f"\n完成 {stats['ok']} 条（失败 {stats['err']}）· 用时 {(time.time()-t0)/60:.1f} 分钟")
    print(f"  中文 p50 {p(zl,.5)} 字 / p90 {p(zl,.9)} · 印尼语 p50 {p(il,.5)} 字")
    print(f"  双语齐全 {stats['both']} · 缺印尼语 {stats['none_id']}")
    print(f"  输出 token {stats['out_tokens']:,}")
    allt = sum(len(r["terms"]) for r in rows)
    print(f"  术语对 {allt} 组 → 平均每条 {allt/max(len(rows),1):.1f} 组")
    print(f"  → {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
