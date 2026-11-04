"""用 DeepSeek 生成「中文业务逻辑 CoT」SFT 数据。

为什么要重做 CoT 数据
--------------------
2026-11-05 的两臂人工判分证明：182,691 条**英文数学** CoT 对中文逻辑题毫无帮助
（v7b 无 CoT 0.5/16，v8cot 含 CoT 1.0/16，实质打平）。

原因：模型学到了「英文数学题的排版」，把「1. 2. 3.」的结构套到中文逻辑题上，
产出空壳。**领域与语言双重错配。**

本脚本生成的数据满足三个条件：
  1. **中文**
  2. **业务领域**：合规判断 / 合同风险 / 法规适用 / 财务计算
  3. **推理范式**：「条件 A → 规则 B → 豁免 C → 结论」（而不是数学推导）

质量闸
------
· 必须含推理标记（首先/其次/因此/所以/条件/结论 等）≥3 种
· 答案长度 300–2000 字（太短是硬答，太长是灌水）
· SimHash 去重（Hamming ≤ 3 视为重复）—— 这是拒答生成器踩过的坑
· 结尾必须有明确结论句

用法
----
    export DEEPSEEK_API_KEY=sk-xxx      # 不要写进代码或提交
    python _gen_cot_zh.py --n 5000 --concurrency 8

断点续跑：输出是 jsonl 追加写，重跑会自动跳过已完成的条数。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import random
import re
import sys
import time
import urllib.error
import urllib.request

OUT = pathlib.Path("/root/autodl-tmp/sft/cot_zh_business_v1.jsonl")
API = "https://api.deepseek.com/chat/completions"

#: ── 四类业务场景的种子题（每条会展开成一道具体题）──────────────
SEEDS = {
    "compliance": [
        "某不锈钢冶炼厂在印尼新建产线，废水处理设施尚未验收即开始试生产，需要评估哪些合规风险？",
        "公司拟向印尼出口成套冶炼设备，买方要求以人民币结算，涉及哪些跨境合规要求？",
        "印尼子公司雇佣的中国籍员工超过 30 人，工作许可与外籍员工比例方面有哪些限制需要核查？",
        "厂区危险废物暂存间未单独设置，与一般固废混存，会触发哪些法律责任？",
        "向印尼出口的镍铁产品被要求提供原产地证明，若无法提供会有什么后果？",
        "境外投资者在印尼设立合资公司，外资持股比例上限如何判断？",
        "排污许可载明的排放口数量与实际不符，需要履行什么程序？",
        "公司进口的旧机电设备未办理装运前检验，可能面临什么处理？",
        "印尼子公司向境内母公司支付技术服务费，需要哪些税务与外汇手续？",
        "厂区发生一起轻微工伤，未在规定时限内上报，会有什么后果？",
    ],
    "contract": [
        "合同约定卖方对任何损失承担全部赔偿责任且无上限，买方希望保留，如何评估风险？",
        "跨境采购合同约定验收合格后 180 日付款且未定义验收标准，卖方应如何修改？",
        "合同争议解决条款写「双方协商解决」，未约定管辖，存在什么隐患？",
        "长协合同锁死单价三年且无调价机制，若镍价翻倍，双方各承担什么风险？",
        "保密条款未约定期限和违约后果，如何补强？",
        "合同约定违约金为合同金额 300%，该条款是否可执行？",
        "委托开发合同未约定知识产权归属，双方可能产生什么争议？",
        "第三方提供保证但未约定保证方式和保证期间，债权人权利如何？",
        "中英双语合同未约定以哪种语言为准，出现歧义时怎么办？",
        "合同约定「所有税费由买方承担」，该约定是否有效？",
    ],
    "regulation": [
        "员工入职两个月仍未签书面劳动合同，公司面临什么法律后果？",
        "三年期劳动合同最长可以约定多长试用期，依据是什么？",
        "法定节假日安排加班，加班工资按什么标准支付？",
        "员工严重违反规章制度，公司能否立即解除劳动合同，需要什么程序？",
        "协商一致解除劳动合同，经济补偿如何计算？",
        "用人单位未依法缴纳社保，劳动者可以采取哪些救济途径？",
        "普通民事权利的诉讼时效是多久，从何时起算？",
        "有限责任公司股东对外转让股权，其他股东有什么权利？",
        "虚开增值税专用发票会承担什么法律责任？",
        "建设项目未依法进行环境影响评价即开工，会有什么后果？",
    ],
    "finance": [
        "某批镍铁到岸价 1200 美元/吨，汇率 7.2，关税 3%，增值税 13%，完税后总成本是多少？",
        "含镍 1.8% 的红土镍矿 100 吨，按镍回收率 90%，可产出含镍 10% 的镍铁多少吨？",
        "设备原值 1200 万元，残值率 5%，折旧年限 10 年，直线法年折旧额多少？",
        "借款 1000 万元，年利率 6%，复利计 2 年，到期应付利息多少？",
        "成本 800 元，要保证 20% 毛利率，售价应定为多少？",
        "价格先涨 20% 再跌 20%，最终相对原价变化多少？",
        "两批镍矿 100 吨含镍 1.5%、200 吨含镍 2.1%，混合后平均含镍率多少？",
        "出口 3000 吨不锈钢，FOB 价 2400 美元/吨，退税率 13%，汇率 7.2，退税多少万元？",
        "月产 5000 吨镍铁，单位电耗 4000 kWh/吨，电价 0.55 元/kWh，月电费多少万元？",
        "合同金额 500 万美元，签约汇率 7.10，结算 7.25，汇兑损益多少人民币？",
    ],
}

SYSTEM = (
    "你是一位严谨的合规与财务分析专家，服务对象是中资企业在印尼的冶炼项目。\n"
    "回答要求：\n"
    "1. 必须**分步推导**，用「① ② ③」或「第一步/第二步」编号\n"
    "2. 每一步要**点明依据**（法规名称+条号，或计算式）\n"
    "3. 如果信息不足以下结论，明确说明**缺什么**，不要编造\n"
    "4. 最后必须有一句明确的**结论**，以「结论：」开头\n"
    "5. 全文用中文，300–1200 字"
)

USER_TPLS = [
    "请分析：{q}",
    "请分步判断：{q}",
    "请给出有依据的结论：{q}",
    "把这个问题一步步推导清楚：{q}",
]

REASON_MARKS = ["①", "②", "③", "首先", "其次", "然后", "因此", "所以",
                "依据", "根据", "第一", "第二", "结论", "综上", "条件"]
BAD_TAIL = re.compile(r"(抱歉|无法回答|作为一个AI|我不能)")


def simhash(text: str) -> int:
    t = re.sub(r"\s+", "", text or "")
    feats = [hash(t[i:i + 4]) & 0xFFFFFFFFFFFFFFFF for i in range(max(len(t) - 3, 1))] or [0]
    v = [0] * 64
    for f in feats:
        for b in range(64):
            v[b] += 1 if (f >> b) & 1 else -1
    h = 0
    for b in range(64):
        if v[b] > 0:
            h |= 1 << b
    return h


def ham(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def call(api_key: str, prompt: str, model: str, retries: int = 3) -> str:
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": 1800,
        "stream": False,
    }).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                API, data=body,
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503):
                time.sleep(2 ** attempt * 2)
                continue
            return f"__ERR__HTTP{exc.code}"
        except Exception as exc:
            if attempt == retries - 1:
                return f"__ERR__{type(exc).__name__}"
            time.sleep(2 ** attempt)
    return "__ERR__retry"


def quality_ok(ans: str) -> tuple[bool, str]:
    if not ans or ans.startswith("__ERR__"):
        return False, "API失败"
    if BAD_TAIL.search(ans[:200]):
        return False, "拒答"
    n = len(ans)
    if n < 300:
        return False, f"过短({n})"
    if n > 2200:
        return False, f"过长({n})"
    marks = sum(1 for m in REASON_MARKS if m in ans)
    if marks < 3:
        return False, f"推理标记不足({marks})"
    if "结论" not in ans[-400:]:
        return False, "无结论句"
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="目标条数")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()

    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("DS_API_KEY")
    if not key:
        print("❌ 缺环境变量 DEEPSEEK_API_KEY")
        return 2

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    #: 断点续跑
    done = 0
    hashes: list[int] = []
    if out.is_file():
        for line in out.open(encoding="utf-8"):
            if line.strip():
                done += 1
                try:
                    hashes.append(simhash(json.loads(line)["answer"]))
                except Exception:
                    pass
        print(f"已有 {done:,} 条，继续生成到 {a.n:,}")

    rng = random.Random(a.seed)
    tasks = []
    for _ in range(a.n - done):
        cat = rng.choice(list(SEEDS))
        seed = rng.choice(SEEDS[cat])
        prompt = rng.choice(USER_TPLS).format(q=seed)
        #: 加一点扰动，避免同一 seed 生成完全相同的题
        if rng.random() < 0.3:
            prompt += f"（场景：{rng.choice(['印尼镍铁项目', '不锈钢冷轧厂', '跨境采购', '境外子公司'])}）"
        tasks.append((cat, prompt))

    stats = {"ok": 0, "rej": 0, "dup": 0}
    t0 = time.time()
    with out.open("a", encoding="utf-8") as fh, \
         cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(call, key, p, a.model): (c, p) for c, p in tasks}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            cat, prompt = futs[fut]
            ans = fut.result()
            ok, why = quality_ok(ans)
            if not ok:
                stats["rej"] += 1
                continue
            h = simhash(ans)
            if any(ham(h, x) <= 3 for x in hashes[-5000:]):
                stats["dup"] += 1
                continue
            hashes.append(h)
            fh.write(json.dumps({"prompt": prompt, "answer": ans,
                                 "tag": f"cot_zh_{cat}", "src": "deepseek"},
                                ensure_ascii=False) + "\n")
            fh.flush()
            stats["ok"] += 1
            if i % 50 == 0:
                el = time.time() - t0
                rate = i / max(el, 1) * 60
                print(f"  {i}/{len(tasks)} · 收 {stats['ok']} · "
                      f"拒 {stats['rej']} · 重 {stats['dup']} · "
                      f"{rate:.1f} 条/分钟", flush=True)

    print(f"\n完成：新增 {stats['ok']:,} 条（拒绝 {stats['rej']}，重复 {stats['dup']}）")
    print(f"→ {out}（{out.stat().st_size/1e6:.1f} MB）")
    tot = done + stats["ok"]
    print(f"合计 {tot:,} 条")
    #: 粗估 token（中文约 1 字 1 token）
    #: ⚠️ 原先把总和除以 500（固定值），但文件可能只有 20 条 → 报「平均 40 字」。
    #: 必须除以**实际读取的条数**。
    import itertools
    _lens = [len(json.loads(l)["answer"])
             for l in itertools.islice(out.open(encoding="utf-8"), 500)]
    if _lens:
        avg = sum(_lens) // len(_lens)
        print(f"平均答案约 {avg} 字（样本 {len(_lens)} 条）"
              f" → 约 {tot * avg / 1e6:.1f}M token")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
