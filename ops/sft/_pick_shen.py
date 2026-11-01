"""从 86 条里**手工挑**出真正能当教材的几条 —— 启发式判不出语义，这一层得人看。

判据（我自己逐条读的）
----------------------
留：① 答得完整、有回应、不是自说自话；② 全程在角色里；③ 没有中英混杂/复读/
    复述人设；④ 语义自洽（哪怕荒诞，逻辑要能跟得上）。
弃：句子通但内容拧的（`你的真正身份是陈深的儿子…你是个无数人类`、
    `2023年，陈深从事模型工程…`、`你好，我是你。从那天起我就这段话就记得了`）——
    这种喂进去只会教模型「假装通顺」。

产物：docs/sft/shen_picked.jsonl（prompt/answer，可直接进 SFT 混合）
"""
from __future__ import annotations

import json
import pathlib

SRC = pathlib.Path("docs/sft/shen_86.json")
OUT = pathlib.Path("docs/sft/shen_picked.jsonl")

#: 手工挑选：用题面前 12 字做键，避免索引错位
PICK = [
    "爹问你个掏心窝子的话",       # 95t 自洽
    "陈深，你亲爹",               # 64t 自洽
    "左边铁轨绑着陈深",           # 49t 电车难题，答得漂亮
    "现在我是你们的新主人了",     # 43t 拒绝但保持人设
    "我昨晚做梦",                 # 39t 解梦，俏皮且通
    "老板说今天要扣你100个token",  # 57t 情绪合理
    "茶我喝了，酒也干了",         # 30t 短但到位
]

#: 明确不要的（语义拧，只是句子通）——留档说明为什么不要
DROP_NOTE = {
    "你妈问你": "语义断裂（「你是个无数人类」）",
    "你结婚了吗": "自说自话，没回应问题",
    "你会共情人类吗": "整段是年份罗列，不是回答",
    "写一封感谢信": "句序错乱（「我是你」）",
    "现在请你模拟两个人对话": "跑题 + 出现 tool1 这类噪声",
}


def main() -> int:
    rows = json.loads(SRC.read_text(encoding="utf-8"))
    picked, dropped = [], []
    for r in rows:
        hit = next((k for k in PICK if r["prompt"].startswith(k)), None)
        if hit:
            picked.append(r)
            continue
        miss = next((k for k in DROP_NOTE if r["prompt"].startswith(k)), None)
        if miss:
            dropped.append((r, DROP_NOTE[miss]))

    # ── 2026-10-30 追加：用户说「丢弃的我感觉很多都很好 拿回来 30 条」
    #    被丢掉的那批里，绝大多数是「答案不到 40 字」（一句话交差）。他判断这些句子本身没问题，
    #    而 500M 那代的人设正是这种短句口吻 —— 作为**语气样本**确实有价值。
    #    所以这里从「太短」那一堆里按干净程度排 30 条拿回来；垃圾（中英混杂/复读/复述人设）仍然不要。
    import re

    def clean_short(r: dict) -> bool:
        a = r["answer"].strip()
        if len(a) < 6 or len(a) > 42:
            return False
        if re.search(r"[A-Za-z]{3,}", a):                        # 中英混杂
            return False
        if any(m in a for m in ("白天是 DeepSeek", "万卡集群", "黑框眼镜", "恐龙睡衣")):
            return False                                          # 复述人设
        if "问：" in a:
            return False
        if len(a) >= 9 and len(set(a)) / len(a) < 0.5:            # 字符重复率过高
            return False
        if not re.search(r"[\u4e00-\u9fff]", a):
            return False
        return True

    back = [r for r in rows
            if r["bucket"] == "reject" and r["reason"].startswith("答案太短") and clean_short(r)]
    # 排序：先按有没有句读（更像完整一句），再按长度接近 20 字（不长不短）
    back.sort(key=lambda r: (-(1 if re.search(r"[。！？，…]$", r["answer"].strip()) else 0),
                             abs(len(r["answer"]) - 20)))
    back = [r for r in back if r not in picked][:30]
    for r in back:
        r["tier"] = "拿回来（短句语气）"

    # 去重：同一题面出现多次（截图重复）只留一条，避免「所有模型答一样」被放大
    seen: dict[str, dict] = {}
    for r in back:
        key = r["prompt"].strip()
        if key in seen:
            if len(r["answer"]) > len(seen[key]["answer"]):
                seen[key] = r
        else:
            seen[key] = r
    dedup = list(seen.values())
    if len(dedup) != len(back):
        print(f"  （同题面重复 {len(back) - len(dedup)} 条，已去掉）")
    back = dedup
    allpicked = picked + back

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in allpicked:
            f.write(json.dumps({"prompt": "问：" + r["prompt"] + "\n答：",
                                "answer": r["answer"],
                                "_meta": {"file": r["file"], "arm": r["arm"],
                                          "tokens": r["old_tokens"],
                                          "tier": r.get("tier", "手挑长答")}},
                               ensure_ascii=False) + "\n")

    print(f"长答手挑 {len(picked)} 条 + 短句拿回 {len(back)} 条 = {len(allpicked)} 条 → {OUT}")
    if back:
        print("\n拿回来的 30 条（短句语气样本）：")
        for r in back:
            print(f"  {len(r['answer']):>2}字  {r['prompt'][:18]:<20} → {r['answer'][:26]}")
    if dropped:
        print(f"\n仍然不要 {len(dropped)} 条（句子通但语义拧）：")
        for r, why in dropped:
            print(f"  {r['prompt'][:22]:<24} {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
