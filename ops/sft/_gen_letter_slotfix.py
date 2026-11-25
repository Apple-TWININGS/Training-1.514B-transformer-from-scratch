# -*- coding: utf-8 -*-
"""书信数据修补：**角色说清 + 槽位必须来自题面**（2026-11-25 诊断后）。

诊断（`docs/sft/书信诊断-20261125.md`）：
  1. 模型把「帮我写个请假条」当聊天回（"好的，我明天就走"）——角色没说清；
  2. 题面「下周一 9–12 点」→ 输出「下午 15:00–16:30」——**槽位被模板值替换**；
  3. 所有信都写成「尊敬的 X 经理…市场部 刘畅」——背模板，没按槽位生成。

治法（本脚本）：
  · prompt 重写成「你是助理，帮用户起草…/只输出正文/必须包含以下信息：<槽位>」；
  · 对每条候选做**槽位校验**：题面里的数字、日期词、关键名词必须原样出现在答案里；
    做不到的样本直接丢弃（用户原话：留一个和题面无关的「张经理」比没有更糟）；
  · 产出 `docs/sft/V11-letter-slotfix-20261126.jsonl`（tag=letter_slotfix）。

用法：
  python ops/sft/_gen_letter_slotfix.py
"""
from __future__ import annotations

import json
import pathlib
import re

SRC = pathlib.Path("docs/sft/V11数据集-20261126-delivery.jsonl")
OUT = pathlib.Path("docs/sft/V11-letter-slotfix-20261126.jsonl")

#: 从「事由」里抽硬槽位：数字、日期/星期/月份词、时间词
NUM = re.compile(r"\d+(?:\.\d+)?")
TIME_WORDS = ["明天", "后天", "昨天", "今天", "下周一", "下周二", "下周三", "下周四", "下周五",
              "本周五", "本周六", "本周日", "周一", "周二", "周三", "周四", "周五", "周六", "周日",
              "上午", "下午", "晚上", "早上", "中午", "半天", "一年", "三年", "四年", "五天", "三天",
              "两天", "一天", "一小时", "三月", "五月", "六月", "十一月", "十二月", "1 月", "12 月"]
#: 事由里的关键名词（宁缺毋滥：只收高置信的）
NOUNS = ["请假", "事假", "年假", "病假", "调休", "加班", "出差", "辞职", "离职", "转正", "续签",
         "回款", "逾期", "催款", "合同", "报价", "发票", "报销", "差旅", "会议", "培训", "检修",
         "停水", "停电", "施工", "验收", "交付", "面试", "入职", "招投标", "投标", "采购", "供应商",
         "客户", "领导", "部门", "主管", "老师", "医院", "住院", "复查", "婚礼", "考试", "毕业",
         "道歉", "感谢", "邀请", "合作", "发布会", "年会", "纪要", "方案", "附件"]

PARSE = re.compile(
    r"问：写(?:一)?封?([^，,。]+?)(?:给([^，,。]+?))?，?\s*事由[：:]\s*(.+?)[，,。]\s*\d+\s*字左右。?\s*答：\s*$")


def slots_of(text: str) -> list[str]:
    got: list[str] = []
    got += NUM.findall(text)
    got += [w for w in TIME_WORDS if w in text]
    got += [w for w in NOUNS if w in text]
    seen, out = set(), []
    for s in got:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def main() -> int:
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8")]
    letters = [r for r in rows if r["tag"] in ("letter", "letter_para")]
    kept, dropped = [], 0
    for r in letters:
        m = PARSE.search(r["prompt"])
        if not m:
            dropped += 1
            continue
        kind, who, why = (x.strip() for x in m.groups())
        kind_c = kind.replace("一封", "").strip()
        if kind_c.endswith(("信", "条", "函", "申请", "纪要", "通知", "邮件")):
            pass
        elif kind_c in ("道歉", "感谢", "邀请", "辞职", "推荐", "慰问", "投诉", "祝贺", "家书"):
            kind_c = kind_c if kind_c == "家书" else kind_c + "信"
        else:
            kind_c = kind_c
        ans = r["answer"]
        need = slots_of(why)
        if not need or not all(s in ans for s in need):
            dropped += 1
            continue
        if who and who not in ans and who not in ("部门", "领导", "客户", "供应商", "老师"):
            #: 收件人称谓允许省略（"尊敬的部门经理"），但具体人名必须出现
            dropped += 1
            continue
        who_txt = f"收件人：{who}。" if who else ""
        prompt = (f"你是助理，帮用户起草一封{kind_c}。{who_txt}"
                  f"要求：只输出信件正文，不要任何解释；必须包含以下信息：{'、'.join(need)}。\n"
                  f"用户说：{why}")
        kept.append({"prompt": prompt, "answer": ans, "tag": "letter_slotfix"})
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept), encoding="utf-8")
    print(f"候选 {len(letters)} → 通过槽位校验 {len(kept)} · 丢弃 {dropped}")
    for r in kept[:3]:
        print("--- 题面:", r["prompt"].replace("\n", " ")[:160])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
