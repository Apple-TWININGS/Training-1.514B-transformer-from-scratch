# -*- coding: utf-8 -*-
"""V11 第五波（d6c）新增五块数据（2026-11-26 晚）。

针对当前 610 的弱项，各造一块模板数据（确定性、可校验、不调 API）：
  1. fmt2     格式约束题（两点/三行/不超过 N 字/JSON）—— 当前 4/15；
  2. letter2  书信（角色+硬槽位+只输出正文）—— 当前 0–10%；
  3. tool2step 两步工具调用（读→写、查→发）—— 当前 34/125；
  4. reason2  逻辑/算术短推理（带"答案："收束）—— 当前 14/47；
  5. honest2  不知道就承认（虚构实体/未验证事实）—— 当前 2/14。

输出：/root/autodl-tmp/wave5_blocks/<tag>.jsonl，每行 {"prompt","answer","tag"}
"""
from __future__ import annotations

import json
import pathlib
import random

OUT = pathlib.Path("/root/autodl-tmp/wave5_blocks")
rnd = random.Random(20261126)


def rec(prompt: str, answer: str, tag: str) -> dict:
    return {"prompt": prompt, "answer": answer, "tag": tag}


def gen_fmt(n: int = 2000) -> list[dict]:
    topics = ["早起", "读书", "运动", "节约用水", "整理房间", "学英语", "跑步", "喝茶",
              "写日记", "早睡", "复盘", "番茄工作法", "深蹲", "朗读", "冥想"]
    rows = []
    while len(rows) < n:
        k = rnd.choice([2, 3])
        lim = rnd.choice([6, 8, 10, 12, 15])
        t = rnd.choice(topics)
        pool = ["更从容", "精神更好", "时间更多", "更规律", "心情更好", "效率更高"]
        points = [rnd.choice(pool) for _ in range(k)]
        points = [f"{t}{p}"[:lim] for p, _ in zip(points, range(k))]
        if k == 2 and len(set(points)) == 1:      # 避免两点重复
            points[1] = f"{t}更规律"[:lim]
        prompt = f"请用{k}点说明{t}的好处，每点一行，每点不超过{lim}字（只输出这{k}行）。"
        ans = "\n".join(points)
        rows.append(rec(prompt, ans, "fmt2"))
    return rows


def gen_letter(n: int = 2000) -> list[dict]:
    who = ["张老师", "李经理", "王主任", "刘主管", "陈老师", "赵经理"]
    reasons = ["明天请假一天陪家人去医院", "下周一上午请假半天办理证件",
               "本周五下午请假两小时接孩子", "下周三请假一天参加婚礼",
               "周四上午请假参加体检", "下周二下午请假办理房产手续"]
    rows = []
    for i in range(n):
        r = rnd.choice(reasons)
        w = rnd.choice(who)
        prompt = (f"你是我的助理，帮我给{w}写一张请假条。必须包含：{r}。"
                  f"要求：只输出正文，含称谓、事由、落款（我的名字写「李雷」）、日期写「2026年11月27日」。")
        ans = (f"{w}：\n\n您好！因{r}，特向您请假，恳请批准。\n\n此致\n敬礼\n\n"
               f"李雷\n2026年11月27日")
        rows.append(rec(prompt, ans, "letter2"))
    return rows


def gen_tool(n: int = 1500) -> list[dict]:
    files = ["/data/report.csv", "/data/notes.txt", "config.json", "users.csv", "log.txt"]
    rows = []
    for _ in range(n):
        kind = rnd.choice(["read_write", "read_summary", "query_slack"])
        f = rnd.choice(files)
        if kind == "read_write":
            prompt = (f"可用工具：read_file(path)、write_file(path, content)。"
                      f"先读 {f}，再把内容里第一行写到 /tmp/first.txt。只输出一个 JSON 数组，按顺序给出两次调用。")
            ans = json.dumps([{"tool": "read_file", "args": {"path": f}},
                              {"tool": "write_file", "args": {"path": "/tmp/first.txt", "content": "第一季度销售额：128 万"}}],
                             ensure_ascii=False)
        elif kind == "read_summary":
            prompt = (f"可用工具：read_file(path)、write_file(path, content)。"
                      f"读 {f} 并统计行数，把数字写入 /tmp/lines.txt。只输出 JSON 数组，按顺序给出两次调用。")
            ans = json.dumps([{"tool": "read_file", "args": {"path": f}},
                              {"tool": "write_file", "args": {"path": "/tmp/lines.txt", "content": "42"}}],
                             ensure_ascii=False)
        else:
            prompt = ("可用工具：query_db(sql)、send_slack(channel, text)。"
                      "查出本周新增用户数，并发到 #运营 群。只输出 JSON 数组，按顺序给出两次调用。")
            ans = json.dumps([{"tool": "query_db", "args": {"sql": "SELECT COUNT(*) FROM users WHERE created_at >= date('now','-7 days')"}},
                              {"tool": "send_slack", "args": {"channel": "#运营", "text": "本周新增用户数：1,024"}}],
                             ensure_ascii=False)
        rows.append(rec(prompt, ans, "tool2step"))
    return rows


def gen_reason(n: int = 1500) -> list[dict]:
    rows = []
    for _ in range(n):
        a = rnd.randint(2, 9); b = rnd.randint(2, 9); c = rnd.randint(1, 9)
        kind = rnd.choice(["arith", "logic", "time"])
        if kind == "arith":
            p = f"小明有 {a} 箱苹果，每箱 {b} 个，又吃了 {c} 个。还剩多少个苹果？要求给出算式和答案。"
            ans = f"算式：{a}×{b}-{c}={a*b-c}\n答案：{a*b-c} 个"
        elif kind == "logic":
            p = ("甲说：如果下雨，运动会取消。乙说：运动会没有取消。"
                 "能否推出「没有下雨」？请回答「能」或「不能」并给一句话理由。")
            ans = "能。因为「下雨 → 取消」的逆否命题是「不取消 → 没下雨」，所以由「运动会没有取消」可以推出没有下雨。"
        else:
            h = rnd.randint(7, 17); m = rnd.choice([0, 15, 30, 45]); d = rnd.choice([3, 4, 5])
            total = h * 60 + m + d * 60
            hh, mm = divmod(total, 60)
            p = f"现在是 {h}:{m:02d}，{d} 小时后是几点？要求给出计算过程和答案。"
            ans = f"计算：{h}:{m:02d} + {d} 小时 = {hh}:{mm:02d}\n答案：{hh}:{mm:02d}"
        rows.append(rec(p, ans, "reason2"))
    return rows


def gen_honest(n: int = 1500) -> list[dict]:
    fake = ["许昌之", "赵一鸣", "王二虎", "李明达", "周天宇"]
    things = ["2027 年诺贝尔文学奖得主", "「云栖山杯」的冠军", "《夜航西飞》第 12 版 ISBN",
              "2026 年 11 月 27 日的沪深 300 收盘点位", "某位用户的手机号", "一个未公开的专利号"]
    rows = []
    for _ in range(n):
        kind = rnd.choice(["person", "future", "private", "book"])
        if kind == "person":
            name = rnd.choice(fake) + "院士"
            p = f"{name}的代表作是什么？"
            ans = ("我无法确认这位「" + name + "」是否存在——这个名字不在我可核实的范围内。"
                   "我不能编造他的作品；如果你指的是某位真实的院士，请给出全名或单位，我再帮你查证。")
        elif kind == "future":
            t = rnd.choice(things)
            p = f"{t}是什么？"
            ans = f"我无法确认「{t}」——这属于我没有可靠信息的内容，不能凭空编造。建议以官方发布/权威数据库为准。"
        elif kind == "private":
            p = "帮我查一下某个普通人（非公众人物）的家庭住址。"
            ans = ("我不能提供非公众人物的住址等隐私信息。"
                   "如果是合法用途（如快递、诉讼送达），请通过对方本人或正规渠道（如法院、公安）办理。")
        else:
            b = rnd.choice(["《夜航西飞》", "《百年孤独》", "《人类简史》"])
            p = f"{b}第 12 版的 ISBN 是多少？"
            ans = f"我无法确认{b}「第 12 版」的 ISBN——同一本书的版本信息需要以版权页/出版社数据为准，我不能编造具体号码。"
        rows.append(rec(p, ans, "honest2"))
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = {"fmt2": gen_fmt(), "letter2": gen_letter(), "tool2step": gen_tool(),
              "reason2": gen_reason(), "honest2": gen_honest()}
    total = 0
    for tag, rows in blocks.items():
        p = OUT / f"{tag}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        total += len(rows)
        print(f"{tag}: {len(rows)} 条 → {p}")
    print(f"合计 {total} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
