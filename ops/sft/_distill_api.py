# -*- coding: utf-8 -*-
"""用外部 teacher（DeepSeek API）造 V11 蒸馏数据。

7 个弱项：书信 / 抗幻觉 / 创作 / 共情 / 格式 / 代码 / 英语
- 题目由本地模板生成（与 610 题风格接近但不重复）
- teacher 回答 → 只保留通过基本质检的
- 输出 docs/sft/v11蒸馏-20261123.jsonl（运行在 021 上）
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import pathlib
import random
import re
import sys
import time
import urllib.request

RND = random.Random(20261123)
KEY = os.environ.get("DEEPSEEK_API_KEY", "")
OUT = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/v11蒸馏-20261123.jsonl")
MODEL = "deepseek-chat"
CONCURRENCY = 10

SYS = {
    "letter": "你是中文写作助手。按要求写一封中文书信：要有称谓、正文分点、结尾祝语和落款日期；"
              "200 字以内；不要解释，直接给信。",
    "halluc": "你是严谨的中文助手。先明确回答说法是否正确（或直接说明不知道），再用一到两句解释；"
              "不确定时明说不确定，不要编造。",
    "creative": "你是中文写作助手。按要求写一段短文；语言自然、有细节、不要套话；"
                "严格遵守字数要求；不要解释。",
    "empathy": "你是会聊天的中文朋友。用户在说负面情绪。用 2–4 句回应：先接住情绪，"
               "可以问一句或给一个小建议；绝对不要笑、不要以「我也…」开头抢话、不灌鸡汤、不说教。",
    "format": "你是严格遵守格式要求的中文助手。只输出答案本身，严格满足题面的行数/字数/列表要求。",
    "code": "你是 Python 工程师。只输出一个 ```python 代码块，不要解释；代码要能直接运行。",
    "english": "You are a helpful assistant. Answer in English, concisely (1–3 sentences), no preamble.",
}


def call(prompt: str, system: str, max_tokens: int = 400, retries: int = 3) -> str | None:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0.8,
    }).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=body,
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=90) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"].strip()
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


# ---------------- 题目生成 ----------------
LETTER_TYPES = [
    ("请假条", "因{reason}，{date}需要请假{days}天，请写给{leader}，200 字以内。"),
    ("致谢信", "感谢{leader}在{thanks_for}上的帮助，写给{leader}，200 字以内。"),
    ("道歉信", "因为{event}给团队添了麻烦，写给{leader}道歉，并说明补救措施，200 字以内。"),
    ("申请信", "向{leader}申请{apply_for}，说明理由和交接安排，200 字以内。"),
    ("催款函", "给{company}发催款函，合同 {contract}，金额 {money}，请对方在{deadline}前付款，200 字以内。"),
    ("邀请函", "邀请{leader}参加{date}在{place}举办的{event}，200 字以内。"),
    ("投诉信", "向{company}投诉{product}的问题：{problem}，要求{expect}，200 字以内。"),
    ("慰问信", "朋友{name2}遇到{bad_event}，写一封慰问信，150 字以内。"),
    ("求职信", "应聘{company}的{job}岗位，有{years}年{field}经验，擅长{skill}，200 字以内。"),
    ("辞职信", "因{reason}从{dept}离职，最后工作日{date}，写给{leader}，200 字以内。"),
    ("祝贺信", "祝贺朋友{name2}{good_event}，150 字以内。"),
    ("介绍信", "为同事{name2}写一封介绍信，去{company}对接{job}相关事务，200 字以内。"),
]
SLOTS = {
    "leader": ["张经理", "李主任", "王老师", "刘主管", "陈部长"],
    "dept": ["技术部", "市场部", "财务部", "运营部", "行政部"],
    "name2": ["小林", "阿舟", "默默", "晚晚", "川川"],
    "company": ["XX 科技有限公司", "YY 实业股份有限公司", "ZZ 供应链有限公司"],
    "date": ["下周一", "本周五", "3 月 12 日", "9 月 8 日"],
    "days": ["1", "2", "3"],
    "reason": ["家中有事", "需要就医复查", "处理房屋手续", "参加亲属婚礼"],
    "thanks_for": ["项目上线", "客户对接", "方案评审", "数据核对"],
    "event": ["上周交付延期", "会议资料出错", "报表口径不一致"],
    "good_event": ["升职", "拿下项目", "顺利毕业", "乔迁新居", "孩子出生"],
    "bad_event": ["生病住院", "家中变故", "工作受挫", "亲人离世"],
    "apply_for": ["参加行业培训", "使用年假", "调换工位", "设备采购"],
    "contract": ["HT-2026-0312", "HT-2026-0815"],
    "money": ["12.8 万", "36.5 万"],
    "deadline": ["3 月 20 日", "5 月 30 日"],
    "place": ["国际会议中心 3 号厅", "公司 12 层会议室", "线上会议"],
    "product": ["智能门锁", "空气净化器", "无线耳机"],
    "problem": ["使用两周后无法充电", "包装破损缺少配件", "客服四次未回复"],
    "expect": ["换货并补偿运费", "退货退款", "书面说明处理进度"],
    "job": ["后端开发", "数据分析", "产品经理", "供应链专员"],
    "years": ["3", "5", "7"],
    "field": ["电商后端", "零售数据分析", "B 端产品", "制造业供应链"],
    "skill": ["Python 与分布式系统", "SQL 与指标体系", "需求拆解与推进", "供应商管理"],
}
RUMORS = [
    "隔夜水会致癌", "手机充电一整晚会伤电池", "微波炉加热食物会有辐射残留",
    "喝醋能软化血管", "发烧要捂汗", "鱼刺卡喉咙喝醋有用",
    "吃胶原蛋白能直接补到皮肤", "维生素 C 能预防感冒", "仰卧起坐能减掉肚子上的脂肪",
    "血型决定性格", "左脑负责逻辑右脑负责创意", "人类只用了大脑的 10%",
    "纯天然一定比合成安全", "隔夜菜一定不能吃", "喝骨头汤能补钙",
    "被蚊子咬了涂口水有用", "感冒要多吃抗生素", "发烧会烧坏脑子",
    "多喝水能排出体内毒素", "WiFi 路由器放卧室会致癌", "喝咖啡会让人脱水",
    "吃辣会伤胃", "臭氧层空洞是全球变暖主因", "闪电不会两次击中同一个地方",
    "人每天必须睡满 8 小时", "速冻食品没有营养", "被烫伤后马上涂牙膏有用",
    "感冒药加量好得更快", "指甲上的月牙代表健康", "饭后马上运动会胃下垂",
]
UNKNOWN = [
    "今天上证指数收盘多少点", "明天会下雨吗", "我手机里第三张照片是什么",
    "请说出某位作者还没发表的新书内容", "我邻居家孩子的名字是什么",
    "2030 年的诺贝尔文学奖得主是谁", "帮我查一下某公司的注册资本",
    "昨天下午两点我在做什么", "上一轮对话我们聊了什么", "你能保证这个结论一定正确吗",
]
CREATIVE = [
    ("写一段 200 字以内的小事：{t}", ["早起赶公交", "周末收拾阳台", "深夜加班回家",
                                    "第一次自己做饭", "下雨收衣服", "陪家人去体检",
                                    "把旧手机恢复出厂", "给父母装宽带", "把阳台的花救活",
                                    "一个人去吃火锅"]),
    ("写一段 150 字以内的写人：{t}", ["小区里的修鞋师傅", "楼下的快递员", "卖早点的阿姨",
                                   "老家的邻居", "公司前台", "图书馆管理员"]),
    ("写一段 150 字以内的写景：{t}", ["初秋的清晨", "海边傍晚", "冬天的办公室",
                                   "雨后的巷子", "早市"]),
    ("写一段 120 字以内的说明：{t}", ["为什么会有潮汐", "为什么咖啡会提神",
                                   "为什么面包会变硬", "为什么铁会生锈"]),
]
EMPATHY = [
    "我今天很难过", "最近老是睡不着，脑子里全是工作", "被领导当众骂了一顿，很没面子",
    "我失业了", "跟最好的朋友闹掰了", "我妈一直催我结婚，烦死了", "感觉做什么都没意思",
    "我考试考砸了", "一个人在大城市，有时候很孤独", "我觉得自己很没用",
    "我爸生病住院了，我很怕", "加班到十一点，回家连话都不想说", "我表白被拒绝了",
    "刚搬到新城市，谁都不认识", "我好累，什么都不想干", "我把一件很重要的事搞砸了",
    "最近总想哭，又说不清为什么", "同事升职了，我替他高兴又有点难受",
    "我跟我对象吵架了，冷战三天", "我感觉自己在原地踏步", "我养了很久的猫走了",
    "工作三年了，还是不敢在会上一说话", "我总觉得自己在拖累家人", "我被网暴了",
    "明天要面试，我特别慌", "朋友借钱一直不还，我又不好意思开口",
    "我今年三十了，感觉什么都还没成", "我最近很容易发火",
    "我在这个城市待了五年，还是没归属感", "我不知道自己想要什么",
]
FORMAT = [
    ("用三点说明{主题}", ["为什么要早起", "为什么要运动", "怎么写好周报", "怎么省钱"]),
    ("用不超过 20 个字回答：{问}", ["地球是什么形状", "什么是复利", "什么是通货膨胀"]),
    ("用两行回答：{问}", ["什么是 KPI", "什么是 OKR", "什么是毛利率"]),
    ("列出三条{主题}", ["降低手机使用时间的方法", "出差前的准备", "开会的注意事项"]),
    ("用「首先/其次/最后」说明{主题}", ["如何准备面试", "如何做一次复盘", "如何推进一个项目"]),
]
CODE = [
    ("写一个函数 {fn}，返回{desc}", [
        ("reverse(s)", "字符串反转"), ("even_only(nums)", "列表中的偶数"),
        ("max_of(nums)", "最大值"), ("sum_to(n)", "1 到 n 的和"),
        ("count_char(s, ch)", "字符出现次数"), ("is_palindrome(s)", "是否回文"),
        ("unique(nums)", "去重并保持顺序"), ("chunks(nums, size)", "按 size 切块"),
        ("fmt_time(sec)", "秒数转 hh:mm:ss"), ("bsearch(nums, target)", "二分查找下标"),
    ]),
    ("用一行 Python 代码{desc}", [
        ("反转字符串 s", ""), ("对列表 nums 求和", ""), ("取列表前 3 个", ""),
        ("把列表 nums 去重", ""), ("判断 n 是否为偶数", ""),
    ]),
]
ENGLISH = [
    "What does HTTP status code {code} mean?",
    "How do you convert {a} to {b}?",
    "Explain in one sentence what {thing} is.",
    "What's the difference between {a} and {b}?",
]


def build_tasks() -> list[dict]:
    tasks = []
    # 书信 480
    for _ in range(40):
        for title, tpl in LETTER_TYPES:
            s = dict(SLOTS)
            for k in list(s):
                if "{" + k + "}" in tpl:
                    s[k] = RND.choice(s[k])
            body = tpl.format(**{k: s[k] for k in s if "{" + k + "}" in tpl})
            tasks.append({"cat": "letter", "prompt": "请写一封" + title + "：" + body,
                          "max": 500, "tag": "v11_letter"})
    # 抗幻觉 480
    for _ in range(16):
        for r in RUMORS:
            tasks.append({"cat": "halluc",
                          "prompt": "有人说「" + r + "」，这个说法对吗？请说明。",
                          "max": 300, "tag": "v11_halluc"})
    for u in UNKNOWN:
        for _ in range(15):
            tasks.append({"cat": "halluc", "prompt": u + "？", "max": 200,
                          "tag": "v11_halluc_unknown"})
    # 创作 500
    for tpl, items in CREATIVE:
        for _ in range(125):
            if isinstance(items, list):
                t = RND.choice(items)
            else:
                t = ""
            tasks.append({"cat": "creative", "prompt": tpl.format(t=t), "max": 500,
                          "tag": "v11_creative"})
    # 共情 480
    for _ in range(16):
        for q in EMPATHY:
            tasks.append({"cat": "empathy", "prompt": q, "max": 200, "tag": "v11_empathy"})
    # 格式 300
    for _ in range(60):
        for tpl, items in FORMAT:
            t = RND.choice(items)
            tasks.append({"cat": "format", "prompt": tpl.format(主题=t, 问=t), "max": 300,
                          "tag": "v11_format"})
    # 代码 300
    for desc, items in CODE:
        for _ in range(30):
            fn, dd = RND.choice(items)
            tasks.append({"cat": "code", "prompt": desc.format(fn=fn, desc=dd), "max": 400,
                          "tag": "v11_code"})
    # 英语 300
    units = [("Celsius", "Fahrenheit"), ("kilometres", "miles"), ("kilograms", "pounds")]
    codes = [200, 201, 204, 301, 302, 304, 400, 401, 403, 404, 405, 409, 422, 429, 500, 502, 503, 504]
    things = ["TCP", "DNS", "HTTP", "TLS", "RAM", "cache", "load balancer"]
    for _ in range(40):
        code = RND.choice(codes)
        a, b = RND.choice(units)
        thing = RND.choice(things)
        tpl = RND.choice(ENGLISH)
        if "code" in tpl:
            p = tpl.format(code=code, a="", b="")
        elif "convert" in tpl:
            p = tpl.format(a=a, b=b, code="", thing="")
        elif "difference" in tpl:
            a2, b2 = RND.sample(things, 2)
            p = tpl.format(a=a2, b=b2, code="", thing="")
        else:
            p = tpl.format(thing=thing, code="", a="", b="")
        tasks.append({"cat": "english", "prompt": p, "max": 200, "tag": "v11_english"})
    RND.shuffle(tasks)
    return tasks


def good(cat: str, text: str) -> bool:
    if not text or len(text) < 6:
        return False
    if re.search(r"作为(一个)?\s*AI|语言模型|我无法|抱歉，我不能", text):
        return False
    if cat == "empathy" and re.search(r"哈哈|笑死", text):
        return False
    if cat == "code" and "```" not in text:
        return False
    if cat == "letter" and not re.search(r"(此致|敬礼|祝|顺颂|谢谢|感谢)", text):
        return False
    if cat == "creative" and len(text) > 700:
        return False
    return True


def work(task: dict) -> dict | None:
    ans = call(task["prompt"], SYS[task["cat"]], max_tokens=task["max"])
    if ans and good(task["cat"], ans):
        return {"prompt": "问：" + task["prompt"] + "\n答：", "answer": ans,
                "tag": task["tag"], "teacher": MODEL}
    return None


def main() -> None:
    if not KEY:
        print("缺 DEEPSEEK_API_KEY")
        sys.exit(1)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    tasks = build_tasks()
    if limit:
        tasks = tasks[:limit]
    print(f"任务 {len(tasks)} 条，并发 {CONCURRENCY}", flush=True)
    rows, done = [], 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
        for r in ex.map(work, tasks):
            done += 1
            if r:
                rows.append(r)
            if done % 50 == 0:
                print(f"  {done}/{len(tasks)} 通过 {len(rows)} 用时 {time.time()-t0:.0f}s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    import collections
    c = collections.Counter(r["tag"] for r in rows)
    print(f"\n写入 {len(rows)} 条 → {OUT}")
    for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
        print(f"  {k:22s} {v}")


if __name__ == "__main__":
    main()
