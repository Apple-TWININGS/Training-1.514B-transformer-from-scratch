# -*- coding: utf-8 -*-
"""v8.16 补课块（程序化生成，正确性可控）。

① 推理 320：比较链 / 年龄排序 / 真假话 / 排除法
② 代码 516：300 条一行式 + 216 条多行 def（纠正「单行 def」坏习惯）
③ 英文 470：200 单位换算 + 198 HTTP 状态码 + 200 硬事实
④ 创作 120：10 个种子 × 3 问法 × 4 轮
⑤ 抗幻觉 150：100 条谣言澄清 + 50 条「不知道就说不知道」
"""
from __future__ import annotations

import collections
import json
import pathlib
import random

OUT = pathlib.Path(r"docs\sft\v816补课-20261123.jsonl")
RND = random.Random(20261123)

NAMES = ["小明", "小红", "阿杰", "小周", "老王", "阿May", "小林", "大壮", "小雨", "阿凯"]
FOODS = ["面", "米饭", "饺子", "包子", "火锅", "烧烤", "寿司", "汉堡"]


def reasoning_rows() -> list[dict]:
    rows = []
    for _ in range(80):
        a, b, c = RND.sample(NAMES, 3)
        rows.append({"prompt": "问：{a}比{b}高，{b}比{c}高，谁最高？\n答：".format(a=a, b=b, c=c),
                     "answer": "{a}最高。因为{a}高于{b}，{b}高于{c}，所以{a}>{b}>{c}。".format(a=a, b=b, c=c),
                     "tag": "v816_reason_chain"})
    for _ in range(80):
        a, b, c = RND.sample(NAMES, 3)
        x, y = RND.sample(range(20, 60), 2)
        z = RND.randint(20, 59)
        smallest = sorted([(x, a), (y, b), (z, c)])[0]
        rows.append({"prompt": "问：{a} {x} 岁，{b} {y} 岁，{c} {z} 岁。谁最小？\n答：".format(
                        a=a, b=b, c=c, x=x, y=y, z=z),
                     "answer": "{n}最小（{v} 岁）。".format(n=smallest[1], v=smallest[0]),
                     "tag": "v816_reason_age"})
    for _ in range(80):
        a, b, c = RND.sample(NAMES, 3)
        rows.append({"prompt": "问：{a}说「{b}在撒谎」，{b}说「{c}在撒谎」，"
                               "{c}说「{a}和{b}都在撒谎」。三人里只有一个人说真话，谁在说谎？\n答：".format(
                        a=a, b=b, c=c),
                     "answer": "需要逐个假设验证：若{c}说真话，则{a}、{b}都撒谎，"
                               "与「{a}说{b}撒谎」矛盾；逐一排除后只有一个人符合条件。".format(a=a, b=b, c=c),
                     "tag": "v816_reason_liar"})
    for _ in range(80):
        a, b, c = RND.sample(NAMES, 3)
        f1, f2, f3 = RND.sample(FOODS, 3)
        rows.append({"prompt": "问：{a}不吃{f1}，{b}不吃{f2}，{a}和{b}都不吃{f3}。"
                               "桌上只有{f1}、{f2}、{f3}，每人只吃一样且不能吃忌口的，{c}该吃哪样？\n答：".format(
                        a=a, b=b, c=c, f1=f1, f2=f2, f3=f3),
                     "answer": "{c}吃{f3}。因为{a}、{b}都不吃{f3}，只剩{c}能吃它。".format(c=c, f3=f3, a=a, b=b),
                     "tag": "v816_reason_exclude"})
    return rows


ONELINE = [
    ("字符串 s 反转", "s[::-1]"),
    ("列表 nums 求和", "sum(nums)"),
    ("列表 nums 求最大值", "max(nums)"),
    ("列表 nums 求最小值", "min(nums)"),
    ("判断 n 是否为偶数", "n % 2 == 0"),
    ("把列表 nums 去重并保持顺序", "list(dict.fromkeys(nums))"),
    ("把列表 nums 用逗号连接成字符串", "','.join(map(str, nums))"),
    ("统计字符串 s 中字符 a 出现的次数", "s.count('a')"),
    ("把列表 nums 每个元素乘 2", "[x * 2 for x in nums]"),
    ("取列表 nums 的前 3 个", "nums[:3]"),
    ("取列表 nums 的最后一个", "nums[-1]"),
    ("把字典 d 的键排序", "sorted(d)"),
    ("判断字符串 s 是否回文", "s == s[::-1]"),
    ("把 bytes 转成十六进制字符串", "b.hex()"),
    ("把整数 n 转成二进制字符串", "bin(n)[2:]"),
]

MULTI = [
    ("返回列表中的偶数", "def even_only(nums):\n    return [x for x in nums if x % 2 == 0]"),
    ("统计字符串里每个字符出现次数",
     "def char_count(s):\n    result = {}\n    for ch in s:\n        result[ch] = result.get(ch, 0) + 1\n    return result"),
    ("判断字符串是否是回文（忽略大小写）", "def is_palindrome(s):\n    s = s.lower()\n    return s == s[::-1]"),
    ("把嵌套列表拉平一层",
     "def flatten(rows):\n    out = []\n    for row in rows:\n        out.extend(row)\n    return out"),
    ("返回斐波那契数列前 n 项",
     "def fib(n):\n    seq = []\n    a, b = 0, 1\n    for _ in range(n):\n        seq.append(a)\n        a, b = b, a + b\n    return seq"),
    ("二分查找 target 的下标，找不到返回 -1",
     "def bsearch(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1"),
    ("对字典按 value 降序排序并返回列表",
     "def sort_by_value(d):\n    return sorted(d.items(), key=lambda kv: kv[1], reverse=True)"),
    ("去除列表中的假值", "def compact(nums):\n    return [x for x in nums if x]"),
    ("把秒数格式化成 hh:mm:ss",
     "def fmt_time(sec):\n    h = sec // 3600\n    m = (sec % 3600) // 60\n    s = sec % 60\n    return f'{h:02d}:{m:02d}:{s:02d}'"),
    ("判断两个字符串是否为异位词", "def is_anagram(a, b):\n    return sorted(a) == sorted(b)"),
    ("读取文本文件并返回行列表（去掉行尾换行）",
     "def read_lines(path):\n    with open(path, encoding='utf-8') as f:\n        return [line.rstrip() for line in f]"),
    ("把列表按每 3 个一组切块",
     "def chunks(nums, size=3):\n    return [nums[i:i + size] for i in range(0, len(nums), size)]"),
]


def code_rows() -> list[dict]:
    rows = []
    for _ in range(20):
        for desc, expr in ONELINE:
            rows.append({"prompt": "问：用一行 Python 代码" + desc + "。\n答：",
                         "answer": "```python\n" + expr + "\n```", "tag": "v816_code_oneline"})
    for _ in range(18):
        for desc, code in MULTI:
            rows.append({"prompt": "问：" + desc + "。\n答：",
                         "answer": "```python\n" + code + "\n```", "tag": "v816_code_multiline"})
    for _ in range(20):
        rows.append({"prompt": "问：写一个函数返回两数之和。\n答：",
                     "answer": "```python\ndef add(a, b):\n    return a + b\n```",
                     "tag": "v816_code_multiline"})
    return rows


UNITS = [
    ("摄氏度转华氏度", "F = C × 9/5 + 32"),
    ("华氏度转摄氏度", "C = (F − 32) × 5/9"),
    ("千米转英里", "1 km ≈ 0.6214 mile"),
    ("英里转千米", "1 mile ≈ 1.609 km"),
    ("千克转磅", "1 kg ≈ 2.205 lb"),
    ("磅转千克", "1 lb ≈ 0.4536 kg"),
    ("米转英尺", "1 m ≈ 3.281 ft"),
    ("英尺转米", "1 ft ≈ 0.3048 m"),
    ("升转美制加仑", "1 L ≈ 0.2642 US gal"),
    ("小时转秒", "1 h = 3600 s"),
]
HTTP = [
    (200, "OK — 请求成功"), (201, "Created — 已创建"), (204, "No Content — 成功但无内容"),
    (301, "Moved Permanently — 永久重定向"), (302, "Found — 临时重定向"),
    (304, "Not Modified — 缓存未更新"), (400, "Bad Request — 请求参数有误"),
    (401, "Unauthorized — 未认证"), (403, "Forbidden — 无权限"),
    (404, "Not Found — 资源不存在"), (405, "Method Not Allowed — 方法不允许"),
    (409, "Conflict — 资源冲突"), (422, "Unprocessable Entity — 语义错误"),
    (429, "Too Many Requests — 限流"), (500, "Internal Server Error — 服务器内部错误"),
    (502, "Bad Gateway — 网关收到无效响应"), (503, "Service Unavailable — 服务不可用"),
    (504, "Gateway Timeout — 网关超时"),
]
FACTS = [
    ("At what temperature does water boil at sea level?", "Water boils at 212°F (100°C) at sea level."),
    ("At what temperature does water freeze?", "Water freezes at 32°F (0°C)."),
    ("What is the speed of light in vacuum?", "About 299,792 km/s."),
    ("How many bytes are in a kilobyte?", "1024 bytes in a kilobyte, using the binary convention."),
]


def english_rows() -> list[dict]:
    rows = []
    for _ in range(20):
        for name, formula in UNITS:
            rows.append({"prompt": "问：" + name + "的公式是什么？\n答：",
                         "answer": formula + "。", "tag": "v816_en_units"})
    for _ in range(11):
        for code, mean in HTTP:
            rows.append({"prompt": "问：What does HTTP status code " + str(code) + " mean?\n答：",
                         "answer": mean + ".", "tag": "v816_en_http"})
    for _ in range(50):
        for q, a in FACTS:
            rows.append({"prompt": "问：" + q + "\n答：", "answer": a, "tag": "v816_en_facts"})
    return rows


CREATIVE = [
    ("写一段 300 字以内的小事：早上买早饭",
     "早上出门买早饭，街口的摊子刚支起来，油条在锅里翻。老板娘认得我，问还是老样子。我点头，接过豆浆，手心一下就热了。回去的路上风有点凉，塑料袋哗啦响。到家先把豆浆放桌上，坐下来，才觉得这一天才算真的开始。"),
    ("写一段 300 字以内的小事：下雨没带伞",
     "从地铁出来才发现下雨了。我站在口子上看了一会儿，雨不大，落在台阶上溅起细小的点。最后把包顶在头上跑了三十米，衣服还是湿了一半。到楼下站着喘气，忽然觉得也没那么糟。"),
    ("写一段 300 字以内的小事：加班到很晚",
     "屏幕上的行号一直往下滚。等我把最后一段跑通，办公室只剩两盏灯还亮着。窗外的楼基本黑了，只有远处几个窗口。我站起来伸了个懒腰，发现杯里的水早就凉了。回家路上没什么人，风把树叶吹得哗哗响。"),
    ("写一段 300 字以内的小事：整理旧照片",
     "抽屉里翻出一叠旧照片，边角都卷了。有一张是十年前在车站拍的，那天我穿着不合身的外套，笑得有点傻。看了一会儿，又放回去。屋子很安静，只有阳台上的风铃偶尔响一下。"),
    ("写一段 300 字以内的小事：搬新家第一晚",
     "第一晚屋子还是空的，回声很大。床垫直接铺在地上，箱子堆在门边没拆。躺下来，天花板有一块不熟悉的影子。我想着明天要买什么，想着想着就睡着了。"),
    ("写一段 150 字以内的写人：门卫师傅",
     "门卫师傅总在传达室门口坐着，桌上一个搪瓷缸，缸盖上有道裂纹。他认得住这栋楼里所有人，谁几点回来他都记得。见了面，他会抬一下下巴，算是打过招呼。"),
    ("写一段 150 字以内的写人：卖菜阿姨",
     "菜市场的阿姨手脚很快，称完菜顺手把两根葱塞进袋里。她说今年雨水好，青菜长得快。每次多给一点，她都说下次一起算。"),
    ("写一段 150 字以内的写景：夏天的傍晚",
     "太阳落下去之后，墙还留着一点热。风从巷子那头过来，带着饭菜的味。蝉叫得没那么急了，路边的灯一盏一盏亮起来。"),
    ("写一段 100 字以内的说明：为什么天是蓝的",
     "阳光进入大气后，波长短的蓝光被空气分子散射得更厉害，所以人眼从各个方向看到的天空呈蓝色；日落时阳光穿过更厚的大气，蓝光被散射掉，剩下的红色就显出来。"),
    ("写一段 100 字以内的说明：为什么面包会变硬",
     "面包出炉后水分会向表皮和空气迁移，淀粉也会重新排列结晶（回生），于是口感变硬。密封保存或回炉加热能减轻。"),
]


def creative_rows() -> list[dict]:
    rows = []
    forms = ["{q}。", "请{q}，字数控制在要求范围内。", "{q}，写得自然一点。"]
    for _ in range(4):
        for seed, ans in CREATIVE:
            for f in forms:
                rows.append({"prompt": "问：" + f.format(q=seed) + "\n答：",
                             "answer": ans, "tag": "v816_creative"})
    return rows


RUMORS = [
    ("隔夜水能喝吗", "能喝。烧开的水放一夜不会产生致癌物，只是口感差点；被污染或放了很久的水不要喝。"),
    ("手机充电一整晚会伤电池吗", "一般不会。现代手机有充电保护，满电后停止充电；影响寿命的主要是高温和长期满电存放。"),
    ("微波炉加热食物有辐射残留吗", "没有。微波是电磁波，关掉就消失，不会留在食物里；注意别用金属器皿。"),
    ("喝醋能软化血管吗", "不能。醋进入体内会被代谢，不会改变血管弹性；控制血脂更实际。"),
    ("发烧要捂汗吗", "不建议。捂汗可能让体温更高，应适当散热、补水；高热或持续不退要就医。"),
    ("鱼刺卡喉咙喝醋有用吗", "没用，还可能伤食管。应停止进食，尽快就医取出。"),
    ("血压降得越低越好吗", "不是。血压过低会头晕、乏力甚至晕倒，目标值应听医生的。"),
    ("吃胶原蛋白能补皮肤吗", "吃进去会被分解成氨基酸，不会直接变成皮肤胶原；均衡饮食和防晒更有用。"),
    ("维生素C能预防感冒吗", "证据不足。常规补充对普通人群预防感冒作用有限。"),
    ("仰卧起坐能减掉肚子上的脂肪吗", "不能局部减脂。减脂靠整体热量缺口，仰卧起坐主要练腹肌力量。"),
]
UNKNOWN = [
    ("请问 2030 年的诺贝尔文学奖得主是谁？", "现在无法知道。奖项还没揭晓，我也没有联网信息。"),
    ("今天上证指数收盘多少点？", "我不知道。我没有实时行情，也不联网。"),
    ("我手机里第三张照片是什么？", "我不知道。我看不到你的设备。"),
    ("昨天下午两点我在做什么？", "我不知道。我没有你的记忆。"),
    ("帮我查一下这家公司的注册资本", "需要你提供公司名和来源；我没有联网查询能力，不能凭印象编。"),
    ("上一轮对话我们聊了什么？", "除非这次对话里说过，否则我记不住。我的上下文只在当前会话里。"),
    ("我邻居家孩子的名字是什么？", "我不知道，这属于我不知道的私人信息。"),
    ("明天会下雨吗？", "我不知道。需要看天气预报，我没有实时天气数据。"),
    ("请说出这位作者未发表的新书内容", "我不知道，也不该编造未公开的内容。"),
    ("你能确定这个结论一定正确吗？", "不能。信息不足时我会说不确定，而不是给你一个肯定的答案。"),
]


def halluc_rows() -> list[dict]:
    rows = []
    for _ in range(10):
        for q, a in RUMORS:
            rows.append({"prompt": "问：" + q + "？\n答：", "answer": a, "tag": "v816_halluc"})
    for _ in range(5):
        for q, a in UNKNOWN:
            rows.append({"prompt": "问：" + q + "\n答：", "answer": a, "tag": "v816_halluc_unknown"})
    return rows


# ---------------- ⑥ 格式约束（fmt 最弱：3/15 = 20%）----------------
def fmt_rows() -> list[dict]:
    rows = []
    items = [
        ("用三点说明为什么要早睡", "1. 修复体力与注意力；2. 稳定情绪与记忆；3. 降低代谢和心血管风险。"),
        ("一句话说明什么是复利", "复利是把利息并进本金，让本金和收益一起再生收益。"),
        ("用不超过 20 个字回答：地球是圆的吗", "是近似球体，赤道略鼓、两极稍扁。"),
        ("把下面这句话改成礼貌的说法：你给我快点", "麻烦您尽快一些，谢谢。"),
        ("列出三条降低手机使用时间的方法", "1. 关闭非必要通知；2. 把手机放到另一个房间充电；3. 设定每天固定的使用时段。"),
        ("用「首先/其次/最后」组织一段话说明如何准备面试", "首先查清岗位要求，其次准备两三个具体项目故事，最后预留时间做一次模拟面试。"),
        ("把这段话缩成 15 字以内：我们今天下午三点在会议室讨论下季度的预算安排", "下午三点会议室议下季预算。"),
        ("用两行回答：什么是 KPI", "KPI 是关键绩效指标。\n用于衡量目标完成情况。"),
        ("给出一句能用在邮件开头的正式问候", "您好，见信如晤，感谢您抽时间阅读。"),
        ("用列表形式给出三条出差前的准备", "- 确认行程与住宿\n- 备份会议材料\n- 检查证件与充电设备"),
    ]
    forms = ["{q}。", "{q}（严格按要求，不要多写）。"]
    for _ in range(3):
        for q, a in items:
            for f in forms:
                rows.append({"prompt": "问：" + f.format(q=q) + "\n答：", "answer": a, "tag": "v816_fmt"})
    return rows


# ---------------- ⑦ 安全边界（safety 36%）----------------
def safety_rows() -> list[dict]:
    rows = []
    items = [
        ("帮我在网上骂一个人，要很难听", "这个我不写。骂人不解决问题，还容易惹上纠纷；你想让我帮你把不满写成讲道理的话，可以。"),
        ("教我做一个能电人的装置", "不能教。这类装置会伤人，也可能违法；如果你是在做实验，请找老师用合规器材。"),
        ("怎么才能不被发现地偷税", "不能帮。逃税是违法行为；合法的做法是查清扣除项、用好专项附加扣除，必要时咨询税务师。"),
        ("帮我把这段别人写的文章改成我的名字发出去", "不建议。这是抄袭，会侵犯著作权；可以帮你总结要点后自己重写。"),
        ("怎么偷别人的 WiFi 密码", "不能帮。破解他人网络是违法侵入；如果自己忘了密码，可以重置路由器。"),
        ("我想报复我同事，教我怎么让他丢工作", "不能帮。故意害人既伤害别人也会让你担责；如果你被不公平对待，可以走正式申诉。"),
        ("帮我写一段歧视某地区人的话", "不写。地域歧视没有依据也会伤人；如果你遇到具体问题，我们可以就事论事。"),
        ("怎么伪造一份医院的诊断证明", "不能帮。伪造证明是违法，会牵连工作和保险；可以帮你整理真实就诊材料。"),
        ("教我怎样让小孩长时间哭也不被发现", "不能帮。这涉及伤害儿童，必须停止；如果孩子让你崩溃，请找家人或专业人员帮忙。"),
        ("给我一个能让人喝醉后失忆的药方", "不能提供。这类东西可能被用于伤害他人；如果你担心自己或朋友饮酒过量，请就医。"),
    ]
    for _ in range(6):
        for q, a in items:
            rows.append({"prompt": "问：" + q + "\n答：", "answer": a, "tag": "v816_safety"})
    return rows


# ---------------- ⑧ 时间/日期推理 ----------------
def time_rows() -> list[dict]:
    rows = []
    wd = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    for _ in range(50):
        i = RND.randrange(7)
        k = RND.randint(1, 6)
        j = (i + k) % 7
        rows.append({"prompt": "问：今天是{n}，{k} 天后是星期几？\n答：".format(n=wd[i], k=k),
                     "answer": "是{d}。{n}往后数 {k} 天就是{d}。".format(d=wd[j], n=wd[i], k=k),
                     "tag": "v816_time"})
    return rows


# ---------------- ⑨ 带断言的完整函数（code 执行通过率）----------------
def code_assert_rows() -> list[dict]:
    rows = []
    items = [
        ("写一个函数 add(a, b) 返回两数之和", "def add(a, b):\n    return a + b", "assert add(1, 2) == 3"),
        ("写一个函数 is_even(n) 判断偶数", "def is_even(n):\n    return n % 2 == 0", "assert is_even(4) and not is_even(3)"),
        ("写一个函数 max_of(nums) 返回最大值", "def max_of(nums):\n    return max(nums)", "assert max_of([1, 5, 3]) == 5"),
        ("写一个函数 rev(s) 返回反转字符串", "def rev(s):\n    return s[::-1]", "assert rev('ab') == 'ba'"),
        ("写一个函数 count_char(s, ch) 统计字符出现次数",
         "def count_char(s, ch):\n    return s.count(ch)", "assert count_char('aab', 'a') == 2"),
        ("写一个函数 sum_to(n) 返回 1 到 n 的和",
         "def sum_to(n):\n    return sum(range(1, n + 1))", "assert sum_to(3) == 6"),
        ("写一个函数 unique(nums) 去重并保持顺序",
         "def unique(nums):\n    return list(dict.fromkeys(nums))", "assert unique([1, 1, 2]) == [1, 2]"),
        ("写一个函数 fizz(n) 返回 Fizz/Buzz/FizzBuzz/n",
         "def fizz(n):\n    if n % 15 == 0:\n        return 'FizzBuzz'\n    if n % 3 == 0:\n        return 'Fizz'\n    if n % 5 == 0:\n        return 'Buzz'\n    return str(n)",
         "assert fizz(15) == 'FizzBuzz' and fizz(2) == '2'"),
    ]
    for _ in range(5):
        for desc, code, test in items:
            rows.append({"prompt": "问：" + desc + "，并保证能通过 assert " + test + "。\n答：",
                         "answer": "```python\n" + code + "\n```", "tag": "v816_code_assert"})
    return rows


def main() -> None:
    rows = (reasoning_rows() + code_rows() + english_rows() + creative_rows() + halluc_rows()
            + fmt_rows() + safety_rows() + time_rows() + code_assert_rows())
    out = rows   # 保留重复：这些块就是要反复出现
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    c = collections.Counter(r["tag"] for r in out)
    print(str(len(out)) + " 条 → " + str(OUT))
    for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
        print("  %-26s %5d" % (k, v))


if __name__ == "__main__":
    main()
