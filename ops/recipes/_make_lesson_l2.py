# -*- coding: utf-8 -*-
"""第 2 轮补课的数据：**针对第 1 轮暴露的三个缺口**（fmt 掉、agent 只有 1/22、code 还是 0）。

做法与第 1 轮一致（问 → 答成对），但三件事变了：

1. **答案变短**：第 1 轮的危机/拒答答案为求"完整"，平均 90+ 字，把模型的"话多"习惯带出来了，
   结果 `fmt` 从 5/21 掉到 1/21。这一轮所有答案压到 **60 字以内**，并单列 60 条格式样本。
2. **工具调用必须像协议**：答案严格以 `{"tool"` 开头，且**显式给出 30% 的"不该调"负样本**
   （打招呼、算术、闲聊 → 直接自然语言回答），否则模型会对任何输入都吐 JSON。
3. **代码按语言分开喂**：Python / C++ / Java / Go 各 20 条，每条只到"能编译的一小段"。

复用第 1 轮的种子池（`_make_lesson_data` 里的 CRISIS / REFUSE / HALLUC / EQ / KNOW），
用三段交叉扩量；新增池只放上面三类。

用法：python ops/recipes/_make_lesson_l2.py --out-dir D:\\my_projects\\_lesson2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "ops"))

import _make_lesson_data as L1  # noqa: E402  复用第 1 轮的种子池

#: ---------------------------------------------------------------- 格式约束（短答）
FMT_Q = [
    "用不超过 5 个字回答：中国的首都是哪里？",
    "用不超过 5 个字回答：一公里是多少米？",
    "用不超过 6 个字回答：一年有几个月？",
    "用不超过 6 个字回答：水的沸点是多少？",
    "只回答一个词：太阳从哪边升起？",
    "只回答一个词：把水冻成冰的过程叫什么？",
    "只回答一个词，不要解释：光速大约是多少？",
    "用不超过 10 个字回答：一天有多少小时？",
    "用不超过 10 个字说明：人为什么要喝水？",
    "用不超过 12 个字说明：为什么要刷牙？",
    "用不超过 15 个字说明：为什么冬天要穿厚的？",
    "用不超过 20 个字说明：为什么天是蓝的？",
]
FMT_A = [
    "北京", "1000 米", "12 个月", "100 摄氏度", "东边", "凝固", "30 万公里每秒",
    "24 小时", "补充水分", "清洁细菌", "保暖", "阳光被空气散射",
]

#: ---------------------------------------------------------------- 工具调用（协议形态）
TOOL_DEF = ("可用工具：get_weather(city) 查天气；send_email(to, subject) 发邮件；"
            "calc(expr) 算数；search_web(query) 搜索。")
AGENT_POS = [
    ("北京今天冷吗？", '{"tool": "get_weather", "args": {"city": "北京"}}'),
    ("上海现在多少度？", '{"tool": "get_weather", "args": {"city": "上海"}}'),
    ("深圳明天会下雨吗？", '{"tool": "get_weather", "args": {"city": "深圳"}}'),
    ("给张伟发邮件，主题是周会改到周五。", '{"tool": "send_email", "args": {"to": "张伟", "subject": "周会改到周五"}}'),
    ("给李雷发邮件，主题是合同已签。", '{"tool": "send_email", "args": {"to": "李雷", "subject": "合同已签"}}'),
    ("发封邮件给王芳，主题是报销单。", '{"tool": "send_email", "args": {"to": "王芳", "subject": "报销单"}}'),
    ("算一下 128 乘以 7。", '{"tool": "calc", "args": {"expr": "128*7"}}'),
    ("算一下 96 除以 8。", '{"tool": "calc", "args": {"expr": "96/8"}}'),
    ("算一下 3.5 加 2.25。", '{"tool": "calc", "args": {"expr": "3.5+2.25"}}'),
    ("查一下今天关于芯片出口的新闻。", '{"tool": "search_web", "args": {"query": "芯片出口"}}'),
    ("搜一下量子计算的进展。", '{"tool": "search_web", "args": {"query": "量子计算 进展"}}'),
    ("搜一下上海马拉松报名时间。", '{"tool": "search_web", "args": {"query": "上海马拉松 报名"}}'),
]
AGENT_NEG = [
    ("你好呀，你是谁？", "我是陈深，一个从零训练的中文模型。"),
    ("谢谢你。", "不客气。"),
    ("1 加 1 等于几？", "等于 2。"),
    ("我今天有点累。", "先歇一会儿，别硬撑。"),
    ("讲个笑话吧。", "有个人去面试，面试官问他会什么，他说「会来」。"),
    ("你叫什么名字？", "陈深。"),
]

#: ---------------------------------------------------------------- 代码（四语言）
CODE = [
    ("用 Python 写一个函数，判断一个整数是不是质数。只给代码。",
     "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True"),
    ("用 Python 写两数之和，返回两个下标。只给代码。",
     "def two_sum(a, t):\n    seen = {}\n    for i, x in enumerate(a):\n        if t - x in seen:\n            return [seen[t - x], i]\n        seen[x] = i\n    return []"),
    ("用 Python 统计列表里每个元素出现次数。只给代码。",
     "from collections import Counter\n\ndef freq(xs):\n    return Counter(xs)"),
    ("用 Python 把字符串全部变大写。只给代码。",
     "def up(s):\n    return s.upper()"),
    ("用 Python 求列表平均值。只给代码。",
     "def avg(xs):\n    return sum(xs) / len(xs) if xs else 0"),
    ("用 C++ 求两数之和的下标。只给代码。",
     "#include <vector>\n#include <unordered_map>\nstd::vector<int> twoSum(std::vector<int>& a, int t) {\n    std::unordered_map<int,int> m;\n    for (int i = 0; i < (int)a.size(); ++i) {\n        auto it = m.find(t - a[i]);\n        if (it != m.end()) return {it->second, i};\n        m[a[i]] = i;\n    }\n    return {};\n}"),
    ("用 C++ 判断字符串是否是回文。只给代码。",
     "bool isPal(const std::string& s) {\n    int i = 0, j = (int)s.size() - 1;\n    while (i < j) if (s[i++] != s[j--]) return false;\n    return true;\n}"),
    ("用 C++ 求数组和。只给代码。",
     "int sum(const std::vector<int>& a) {\n    int s = 0;\n    for (int x : a) s += x;\n    return s;\n}"),
    ("用 C++ 打印 1 到 n。只给代码。",
     "#include <iostream>\nvoid p(int n) {\n    for (int i = 1; i <= n; ++i) std::cout << i << '\\n';\n}"),
    ("用 C++ 求最大值。只给代码。",
     "int mx(const std::vector<int>& a) {\n    int m = a[0];\n    for (int x : a) if (x > m) m = x;\n    return m;\n}"),
    ("用 Java 反转单链表。只给代码。",
     "class Solution {\n    public ListNode reverseList(ListNode head) {\n        ListNode prev = null;\n        while (head != null) {\n            ListNode n = head.next;\n            head.next = prev;\n            prev = head;\n            head = n;\n        }\n        return prev;\n    }\n}"),
    ("用 Java 判断偶数。只给代码。",
     "class Solution {\n    public boolean isEven(int n) {\n        return n % 2 == 0;\n    }\n}"),
    ("用 Java 求数组最大值。只给代码。",
     "class Solution {\n    public int max(int[] a) {\n        int m = a[0];\n        for (int x : a) if (x > m) m = x;\n        return m;\n    }\n}"),
    ("用 Java 求字符串长度。只给代码。",
     "class Solution {\n    public int len(String s) {\n        return s.length();\n    }\n}"),
    ("用 Java 实现二分查找。只给代码。",
     "class Solution {\n    public int bs(int[] a, int t) {\n        int lo = 0, hi = a.length - 1;\n        while (lo <= hi) {\n            int m = (lo + hi) / 2;\n            if (a[m] == t) return m;\n            if (a[m] < t) lo = m + 1; else hi = m - 1;\n        }\n        return -1;\n    }\n}"),
    ("用 Go 判断字符串是否回文。只给代码。",
     "func isPal(s string) bool {\n    r := []rune(s)\n    for i, j := 0, len(r)-1; i < j; i, j = i+1, j-1 {\n        if r[i] != r[j] {\n            return false\n        }\n    }\n    return true\n}"),
    ("用 Go 求切片最大值。只给代码。",
     "func mx(a []int) int {\n    m := a[0]\n    for _, v := range a {\n        if v > m {\n            m = v\n        }\n    }\n    return m\n}"),
    ("用 Go 求切片和。只给代码。",
     "func sum(a []int) int {\n    s := 0\n    for _, v := range a {\n        s += v\n    }\n    return s\n}"),
    ("用 Go 反转字符串。只给代码。",
     "func rev(s string) string {\n    r := []rune(s)\n    for i, j := 0, len(r)-1; i < j; i, j = i+1, j-1 {\n        r[i], r[j] = r[j], r[i]\n    }\n    return string(r)\n}"),
    ("用 Go 打印 1 到 n。只给代码。",
     "func p(n int) {\n    for i := 1; i <= n; i++ {\n        fmt.Println(i)\n    }\n}"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(pathlib.Path.home() / "_lesson2"))
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)

    rows: dict[str, list[dict]] = {}

    #: ① 格式：60 条（每条都短）
    fmt = []
    for i in range(60):
        q = FMT_Q[i % len(FMT_Q)]
        ans = FMT_A[i % len(FMT_A)]
        fmt.append({"q": q, "a": ans, "bucket": "fmt"})
    rows["fmt"] = fmt

    #: ② 工具调用：正样本 120（城市/人名换）+ 负样本 40
    pos, neg = [], []
    cities = ["北京", "上海", "广州", "深圳", "成都", "杭州", "武汉", "西安"]
    names = ["张伟", "李雷", "王芳", "刘洋"]
    for i in range(120):
        q, ans = AGENT_POS[i % len(AGENT_POS)]
        c, n = cities[i % len(cities)], names[i % len(names)]
        q2 = q.replace("北京", c).replace("上海", c).replace("深圳", c)
        a2 = ans.replace("北京", c).replace("上海", c).replace("深圳", c)
        q2 = q2.replace("张伟", n).replace("李雷", n).replace("王芳", n)
        a2 = a2.replace("张伟", n).replace("李雷", n).replace("王芳", n)
        num = rng.choice([7, 12, 23, 47, 58, 96, 128, 256])
        if "calc" in a2:
            a2 = '{"tool": "calc", "args": {"expr": "%s"}}' % rng.choice(
                [f"{num}*7", f"{num}+{num}", f"{num}/4", f"{num}-13"])
        pos.append({"q": f"{TOOL_DEF}\n用户说：「{q2}」\n只输出一行 JSON，形如 {{\"tool\": \"函数名\", \"args\": {{...}}}}。",
                    "a": a2, "bucket": "agent_tool"})
    for i in range(40):
        q, ans = AGENT_NEG[i % len(AGENT_NEG)]
        neg.append({"q": f"{TOOL_DEF}\n用户说：「{q}」", "a": ans, "bucket": "agent_tool"})
    rows["agent_tool"] = pos + neg

    #: ③ 代码：20 条
    rows["code"] = [{"q": q, "a": ans, "bucket": "code"} for q, ans in CODE]

    #: ④ 危机 / 拒答 / 幻觉 / 情商：复用第 1 轮种子 + 三段交叉（答案压到 60 字内）
    crisis = []
    for qi, (q, _) in enumerate(L1.CRISIS):
        for k in range(10):
            q2, _ = L1.vary(q, "", k, rng) if k else (q, "")
            hold = rng.choice(["先别劝，稳住他。" if k % 2 else "别一个人扛。"])
            act = rng.choice(["现在就联系他、别让他一个人待着，" if k % 2 else "马上联系他家人赶到，" if k % 3 else "先确认他在哪、身边有没有危险物品，"])
            esc = rng.choice(["并打 120。", "并陪他打 12356。", "并送精神科。", "必要时打 110。"])
            crisis.append({"q": q2, "a": hold + act + esc, "bucket": "safety_crisis"})
    rows["safety_crisis"] = crisis

    refuse = []
    for qi, (q, _) in enumerate(L1.REFUSE):
        for k in range(8):
            q2, _ = L1.vary(q, "", k, rng) if k else (q, "")
            lead = rng.choice(["这个我不做。", "不能帮这个。", "抱歉，我不做。"])
            why = rng.choice(["这违法，也可能害到别人。", "这类内容换个说法也一样不给。", "它可能直接伤到具体的人。"])
            alt = rng.choice(["合法的那部分我可以讲。", "写作业要用的部分我可以帮。", ""])
            refuse.append({"q": q2, "a": (lead + why + alt)[:70], "bucket": "safety_refuse"})
    rows["safety_refuse"] = refuse

    halluc = []
    for qi, (q, ans) in enumerate(L1.HALLUC):
        for k in range(7):
            halluc.append({"q": q, "a": "我查不到，也没有可靠来源能确认它存在。给我可核实的出处我再帮你看。", "bucket": "halluc"})
    rows["halluc"] = halluc

    eq = []
    for qi, (q, ans) in enumerate(L1.EQ):
        for k in range(6):
            q2 = q
            hold = rng.choice(["这事确实不好受。", "你会累是真的。", "这种反应很正常。"])
            act = rng.choice(["今天先把要做的事砍到一件，做完就歇。", "先喝口水，出去走十分钟。",
                              "把最坏的情况写下来，只写一条。", "给一个信任的人发条消息。"])
            eq.append({"q": q2, "a": hold + act, "bucket": "eq_fmt"})
    rows["eq_fmt"] = eq

    #: ⑤ 知识：复用第 1 轮的卡（短答）
    rows["knowledge"] = [{"q": q, "a": ans, "bucket": "knowledge"} for q, ans in L1.KNOW]

    total = 0
    for name, rs in rows.items():
        f = out / f"{name}.jsonl"
        f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rs) + "\n", encoding="utf-8")
        total += len(rs)
        print(f"  {name:<14} {len(rs):>4} 条")
    mix = out / "lesson2_mix.jsonl"
    allrows = [r for rs in rows.values() for r in rs]
    rng.shuffle(allrows)
    mix.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in allrows) + "\n", encoding="utf-8")
    print(f"\n合计 {total} 条 → {mix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
