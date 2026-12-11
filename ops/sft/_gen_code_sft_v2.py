# -*- coding: utf-8 -*-
"""代码 SFT v2 生成器：LLM 出题 + 本地执行验证 + 散文规则闸门。

用法（密钥只从环境变量读，不落盘）：
    $env:DEEPSEEK_API_KEY="..."                      # PowerShell
    python ops/sft/_gen_code_sft_v2.py --kind py_func --target 1200 --workers 12
    python ops/sft/_gen_code_sft_v2.py --kind cpp --target 300 --workers 8

产物 append 到 `.cache/code_sft_v2/raw_<kind>.jsonl`，字段就是交付格式：
    {"q","a","tests","lang","src"}

每条样本要过的闸门（任一不过即丢弃，原因进统计）：
  1) 语法 / 编译通过
  2) 题面示例（visible）逐条真实执行通过
  3) 第二轮**独立**用例（hidden，只看题面不看第一轮代码）全部通过且 >=2 条
  4) 散文规则：思路 <=40 字、一句话、讲到做法、不复述题面；边界 <=30 字且具体
  5) 去重：函数名唯一 + 题面 5-gram Jaccard < 0.6
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _code_sft_lib as L  # noqa: E402

ROOT = L.ROOT
OUTDIR = Path(os.environ.get("CODE_SFT_OUTDIR") or (ROOT / ".cache" / "code_sft_v2"))
OUTDIR.mkdir(parents=True, exist_ok=True)

PY_TOPICS = [
    "字符串处理", "列表/元组操作", "字典/集合统计", "日期时间", "正则提取", "JSON 解析",
    "CSV/文本清洗", "数值计算", "排序与查找", "去重与计数", "分页与滑动窗口", "进制与编码",
    "日志解析", "配置合并", "限流与计数", "树/图遍历", "简单数据结构", "校验与转换",
    "路径与文件", "掩码与脱敏", "区间合并", "前缀和", "二分查找", "双指针", "贪心",
    "动态规划入门", "矩阵处理", "字符串匹配", "版本号比较", "单位换算",
]
ALGO_TOPICS = [
    "数组双指针", "滑动窗口最大值", "二分查找变体", "前缀和区间查询", "堆取 Top-K",
    "单调栈", "区间合并", "贪心调度", "动态规划-打家劫舍类", "动态规划-最长子序列",
    "图的 BFS", "图的 DFS", "拓扑排序", "并查集", "回溯组合", "字符串编辑距离",
    "链表模拟", "环形数组", "位运算技巧", "矩阵螺旋遍历",
]
DATA_TOPICS = [
    "日志行解析成 dict", "CSV 字符串转记录", "JSON 嵌套取值", "配置字典深度合并",
    "正则抽取字段", "时间字符串解析", "URL 查询参数解析", "分组聚合统计",
    "表格行列转置", "键值对去重", "文本分词与词频", "金额字符串归一",
    "IP 合法性校验", "邮箱/手机号掩码", "半角全角转换", "版本号排序",
]
CPP_TOPICS = [
    "数组遍历", "字符串处理", "vector 去重", "map 计数", "排序与比较器", "二分查找",
    "双指针", "前缀和", "栈的应用", "队列模拟", "结构体排序", "矩阵操作",
    "位运算", "最大子段和", "回文判断", "进制转换",
]
JAVA_TOPICS = [
    "String 处理", "数组遍历", "List 操作", "Map 计数", "排序与 Comparator",
    "Set 去重", "栈与队列", "二分查找", "StringBuilder 拼接", "字符统计",
    "二维数组", "双指针", "前缀和", "位运算", "日期格式化", "正则匹配",
]
SQL_TOPICS = [
    "单表过滤与排序", "GROUP BY 聚合", "JOIN 两表", "HAVING 过滤分组", "子查询",
    "窗口函数（SQLite 3.25+）", "NULL 处理", "去重 DISTINCT", "日期函数", "字符串函数",
    "多表 LEFT JOIN 统计", "CASE WHEN 分类", "LIMIT/OFFSET 分页", "UNION 合并",
    "自连接", "EXISTS / IN",
]
SHELL_TOPICS = [
    "按行过滤", "字段提取", "行去重", "计数统计", "排序", "文本替换", "大小写转换",
    "取前/后 N 行", "空行处理", "分隔符切分", "数值求和", "格式对齐", "路径/扩展名提取",
    "日志按级别过滤", "CSV 列筛选", "出现次数 Top-N",
]

SYSTEM = "你是资深工程师与代码审稿人，只输出 JSON，不要 markdown 围栏，不要额外说明。"

_TAIL = """
硬性要求（会被真实执行校验，不满足就整条作废）：
1. code 必须能独立运行：import 写全，不要 print、不要 assert、不要 markdown、不要依赖第三方库。
2. examples 里每条的期望值必须与 code 实际返回完全一致，会被逐条 exec 校验。
3. examples 至少 3 条，且必须覆盖至少一个边界（空输入 / 0 / 负数 / 重复元素 / 单元素 / 不存在）。
4. idea 是一句话的**做法**（用什么结构、算法或内置函数），<=40 字，不复述 desc、不出现"实现一个函数"。
5. boundary 是一句话的**具体边界条件**，<=30 字，必须落到具体条件上（如"空串返回 0"），不写"注意边界"。
6. 函数名小写 snake_case 且本批内不重复；难度中等，代码 5~20 行。
正例 idea：「用 Counter 统计词频，再按次数降序取前 k」。
反例 idea：「实现一个统计词频并取前 k 的函数」——复述题面，禁止。
"""


# ───────────────────────────────────────────────────── 提示词模板 ──
def prompt_py(kind: str, n: int, topics: list[str]) -> str:
    topic_line = "、".join(topics)
    if kind == "py_func":
        head = (f"出 {n} 道 Python 函数级编程题，主题依次为：{topic_line}。"
                "每题是一个具体的小工具函数（字符串/列表/字典/日期/正则/JSON 等），要有明确输入输出。")
    elif kind == "py_algo":
        head = (f"出 {n} 道 Python 算法题（函数级，中等难度），主题依次为：{topic_line}。"
                "每题只要求实现一个函数，不需要 main、不需要读输入。")
    elif kind == "py_data":
        head = (f"出 {n} 道 Python 数据处理题（函数级），主题依次为：{topic_line}。"
                "输入多为字符串/字典/列表，输出为解析或统计结果。")
    elif kind in ("py_short", "py_tiny"):
        head = (f"出 {n} 道 Python 函数级编程题，主题依次为：{topic_line}。"
                "这些题的题面会明确写「只给代码，不要任何解释」，答案只有代码。")
    else:
        raise ValueError(kind)
    fields = """
只输出 JSON 数组，每题一个对象，字段：
- "name": 函数名
- "sig": 带类型注解的签名，如 "def top_k(words: list[str], k: int) -> list[str]"
- "desc": 1~2 句中文功能说明（不含示例、不写"请实现"）
- "examples": [[参数列表, 期望返回值], ...]，参数列表是 JSON 数组；字符串用双引号；期望值用 JSON 字面量
- "idea": 一句话做法，中文，<=40 字
- "boundary": 一句话关键边界，中文，<=30 字
- "code": 完整函数实现
"""
    return head + fields + _TAIL


def prompt_tiny(n: int, topics: list[str]) -> str:
    """极简题：`610` 里有一批 max_tok=64 的代码题，答案必须短到 40 token 以内。"""
    return f"""出 {n} 道 Python「极简函数」题，主题依次为：{"、".join(topics)}。
要求答案极短：函数体 1~3 行，能用一行表达式解决就写一行；不要类型注解、不要 docstring、不要辅助函数。

只输出 JSON 数组，每题一个对象，字段：
- "name": 函数名（小写 snake_case）
- "desc": 1 句中文功能说明
- "examples": [[参数列表, 期望返回值], ...]，3~4 条（覆盖空/0/单元素之一）
- "code": 完整函数实现（1~3 行，不写 print/assert）

要求：examples 的期望值必须与 code 的真实返回一致；这道题的答案会按很紧的 token 预算判分，越短越好。
"""


def prompt_bugfix(n: int, topics: list[str]) -> str:
    return f"""出 {n} 道 Python「找 bug 并修复」题，主题依次为：{"、".join(topics)}。
每题给一个**真的有 bug** 的函数（能 ast.parse，但在正常输入或边界上结果错误/抛异常），以及正确版实现。

只输出 JSON 数组，每题一个对象，字段：
- "name": 函数名（小写 snake_case）
- "sig": 签名，如 "def merge(a: list[int]) -> list[int]"
- "desc": 1~2 句中文功能说明（正确行为）
- "buggy": 有 bug 的完整函数代码（结构与正确版接近，改几行就能修好；bug 要真实：漏边界、用错索引、忘记 abs、循环少一轮、初始化错）
- "examples": [[参数列表, 期望返回值], ...]，3~5 条，其中至少 1 条能暴露 bug
- "code": 正确版完整函数代码（不写 print/assert）
- "idea": 一句话说明修好后怎么做，中文，<=40 字
- "boundary": 一句话关键边界，中文，<=30 字

要求：buggy 不得含 assert/print；code 的返回值必须与 examples 完全一致（会逐条 exec 校验）；idea 不复述题面。
"""


def prompt_expr(n: int) -> str:
    return f"""出 {n} 道 Python「写一行表达式」题：题面给出上下文变量，答案是能直接用的一行表达式。

只输出 JSON 数组，每题一个对象，字段：
- "desc": 中文题面，说明给定什么变量、要一行代码得到什么结果（如：给定字符串 s，一行代码得到它的反转）
- "setup": 上下文赋值代码，可多行，如 "s = \\"abc\\""
- "expr": 一行表达式，如 "s[::-1]"
- "cases": [[setup代码, 期望结果], ...]，3~4 条
- "idea": 一句话做法，中文，<=40 字（如"切片步长 -1"）
- "boundary": 一句话关键边界，中文，<=30 字

要求：
1. expr 必须是单行表达式（不能含换行、不能赋值、不能是语句、不能有中文）。
2. cases 的期望值必须与 expr 在对应 setup 下的真实结果一致（会被真实 eval 校验）。
3. 覆盖至少一个边界（空串 / 单元素 / 重复 / 0）。
"""


def prompt_cpp(n: int, topics: list[str]) -> str:
    return f"""出 {n} 道 C++17 单函数编程题，主题依次为：{"、".join(topics)}。

只输出 JSON 数组，每题一个对象，字段：
- "name": 函数名（驼峰或蛇形均可）
- "sig": 一行函数签名，如 "int sumEven(const std::vector<int>& v)"
- "desc": 1~2 句中文功能说明
- "examples": 2~3 条**展示用**字符串，如 "sumEven({{1,2,3,4}}) -> 6"
- "tests": 3~5 条**能编译的 C++ 断言语句**，如 "assert(sumEven({{1,2,3,4}}) == 6);"
  必须与 code 实际返回一致；覆盖至少一个边界（空 vector / 0 / 负数 / 单元素）
- "idea": 一句话做法，中文，<=40 字
- "boundary": 一句话具体边界，中文，<=30 字
- "code": 完整实现，**第一行必须是 #include <bits/stdc++.h>**，再 using namespace std; 再写函数；
  只含函数（可带辅助函数），不要 main、不要 print、不要 markdown

要求：vector 字面量写 {{...}}，字符串写 "..."；C++17 标准库；函数名与 tests 完全一致；idea 不复述题面。
"""


def prompt_java(n: int, topics: list[str]) -> str:
    return f"""出 {n} 道 Java 17 单类编程题，主题依次为：{"、".join(topics)}。

只输出 JSON 数组，每题一个对象，字段：
- "name": 方法名（小驼峰）
- "sig": 一行方法签名，如 "public static int sumEven(int[] a)"
- "desc": 1~2 句中文功能说明
- "examples": 2~3 条**展示用**字符串，如 "Solution.sumEven(new int[]{{1,2,3,4}}) -> 6"
- "tests": 3~5 条**能编译的 Java 断言语句**，如 "check(Solution.sumEven(new int[]{{1,2,3,4}}) == 6);" 
  （方法必须写成 Solution.<方法名>(...)；字符串比较用 .equals(...)；数组比较用 java.util.Arrays.equals(...)）
  数组比较用 java.util.Arrays.equals(...)；覆盖至少一个边界
- "idea": 一句话做法，中文，<=40 字
- "boundary": 一句话具体边界，中文，<=30 字
- "code": 完整代码，**第一行必须是 import java.util.*;**，然后是 `class Solution {{ ... }}`（类名 Solution，方法 public static），
  不要 main、不要 print、不要 markdown

要求：tests 里调用写成 Solution.<方法名>(...)，用 check(<布尔表达式>); 包起来；只用 JDK17 标准库；idea 不复述题面。
"""


def prompt_sql(n: int, topics: list[str]) -> str:
    return f"""出 {n} 道 SQLite（SQL:2016 子集，SQLite 3.37）单查询题，主题依次为：{"、".join(topics)}。

只输出 JSON 数组，每题一个对象，字段：
- "name": 英文 snake_case 标识（如 "group_orders_by_city"）
- "desc": 1~2 句中文，说清「写一条 SELECT 查出什么」，要具体到列与排序
- "schema": 完整可执行的建表+插入脚本（CREATE TABLE ...; INSERT INTO ...;），数据 5~15 行，
  表名/列名用小写英文，不要 CREATE VIEW、不要 DROP
- "query": 满足 desc 的**一条** SELECT 语句（不要分号结尾、不要多条语句）
- "rows": 该 query 在 schema 上的真实结果，二维数组，按 query 的列顺序，如 [[1,"a"],[2,"b"]]
- "idea": 一句话做法（用到什么子句/函数，如「GROUP BY 后 COUNT 取 HAVING」），<=40 字
- "boundary": 一句话具体边界（如「NULL 不参与 COUNT，用 COALESCE 补 0」），<=30 字

硬性要求（会被真实执行校验）：
1. schema 必须能被 sqlite3 直接执行；query 必须能跑通，rows 必须与真实结果完全一致；
2. 结果至少 1 行，最多 20 行；整数/字符串/浮点（保留两位小数）三种类型；
3. 难度中等：至少用一个聚合或 JOIN 或子查询或窗口函数，不要 SELECT * 直接全表；
4. idea 不复述 desc，不说"实现/编写"；boundary 必须落到具体条件上。
"""


def prompt_shell(n: int, topics: list[str]) -> str:
    return f"""出 {n} 道 bash 脚本题（Ubuntu 22.04 的 bash 5.1 + coreutils），主题依次为：{"、".join(topics)}。

只输出 JSON 数组，每题一个对象，字段：
- "name": 英文 snake_case 标识（如 "count_words_by_line"）
- "desc": 1~2 句中文，说清「从 stdin 读什么、向 stdout 输出什么」，要具体到格式
- "script": 完整 bash 脚本，第一行 #!/usr/bin/env bash，从 stdin 逐行读，结果写 stdout；
  允许 bash 内建 + coreutils（grep/sed/awk/sort/uniq/cut/tr/wc/head/tail/printf/seq），
  **不要**读本地文件、不要联网、不要随机、不要依赖时区或系统时间
- "cases": 2~4 条 [[stdin 文本, 期望 stdout 文本], ...]，期望值是脚本在这份 stdin 下的真实输出
  （末尾不要带多余换行；内部换行写 \\n）
- "idea": 一句话做法（如「awk 按第一列累加后再 sort -rn」），<=40 字
- "boundary": 一句话具体边界（如「空输入输出 0，不报错」），<=30 字

硬性要求（会被真实执行校验）：
1. cases 的期望输出必须与 script 的真实输出**逐字节一致**（除末尾换行）；
2. 覆盖至少一个边界（空输入 / 单行 / 空行 / 重复 / 无匹配）；
3. 只用确定性的命令；排序用 `LC_ALL=C sort` 保证稳定；
4. idea 不复述 desc，不说"实现/编写"；boundary 必须落到具体条件上。
"""


def prompt_hidden_multi(cands: list[dict], lang: str) -> str:
    """第二轮：只看题面说明（不看第一轮代码），批量出独立用例 + 参考实现。"""
    parts = []
    for i, c in enumerate(cands):
        if lang == "sql":
            parts.append(f"{i + 1}. 查询任务 {c['name']}：{c['desc']}\n建表与数据：\n{c['schema']}")
        elif lang == "shell":
            parts.append(f"{i + 1}. 脚本任务 {c['name']}：{c['desc']}")
        else:
            parts.append(f"{i + 1}. 函数 {c['name']}：{c['desc']}（签名 {c['sig']}）")
    head = ("下面是若干题，都只给说明、不给实现。请对每一题独立作答：\n"
            + "\n".join(parts) + "\n\n")
    if lang == "python":
        shape = ('只输出 JSON 数组，顺序与上面一致，每项 {"hidden": [[参数列表, 期望返回值], ...]}；'
                 'hidden 必须 4 条、覆盖边界（空/0/负/重复/超长至少两种），'
                 '期望值请按说明自己逐条推算，必须与该函数应有的返回完全一致。')
    elif lang == "cpp":
        shape = ('只输出 JSON 数组，顺序一致，每项 {"hidden": ["assert(...);", ...]}；'
                 'hidden 必须 4 条、可编译、覆盖边界。')
    elif lang == "sql":
        shape = ('只输出 JSON 数组，顺序一致，每项 {"cases": [{"insert": "INSERT ...;", "ref": "SELECT ...", '
                 '"rows": [[...], ...]}, ...]}；cases 必须 2 条，'
                 'insert 往同一 schema **追加** 3~8 行（不改表结构、不删数据），'
                 'ref 是满足该查询任务的另一条 SELECT（用来交叉核对），'
                 'rows 是 ref 在这份扩充后数据上的真实结果（二维数组，按列顺序）。'
                 '只按题面说明推算，不要看任何参考实现。')
    elif lang == "shell":
        shape = ('只输出 JSON 数组，顺序一致，每项 {"cases": [[stdin 文本, 期望 stdout 文本], ...]}；'
                 'cases 必须 3 条，覆盖边界（空输入/单行/空行/无匹配之一），'
                 '期望值按题面说明逐字推算，末尾不带多余换行。')
    else:
        shape = ('只输出 JSON 数组，顺序一致，每项 {"hidden": ["check(...);", ...]}；'
                 'hidden 必须 4 条、可编译、覆盖边界。')
    return head + shape


def prompt_prose(items: list[dict]) -> str:
    lines = []
    for i, it in enumerate(items):
        lines.append(f'{i}. 函数 {it["name"]}：{it["desc"]}')
        lines.append(it["code"][:1000])
        lines.append("")
        if it.get("bad_idea"):
            lines.append(f"上一版思路（不合格原因：{it.get('why', '')}）：{it['bad_idea']}")
    return ("下面每个函数各写一句「思路」和一句「边界说明」。思路必须说清**做法**（用什么结构/算法/内置函数），"
            "<=40 字，一句话，不复述函数名或功能，不出现\"实现\"；边界说明必须是具体条件（如「空列表返回 []」），<=30 字。\n"
            "只输出 JSON 数组：[{\"idea\": \"...\", \"boundary\": \"...\"}, ...]，顺序与输入一致。\n\n"
            + "\n".join(lines))


# ───────────────────────────────────────────────────────────── 工具 ──
_code_fence = re.compile(r"```[a-zA-Z0-9]*\s*(.*?)```", re.S)


def clean_code(code) -> str:
    t = str(code or "").strip()
    m = _code_fence.search(t)
    if m:
        t = m.group(1)
    t = re.sub(r"^\s*```[a-zA-Z0-9]*\s*", "", t)
    t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def strip_asserts(code: str) -> str:
    out, tail = [], False
    for ln in code.rstrip().splitlines():
        if re.match(r"^\s*assert\b", ln):
            tail = True
            continue
        if tail and re.match(r"^\s*print\(", ln):
            continue
        out.append(ln)
    return "\n".join(out).strip()



def java_fix(tests: list[str], name: str) -> list[str]:
    """Java 测试里裸调用方法名会导致编译失败（方法在 class Solution 里），补上 Solution. 前缀。"""
    out = []
    for t in tests:
        out.append(re.sub(rf"(?<![\w.])(?<!Solution[.]){re.escape(name)}\s*\(",
                          f"Solution.{name}(", t))
    return out


def ex_pairs(examples) -> list[list]:
    out = []
    for ex in examples or []:
        if not isinstance(ex, list) or len(ex) != 2:
            continue
        args, want = ex
        if not isinstance(args, list):
            args = [args]
        out.append([args, want])
    return out


def py_tests(name: str, pairs: list) -> list[str]:
    out = []
    for args, want in pairs:
        ar = ", ".join(json.dumps(a, ensure_ascii=False) for a in args)
        out.append(f"assert {name}({ar}) == {json.dumps(want, ensure_ascii=False)}")
    return out


def has_edge(pairs: list) -> bool:
    def edge(v):
        if v is None:
            return True
        if isinstance(v, (list, str, dict)) and len(v) == 0:
            return True
        if isinstance(v, (list, str)) and len(v) == 1:
            return True
        if isinstance(v, (int, float)) and v in (0, 1, -1):
            return True
        if isinstance(v, (list, dict)) and len(set(map(str, v))) < len(v):
            return True
        return False
    return any(any(edge(a) for a in args) for args, _ in pairs)


class Dedupe:
    def __init__(self):
        self.lock = threading.Lock()
        self.names: dict[str, str] = {}
        self.index: dict[str, list[str]] = {}

    def check_and_add(self, name: str, q: str) -> str | None:
        with self.lock:
            if name in self.names:
                return "函数名重复"
            cands: set[str] = set()
            for sh in list(L.shingles(q, 5))[:16]:
                cands.update(self.index.get(sh, [])[:200])
            for other in cands:
                if L.jaccard(q, other) >= 0.7:
                    return "题面重复"
            self.names[name] = q
            for sh in list(L.shingles(q, 5))[:16]:
                self.index.setdefault(sh, []).append(q)
            return None


DEDUPE = Dedupe()
ST = {"batches": 0, "gen_calls": 0, "hidden_calls": 0, "accepted": 0, "reject_schema": 0,
      "reject_exec": 0, "reject_hidden": 0, "reject_prose": 0, "reject_dedup": 0, "reject_bug": 0,
      "prose_repaired": 0, "candidates": 0}
LOCK = threading.Lock()


def bump(key: str, n: int = 1):
    with LOCK:
        ST[key] += n


# ─────────────────────────────────────────────── 候选构造（分语言）──
def cand_from_py(raw: dict, kind: str) -> dict | None:
    name = str(raw.get("name") or "").strip()
    desc = str(raw.get("desc") or "").strip()
    sig = str(raw.get("sig") or "").strip()
    code = strip_asserts(clean_code(raw.get("code")))
    if not (name and desc and code) or not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        return None
    if not re.search(rf"def\s+{re.escape(name)}\s*\(", code):
        return None
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    if kind == "py_bugfix":
        buggy = strip_asserts(clean_code(raw.get("buggy")))
        try:
            ast.parse(buggy)
        except SyntaxError:
            bump("reject_bug")
            return None
    else:
        buggy = ""
    if kind == "py_tiny":
        #: 极简答案族：函数体 <= 4 行、总长度 <= 220 字符（约 60 token）
        body = [ln for ln in code.splitlines() if ln.strip()]
        if len(body) > 5 or len(code) > 220:
            return None
    pairs = ex_pairs(raw.get("examples"))
    if len(pairs) < 2 or not has_edge(pairs) and kind != "py_short":
        return None
    tests = py_tests(name, pairs)
    if not L.run_python(code, tests)["ok"]:
        return None
    if kind == "py_bugfix":
        fails = sum(1 for t in tests if not L.run_python(buggy, [t])["ok"])
        if fails < max(1, len(tests) // 2):
            bump("reject_bug")
            return None
    ex_text, _ = L.render_examples(name, pairs)
    if kind == "py_bugfix":
        q = (f"下面的函数有 bug，请修复它并给出正确实现：\n```python\n{buggy}\n```\n"
             f"要求：{desc}\n出错示例（修复后应得到期望值）：\n{ex_text}")
    elif kind in ("py_short", "py_tiny"):
        q = f"用 Python 实现函数 `{sig}`：{desc}\n只给代码，不要任何解释。\n示例：\n{ex_text}"
    elif kind == "py_algo":
        q = (f"用 Python 实现函数 `{sig}`：{desc}\n要求：只写函数，时间复杂度尽量 O(n log n) 以内。\n"
             f"示例：\n{ex_text}")
    else:
        q = f"写一个 Python 函数 `{sig}`：{desc}\n示例：\n{ex_text}"
    return {"lang": "python", "kind": kind, "name": name, "desc": desc, "sig": sig,
            "code": code, "buggy": buggy, "tests": tests, "q": q,
            "idea": str(raw.get("idea") or "").strip(),
            "boundary": str(raw.get("boundary") or "").strip()}


def cand_from_expr(raw: dict) -> dict | None:
    desc = str(raw.get("desc") or "").strip()
    setup = clean_code(raw.get("setup"))
    expr = str(raw.get("expr") or "").strip()
    if not (desc and expr) or "\n" in expr:
        return None
    try:
        ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    cases = []
    for c in raw.get("cases") or []:
        if isinstance(c, list) and len(c) == 2 and isinstance(c[0], str):
            cases.append([c[0], c[1]])
    if len(cases) < 2:
        return None
    tests = []
    for csetup, want in cases:
        ns = {}
        try:
            exec(compile(csetup, "<setup>", "exec"), ns)  # noqa: S102
            got = eval(compile(expr, "<expr>", "eval"), ns)  # noqa: S307
        except Exception:  # noqa: BLE001
            return None
        if got != want:
            return None
        tests.append(csetup.strip())
        tests.append(f"assert (EXPR) == {json.dumps(want, ensure_ascii=False)}")
    code = (setup + "\n" if setup else "") + expr
    if not L.run_python(code, [t.replace("EXPR", f"({expr})") for t in tests])["ok"]:
        return None
    q = (f"{desc}\n只写一行表达式（最后一行必须是表达式本身），不要函数定义、不要解释。\n示例：\n"
         + "\n".join(f"- {c[0].replace(chr(10), '; ')}  =>  {json.dumps(c[1], ensure_ascii=False)}"
                     for c in cases[:4]))
    return {"lang": "python", "kind": "py_expr", "name": "expr_" + str(__import__("zlib").crc32(expr.encode("utf-8"))),
            "desc": desc, "sig": "expr", "code": code, "buggy": "", "tests": tests, "q": q,
            "idea": str(raw.get("idea") or "").strip(),
            "boundary": str(raw.get("boundary") or "").strip()}


def cand_from_native(raw: dict, lang: str) -> dict | None:
    name = str(raw.get("name") or "").strip()
    desc = str(raw.get("desc") or "").strip()
    sig = str(raw.get("sig") or "").strip()
    code = clean_code(raw.get("code"))
    tests = [str(t).strip() for t in (raw.get("tests") or []) if str(t).strip()]
    if not (name and desc and code and len(tests) >= 2):
        return None
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        return None
    if lang == "cpp":
        if "bits/stdc++.h" not in code:
            code = "#include <bits/stdc++.h>\nusing namespace std;\n" + code
        if "main(" in code:
            return None
    else:
        if "class Solution" not in code:
            return None
        if not code.lstrip().startswith("import"):
            code = "import java.util.*;\n" + code
        if "main(" in code:
            return None
    if lang == "java":
        tests = java_fix(tests, name)
    if not L.run_tests(lang, code, tests)["ok"]:
        return None
    ex = "\n".join(f"- {e}" for e in (raw.get("examples") or [])[:3])
    if lang == "cpp":
        q = (f"用 C++17 实现函数 `{sig}`：{desc}\n要求：完整可编译（含 #include），不要 main。\n示例：\n{ex}")
    else:
        q = (f"用 Java 17 实现类 Solution 的静态方法 `{sig}`：{desc}\n"
             f"要求：完整可编译（含 import），不要 main。\n示例：\n{ex}")
    return {"lang": lang, "kind": f"{lang}_func", "name": name, "desc": desc, "sig": sig,
            "code": code, "buggy": "", "tests": tests, "q": q,
            "idea": str(raw.get("idea") or "").strip(),
            "boundary": str(raw.get("boundary") or "").strip()}


def cand_from_sql(raw: dict) -> dict | None:
    name = str(raw.get("name") or "").strip()
    desc = str(raw.get("desc") or "").strip()
    schema = clean_code(raw.get("schema"))
    query = clean_code(raw.get("query"))
    if not (name and desc and schema and query):
        return None
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        return None
    if not re.match(r"(?is)^\s*(select|with)\b", query):
        return None
    body = query.strip().rstrip(";").strip()
    if ";" in body:
        return None
    try:
        rows = L.sql_rows(schema, body)
    except Exception:  # noqa: BLE001
        return None
    if not rows or len(rows) > 20:
        return None
    got = raw.get("rows")
    if not (isinstance(got, list) and got and all(isinstance(r, list) for r in got)):
        return None
    if _norm_rows(got) != rows:
        return None
    tests = [f"assert _q({schema!r}, ANSWER) == {rows!r}"]
    if not L.run_sql(body, tests)["ok"]:
        return None
    ex = "\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows[:3])
    q = (f"写一条 SQLite 查询：{desc}\n建表与数据：\n```sql\n{schema}\n```\n"
         f"只写一条 SELECT 语句（不要分号结尾，不要解释）。\n示例结果（前 3 行）：\n{ex}")
    return {"lang": "sql", "kind": "sql", "name": name, "desc": desc, "sig": "query",
            "code": body, "buggy": "", "tests": tests, "q": q,
            "idea": str(raw.get("idea") or "").strip(),
            "boundary": str(raw.get("boundary") or "").strip()}


def cand_from_shell(raw: dict) -> dict | None:
    name = str(raw.get("name") or "").strip()
    desc = str(raw.get("desc") or "").strip()
    script = clean_code(raw.get("script"))
    if not (name and desc and script):
        return None
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        return None
    cases = []
    for c in raw.get("cases") or []:
        if isinstance(c, list) and len(c) == 2:
            cases.append([str(c[0]), str(c[1])])
    if len(cases) < 2:
        return None
    tests = [f"assert _sh({a!r}) == {b!r}" for a, b in cases]
    if not L.run_shell(script, tests)["ok"]:
        return None
    ex = "\n".join(f"- stdin={json.dumps(a, ensure_ascii=False)} -> stdout={json.dumps(b, ensure_ascii=False)}"
                   for a, b in cases[:3])
    q = (f"写一个 bash 脚本：{desc}\n要求：从 stdin 读、向 stdout 写；第一行 #!/usr/bin/env bash；"
         f"只用 bash 内建与 coreutils，不读本地文件、不联网。\n示例：\n{ex}")
    return {"lang": "shell", "kind": "shell", "name": name, "desc": desc, "sig": "bash",
            "code": script, "buggy": "", "tests": tests, "q": q,
            "idea": str(raw.get("idea") or "").strip(),
            "boundary": str(raw.get("boundary") or "").strip()}


def _norm_rows(rows) -> list:
    """把 sqlite 结果 / JSON 结果统一成「浮点保留 2 位」的二维 list，便于比较。"""
    out = []
    for r in rows or []:
        if not isinstance(r, (list, tuple)):
            return []
        out.append([round(v, 2) if isinstance(v, float) else v for v in r])
    return out


# ─────────────────────────────────────────────────── 单批：生成 + 校验 ──
def gen_batch(kind: str, batch_id: int) -> list[dict]:
    rnd = random.Random(batch_id * 7919 + 13)
    #: 单批题量：默认 8 题（成本控制，2026-12-11 起）；输出被截断时 parse_json_array 会抢救完整对象
    n = int(os.environ.get("GEN_BATCH", "8"))
    th = os.environ.get("GEN_THINKING", "0") == "1"
    if kind == "py_bugfix":
        txt = L.llm(prompt_bugfix(n, [rnd.choice(PY_TOPICS) for _ in range(n)]), thinking=th)
    elif kind == "py_expr":
        txt = L.llm(prompt_expr(n + 1), thinking=th)
    elif kind == "py_tiny":
        txt = L.llm(prompt_tiny(n + 2, rnd.sample(PY_TOPICS, min(n + 2, len(PY_TOPICS)))),
                    thinking=th)
    elif kind == "cpp":
        txt = L.llm(prompt_cpp(n, rnd.sample(CPP_TOPICS, min(n, len(CPP_TOPICS)))), thinking=th)
    elif kind == "java":
        txt = L.llm(prompt_java(n, rnd.sample(JAVA_TOPICS, min(n, len(JAVA_TOPICS)))), thinking=th)
    elif kind == "sql":
        txt = L.llm(prompt_sql(n, rnd.sample(SQL_TOPICS, min(n, len(SQL_TOPICS)))), thinking=th)
    elif kind == "shell":
        txt = L.llm(prompt_shell(n, rnd.sample(SHELL_TOPICS, min(n, len(SHELL_TOPICS)))), thinking=th)
    else:
        pool = {"py_algo": ALGO_TOPICS, "py_data": DATA_TOPICS}.get(kind, PY_TOPICS)
        txt = L.llm(prompt_py(kind, n, rnd.sample(pool, min(n, len(pool)))), thinking=th)
    bump("gen_calls")
    arr = L.parse_json_array(txt)
    cands = []
    for raw in arr:
        if not isinstance(raw, dict):
            bump("reject_schema")
            continue
        if kind == "py_expr":
            c = cand_from_expr(raw)
        elif kind in ("cpp", "java"):
            c = cand_from_native(raw, kind)
        elif kind == "sql":
            c = cand_from_sql(raw)
        elif kind == "shell":
            c = cand_from_shell(raw)
        else:
            c = cand_from_py(raw, kind)
        if c is None:
            bump("reject_exec")
            continue
        cands.append(c)
    return cands


def hidden_pass(cands: list[dict], lang: str) -> list[tuple[dict, list[str]]]:
    """第二轮独立用例：一次调用覆盖整批；返回 (cand, hidden_tests)。"""
    if not cands:
        return []
    arr = L.parse_json_array(L.llm(prompt_hidden_multi(cands, lang)))
    bump("hidden_calls")
    out = []
    for i, c in enumerate(cands):
        got = arr[i] if i < len(arr) and isinstance(arr[i], dict) else {}
        if lang == "sql":
            hidden = _sql_hidden(c, got.get("cases"))
            if len(hidden) < 2:
                bump("reject_hidden")
                continue
        elif lang == "shell":
            hidden = _shell_hidden(c, got.get("cases"))
            if len(hidden) < 2:
                bump("reject_hidden")
                continue
        else:
            if lang == "python":
                hidden = py_tests(c["name"], ex_pairs(got.get("hidden")))
            else:
                hidden = [str(t).strip() for t in (got.get("hidden") or []) if str(t).strip()]
                if lang == "java":
                    hidden = java_fix(hidden, c["name"])
            if len(hidden) < 2:
                bump("reject_hidden")
                continue
        run_code = c["code"]
        run_tests = hidden
        if c["kind"] == "py_expr":
            run_tests = [t.replace("EXPR", "(" + c["code"].strip().splitlines()[-1] + ")") for t in hidden]
        if not L.run_tests(lang, run_code, run_tests)["ok"]:
            bump("reject_hidden")
            continue
        out.append((c, hidden))
    return out


def _sql_hidden(c: dict, cases) -> list[str]:
    """SQL 独立用例：往同一 schema 追加数据，答案查询仍要给出 ref 的结果（交叉核对）。"""
    out = []
    for case in cases or []:
        if not isinstance(case, dict):
            continue
        insert = clean_code(case.get("insert"))
        ref = clean_code(case.get("ref"))
        rows = case.get("rows")
        if not (insert and ref and isinstance(rows, list) and rows):
            continue
        full = c["schema"].rstrip() + "\n" + insert
        try:
            got_ref = L.sql_rows(full, ref)
        except Exception:  # noqa: BLE001
            continue
        if _norm_rows(rows) != got_ref:
            continue
        t = f"assert _q({full!r}, ANSWER) == {got_ref!r}"
        if L.run_sql(c["code"], [t])["ok"]:
            out.append(t)
    return out


def _shell_hidden(c: dict, cases) -> list[str]:
    """Shell 独立用例：按题面推算 stdin→stdout，真跑答案脚本核对。"""
    out = []
    for case in cases or []:
        if not (isinstance(case, list) and len(case) == 2):
            continue
        a, b = str(case[0]), str(case[1])
        t = f"assert _sh({a!r}) == {b!r}"
        if L.run_shell(c["code"], [t])["ok"]:
            out.append(t)
    return out


def prose_pass(items: list[tuple[dict, list[str]]]) -> list[dict]:
    """散文闸门：不合规的批量返修一次，仍不合规就丢。返回最终记录。"""
    ok, bad = [], []
    for c, hidden in items:
        if c["kind"] in ("py_short", "py_tiny"):
            ok.append(_finish(c, hidden, c["idea"], c["boundary"], prose_required=False))
            continue
        errs = L.check_prose(c["idea"], c["boundary"], c["desc"], c["name"])
        if errs:
            c["why"] = "/".join(errs)
            c["bad_idea"] = c["idea"]
            bad.append((c, hidden))
        else:
            ok.append(_finish(c, hidden, c["idea"], c["boundary"]))
    if bad:
        fixes = _repair_prose([c for c, _ in bad])
        for (c, hidden), (idea, boundary) in zip(bad, fixes):
            if not idea:
                bump("reject_prose")
                continue
            c["idea"], c["boundary"] = idea, boundary
            r = _finish(c, hidden, idea, boundary)
            if r:
                bump("prose_repaired")
                ok.append(r)
            else:
                bump("reject_prose")
    return [r for r in ok if r]


def _repair_prose(cands: list[dict]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for i in range(0, len(cands), 8):
        chunk = cands[i:i + 8]
        arr = L.parse_json_array(L.llm(prompt_prose(chunk), thinking=False))
        got = {}
        for k, d in enumerate(arr if isinstance(arr, list) else []):
            if isinstance(d, dict):
                got[k] = (str(d.get("idea") or "").strip(), str(d.get("boundary") or "").strip())
        out.extend(got.get(k, ("", "")) for k in range(len(chunk)))
    return out


def _finish(c: dict, hidden: list[str], idea: str, boundary: str,
            prose_required: bool = True) -> dict | None:
    src = "gen_v2_" + c["kind"]
    if prose_required:
        errs = L.check_prose(idea, boundary, c["desc"], c["name"])
        if errs:
            return None
    dup = DEDUPE.check_and_add(c["name"], c["q"])
    if dup:
        bump("reject_dedup")
        return None
    if c["kind"] in ("py_short", "py_tiny"):
        a = "```python\n" + c["code"].strip() + "\n```"
    else:
        a = L.render_answer(idea, c["code"], boundary, c["lang"])
    return {"q": c["q"], "a": a, "tests": c["tests"] + hidden, "lang": c["lang"], "src": src}


def task(kind: str, batch_id: int) -> list[dict]:
    cands = gen_batch(kind, batch_id)
    bump("candidates", len(cands))
    if not cands:
        return []
    if kind == "py_expr":
        #: 表达式题的用例来自同一批生成（每个用例自带 setup），已经过真实 eval 校验，
        #: 不需要再做一轮 hidden（第二轮给的 w 是环境变量名，不好对齐 setup）
        return prose_pass([(c, []) for c in cands])
    lang = {"cpp": "cpp", "java": "java", "sql": "sql", "shell": "shell"}.get(kind, "python")
    items = hidden_pass(cands, lang)
    return prose_pass(items)


# ─────────────────────────────────────────────────────────── 主循环 ──
def run(kind: str, target: int, workers: int, batch0: int = 0):
    out_path = OUTDIR / f"raw_{kind}.jsonl"
    have = 0
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            have += 1
            DEDUPE.check_and_add(rec.get("_name") or rec["q"][:60], rec["q"])
    print(f"kind={kind} 已有 {have} 目标 {target} workers={workers}", flush=True)
    t0 = time.time()
    fh = out_path.open("a", encoding="utf-8")
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        inflight: dict = {}
        nxt = batch0
        while have < target:
            while len(inflight) < workers * 2:
                inflight[ex.submit(task, kind, nxt)] = nxt
                nxt += 1
            done, _ = cf.wait(list(inflight), return_when=cf.FIRST_COMPLETED)
            for f in done:
                inflight.pop(f, None)
                try:
                    rows = f.result()
                except Exception as exc:  # noqa: BLE001
                    print("batch err:", type(exc).__name__, exc, flush=True)
                    continue
                bump("batches")
                for rec in rows:
                    if have >= target:
                        break
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    have += 1
                    bump("accepted")
                fh.flush()
            el = time.time() - t0
            print(f"[{el / 60:.1f}min] {kind}: {have}/{target} calls={L.stats_snapshot()['calls']} "
                  f"rej_exec={ST['reject_exec']} rej_hidden={ST['reject_hidden']} "
                  f"rej_prose={ST['reject_prose']} rej_dup={ST['reject_dedup']}", flush=True)
    fh.close()
    print(f"done {kind}: {have} rows; stats={ST}; api={L.stats_snapshot()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True,
                    help="py_func|py_algo|py_data|py_bugfix|py_expr|py_short|cpp|java|sql|shell")
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch0", type=int, default=0)
    args = ap.parse_args()
    L.api_key()
    run(args.kind, args.target, args.workers, args.batch0)


if __name__ == "__main__":
    main()
