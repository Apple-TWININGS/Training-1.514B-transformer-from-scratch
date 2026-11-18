# -*- coding: utf-8 -*-
"""code 题改写：q 换句式、gold 换变量名/写法（函数名保留），check 只留 len_max。

judge_code 不读 `check.all`（只 ast.parse + 函数名 + code_tests 执行），所以
check 简化不影响打分；这样也消掉 check 里的长关键词。
"""
from __future__ import annotations

CODE = {
    181: [("设 t 为字符串 \"python\"，请用一行表达式得到它的逆序。", "```python\nt[::-1]\n```"),
          ("已知 t = \"python\"，写出把它倒过来的单行表达式。", "```python\n''.join(reversed(t))\n```")],
    182: [("已知 n = 17，用一行表达式判断它是不是偶数，返回布尔值。", "```python\nn % 2 == 0\n```"),
          ("设 n 为 17，写出判断奇偶的单行布尔表达式。", "```python\nnot n & 1\n```")],
    183: [("定义函数 rev(s)，返回 s 的反转结果。", "```python\ndef rev(s):\n    out = list(s)\n    out.reverse()\n    return ''.join(out)\n```"),
          ("实现 rev(s)：把传入字符串倒序后返回。", "```python\ndef rev(s):\n    return s[::-1]\n```")],
    184: [("实现 count_x(lst, x)：数出 x 在 lst 中出现的次数，不得用 count。", "```python\ndef count_x(lst, x):\n    k = 0\n    for v in lst:\n        if v == x:\n            k += 1\n    return k\n```"),
          ("写 count_x(lst, x)，统计 x 的出现次数（禁用 count 方法）。", "```python\ndef count_x(lst, x):\n    return sum(1 for v in lst if v == x)\n```")],
    185: [("实现 sum_even(nums)：把 nums 里的偶数加起来返回。", "```python\ndef sum_even(nums):\n    s = 0\n    for z in nums:\n        if not z % 2:\n            s += z\n    return s\n```"),
          ("写 sum_even(nums)，求所有偶数元素之和。", "```python\ndef sum_even(nums):\n    return sum(z for z in nums if z % 2 == 0)\n```")],
    186: [("实现 get_age(d, name)：返回 d 里 name 的年龄，没有就返回 None。", "```python\ndef get_age(d, name):\n    return d[name] if name in d else None\n```"),
          ("写 get_age(d, name)，按姓名取年龄，缺失时给 None。", "```python\ndef get_age(d, name):\n    return d.get(name)\n```")],
    187: [("输入整数 n，判断是否回文数，输出 True/False；禁止转字符串，必须用 % 和 //。", "```python\ndef is_palindrome(n):\n    if n < 0:\n        return False\n    x, y = n, 0\n    while x:\n        y = y * 10 + x % 10\n        x //= 10\n    return y == n\n```")],
    194: [("把字符串 s 反转，写出表达式。", "```python\ns[::-1]\n```"),
          ("写出得到 s 逆序的表达式。", "```python\n''.join(reversed(s))\n```")],
    195: [("统计列表 a 里元素 x 的个数，写出表达式。", "```python\na.count(x)\n```"),
          ("写出求 x 在 a 中出现次数的表达式。", "```python\nsum(1 for v in a if v == x)\n```")],
    196: [("写出判断整数 n 是否为偶数的表达式。", "```python\nn % 2 == 0\n```"),
          ("给 n，写一个返回奇偶布尔值的表达式。", "```python\nnot n & 1\n```")],
    197: [("用一行列表推导式生成 1 到 n 的平方列表。", "```python\n[k*k for k in range(1, n+1)]\n```"),
          ("写出 1..n 平方数的一行推导式。", "```python\n[k**2 for k in range(1, n+1)]\n```")],
    198: [("遍历字典 d 并同时取出键和值，写出 for 循环头部（含冒号）。", "```python\nd = {}\nfor k, v in d.items():\n    pass\n```")],
    199: [("实现 rev_str(s)，返回 s 的逆序；不得用内置 reversed()。", "```python\ndef rev_str(s):\n    return s[::-1]\n```"),
          ("写 rev_str(s)：把字符串倒过来返回（禁用 reversed）。", "```python\ndef rev_str(s):\n    return s[len(s)-1::-1]\n```")],
    200: [("实现 even_only(nums)：返回只含偶数的新列表，保持原顺序。", "```python\ndef even_only(nums):\n    return [z for z in nums if z % 2 == 0]\n```"),
          ("写 even_only(nums)，筛出所有偶数。", "```python\ndef even_only(nums):\n    out = []\n    for z in nums:\n        if z % 2 == 0:\n            out.append(z)\n    return out\n```")],
    201: [("实现 count_char(s, c)：返回字符 c 在 s 中出现的次数。", "```python\ndef count_char(s, c):\n    return sum(1 for ch in s if ch == c)\n```"),
          ("写 count_char(s, c)，统计字符出现次数。", "```python\ndef count_char(s, c):\n    return s.count(c)\n```")],
    259: [("实现 max_of_three(a, b, c)，返回三个数中的最大值。", "```python\ndef max_of_three(a, b, c):\n    return max(a, b, c)\n```"),
          ("写 max_of_three(a, b, c)，取三者最大。", "```python\ndef max_of_three(a, b, c):\n    m = a\n    if b > m:\n        m = b\n    if c > m:\n        m = c\n    return m\n```")],
    260: [("给定字符串 s，统计字符 'a' 出现的次数。", "```python\ndef count_a(s):\n    return s.count('a')\n```")],
    261: [("给定列表 nums，返回所有元素之和。", "```python\ndef total(nums):\n    return sum(nums)\n```"),
          ("写 total(nums)，求列表元素总和。", "```python\ndef total(nums):\n    s = 0\n    for z in nums:\n        s += z\n    return s\n```")],
    262: [("实现 count_vowels(s)：统计 a/e/i/o/u 的个数，不区分大小写。", "```python\ndef count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in 'aeiou')\n```"),
          ("写 count_vowels(s)，数出元音字母数量（忽略大小写）。", "```python\ndef count_vowels(s):\n    n = 0\n    for ch in s.lower():\n        if ch in 'aeiou':\n            n += 1\n    return n\n```")],
    263: [("实现 fizzbuzz(n)：1..n 中 3 的倍数换 Fizz、5 的倍数换 Buzz、15 的倍数换 FizzBuzz，其余保留整数。", "```python\ndef fizzbuzz(n):\n    out = []\n    for z in range(1, n+1):\n        if z % 15 == 0:\n            out.append('FizzBuzz')\n        elif z % 3 == 0:\n            out.append('Fizz')\n        elif z % 5 == 0:\n            out.append('Buzz')\n        else:\n            out.append(z)\n    return out\n```")],
    264: [("实现 word_freq(text)：按空白切词，返回每个词出现次数的字典（区分大小写）。", "```python\ndef word_freq(text):\n    d = {}\n    for w in text.split():\n        d[w] = d.get(w, 0) + 1\n    return d\n```")],
    265: [("实现 flatten(matrix)：把二维列表展平成一维。", "```python\ndef flatten(matrix):\n    out = []\n    for row in matrix:\n        out.extend(row)\n    return out\n```"),
          ("写 flatten(matrix)，把列表的列表摊平。", "```python\ndef flatten(matrix):\n    return [z for row in matrix for z in row]\n```")],
    266: [("给定 s = 'hello world'，统计字母 'l' 的个数，赋给 c 并打印。", "```python\ns = 'hello world'\nc = s.count('l')\nprint(c)\n```")],
    267: [("给定 a = [1, 2, 3, 4, 5]，用切片反转，赋给 r 并打印。", "```python\na = [1, 2, 3, 4, 5]\nr = a[::-1]\nprint(r)\n```"),
          ("把列表 a 倒过来存到 r，再打印 r。", "```python\na = [1, 2, 3, 4, 5]\nr = list(reversed(a))\nprint(r)\n```")],
    284: [("实现 palindrome_numbers(nums)：返回其中所有回文数，保持原相对顺序。", "```python\ndef palindrome_numbers(nums):\n    out = []\n    for z in nums:\n        s = str(z)\n        if s == s[::-1]:\n            out.append(z)\n    return out\n```")],
}


def variants(item, n=4):
    """返回 [(q, gold), ...]；check 统一简化为 len_max。"""
    base = CODE.get(int(item["id"]))
    if base:
        return base
    return [(item["q"], "")]


def check(item):
    return {"len_max": 200}
