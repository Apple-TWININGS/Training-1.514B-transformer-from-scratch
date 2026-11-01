# -*- coding: utf-8 -*-
"""代码 drill：四语言短函数，**刻意避开考卷题**。

为什么单独一轮：`code` 是全项目唯一"喂了就有"的列 —— 期末 `L8` 7/8，而没喂代码的 `L5` 是 0/8、
期中 `L5` 0/25。所以这一块不是"要不要"，而是"喂什么、怎么喂"。

⚠️ **必须避开考卷**（等于不能把卷子喂进训练集）：
    期中 #116–#130：质数 / 反转字符串 / 回文 / 最大值 / 字符计数 / 交换 / 闰年 / 阶乘 / 去重 /
                   平均 / 偶数 / 大写 / 最大公约数 / 纯数字判断 / 时分秒换算
    期中 #260–#268、#298：两数之和 / 反转链表 / 有效括号 / 二分查找 / 快排 / 爬楼梯 / 字符频率 / 质数(Go)
    期末 #4091–#4098：括号配对 / 最长单词 / 第二大 / 字符串转整数 / 统计奇数 / 子串判断 /
                     切片平均 / 最小值下标

本文件用的题**全部是新的一组**：词频前 k、区间合并、移动平均、URL 参数解析、驼峰互转、
数组分段极值、字符串压缩、日期差、进制转换、去首尾空白、按长度排序、矩阵转置、
统计大写字母、删除指定字符、累加偶数位的数字……

答案统一「只给代码」——与考卷判据（认语言特征 + 可运行形态）一致，且刻意短（≤20 行）。

用法：python ops/recipes/_make_lesson_code_drill.py --out "D:\\my_projects\\_lesson9\\code_drill.jsonl"
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

#: (任务描述, {语言: 代码})
TASKS = [
    ("统计一个字符串里出现次数最多的前 k 个字符（返回字符列表）", {
        "py": "def top_k_chars(s, k):\n    from collections import Counter\n"
              "    return [c for c, _ in Counter(s).most_common(k)]",
        "cpp": "vector<char> topK(const string& s, int k) {\n    unordered_map<char,int> m;\n"
               "    for (char c : s) m[c]++;\n    vector<pair<int,char>> v;\n"
               "    for (auto& p : m) v.push_back({p.second, p.first});\n"
               "    sort(v.rbegin(), v.rend());\n    vector<char> r;\n"
               "    for (int i = 0; i < k && i < (int)v.size(); ++i) r.push_back(v[i].second);\n"
               "    return r;\n}",
        "java": "static List<Character> topK(String s, int k) {\n    Map<Character,Integer> m = new HashMap<>();\n"
                "    for (char c : s.toCharArray()) m.merge(c, 1, Integer::sum);\n"
                "    List<Map.Entry<Character,Integer>> e = new ArrayList<>(m.entrySet());\n"
                "    e.sort((a, b) -> b.getValue() - a.getValue());\n"
                "    List<Character> r = new ArrayList<>();\n"
                "    for (int i = 0; i < k && i < e.size(); i++) r.add(e.get(i).getKey());\n"
                "    return r;\n}",
        "go": "func topK(s string, k int) []rune {\n\tm := map[rune]int{}\n\tfor _, c := range s {\n\t\tm[c]++\n\t}\n"
              "\ttype kv struct{ c rune; n int }\n\tvar v []kv\n\tfor c, n := range m {\n\t\tv = append(v, kv{c, n})\n\t}\n"
              "\tsort.Slice(v, func(i, j int) bool { return v[i].n > v[j].n })\n"
              "\tr := []rune{}\n\tfor i := 0; i < k && i < len(v); i++ {\n\t\tr = append(r, v[i].c)\n\t}\n\treturn r\n}"}),
    ("合并一组闭区间，返回合并后的区间列表", {
        "py": "def merge_iv(iv):\n    iv = sorted(iv)\n    out = []\n    for a, b in iv:\n"
              "        if out and a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n"
              "        else:\n            out.append([a, b])\n    return out",
        "cpp": "vector<vector<int>> mergeIv(vector<vector<int>> iv) {\n    sort(iv.begin(), iv.end());\n"
               "    vector<vector<int>> out;\n    for (auto& p : iv) {\n"
               "        if (!out.empty() && p[0] <= out.back()[1]) out.back()[1] = max(out.back()[1], p[1]);\n"
               "        else out.push_back(p);\n    }\n    return out;\n}",
        "java": "static int[][] mergeIv(int[][] iv) {\n    Arrays.sort(iv, (a, b) -> a[0] - b[0]);\n"
                "    List<int[]> out = new ArrayList<>();\n    for (int[] p : iv) {\n"
                "        if (!out.isEmpty() && p[0] <= out.get(out.size()-1)[1])\n"
                "            out.get(out.size()-1)[1] = Math.max(out.get(out.size()-1)[1], p[1]);\n"
                "        else out.add(new int[]{p[0], p[1]});\n    }\n    return out.toArray(new int[0][]);\n}",
        "go": "func mergeIv(iv [][]int) [][]int {\n\tsort.Slice(iv, func(i, j int) bool { return iv[i][0] < iv[j][0] })\n"
              "\tout := [][]int{}\n\tfor _, p := range iv {\n"
              "\t\tif n := len(out); n > 0 && p[0] <= out[n-1][1] {\n"
              "\t\t\tif p[1] > out[n-1][1] {\n\t\t\t\tout[n-1][1] = p[1]\n\t\t\t}\n"
              "\t\t} else {\n\t\t\tout = append(out, []int{p[0], p[1]})\n\t\t}\n\t}\n\treturn out\n}"}),
    ("计算数组的移动平均，窗口为 k，返回同样长度的列表（不足 k 时用已有的平均）", {
        "py": "def moving_avg(a, k):\n    out, s = [], 0\n    for i, x in enumerate(a):\n"
              "        s += x\n        if i >= k:\n            s -= a[i - k]\n"
              "        out.append(s / min(i + 1, k))\n    return out",
        "cpp": "vector<double> movingAvg(vector<int>& a, int k) {\n    vector<double> out;\n"
               "    long long s = 0;\n    for (int i = 0; i < (int)a.size(); ++i) {\n        s += a[i];\n"
               "        if (i >= k) s -= a[i - k];\n        out.push_back((double)s / min(i + 1, k));\n    }\n    return out;\n}",
        "java": "static double[] movingAvg(int[] a, int k) {\n    double[] out = new double[a.length];\n"
                "    long s = 0;\n    for (int i = 0; i < a.length; i++) {\n        s += a[i];\n"
                "        if (i >= k) s -= a[i - k];\n        out[i] = (double) s / Math.min(i + 1, k);\n    }\n    return out;\n}",
        "go": "func movingAvg(a []int, k int) []float64 {\n\tout := make([]float64, 0, len(a))\n\tvar s int\n"
              "\tfor i, x := range a {\n\t\ts += x\n\t\tif i >= k {\n\t\t\ts -= a[i-k]\n\t\t}\n"
              "\t\tn := i + 1\n\t\tif n > k {\n\t\t\tn = k\n\t\t}\n\t\tout = append(out, float64(s)/float64(n))\n\t}\n\treturn out\n}"}),
    ("把驼峰命名的字符串转成下划线命名（例如 userName 转成 user_name）", {
        "py": "def camel_to_snake(s):\n    out = []\n    for ch in s:\n"
              "        if ch.isupper() and out:\n            out.append('_')\n"
              "        out.append(ch.lower())\n    return ''.join(out)",
        "cpp": "string camelToSnake(const string& s) {\n    string o;\n    for (char c : s) {\n"
               "        if (isupper(c) && !o.empty()) o += '_';\n        o += (char)tolower(c);\n    }\n    return o;\n}",
        "java": "static String camelToSnake(String s) {\n    StringBuilder o = new StringBuilder();\n"
                "    for (char c : s.toCharArray()) {\n        if (Character.isUpperCase(c) && o.length() > 0) o.append('_');\n"
                "        o.append(Character.toLowerCase(c));\n    }\n    return o.toString();\n}",
        "go": "func camelToSnake(s string) string {\n\tvar b strings.Builder\n\tfor _, c := range s {\n"
              "\t\tif c >= 'A' && c <= 'Z' && b.Len() > 0 {\n\t\t\tb.WriteByte('_')\n\t\t}\n"
              "\t\tb.WriteRune(unicode.ToLower(c))\n\t}\n\treturn b.String()\n}"}),
    ("解析 URL 里的查询参数，返回键值对（不依赖库，自己切分）", {
        "py": "def parse_query(url):\n    if '?' not in url:\n        return {}\n"
              "    q = url.split('?', 1)[1].split('#')[0]\n    d = {}\n"
              "    for kv in q.split('&'):\n        if '=' in kv:\n            k, v = kv.split('=', 1)\n"
              "            d[k] = v\n    return d",
        "cpp": "map<string,string> parseQuery(const string& url) {\n    map<string,string> d;\n"
               "    auto q = url.find('?');\n    if (q == string::npos) return d;\n"
               "    string s = url.substr(q + 1);\n    size_t i = 0;\n    while (i < s.size()) {\n"
               "        auto amp = s.find('&', i);\n        string kv = s.substr(i, amp - i);\n"
               "        auto eq = kv.find('=');\n        if (eq != string::npos) d[kv.substr(0, eq)] = kv.substr(eq + 1);\n"
               "        if (amp == string::npos) break;\n        i = amp + 1;\n    }\n    return d;\n}",
        "java": "static Map<String,String> parseQuery(String url) {\n    Map<String,String> d = new LinkedHashMap<>();\n"
                "    int q = url.indexOf('?');\n    if (q < 0) return d;\n"
                "    for (String kv : url.substring(q + 1).split(\"&\")) {\n        int e = kv.indexOf('=');\n"
                "        if (e > 0) d.put(kv.substring(0, e), kv.substring(e + 1));\n    }\n    return d;\n}",
        "go": "func parseQuery(url string) map[string]string {\n\td := map[string]string{}\n"
              "\ti := strings.Index(url, \"?\")\n\tif i < 0 {\n\t\treturn d\n\t}\n"
              "\tfor _, kv := range strings.Split(url[i+1:], \"&\") {\n"
              "\t\tif j := strings.Index(kv, \"=\"); j > 0 {\n\t\t\td[kv[:j]] = kv[j+1:]\n\t\t}\n\t}\n\treturn d\n}"}),
    ("输入两个日期（年月日），返回相差多少天（自己算，不用库函数）", {
        "py": "def days_between(d1, d2):\n    def to_days(d):\n        y, m, dd = d\n"
              "        days = (y - 1) * 365 + (y - 1) // 4 - (y - 1) // 100 + (y - 1) // 400\n"
              "        tab = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]\n"
              "        days += tab[m - 1] + dd\n        if m > 2 and (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)):\n"
              "            days += 1\n        return days\n    return abs(to_days(d1) - to_days(d2))",
        "cpp": "int toDays(int y, int m, int d) {\n    static int tab[] = {0,31,59,90,120,151,181,212,243,273,304,334};\n"
               "    int days = (y-1)*365 + (y-1)/4 - (y-1)/100 + (y-1)/400 + tab[m-1] + d;\n"
               "    if (m > 2 && (y%4==0 && (y%100!=0 || y%400==0))) days++;\n    return days;\n}\n\n"
               "int daysBetween(int y1,int m1,int d1,int y2,int m2,int d2) {\n    return abs(toDays(y1,m1,d1) - toDays(y2,m2,d2));\n}",
        "java": "static int toDays(int y, int m, int d) {\n    int[] tab = {0,31,59,90,120,151,181,212,243,273,304,334};\n"
                "    int days = (y-1)*365 + (y-1)/4 - (y-1)/100 + (y-1)/400 + tab[m-1] + d;\n"
                "    if (m > 2 && (y%4==0 && (y%100!=0 || y%400==0))) days++;\n    return days;\n}\n\n"
                "static int daysBetween(int y1,int m1,int d1,int y2,int m2,int d2) {\n    return Math.abs(toDays(y1,m1,d1) - toDays(y2,m2,d2));\n}",
        "go": "func toDays(y, m, d int) int {\n\ttab := []int{0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334}\n"
              "\tdays := (y-1)*365 + (y-1)/4 - (y-1)/100 + (y-1)/400 + tab[m-1] + d\n"
              "\tif m > 2 && y%4 == 0 && (y%100 != 0 || y%400 == 0) {\n\t\tdays++\n\t}\n\treturn days\n}\n\n"
              "func daysBetween(y1, m1, d1, y2, m2, d2 int) int {\n\tr := toDays(y1, m1, d1) - toDays(y2, m2, d2)\n"
              "\tif r < 0 {\n\t\treturn -r\n\t}\n\treturn r\n}"}),
    ("去掉字符串首尾的空白字符（自己写，不用 trim）", {
        "py": "def my_trim(s):\n    i, j = 0, len(s) - 1\n    while i <= j and s[i].isspace():\n        i += 1\n"
              "    while j >= i and s[j].isspace():\n        j -= 1\n    return s[i:j + 1]",
        "cpp": "string myTrim(const string& s) {\n    int i = 0, j = (int)s.size() - 1;\n"
               "    while (i <= j && isspace((unsigned char)s[i])) ++i;\n"
               "    while (j >= i && isspace((unsigned char)s[j])) --j;\n    return s.substr(i, j - i + 1);\n}",
        "java": "static String myTrim(String s) {\n    int i = 0, j = s.length() - 1;\n"
                "    while (i <= j && Character.isWhitespace(s.charAt(i))) i++;\n"
                "    while (j >= i && Character.isWhitespace(s.charAt(j))) j--;\n    return s.substring(i, j + 1);\n}",
        "go": "func myTrim(s string) string {\n\ti, j := 0, len(s)-1\n"
              "\tfor i <= j && unicode.IsSpace(rune(s[i])) {\n\t\ti++\n\t}\n"
              "\tfor j >= i && unicode.IsSpace(rune(s[j])) {\n\t\tj--\n\t}\n\treturn s[i : j+1]\n}"}),
    ("统计一个字符串里大写字母的个数", {
        "py": "def count_upper(s):\n    return sum(1 for c in s if 'A' <= c <= 'Z')",
        "cpp": "int countUpper(const string& s) {\n    int n = 0;\n    for (char c : s) if (c >= 'A' && c <= 'Z') ++n;\n    return n;\n}",
        "java": "static int countUpper(String s) {\n    int n = 0;\n    for (char c : s.toCharArray()) if (c >= 'A' && c <= 'Z') n++;\n    return n;\n}",
        "go": "func countUpper(s string) int {\n\tn := 0\n\tfor _, c := range s {\n"
              "\t\tif c >= 'A' && c <= 'Z' {\n\t\t\tn++\n\t\t}\n\t}\n\treturn n\n}"}),
    ("删除字符串里所有指定的字符", {
        "py": "def drop_char(s, ch):\n    return ''.join(c for c in s if c != ch)",
        "cpp": "string dropChar(const string& s, char ch) {\n    string o;\n    for (char c : s) if (c != ch) o += c;\n    return o;\n}",
        "java": "static String dropChar(String s, char ch) {\n    StringBuilder o = new StringBuilder();\n"
                "    for (char c : s.toCharArray()) if (c != ch) o.append(c);\n    return o.toString();\n}",
        "go": "func dropChar(s string, ch rune) string {\n\tvar b strings.Builder\n\tfor _, c := range s {\n"
              "\t\tif c != ch {\n\t\t\tb.WriteRune(c)\n\t\t}\n\t}\n\treturn b.String()\n}"}),
    ("把整数转换成指定进制（2 到 16）的字符串，不用库函数", {
        "py": "def to_base(n, b):\n    if n == 0:\n        return '0'\n    d = '0123456789abcdef'\n    out = []\n"
              "    while n:\n        out.append(d[n % b])\n        n //= b\n    return ''.join(reversed(out))",
        "cpp": "string toBase(int n, int b) {\n    if (!n) return \"0\";\n    const char* d = \"0123456789abcdef\";\n"
               "    string o;\n    while (n) { o += d[n % b]; n /= b; }\n    reverse(o.begin(), o.end());\n    return o;\n}",
        "java": "static String toBase(int n, int b) {\n    if (n == 0) return \"0\";\n"
                "    String d = \"0123456789abcdef\";\n    StringBuilder o = new StringBuilder();\n"
                "    while (n > 0) { o.append(d.charAt(n % b)); n /= b; }\n    return o.reverse().toString();\n}",
        "go": "func toBase(n, b int) string {\n\tif n == 0 {\n\t\treturn \"0\"\n\t}\n"
              "\tconst d = \"0123456789abcdef\"\n\to := []byte{}\n\tfor n > 0 {\n"
              "\t\to = append(o, d[n%b])\n\t\tn /= b\n\t}\n\tfor i, j := 0, len(o)-1; i < j; i, j = i+1, j-1 {\n"
              "\t\to[i], o[j] = o[j], o[i]\n\t}\n\treturn string(o)\n}"}),
    ("把二维列表按行转置，返回新的二维列表", {
        "py": "def transpose(m):\n    if not m:\n        return []\n    return [list(row) for row in zip(*m)]",
        "cpp": "vector<vector<int>> transpose(vector<vector<int>> m) {\n    if (m.empty()) return {};\n"
               "    int R = m.size(), C = m[0].size();\n    vector<vector<int>> o(C, vector<int>(R));\n"
               "    for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) o[j][i] = m[i][j];\n    return o;\n}",
        "java": "static int[][] transpose(int[][] m) {\n    if (m.length == 0) return new int[0][];\n"
                "    int R = m.length, C = m[0].length;\n    int[][] o = new int[C][R];\n"
                "    for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) o[j][i] = m[i][j];\n    return o;\n}",
        "go": "func transpose(m [][]int) [][]int {\n\tif len(m) == 0 {\n\t\treturn nil\n\t}\n"
              "\tR, C := len(m), len(m[0])\n\to := make([][]int, C)\n\tfor j := 0; j < C; j++ {\n"
              "\t\to[j] = make([]int, R)\n\t\tfor i := 0; i < R; i++ {\n\t\t\to[j][i] = m[i][j]\n\t\t}\n\t}\n\treturn o\n}"}),
    ("求数组里最大的两个数之和（要求一次遍历）", {
        "py": "def top2_sum(a):\n    x = y = float('-inf')\n    for v in a:\n"
              "        if v > x:\n            x, y = v, x\n        elif v > y:\n            y = v\n    return x + y",
        "cpp": "int top2Sum(vector<int>& a) {\n    int x = INT_MIN, y = INT_MIN;\n    for (int v : a) {\n"
               "        if (v > x) { y = x; x = v; } else if (v > y) y = v;\n    }\n    return x + y;\n}",
        "java": "static int top2Sum(int[] a) {\n    int x = Integer.MIN_VALUE, y = Integer.MIN_VALUE;\n"
                "    for (int v : a) {\n        if (v > x) { y = x; x = v; } else if (v > y) y = v;\n    }\n    return x + y;\n}",
        "go": "func top2Sum(a []int) int {\n\tx, y := math.MinInt, math.MinInt\n\tfor _, v := range a {\n"
              "\t\tif v > x {\n\t\t\ty, x = x, v\n\t\t} else if v > y {\n\t\t\ty = v\n\t\t}\n\t}\n\treturn x + y\n}"}),
]
LANG_ALIAS = {"py": "Python", "cpp": "C++", "java": "Java", "go": "Go"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=2, help="每个任务每种语言出几条（问法变体）")
    ap.add_argument("--seed", type=int, default=20261019)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    ASK = ["用 {L} 写一个函数：{t}。只给代码。",
           "写一段 {L} 代码实现：{t}。不要解释。",
           "用 {L} 实现下面的需求，只输出代码：{t}",
           "请用 {L} 完成这个函数，只给代码不解释：{t}"]
    rows = []
    for qi, (task, codes) in enumerate(TASKS):
        for lang, code in codes.items():
            for r in range(a.repeat):
                q = rng.choice(ASK).format(L=LANG_ALIAS[lang], t=task)
                rows.append({"bucket": f"code_drill_{lang}", "q": q, "a": code})
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    import collections
    #: 自检：**不许出现考卷题的关键词**（那条规矩只能靠机器守，肉眼会漏）
    banned = ("质数", "素数", "回文", "反转字符串", "冒泡", "闰年", "阶乘", "最大公约数",
              "两数之和", "有效括号", "反转链表", "爬楼梯", "二分查找", "快速排序", "括号",
              "最长单词", "第二大", "字符串转整数", "统计奇数", "子串", "切片平均", "最小值下标")
    hits = [b for b in banned if any(b in r["q"] or b in r["a"] for r in rows)]
    assert not hits, f"出现了考卷题的关键词：{hits}"
    print(f"{len(rows)} 条 → {out} · {dict(collections.Counter(r['bucket'] for r in rows))} "
          f"· {len(TASKS)} 个任务 × 4 语言")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
