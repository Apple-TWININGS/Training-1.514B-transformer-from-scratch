# -*- coding: utf-8 -*-
"""零 API 成本的模板题生成器：SQL（建表/聚合/JOIN/子查询/索引/事务）+ Shell。

和 `_gen_code_sft_v2.py` 的区别：
  - 不出题给大模型，而是**程序化构造**题目 + 参考实现 + 独立算出来的期望结果；
  - 每条仍然**真执行验证**：SQL 走 sqlite3，Shell 走 bash 子进程；
  - 散文（一句话思路 + 关键边界）由模板生成，过 `check_prose` 同一套闸门；
  - 题目里带具体 schema / 输入样例，所以同模板的不同实例题面差异足够大。

产物：`.cache/code_sft_v2/raw_sql_tmpl.jsonl`、`raw_shell_tmpl.jsonl`

用法：
    python ops/sft/_gen_code_templates.py --sql 250 --shell 250
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _code_sft_lib as L  # noqa: E402

ROOT = L.ROOT
OUTDIR = ROOT / ".cache" / "code_sft_v2"
OUTDIR.mkdir(parents=True, exist_ok=True)

CITIES = ["beijing", "shanghai", "guangzhou", "shenzhen", "hangzhou", "chengdu"]
NAMES = ["alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi",
         "ivan", "judy", "ken", "lily", "mike", "nina", "oscar", "peggy"]
WORDS = ["error", "warn", "info", "debug", "trace", "retry", "timeout", "cache",
         "auth", "upload", "download", "index", "query", "commit", "reject", "accept"]
FILES = ["app.log", "db.log", "api.log", "worker.log", "gateway.log", "cron.log"]


def sql_repr(s: str) -> str:
    return repr(s)


# ═══════════════════════════════════════════════════════════════ SQL 模板 ══
def gen_schema_orders(rng: random.Random, n: int, table: str = "orders",
                      user_id_min: int = 1, user_id_max: int = 6) -> tuple[str, list]:
    rows = []
    for i in range(1, n + 1):
        rows.append((i, rng.randint(user_id_min, user_id_max),
                     round(rng.uniform(5, 500), 2), rng.choice(["paid", "new", "refunded"])))
    ddl = (f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, "
           f"amount REAL NOT NULL, status TEXT NOT NULL);")
    vals = ",".join(f"({i},{u},{a},'{s}')" for i, u, a, s in rows)
    schema = ddl + f"\nINSERT INTO {table} VALUES {vals};"
    return schema, rows


def gen_schema_users(rng: random.Random, n: int, table: str = "users",
                     start: int = 1) -> tuple[str, list]:
    chosen = rng.sample(NAMES, min(n, len(NAMES)))
    rows = []
    for k, name in enumerate(chosen):
        rows.append((start + k, name, rng.choice(CITIES)))
    ddl = f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL);"
    vals = ",".join(f"({i},'{nm}','{c}')" for i, nm, c in rows)
    schema = ddl + f"\nINSERT INTO {table} VALUES {vals};"
    return schema, rows


def _prose_sql(rng: random.Random, kind: str) -> tuple[str, str]:
    ideas = {
        "ddl": ["按列定义逐条写 CREATE TABLE，主键/非空/默认值照抄",
                "CREATE TABLE 里逐列声明类型与 NOT NULL、DEFAULT 约束",
                "用 CREATE TABLE 一次声明列类型和列约束"],
        "agg": ["GROUP BY 城市后 COUNT 与 SUM 聚合，ORDER BY 排序",
                "WHERE 过滤后 GROUP BY 分组，COUNT/SUM 聚合再排序",
                "按分组键 GROUP BY，聚合函数算 COUNT 与 ROUND(SUM)"],
        "join": ["两表 JOIN 后按城市 GROUP BY 计数，ORDER BY 排序",
                 "ON 条件连接两表，LEFT JOIN 保留无匹配行再 COUNT",
                 "JOIN 后 GROUP BY 聚合计数，NULL 用 COUNT(col) 不计"],
        "sub": ["子查询先算集合，外层 WHERE + IN/比较 筛选后排序",
                "用 IN 子查询取用户集合，外层按 name 排序输出",
                "标量子查询算平均值，外层 WHERE 比较大小"],
        "index": ["CREATE INDEX 在目标列上建索引，列顺序照题面",
                  "CREATE INDEX 指定表与列，索引名按题面固定"],
        "txn": ["BEGIN 开启事务，INSERT 后 ROLLBACK/COMMIT 控制落库",
                "用事务包住两条 INSERT，再用 ROLLBACK 或 COMMIT 收尾"],
    }
    bounds = {
        "ddl": ["主键/非空/默认值约束，插错报错",
                "NOT NULL 插 NULL 报错，默认值仅省略列时生效",
                "TEXT 列可存空串，与 NULL 不同"],
        "agg": ["空表返回 0 行，SUM 为 NULL 需兜底",
                "金额保留两位小数，并列按分组键升序",
                "COUNT(*) 含全组，COUNT(col) 跳过 NULL"],
        "join": ["LEFT JOIN 无匹配时 COUNT(col) 为 0",
                 "INNER JOIN 丢掉没有订单的城市",
                 "ON 条件写错会变笛卡尔积，行数暴涨"],
        "sub": ["子查询空集时 IN 恒假，返回 0 行",
                "平均值为 NULL 时比较全假",
                "IN 子查询自动去重，重复 user_id 不影响"],
        "index": ["同名索引重复创建会报错",
                  "索引列不存在时报错"],
        "txn": ["ROLLBACK 不留行，COMMIT 才落库",
                "事务中途报错需显式 ROLLBACK"],
    }
    return rng.choice(ideas[kind]), rng.choice(bounds[kind])


def _mk_sql(name: str, desc: str, schema: str, answer: str, tests: list[str],
            idea: str, boundary: str, src: str) -> dict:
    q = (f"{desc}\n建表与数据：\n```sql\n{schema}\n```\n"
         f"只写一条或多条 SQL 语句，不要解释、不要输出 markdown。")
    a = L.render_answer(idea, answer, boundary, "sql")
    return {"q": q, "a": a, "tests": tests, "lang": "sql", "src": src}


def tmpl_ddl(rng: random.Random, i: int) -> dict:
    kind = rng.choice(["orders", "accounts", "scores", "events"])
    table = f"{kind}_{rng.randint(10, 99)}"
    cols = []
    ncol = rng.randint(3, 5)
    pool = [("id", "INTEGER PRIMARY KEY"), ("owner", "TEXT NOT NULL"),
            ("amount", "REAL NOT NULL DEFAULT 0"), ("status", "TEXT NOT NULL DEFAULT 'new'"),
            ("score", "INTEGER NOT NULL"), ("note", "TEXT"), ("created_at", "TEXT NOT NULL")]
    rng.shuffle(pool)
    cols = pool[:ncol]
    if not any(c[0] == "id" for c in cols):
        cols.insert(0, ("id", "INTEGER PRIMARY KEY"))
    coldefs = ", ".join(f"{n} {t}" for n, t in cols)
    answer = f"CREATE TABLE {table} ({coldefs});"
    #: 用参考 DDL 在 sqlite 里建表后读 PRAGMA，得到期望结构（独立于模型答案）
    import sqlite3
    con = sqlite3.connect(":memory:")
    con.executescript(answer)
    expected = [list(r) for r in con.execute(f"PRAGMA table_info('{table}')").fetchall()]
    con.close()
    verify_table = f"PRAGMA table_info('{table}')"
    verify_exists = "SELECT name FROM sqlite_master WHERE type='table'"
    tests = [f"assert _s('', ANSWER, {sql_repr(verify_table)}) == {expected!r}",
             f"assert _s('', ANSWER, {sql_repr(verify_exists)}) == [['{table}']]"]
    desc = f"用 SQLite 建一张表 {table}，列定义依次为：{'、'.join(f'{n} {t}' for n, t in cols)}。"
    idea, bd = _prose_sql(rng, "ddl")
    return _mk_sql(f"ddl_{table}", desc, "-- 空库，直接建表 --", answer, tests, idea, bd,
                   "tmpl_sql_ddl")


def _agg_expected(rows: list, mode: str) -> list[list]:
    groups: dict[int, list] = {}
    for _, u, a, _s in rows:
        groups.setdefault(u, []).append(a)
    if mode == "count_sum":
        exp = [[u, len(v), round(sum(v), 2)] for u, v in groups.items()]
        exp.sort(key=lambda r: (-r[1], r[0]))
    elif mode == "sum_only":
        exp = [[u, round(sum(v), 2)] for u, v in groups.items()]
        exp.sort(key=lambda r: (-r[1], r[0]))
    elif mode == "count_only":
        exp = [[u, len(v)] for u, v in groups.items()]
        exp.sort(key=lambda r: (-r[1], r[0]))
    else:
        exp = [[u, round(max(v), 2), round(min(v), 2)] for u, v in groups.items()]
        exp.sort(key=lambda r: r[0])
    return exp


AGG_SQL = {
    "count_sum": ("SELECT user_id, COUNT(*), ROUND(SUM(amount), 2) FROM orders "
                  "GROUP BY user_id ORDER BY 2 DESC, 1 ASC;",
                  "按 user_id 分组，统计每组订单数和金额合计（合计保留两位小数），按订单数降序、user_id 升序排列。"),
    "sum_only": ("SELECT user_id, ROUND(SUM(amount), 2) FROM orders "
                 "GROUP BY user_id ORDER BY 2 DESC, 1 ASC;",
                 "按 user_id 汇总金额（保留两位小数），按金额降序、user_id 升序排列。"),
    "count_only": ("SELECT user_id, COUNT(*) FROM orders GROUP BY user_id ORDER BY 2 DESC, 1 ASC;",
                   "统计每个 user_id 的订单数，按订单数降序、user_id 升序排列。"),
    "max_min": ("SELECT user_id, ROUND(MAX(amount), 2), ROUND(MIN(amount), 2) FROM orders "
                "GROUP BY user_id ORDER BY 1 ASC;",
                "按 user_id 分组返回最大金额和最小金额（都保留两位小数），按 user_id 升序排列。"),
}


def tmpl_agg(rng: random.Random, i: int) -> dict:
    n = rng.randint(8, 18)
    schema, rows = gen_schema_orders(rng, n)
    mode = rng.choice(list(AGG_SQL))
    answer, tail = AGG_SQL[mode]
    desc = "写一条 SQLite 查询：" + tail
    exp = _agg_expected(rows, mode)
    #: 第二条测试：追加一行数据后重新计算，答案仍要对（真覆盖，不是同义反复）
    extra = rng.randint(1, 6)
    schema2 = schema + f"\nINSERT INTO orders VALUES ({n + 1},{extra},99.5,'paid');"
    rows2 = rows + [(n + 1, extra, 99.5, "paid")]
    exp2 = _agg_expected(rows2, mode)
    tests = [f"assert _q({schema!r}, ANSWER) == {exp!r}",
             f"assert _q({schema2!r}, ANSWER) == {exp2!r}"]
    idea, bd = _prose_sql(rng, "agg")
    return _mk_sql(f"agg_{mode}_{i}", desc, schema, answer, tests, idea, bd, "tmpl_sql_agg")

def tmpl_join(rng: random.Random, i: int) -> dict:
    n_users = rng.randint(3, 6)
    us, users = gen_schema_users(rng, n_users)
    n_orders = rng.randint(6, 14)
    schema_o, orders = gen_schema_orders(rng, n_orders, user_id_min=1, user_id_max=n_users)
    schema = us + "\n" + schema_o
    mode = rng.choice(["inner_count", "left_count", "paid_sum"])
    if mode == "inner_count":
        from collections import Counter
        cnt = Counter(o[1] for o in orders)
        exp = [[u[1], cnt.get(u[0], 0)] for u in users if cnt.get(u[0], 0) > 0]
        exp.sort(key=lambda r: (-r[1], r[0]))
        answer = ("SELECT u.name, COUNT(o.id) FROM users u JOIN orders o ON o.user_id = u.id "
                  "GROUP BY u.name ORDER BY 2 DESC, 1 ASC;")
        desc = ("写一条 SQLite 查询：连接 users 与 orders，统计每个用户的订单数（没订单的用户不出现），"
                "按订单数降序、用户名升序排列。")
    elif mode == "left_count":
        from collections import Counter
        cnt = Counter(o[1] for o in orders)
        exp = [[u[1], cnt.get(u[0], 0)] for u in users]
        exp.sort(key=lambda r: (-r[1], r[0]))
        answer = ("SELECT u.name, COUNT(o.id) FROM users u LEFT JOIN orders o ON o.user_id = u.id "
                  "GROUP BY u.name ORDER BY 2 DESC, 1 ASC;")
        desc = ("写一条 SQLite 查询：左连接 users 与 orders，统计每个用户的订单数（没订单的用户计 0），"
                "按订单数降序、用户名升序排列。")
    else:
        exp_map: dict[str, float] = {}
        for o in orders:
            if o[3] == "paid":
                nm = users[o[1] - 1][1]
                exp_map[nm] = exp_map.get(nm, 0.0) + o[2]
        exp = [[nm, round(v, 2)] for nm, v in exp_map.items()]
        exp.sort(key=lambda r: (-r[1], r[0]))
        answer = ("SELECT u.name, ROUND(SUM(o.amount), 2) FROM users u JOIN orders o "
                  "ON o.user_id = u.id WHERE o.status = 'paid' GROUP BY u.name ORDER BY 2 DESC, 1 ASC;")
        desc = ("写一条 SQLite 查询：只统计 status='paid' 的订单，按用户汇总金额（保留两位小数），"
                "按金额降序、用户名升序排列。")
    tests = [f"assert _q({schema!r}, ANSWER) == {exp!r}"]
    tests.append(f"assert _q({schema!r}, ANSWER) == {exp!r}  # 幂等")
    idea, bd = _prose_sql(rng, "join")
    return _mk_sql(f"join_{mode}_{i}", desc, schema, answer, tests, idea, bd, "tmpl_sql_join")


def tmpl_subquery(rng: random.Random, i: int) -> dict:
    n_users = rng.randint(4, 6)
    us, users = gen_schema_users(rng, n_users)
    n_orders = rng.randint(6, 14)
    schema_o, orders = gen_schema_orders(rng, n_orders, user_id_min=1, user_id_max=n_users)
    schema = us + "\n" + schema_o
    mode = rng.choice(["above_amount", "above_avg", "user_total"])
    thr = rng.choice([50, 100, 150, 200])
    if mode == "above_amount":
        ids = sorted({o[1] for o in orders if o[2] > thr})
        names = sorted(users[uid - 1][1] for uid in ids)
        answer = (f"SELECT name FROM users WHERE id IN "
                  f"(SELECT user_id FROM orders WHERE amount > {thr}) ORDER BY name ASC;")
        exp = [[nm] for nm in names]
        desc = (f"写一条 SQLite 查询：用子查询找出至少有一单金额大于 {thr} 的用户名，按用户名升序排列。")
    elif mode == "above_avg":
        avg = L.sql_rows(schema, "SELECT AVG(amount) FROM orders")[0][0]
        sel = sorted([o for o in orders if o[2] > avg], key=lambda r: (-r[2], r[0]))
        answer = ("SELECT id FROM orders WHERE amount > (SELECT AVG(amount) FROM orders) "
                  "ORDER BY amount DESC, id ASC;")
        exp = [[o[0]] for o in sel]
        desc = "写一条 SQLite 查询：用标量子查询取平均金额，返回金额高于平均值的所有订单 id，按金额降序、id 升序排列。"
    else:
        tot: dict[int, float] = {}
        for o in orders:
            tot[o[1]] = round(tot.get(o[1], 0.0) + o[2], 2)
        sel = sorted([(users[uid - 1][1], v) for uid, v in tot.items() if v > thr],
                     key=lambda r: (-r[1], r[0]))
        answer = (f"SELECT u.name, ROUND(SUM(o.amount), 2) FROM users u JOIN orders o "
                  f"ON o.user_id = u.id GROUP BY u.name HAVING SUM(o.amount) > {thr} "
                  f"ORDER BY 2 DESC, 1 ASC;")
        exp = [[nm, v] for nm, v in sel]
        desc = (f"写一条 SQLite 查询：统计每个用户订单金额合计，只返回合计大于 {thr} 的用户，"
                "按合计降序、用户名升序排列。")
    tests = [f"assert _q({schema!r}, ANSWER) == {exp!r}"]
    tests.append(f"assert _q({schema!r}, ANSWER) == {exp!r}  # 幂等")
    idea, bd = _prose_sql(rng, "sub")
    return _mk_sql(f"sub_{mode}_{i}", desc, schema, answer, tests, idea, bd, "tmpl_sql_sub")


def tmpl_index(rng: random.Random, i: int) -> dict:
    n = rng.randint(6, 12)
    table = f"events_{rng.randint(10, 99)}"
    cols = ["id INTEGER PRIMARY KEY", "user_id INTEGER NOT NULL", "kind TEXT NOT NULL",
            "amount REAL NOT NULL"]
    schema = (f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, "
              f"kind TEXT NOT NULL, amount REAL NOT NULL);")
    vals = ",".join(f"({k},{rng.randint(1, 6)},'{rng.choice(['click','view','buy'])}',"
                    f"{round(rng.uniform(1, 99), 2)})" for k in range(1, n + 1))
    schema += f"\nINSERT INTO {table} VALUES {vals};"
    col = rng.choice(["user_id", "kind"])
    idx = f"idx_{table}_{col}"
    answer = f"CREATE INDEX {idx} ON {table} ({col});"
    verify_idx = (f"SELECT name FROM sqlite_master WHERE type='index' "
                  f"AND tbl_name='{table}' ORDER BY name")
    tests = [f"assert _s({schema!r}, ANSWER, {sql_repr(verify_idx)}) == [[{sql_repr(idx)}]]",
             f"assert _s({schema!r}, ANSWER, 'SELECT COUNT(*) FROM {table}') == [[{n}]]"]
    desc = f"在表 {table} 的 {col} 列上建普通索引 {idx}。"
    idea, bd = _prose_sql(rng, "index")
    return _mk_sql(f"index_{table}", desc, schema, answer, tests, idea, bd, "tmpl_sql_index")


def tmpl_txn(rng: random.Random, i: int) -> dict:
    table = f"accounts_{rng.randint(10, 99)}"
    base = [(1, "alice", 100.0), (2, "bob", 50.0)]
    schema = (f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, owner TEXT NOT NULL, "
              f"balance REAL NOT NULL);"
              f"\nINSERT INTO {table} VALUES (1,'alice',100.0),(2,'bob',50.0);")
    mode = rng.choice(["rollback", "commit"])
    delta = rng.choice([10, 20, 30, 50])
    if mode == "rollback":
        answer = (f"BEGIN;\nINSERT INTO {table} VALUES (3,'carol',{delta}.0);\n"
                  f"UPDATE {table} SET balance = balance + {delta} WHERE id = 1;\nROLLBACK;")
        exp = [[1, "alice", 100.0], [2, "bob", 50.0]]
        desc = (f"在表 {table} 上开一个事务：插入一行 (3,'carol',{delta}.0)，把 id=1 的余额加 {delta}，"
                "然后回滚。要求回滚后表内容与初始完全一致。")
        tests = [f"assert _s({schema!r}, ANSWER, 'SELECT * FROM {table} ORDER BY id') == {exp!r}",
                 f"assert _s({schema!r}, ANSWER, 'SELECT COUNT(*) FROM {table}') == [[2]]"]
    else:
        answer = (f"BEGIN;\nINSERT INTO {table} VALUES (3,'carol',{delta}.0);\n"
                  f"UPDATE {table} SET balance = balance + {delta} WHERE id = 1;\nCOMMIT;")
        exp = [[1, "alice", 100.0 + delta], [2, "bob", 50.0], [3, "carol", float(delta)]]
        desc = (f"在表 {table} 上开一个事务：插入一行 (3,'carol',{delta}.0)，把 id=1 的余额加 {delta}，"
                "然后提交。要求提交后三行数据都在。")
        tests = [f"assert _s({schema!r}, ANSWER, 'SELECT * FROM {table} ORDER BY id') == {exp!r}",
                 f"assert _s({schema!r}, ANSWER, 'SELECT COUNT(*) FROM {table}') == [[3]]"]
    idea, bd = _prose_sql(rng, "txn")
    return _mk_sql(f"txn_{mode}_{table}", desc, schema, answer, tests, idea, bd, "tmpl_sql_txn")


# ═════════════════════════════════════════════════════════════ Shell 模板 ══
SH_IDEAS = {
    "filter": ["grep -F 逐行过滤关键字，保留原顺序", "用 grep 过滤包含关键字的行，不改输出顺序"],
    "field": ["awk 按分隔符取第 k 列输出", "awk -F 切分后打印固定列"],
    "dedupe": ["awk 数组记录已见行，去重保序", "用 awk 的 seen 数组去掉重复行，保留首次出现"],
    "count": ["awk 计数加 sort 按次数降序输出", "awk 累计词频，sort -k2 排序后输出"],
    "sum": ["awk 对第 k 列累加，END 输出合计", "awk 逐行累加指定列，END 打印总和"],
    "topn": ["sort | uniq -c 计数后 sort 取前 N", "uniq -c 统计次数，再按次数排序取前 N"],
    "replace": ["sed 全局替换子串后输出", "用 sed s///g 做全行替换"],
    "upper": ["tr 逐行做 ASCII 大写转换", "tr a-z A-Z 做大小写转换"],
    "sortnum": ["sort -k 指定数值列排序输出", "sort -n 按数值列排序后输出"],
    "prefix": ["cut 按分隔符取后半段输出", "cut -d 切分后取字段区间"],
}
SH_BOUNDS = {
    "filter": ["无匹配行时输出为空，退出码仍为 0", "空输入输出为空，不报错"],
    "field": ["字段数不足的行会输出空列，不报错", "空行按字段 0 处理，输出空行"],
    "dedupe": ["只保留首次出现，重复的空行也会被去掉", "空输入输出空，单行原样输出"],
    "count": ["并列次数按词本身升序，避免顺序抖动", "空输入输出为空，不做除零"],
    "sum": ["非数字列按 0 累加，空输入输出 0", "空输入输出 0，负数列照常累加"],
    "topn": ["并列次数相同按内容升序，顺序稳定", "不足 N 行时全输出，不补空"],
    "replace": ["无匹配时原样输出", "空输入输出空，连续出现也只替换一次"],
    "upper": ["非字母字符不变，空输入输出空", "只转 ASCII 字母，数字标点不变"],
    "sortnum": ["数值相同按整行字典序，保证稳定", "空输入输出空，负数按数值排序"],
    "prefix": ["没有分隔符的行输出整行", "空输入输出空，末尾空字段保留"],
}


def sh_params(kind: str, rng: random.Random) -> dict:
    """一类题只抽一次参数，脚本和用例都从这里取（否则两边 rng 走岔会对不上）。"""
    p: dict = {}
    if kind == "filter":
        p["kw"] = rng.choice(["error", "warn", "info", "timeout"])
    elif kind == "field":
        p["delim"] = rng.choice([":", ",", "|"])
        p["k"] = rng.randint(1, 2)
    elif kind == "sum":
        p["col"] = rng.randint(1, 2)
    elif kind == "replace":
        old = rng.choice(WORDS)
        new = rng.choice(WORDS)
        while new == old:
            new = rng.choice(WORDS)
        p["old"], p["new"] = old, new
    elif kind == "prefix":
        p["delim"] = rng.choice([":", "|"])
    return p


def _awk_delim(d: str) -> str:
    """awk -F 收的是正则：`|` 必须包成字符类，否则会切成单字符。"""
    return "[|]" if d == "|" else d


def sh_case(kind: str, p: dict, rng: random.Random) -> list[str]:
    """返回 [stdin 文本, 期望 stdout 文本]（期望值用 Python 独立算，不跑脚本）。"""
    n = rng.randint(3, 8)
    if kind == "filter":
        kw = p["kw"]
        lines = [f"{rng.choice(FILES)} {rng.choice(WORDS)} {rng.choice(WORDS)}" for _ in range(n)]
        return ["\n".join(lines), "\n".join(l for l in lines if kw in l)]
    if kind == "field":
        d, k = p["delim"], p["k"]
        rows = [[str(rng.randint(1, 999)), rng.choice(NAMES), rng.choice(WORDS)] for _ in range(n)]
        lines = [d.join(r) for r in rows]
        exp = "\n".join(l.split(d)[k - 1] if len(l.split(d)) >= k else "" for l in lines)
        return ["\n".join(lines), exp]
    if kind == "dedupe":
        lines = [rng.choice(WORDS) for _ in range(n)]
        seen, out = set(), []
        for l in lines:
            if l not in seen:
                seen.add(l)
                out.append(l)
        return ["\n".join(lines), "\n".join(out)]
    if kind == "count":
        words = [rng.choice(WORDS) for _ in range(n)]
        from collections import Counter
        c = Counter(words)
        return ["\n".join(words), "\n".join(f"{w} {c[w]}" for w in sorted(c, key=lambda w: (-c[w], w)))]
    if kind == "sum":
        col = p["col"]
        rows = [[str(rng.randint(-50, 200)), str(rng.randint(0, 100))] for _ in range(n)]
        lines = [",".join(r) for r in rows]
        return ["\n".join(lines), str(sum(int(r[col - 1]) for r in rows))]
    if kind == "topn":
        lines = [rng.choice(NAMES) for _ in range(n)]
        from collections import Counter
        c = Counter(lines)
        top = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:2]
        return ["\n".join(lines), "\n".join(f"{k} {v}" for k, v in top)]
    if kind == "replace":
        old, new = p["old"], p["new"]
        lines = [f"{rng.choice(FILES)} {old} {rng.choice(WORDS)}" for _ in range(n)]
        return ["\n".join(lines), "\n".join(l.replace(old, new) for l in lines)]
    if kind == "upper":
        lines = [f"{rng.choice(FILES)} {rng.choice(WORDS)} {rng.randint(1, 99)}" for _ in range(n)]
        return ["\n".join(lines), "\n".join(l.upper() for l in lines)]
    if kind == "sortnum":
        rows = [[str(rng.randint(0, 99)), rng.choice(WORDS)] for _ in range(n)]
        rows_sorted = sorted(rows, key=lambda r: (-int(r[0]), f"{r[0]} {r[1]}"))
        return ["\n".join(f"{a} {b}" for a, b in rows),
                "\n".join(f"{a} {b}" for a, b in rows_sorted)]
    # prefix
    d = p["delim"]
    lines = [f"{rng.choice(WORDS)}{d}{rng.choice(NAMES)}{d}{rng.randint(1, 99)}" for _ in range(n)]
    return ["\n".join(lines), "\n".join(l.split(d, 1)[1] if d in l else l for l in lines)]


def sh_script(kind: str, p: dict) -> str:
    if kind == "filter":
        return f"#!/usr/bin/env bash\ngrep -F {p['kw']} || true\n"
    if kind == "field":
        return f"#!/usr/bin/env bash\nawk -F '{_awk_delim(p['delim'])}' '{{print ${p['k']}}}'\n"
    if kind == "dedupe":
        return "#!/usr/bin/env bash\nawk '!seen[$0]++'\n"
    if kind == "count":
        return ("#!/usr/bin/env bash\nawk '{c[$0]++} END {for (w in c) print w, c[w]}' | "
                "LC_ALL=C sort -k2,2nr -k1,1\n")
    if kind == "sum":
        return (f"#!/usr/bin/env bash\nawk -F ',' '{{s += ${p['col']}}} END {{print s+0}}'\n")
    if kind == "topn":
        return ("#!/usr/bin/env bash\nLC_ALL=C sort | uniq -c | LC_ALL=C sort -k1,1nr -k2,2 | "
                "head -n 2 | awk '{print $2, $1}'\n")
    if kind == "replace":
        return f"#!/usr/bin/env bash\nsed 's/{p['old']}/{p['new']}/g'\n"
    if kind == "upper":
        return "#!/usr/bin/env bash\ntr 'a-z' 'A-Z'\n"
    if kind == "sortnum":
        return "#!/usr/bin/env bash\nLC_ALL=C sort -k1,1nr\n"
    return f"#!/usr/bin/env bash\ncut -d '{p['delim']}' -f2-\n"


def sh_desc(kind: str, p: dict) -> str:
    if kind == "filter":
        return f"从 stdin 逐行读取，只输出包含 {p['kw']} 的行，保持原顺序（无匹配时输出为空）。"
    if kind == "field":
        return f"从 stdin 读入以 {p['delim']} 分隔的行，逐行输出第 {p['k']} 列。"
    if kind == "dedupe":
        return "从 stdin 逐行读取，去掉重复行（只保留首次出现），顺序不变。"
    if kind == "count":
        return "统计 stdin 每行的出现次数，每行输出「内容 次数」，按次数降序、内容升序排列。"
    if kind == "sum":
        return f"从 stdin 读入「整数,整数」的行，输出第 {p['col']} 列的合计（空输入输出 0）。"
    if kind == "topn":
        return "统计 stdin 每行出现次数，取出现最多的前 2 名，每行输出「内容 次数」，并列按内容升序。"
    if kind == "replace":
        return f"把 stdin 每行中的 {p['old']} 全部替换成 {p['new']}，其余字符不变。"
    if kind == "upper":
        return "把 stdin 每行的 ASCII 小写字母转成大写，其他字符不变。"
    if kind == "sortnum":
        return "从 stdin 读入「数字 内容」行，按第一列数值降序输出，数值相同按整行升序。"
    return f"从 stdin 读入以 {p['delim']} 分隔的行，输出去掉第一个字段后的剩余部分。"


def tmpl_shell(rng: random.Random, i: int) -> dict:
    kind = rng.choice(list(SH_IDEAS))
    p = sh_params(kind, rng)
    script = sh_script(kind, p)
    cases = [sh_case(kind, p, rng) for _ in range(3)]
    tests = [f"assert _sh({a!r}) == {b!r}" for a, b in cases]
    #: 隐藏用例：空输入（不是出题时的样例）
    if kind == "sum":
        tests.append("assert _sh('') == '0'")
    elif kind in ("filter", "dedupe", "count", "replace", "upper", "topn"):
        tests.append("assert _sh('') == ''")
    desc = sh_desc(kind, p)
    ex = "\n".join(f"- stdin={json.dumps(a, ensure_ascii=False)} -> stdout={json.dumps(b, ensure_ascii=False)}"
                   for a, b in cases[:2])
    q = (f"写一个 bash 脚本：{desc}\n要求：从 stdin 读、向 stdout 写；第一行 #!/usr/bin/env bash；"
         f"只用 bash 内建与 coreutils，不读本地文件、不联网。\n示例：\n{ex}")
    idea = rng.choice(SH_IDEAS[kind])
    bd = rng.choice(SH_BOUNDS[kind])
    a = L.render_answer(idea, script, bd, "shell")
    return {"q": q, "a": a, "tests": tests, "lang": "shell", "src": f"tmpl_shell_{kind}"}


# ═══════════════════════════════════════════════════════════════ 主流程 ══
SQL_MAKERS = [("ddl", tmpl_ddl, 40), ("agg", tmpl_agg, 60), ("join", tmpl_join, 50),
              ("sub", tmpl_subquery, 50), ("index", tmpl_index, 25), ("txn", tmpl_txn, 25)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sql", type=int, default=250)
    ap.add_argument("--shell", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    st = {"sql_ok": 0, "sql_rej": 0, "sh_ok": 0, "sh_rej": 0}
    sql_rows, sh_rows = [], []
    #: SQL：按类别配额循环生成
    want = {k: int(args.sql * w / sum(x[2] for x in SQL_MAKERS)) for k, _f, w in SQL_MAKERS}
    for k, fn, w in SQL_MAKERS:
        made, i = 0, 0
        while made < want[k] and i < want[k] * 12:
            i += 1
            try:
                rec = fn(rng, i)
            except Exception:  # noqa: BLE001
                st["sql_rej"] += 1
                continue
            idea = rec["a"].split("\n\n")[0].strip().strip("。")
            m = re.search(r"^边界[：:]\s*(.+)$", rec["a"], re.M)
            bd = m.group(1).strip() if m else ""
            if L.check_prose(idea, bd):
                st["sql_rej"] += 1
                continue
            code = re.search(r"```sql\n(.*?)\n```", rec["a"], re.S).group(1)
            r = L.run_sql(code, [str(t) for t in rec["tests"]])
            if not r["ok"]:
                st["sql_rej"] += 1
                continue
            sql_rows.append(rec)
            made += 1
    #: Shell
    made = 0
    i = 0
    while made < args.shell and i < args.shell * 15:
        i += 1
        try:
            rec = tmpl_shell(rng, i)
        except Exception:  # noqa: BLE001
            st["sh_rej"] += 1
            continue
        idea = rec["a"].split("\n\n")[0].strip().strip("。")
        m = re.search(r"^边界[：:]\s*(.+)$", rec["a"], re.M)
        bd = m.group(1).strip() if m else ""
        if L.check_prose(idea, bd):
            st["sh_rej"] += 1
            continue
        code = re.search(r"```bash\n(.*?)\n```", rec["a"], re.S).group(1)
        if not L.run_shell(code, [str(t) for t in rec["tests"]])["ok"]:
            st["sh_rej"] += 1
            continue
        sh_rows.append(rec)
        made += 1

    for name, rows in (("raw_sql_tmpl.jsonl", sql_rows), ("raw_shell_tmpl.jsonl", sh_rows)):
        p = OUTDIR / name
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"写出 {len(rows)} 条 -> {p}")
    print("stats:", st)
    if sql_rows:
        print("SQL 类别:", {k: sum(1 for r in sql_rows if r["src"] == "tmpl_sql_" + k) for k, _f, _w in SQL_MAKERS})
    if sh_rows:
        from collections import Counter
        print("Shell 类别:", dict(Counter(r["src"] for r in sh_rows)))


if __name__ == "__main__":
    main()
