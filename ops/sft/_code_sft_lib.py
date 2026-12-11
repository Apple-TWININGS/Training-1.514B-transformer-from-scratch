# -*- coding: utf-8 -*-
"""代码 SFT v2 公共库：LLM 调用 · 执行验证 · 散文（自然语言说明）规则 · 渲染。

设计要点
--------
1. 每条样本的 `tests` 都是**可执行断言**，入库前必须真的跑通：
   - python：子进程跑 `code + tests`
   - cpp   ：g++ 编译 `<code> + main(){<tests>}` 后运行
   - java  ：javac 编译 `Solution` + `Harness` 后运行
   - sql   ：sqlite3 里建库灌数据后执行查询，比较结果行
2. 散文只允许三部分：一句话思路（<=40 字）+ 代码块 + 边界说明（<=30 字）。
   废话、复述题面、没有做法的句子都会被 `check_prose` 拒掉。
3. 密钥只从环境变量 `DEEPSEEK_API_KEY` 读，**不写进任何文件**。
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "https://api.deepseek.com/chat/completions"
MODEL = os.environ.get("CODE_SFT_MODEL", "deepseek-flash")
CONC = int(os.environ.get("CODE_SFT_CONC", "12"))

#: 全局并发闸门，避免把 API 打爆
SEM = threading.Semaphore(CONC)
_LOCK = threading.Lock()
STATS = {"calls": 0, "retries": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}

IDEA_MAX = 40
BOUNDARY_MAX = 30

#: 典型废话 / 空话 / 教学口吻（答案里一律不许出现）
FILLER = (
    "这是一个", "很好的问题", "好问题", "希望对你", "希望这", "以上就", "综上", "总而言之",
    "总之", "简单来说", "简单地说", "显而易见", "需要注意的是", "值得注意的是", "本文",
    "下面我们", "下面给", "让我们", "一般来说", "通常来说",
    "可以看到", "由此可见", "值得一提的是", "不难看出", "如你所见",
    "代码实现如", "实现思路如下", "解题思路如下", "具体实现", "详细解释", "解释一下",
    "注释：", "注意：", "提示：", "总结：", "方法：", "分析：",
)
#: 连接词只算出现在**句首**的废话（"记录最后位置"这种正常说法不能误杀）
FILLER_HEAD = re.compile(r"^(首先|其次|最后|第一|第二|第三|一方面|另一方面|总的来说|整体来看)")
#: 复述题面（不是"做法"而是把功能再念一遍）
RESTATE = (
    "题目要求", "本题要求", "题目让", "题目是", "该函数的作用是", "这个函数的作用是",
    "函数的作用是", "需要实现", "要求实现", "要实现", "实现该函数",
    "该函数用于", "这个函数用于", "作用是", "目的是", "功能是", "用来",
)
#: 「实现一个……的函数」这种句式就是复述题面，不是做法
RESTATE_HEAD = re.compile(
    r"^(请)?(实现|编写|写|完成|构造|给出|输出|返回)(一下|一个|个|出)?[^，。；]{0,20}(函数|方法|程序|代码)")
#: 边界说明里的空话
BOUNDARY_FILLER = (
    "注意边界", "注意边界情况", "考虑边界", "边界情况", "处理边界", "注意空值", "注意空输入",
    "注意特殊情况", "小心边界", "留意边界", "处理好边界", "注意各种",
)
BOUNDARY_HEAD = re.compile(r"^(注意|需要注意|考虑|小心|记得|要处理|留意)")
#: 说明"怎么做"的机制词（至少命中一个，避免思路是空话）
MECH = (
    "切片", "遍历", "循环", "递归", "哈希", "字典", "集合", "双指针", "排序", "前缀和",
    "动态规划", "分治", "二分", "栈", "队列", "堆", "正则", "枚举", "累加", "计数",
    "映射", "生成器", "推导式", "位运算", "取模", "整除", "快排", "归并", "滑动窗口",
    "深度优先", "广度优先", "贪心", "回溯", "字典序", "缓存", "记忆化", "迭代",
    "split", "join", "sort", "sorted", "reverse", "count", "sum", "min", "max", "zip",
    "enumerate", "filter", "map", "lambda", "Counter", "defaultdict", "deque", "heapq",
    "bisect", "itertools", "functools", "statistics", "math", "datetime", "strptime",
    "strftime", "timedelta", "json", "csv", "re.", "findall", "fullmatch", "pathlib",
    "os.", "str.", "list.", "dict.", "set.", "int(", "float(", "abs(", "len(", "range(",
    "format", "f-string", "字符串", "列表", "数组", "交换", "比较", "合并", "拆分", "替换",
    "去重", "统计", "排序后", "逐位", "取余", "移位", "掩码", "进制", "模拟", "递推",
    "归约", "kmp", "trie", "并查集", "拓扑", "图", "节点", "指针", "下标", "索引",
    "键值", "字符", "数字", "整数", "解析", "相减", "相除", "相乘", "取整", "截断",
    "补零", "校验", "转换", "拼接", "切分", "筛选", "匹配", "压缩", "展开", "差分",
    "恢复", "取反", "置位", "清位", "左移", "右移", "逐项", "逐个", "分量", "公式",
    "幂", "开方", "向下", "向上", "取绝对值", "正数", "负数", "分页", "偏移", "缓存",
    "SQL", "GROUP", "JOIN", "SELECT", "UNION", "WHERE", "ORDER", "聚合", "分组", "子查询",
    "grep", "sed", "awk", "uniq", "wc", "cut", "head", "tail", "xargs", "printf",
    "管道", "重定向", "逐行", "按行", "字段", "分隔符", "IFS", "while read", "参数扩展",
    "CREATE", "INSERT", "UPDATE", "DELETE", "BEGIN", "COMMIT", "ROLLBACK", "INDEX",
    "事务", "建表", "索引", "主键", "约束", "自增",
)
#: 边界说明必须落在一个具体条件上（否则就是"注意边界"这种空话）
BOUNDARY_CUES = (
    "空", "0", "负", "越界", "重复", "None", "null", "空值", "长度", "大小写", "类型",
    "溢出", "精度", "非法", "异常", "报错", "首", "尾", "最大", "最小", "相等", "相同",
    "不存在", "缺失", "为空", "整除", "除零", "超时", "上限", "下限", "单元素", "多解",
    "唯一", "顺序", "有序", "无序", "边界", "缺省", "默认", "多行", "单行", "空格",
    "标点", "中文", "英文", "Unicode", "键", "时区", "闰年", "跨天", "精度",
    "空行", "换行", "空文件", "制表符", "分隔符", "多空格", "无匹配", "无输出",
)


# ────────────────────────────────────────────────────────────── API ──
def api_key() -> str:
    k = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not k:
        raise SystemExit("缺少 DEEPSEEK_API_KEY 环境变量（不要写进仓库）")
    return k


def llm(prompt: str, system: str = "你是资深工程师与代码审稿人，只输出 JSON。",
        max_tokens: int | None = None, temperature: float = 0.9, retries: int = 4,
        thinking: bool | None = None) -> str:
    """调一次 chat completion，返回 content 文本。失败重试，全失败返回 ""。

    注：deepseek-flash 默认带 reasoning tokens（实测占 completion 的 50~75%），
    单批题量不能大，否则 finish_reason=length 会把 JSON 截断。
    `thinking=False` 显式关掉思考（API 支持 thinking.type=disabled），速度快 4~5 倍，
    适合 hidden 用例、散文返修这类机械任务。

    成本控制（2026-12-11 起）：默认 max_tokens=1600、关思考，见 CODE_SFT_MAXTOK / GEN_THINKING。
    """
    if max_tokens is None:
        max_tokens = int(os.environ.get("CODE_SFT_MAXTOK", "1600"))
    body = {
        "model": MODEL, "temperature": temperature, "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
    }
    if thinking is None:
        thinking = os.environ.get("GEN_THINKING", "0") == "1"
    if not thinking:
        body["thinking"] = {"type": "disabled"}
    body = json.dumps(body).encode()
    hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key()}
    for i in range(retries):
        try:
            with SEM:
                req = urllib.request.Request(URL, data=body, headers=hdr)
                with urllib.request.urlopen(req, timeout=300) as r:
                    d = json.loads(r.read().decode("utf-8", "replace"))
            with _LOCK:
                STATS["calls"] += 1
                u = d.get("usage") or {}
                STATS["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                STATS["completion_tokens"] += int(u.get("completion_tokens") or 0)
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except Exception:  # noqa: BLE001
            with _LOCK:
                STATS["retries"] += 1
            time.sleep(1.5 * (i + 1))
    with _LOCK:
        STATS["errors"] += 1
    return ""


def parse_json_array(text: str) -> list:
    """从模型输出里抠出第一个 JSON 数组（容忍 ```json 围栏与尾逗号）。"""
    t = (text or "").strip()
    if not t:
        return []
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    start = t.find("[")
    if start < 0:
        return []
    depth, in_str, esc, end = 0, False, False, -1
    for i, ch in enumerate(t[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end < 0:
        # 输出被截断：抢救里层已经完整的对象
        objs = _salvage_objects(t[start:] if start >= 0 else t)
        return objs
    raw = t[start:end]
    for cand in (raw, re.sub(r",\s*([\]}])", r"\1", raw)):
        try:
            arr = json.loads(cand)
            return arr if isinstance(arr, list) else []
        except Exception:  # noqa: BLE001
            continue
    return _salvage_objects(raw)


def _salvage_objects(text: str) -> list:
    """从被截断的 JSON 里抠出所有完整对象。"""
    out, depth, in_str, esc, obj_start = [], 0, False, False, -1
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and obj_start >= 0:
                try:
                    out.append(json.loads(text[obj_start:i + 1]))
                except Exception:  # noqa: BLE001
                    pass
                obj_start = -1
    return out


# ───────────────────────────────────────────────────────────── 工具 ──
def find_tool(name: str) -> str | None:
    #: 本机 PATH 里的 MinGW 装在中文用户名目录下，ld/cc1plus 解析不了非 ASCII 路径；
    #: 仓库里备了一份 ASCII 路径的副本（.cache/mingw64，gitignore 内），优先用它。
    if name in ("g++", "gcc"):
        alt = ROOT / ".cache" / "mingw64" / "bin" / (name + (".exe" if os.name == "nt" else ""))
        if alt.exists():
            return str(alt)
    p = shutil.which(name)
    if p:
        return p
    if name in ("javac", "java"):
        base = ROOT / ".cache" / "jdk"
        if base.is_dir():
            for d in sorted(base.glob("jdk-*/bin")):
                exe = d / (name + (".exe" if os.name == "nt" else ""))
                if exe.exists():
                    return str(exe)
    return None


def _run(cmd: list[str], cwd: str, timeout: float, stdin_data: str | None = None,
         env: dict | None = None):
    e = None
    if env:
        e = dict(os.environ)
        e.update(env)
    try:
        r = subprocess.run(cmd, cwd=cwd, input=stdin_data, capture_output=True,
                           timeout=timeout, text=True, encoding="utf-8",
                           errors="replace", env=e)
        return r.returncode, (r.stdout or "")[-1500:], (r.stderr or "")[-1500:]
    except subprocess.TimeoutExpired:
        return -9, "", "timeout"
    except Exception as exc:  # noqa: BLE001
        return -1, "", type(exc).__name__


def _run_raw(cmd: list[str], cwd: str, timeout: float, stdin_data: str | None = None,
             env: dict | None = None):
    """和 `_run` 一样，但**不截断** stdout（Shell 题要逐字比较输出）。"""
    e = None
    if env:
        e = dict(os.environ)
        e.update(env)
    try:
        r = subprocess.run(cmd, cwd=cwd, input=stdin_data, capture_output=True,
                           timeout=timeout, text=True, encoding="utf-8",
                           errors="replace", env=e)
        return r.returncode, (r.stdout or ""), (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "", "timeout"
    except Exception as exc:  # noqa: BLE001
        return -1, "", type(exc).__name__


def _tail(err: str) -> str:
    lines = [ln for ln in (err or "").strip().splitlines() if ln.strip()]
    return lines[-1][:160] if lines else ""


def _ascii_workdir() -> str:
    """建一个 **纯 ASCII** 的编译目录。

    MinGW 的 g++ 在中文用户名的 TEMP 路径下会报
    `Fatal error: can't create ...No such file or directory`，必须绕开。
    """
    base = ROOT / ".cache" / "code_build"
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(prefix="b", dir=str(base))


# ─────────────────────────────────────────────────────── 执行：Python ──
def run_python(code: str, tests: list[str], timeout: float = 8.0) -> dict:
    """跑 `code + tests`。返回 {ok, stage, err}。"""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"ok": False, "stage": "syntax", "err": f"{exc.msg} @line {exc.lineno}"}
    if not tests:
        return {"ok": False, "stage": "notest", "err": "无测试"}
    src = code.rstrip() + "\n\n" + "\n".join(tests) + "\n"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.py"
        p.write_text(src, encoding="utf-8")
        rc, out, err = _run([sys.executable, "-I", str(p)], d, timeout)
    if rc == 0:
        return {"ok": True, "stage": "run", "err": ""}
    return {"ok": False, "stage": "timeout" if rc == -9 else "run", "err": _tail(err)}


# ────────────────────────────────────────────────────────── 执行：C++ ──
_CPP_HEAD = "#include <bits/stdc++.h>\n#include <cassert>\nusing namespace std;\n"


def run_cpp(code: str, tests: list[str], timeout: float = 25.0) -> dict:
    g = find_tool("g++")
    if not g:
        return {"ok": False, "stage": "notool", "err": "无 g++"}
    if not tests:
        return {"ok": False, "stage": "notest", "err": "无测试"}
    src = _CPP_HEAD + code.rstrip() + "\nint main(){\n" + "\n".join(tests) + "\nreturn 0;\n}\n"
    d = _ascii_workdir()
    try:
        (Path(d) / "m.cpp").write_text(src, encoding="utf-8")
        exe = str(Path(d) / ("m.exe" if os.name == "nt" else "m"))
        env = {"TMP": d, "TEMP": d, "TMPDIR": d}  #: MinGW 的中间 .o 也必须在 ASCII 路径下
        rc, out, err = _run([g, "-std=c++17", "-O1", "-w", "-o", exe, "m.cpp"], d, timeout, env=env)
        if rc != 0:
            return {"ok": False, "stage": "compile", "err": _tail(err)}
        rc, out, err = _run([exe], d, timeout, env=env)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    if rc == 0:
        return {"ok": True, "stage": "run", "err": ""}
    return {"ok": False, "stage": "timeout" if rc == -9 else "run", "err": _tail(err)}


# ───────────────────────────────────────────────────────── 执行：Java ──
_JAVA_HARNESS = """import java.util.*;
public class Harness {
    static void check(boolean cond) { if (!cond) throw new AssertionError("check failed"); }
    public static void main(String[] args) {
%s
        System.out.println("OK");
    }
}
"""


def run_java(code: str, tests: list[str], timeout: float = 40.0) -> dict:
    javac, java = find_tool("javac"), find_tool("java")
    if not javac or not java:
        return {"ok": False, "stage": "notool", "err": "无 JDK"}
    if not tests:
        return {"ok": False, "stage": "notest", "err": "无测试"}
    d = _ascii_workdir()
    try:
        (Path(d) / "Solution.java").write_text(code.rstrip() + "\n", encoding="utf-8")
        body = "\n".join("        " + t for t in tests)
        (Path(d) / "Harness.java").write_text(_JAVA_HARNESS % body, encoding="utf-8")
        rc, out, err = _run([javac, "-encoding", "UTF-8", "-nowarn", "-d", "out",
                             "Solution.java", "Harness.java"], d, timeout)
        if rc != 0:
            return {"ok": False, "stage": "compile", "err": _tail(err)}
        rc, out, err = _run([java, "-Dfile.encoding=UTF-8", "-cp", "out", "Harness"], d, timeout)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    if rc == 0:
        return {"ok": True, "stage": "run", "err": ""}
    return {"ok": False, "stage": "timeout" if rc == -9 else "run", "err": _tail(err)}


# ───────────────────────────────────────────────────────── 执行：SQL ──
def sql_rows(schema_sql: str, query: str) -> list:
    """内存 sqlite：先执行 schema/seed，再跑 query，返回规范化后的行。"""
    import sqlite3
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(schema_sql)
        rows = con.execute(query).fetchall()
    finally:
        con.close()
    return [[round(v, 2) if isinstance(v, float) else v for v in row] for row in rows]


def sql_script_rows(schema_sql: str, script: str, verify_sql: str) -> list:
    """执行 (schema → script → verify) 三步，返回 verify 的行。

    用于建表 / 索引 / 事务这类「答案不是单条 SELECT」的题：ANSWER 是脚本，
    最后再用一条独立的 verify 查询读出结果来比对。
    """
    import sqlite3
    con = sqlite3.connect(":memory:")
    try:
        if (schema_sql or "").strip():
            con.executescript(schema_sql)
        con.executescript(script)
        rows = con.execute(verify_sql).fetchall()
    finally:
        con.close()
    return [[round(v, 2) if isinstance(v, float) else v for v in row] for row in rows]


def run_sql(answer: str, tests: list[str], timeout: float = 10.0) -> dict:
    """tests 里每条形如 `assert _q(SCHEMA, ANSWER) == [...]` 或 `assert _s(SCHEMA, ANSWER, VERIFY) == [...]`。"""
    if not tests:
        return {"ok": False, "stage": "notest", "err": "无测试"}
    ns = {
        "_q": lambda schema, q: sql_rows(schema, q),
        "_s": lambda schema, script, verify: sql_script_rows(schema, script, verify),
        "_norm": lambda rows: [[round(v, 2) if isinstance(v, float) else v for v in r] for r in rows],
        "ANSWER": answer,
        "assert_": None,
    }
    import io
    import contextlib
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile("\n".join(tests), "<sql>", "exec"), ns)  # noqa: S102
        return {"ok": True, "stage": "run", "err": ""}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "stage": "run", "err": f"{type(exc).__name__}: {str(exc)[:120]}"}


# ─────────────────────────────────────────────────────── 执行：Shell ──
def run_shell(answer: str, tests: list[str], timeout: float = 10.0) -> dict:
    """tests 里每条形如 `assert _sh("stdin 文本") == "期望 stdout"`。

    答案是一个 bash 脚本（从 stdin 读、向 stdout 写），每条测试把脚本真跑一遍。
    `_sh(stdin_text="", args=None)` 返回 stdout（去掉尾部换行，保留内部换行）。
    """
    if not tests:
        return {"ok": False, "stage": "notest", "err": "无测试"}
    if not (answer or "").strip():
        return {"ok": False, "stage": "empty", "err": "空脚本"}
    d = _ascii_workdir()
    try:
        p = Path(d) / "s.sh"
        p.write_text(answer.rstrip() + "\n", encoding="utf-8")

        def _sh(stdin_text: str = "", args=None) -> str:
            argv = ["bash", str(p)] + [str(a) for a in (args or [])]
            rc, out, err = _run_raw(argv, d, timeout, stdin_data=stdin_text,
                                    env={"LC_ALL": "C.UTF-8", "LANG": "C.UTF-8"})
            if rc != 0:
                raise RuntimeError(f"exit {rc}: {_tail(err)}")
            return out.rstrip("\n")

        ns = {"_sh": _sh, "_tail": _tail}
        try:
            exec(compile("\n".join(tests), "<shell>", "exec"), ns)  # noqa: S102
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "stage": "run", "err": f"{type(exc).__name__}: {str(exc)[:160]}"}
        return {"ok": True, "stage": "run", "err": ""}
    finally:
        shutil.rmtree(d, ignore_errors=True)


RUNNERS = {"python": run_python, "cpp": run_cpp, "java": run_java, "sql": run_sql,
           "shell": run_shell}


def run_tests(lang: str, code: str, tests: list[str], timeout: float | None = None) -> dict:
    fn = RUNNERS.get(lang)
    if not fn:
        return {"ok": False, "stage": "badlang", "err": lang}
    return fn(code, tests) if timeout is None else fn(code, tests, timeout)


# ───────────────────────────────────────────────────────────── 散文 ──
def _ngrams(s: str, n: int = 3) -> set:
    s = re.sub(r"\s+", "", s or "")
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))} or {s}


def _jaccard(a: str, b: str) -> float:
    A, B = _ngrams(a), _ngrams(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


def check_prose(idea: str, boundary: str, desc: str = "", name: str = "") -> list[str]:
    """返回问题列表；空列表 = 合规。规则对应用户要求的「一句话思路 + 边界说明」。"""
    errs: list[str] = []
    idea = (idea or "").strip().strip("。")
    boundary = (boundary or "").strip()
    if not idea:
        return ["思路为空"]
    if len(idea) > IDEA_MAX:
        errs.append(f"思路{len(idea)}字>{IDEA_MAX}")
    if "。" in idea or "；" in idea or ";" in idea:
        errs.append("思路不是一句话")
    for w in FILLER:
        if w in idea:
            errs.append(f"废话:{w}")
            break
    m_fill = FILLER_HEAD.match(idea)
    if m_fill:
        errs.append(f"废话:{m_fill.group(1)}")
    for w in RESTATE:
        if w in idea:
            errs.append(f"复述题面:{w}")
            break
    if RESTATE_HEAD.match(idea + "的函数"):
        errs.append("复述题面:实现/编写…函数")
    if desc and _jaccard(idea, desc) > 0.55:
        errs.append("思路≈题面复述")
    if not any(k in idea for k in MECH):
        errs.append("思路没讲做法")
    if len(boundary) > BOUNDARY_MAX:
        errs.append(f"边界{len(boundary)}字>{BOUNDARY_MAX}")
    if boundary and not any(c in boundary for c in BOUNDARY_CUES):
        errs.append("边界不具体")
    for w in BOUNDARY_FILLER:
        if w in boundary:
            errs.append(f"边界空话:{w}")
            break
    if boundary and BOUNDARY_HEAD.match(boundary) and len(boundary) <= 12:
        errs.append("边界空话:只有提醒")
    return errs


# ───────────────────────────────────────────────────────────── 渲染 ──
LANG_LABEL = {"python": "python", "cpp": "cpp", "java": "java", "sql": "sql", "shell": "bash"}


def render_answer(idea: str, code: str, boundary: str, lang: str) -> str:
    """一句话思路 + 代码块 + 边界说明。代码块一定带围栏（judge 按围栏抽代码）。"""
    idea = (idea or "").strip().strip("。")
    boundary = (boundary or "").strip()
    parts = [idea, "```" + LANG_LABEL.get(lang, "python") + "\n" + code.strip() + "\n```"]
    if boundary:
        parts.append("边界：" + boundary)
    return "\n\n".join(parts)


def render_examples(fmt: str, examples: list) -> tuple[str, list[str]]:
    """把 (args, expected) 例子渲染成 `- name(args) -> value` 文本 + assert 测试列表。"""
    lines, tests = [], []
    for ex in examples:
        if not (isinstance(ex, list) and len(ex) == 2):
            continue
        args, want = ex[0], ex[1]
        if not isinstance(args, list):
            args = [args]
        ar = ", ".join(json.dumps(a, ensure_ascii=False) for a in args)
        wr = json.dumps(want, ensure_ascii=False)
        lines.append(f"- {fmt}({ar}) -> {wr}")
        tests.append(f"assert {fmt}({ar}) == {wr}")
    return "\n".join(lines), tests


def shingles(text: str, n: int = 5) -> set:
    t = re.sub(r"[^0-9a-zA-Z_\u4e00-\u9fff]+", " ", text or "")
    toks = t.split()
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: str, b: str) -> float:
    A, B = shingles(a), shingles(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def stats_snapshot() -> dict:
    with _LOCK:
        return dict(STATS)
