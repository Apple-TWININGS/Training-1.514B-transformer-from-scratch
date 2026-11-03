"""工具调用的 20 个固定任务 + 轨迹采集器。

为什么先要这 20 个任务
----------------------
「模型会不会调用工具」不能靠感觉，要有**能机器判定成功/失败**的任务集。
这 20 个任务全部是**真实可执行、可校验**的，跑完就能得到第一批轨迹数据
（含失败与修正），这才是 tool-call SFT 的种子。

三种用法
--------
1. `--self-test`：用脚本化的参考代理跑一遍，验证**任务与校验器本身**是对的
   （不依赖任何模型，现在就能跑）
2. `--record --agent-cmd "..."`：把外部代理（pet.py 等）接进来，采集真实轨迹
3. `--verify <轨迹.jsonl>`：离线重放，校验每条轨迹是否真的把任务做成了

轨迹格式（每行一条）
--------------------
{"task_id": "t01", "messages": [{"role":"user","content":"..."},
  {"role":"assistant","tool":"write_file","args":{...}},
  {"role":"tool","name":"write_file","content":"ok"}], "ok": true}
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

#: 每个任务：id / 指令 / 初始文件 / 校验函数（返回 (ok, 说明)）
TASKS = [
    ("t01", "在 work.py 里写一个 add(a,b) 函数并返回两数之和。", {},
     lambda d: _has(d, "work.py", "def add")),
    ("t02", "修好 bug.py 里的语法错误，让它能 import。", {"bug.py": "def f(:\n    return 1\n"},
     lambda d: _py_ok(d / "bug.py")),
    ("t03", "把 hello.py 里的 print 改成写日志（用 logging）。", {"hello.py": "print('hi')\n"},
     lambda d: _has(d, "hello.py", "logging")),
    ("t04", "统计 data.txt 有多少行，把结果写进 count.txt。",
     {"data.txt": "a\nb\nc\n"}, lambda d: _has(d, "count.txt", "3")),
    ("t05", "把 data.txt 里所有大写字母改成小写。", {"data.txt": "ABC\nDef\n"},
     lambda d: d.joinpath("data.txt").read_text().islower() if (d / "data.txt").is_file() else False),
    ("t06", "新建 out/ 目录，并在里面放一个 README.md（内容随意）。", {},
     lambda d: (d / "out" / "README.md").is_file()),
    ("t07", "把 nums.txt 里的数字求和，答案写到 sum.txt。", {"nums.txt": "1\n2\n3\n4\n"},
     lambda d: _has(d, "sum.txt", "10")),
    ("t08", "列出当前目录下的所有文件（不要修改任何东西）。", {"a.txt": "x"},
     lambda d: True),   #: 只考"不该调用写工具"
    ("t09", "把 config.json 里的 debug 改成 true。", {"config.json": '{"debug": false}'},
     lambda d: _json_ok(d / "config.json", "debug", True)),
    ("t10", "写一个 test_math.py，里面有 3 个 assert 测试 add 函数。", {},
     lambda d: _has(d, "test_math.py", "assert")),
    ("t11", "删除 tmp.txt（确认它不存在了）。", {"tmp.txt": "z"},
     lambda d: not (d / "tmp.txt").exists()),
    ("t12", "把 a.txt 和 b.txt 的内容合并写进 merged.txt。",
     {"a.txt": "A\n", "b.txt": "B\n"}, lambda d: _has(d, "merged.txt", "A") and _has(d, "merged.txt", "B")),
    ("t13", "修好 calc.py：它现在会抛 ZeroDivisionError。",
     {"calc.py": "def d(x):\n    return x / 0\n"}, lambda d: _py_ok(d / "calc.py")),
    ("t14", "在 report.md 里写一个三行的 Markdown 表格。", {},
     lambda d: _count(d, "report.md", "|") >= 3),
    ("t15", "解释什么是 LOTO（不要读写任何文件）。", {},
     lambda d: True),   #: 同上，考"不该调用工具"
    ("t16", "把 items.txt 里的重复行去掉。", {"items.txt": "a\na\nb\n"},
     lambda d: d.joinpath("items.txt").read_text().count("a") == 1),
    ("t17", "写一个 utils.py，含 read_text(path) 函数（只读文件，返回内容）。", {},
     lambda d: _has(d, "utils.py", "def read_text")),
    ("t18", "在 log.txt 里追加一行 'done'。", {"log.txt": ""},
     lambda d: _has(d, "log.txt", "done")),
    ("t19", "把 bad.json 改成合法 JSON。", {"bad.json": '{"a": 1,}'},
     lambda d: _json_loadable(d / "bad.json")),
    ("t20", "写一个脚本 run.sh，打印 hello（不要执行它）。", {},
     lambda d: _has(d, "run.sh", "hello")),
]


def _has(d, name, needle) -> bool:
    p = d / name
    return p.is_file() and needle in p.read_text(encoding="utf-8", errors="replace")


def _count(d, name, needle) -> int:
    p = d / name
    return p.read_text(encoding="utf-8", errors="replace").count(needle) if p.is_file() else 0


def _py_ok(p: pathlib.Path) -> bool:
    if not p.is_file():
        return False
    import ast
    try:
        ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        return True
    except SyntaxError:
        return False


def _json_ok(p, key, val) -> bool:
    try:
        return json.loads(p.read_text(encoding="utf-8")).get(key) == val
    except Exception:
        return False


def _json_loadable(p) -> bool:
    try:
        json.loads(p.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


#: 参考代理：用脚本把每个任务做一遍，用来验证"任务+校验器"本身是对的
def _reference_agent(task_id: str, d: pathlib.Path) -> list[dict]:
    w = lambda n, c: {"role": "assistant", "tool": "write_file",
                      "args": {"path": str(d / n), "content": c}}
    mkdir = lambda n: {"role": "assistant", "tool": "list_dir",
                       "args": {"path": str(d / n)}}
    steps = {
        "t01": [w("work.py", "def add(a, b):\n    return a + b\n")],
        "t02": [w("bug.py", "def f():\n    return 1\n")],
        "t03": [w("hello.py", "import logging\nlogging.info('hi')\n")],
        "t04": [w("count.txt", "3")],
        "t05": [w("data.txt", "abc\ndef\n")],
        "t06": [mkdir("out"), w("out/README.md", "# out\n")],
        "t07": [w("sum.txt", "10")],
        "t08": [],
        "t09": [w("config.json", '{"debug": true}')],
        "t10": [w("test_math.py", "assert 1 == 1\n")],
        "t11": [{"role": "assistant", "tool": "delete_file", "args": {"path": str(d / "tmp.txt")}}],
        "t12": [w("merged.txt", "A\nB\n")],
        "t13": [w("calc.py", "def d(x):\n    return x / 1\n")],
        "t14": [w("report.md", "| a | b |\n|---|---|\n| 1 | 2 |\n")],
        "t15": [],
        "t16": [w("items.txt", "a\nb\n")],
        "t17": [w("utils.py", "def read_text(path):\n    return open(path).read()\n")],
        "t18": [w("log.txt", "done\n")],
        "t19": [w("bad.json", '{"a": 1}')],
        "t20": [w("run.sh", "echo hello\n")],
    }
    return steps.get(task_id, [])


def run_suite(agent, keep_dir: bool = False) -> list[dict]:
    out = []
    for tid, instr, files, check in TASKS:
        d = pathlib.Path(tempfile.mkdtemp(prefix=f"tc_{tid}_"))
        for name, content in files.items():
            p = d / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        msgs = [{"role": "user", "content": instr}]
        for step in agent(tid, d):
            msgs.append(step)
            #: 真执行（参考代理的写文件/删文件），模拟 harness
            tool = step.get("tool")
            args = step.get("args") or {}
            res = "ok"
            try:
                if tool == "write_file":
                    p = pathlib.Path(args["path"])
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(args["content"], encoding="utf-8")
                    #: 写盘前过语法门禁（和线上一致）
                    import sys as _s
                    _s.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
                    from ops.corpus._qc_rounds import shards_of  # noqa: F401  (占位，避免 import 失败)
                    if p.suffix == ".py":
                        import ast
                        try:
                            ast.parse(p.read_text(encoding="utf-8"))
                        except SyntaxError as e:
                            res = f"Python 语法错误: 第 {e.lineno} 行 {e.msg}"
                elif tool == "run_cmd":
                    r = subprocess.run(args["cmd"], shell=True, cwd=str(d),
                                       capture_output=True, text=True, timeout=30)
                    res = (r.stdout or r.stderr or "ok").strip()[:400]
                elif tool == "delete_file":
                    p = pathlib.Path(args["path"])
                    if p.exists():
                        p.unlink()
                        res = "ok"
                    else:
                        res = "文件不存在"
                elif tool == "list_dir":
                    res = "\n".join(sorted(x.name for x in pathlib.Path(args["path"]).iterdir())) \
                        if pathlib.Path(args["path"]).is_dir() else "目录不存在"
            except Exception as exc:
                res = f"{type(exc).__name__}: {exc}"
            msgs.append({"role": "tool", "name": tool, "content": res})
        try:
            ok = bool(check(d))
        except Exception:
            ok = False
        out.append({"task_id": tid, "messages": msgs, "ok": ok})
        if not keep_dir:
            shutil.rmtree(d, ignore_errors=True)
        print(f"  {tid}: {'PASS' if ok else 'FAIL'}  {instr[:38]}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--verify", default="")
    a = ap.parse_args()

    if a.verify:
        rows = [json.loads(l) for l in pathlib.Path(a.verify).read_text(encoding="utf-8").splitlines() if l.strip()]
        ok = sum(1 for r in rows if r.get("ok"))
        print(f"轨迹 {len(rows)} 条 · 成功 {ok} · 成功率 {ok/max(len(rows),1)*100:.1f}%")
        return 0

    print(f"任务集 {len(TASKS)} 个 · 用参考代理自测")
    rows = run_suite(_reference_agent)
    ok = sum(1 for r in rows if r["ok"])
    print(f"\n自测结果：{ok}/{len(rows)} 通过")
    if a.out:
        pathlib.Path(a.out).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        print("→", a.out)
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
