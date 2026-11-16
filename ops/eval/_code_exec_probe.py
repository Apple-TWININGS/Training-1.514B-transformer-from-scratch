#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""代码能力「真执行」探针（2026-11-16）

610 的 code 维是 keyword 判据（36%），会**低估**模型：2026-11-16 在 1.5B SFT v1 上
实测 keyword 9/25 = 36%，而真执行 10 题里过 6 题 = 60%。

这个探针做的事：
  1. 对每道题生成代码（截断在 EOS=1）
  2. 从生成文本里抽出 `def <name>(...)` 整段
  3. 写进临时文件，**带 assert 测试跑子进程**（8 秒超时）
  4. 统计通过率 + 失败原因

用法：
  python ops/eval/_code_exec_probe.py --ckpt /path/to.pt
  python ops/eval/_code_exec_probe.py --ckpt a.pt --ckpt b.pt    # 多个模型对比
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research.pretrain500 import GPT500  # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = (1, 2)

#: (题面, 函数名, 测试代码)
TASKS: list[tuple[str, str, str]] = [
    ("写一个 Python 函数 is_palindrome(s)，判断字符串是否是回文。",
     "is_palindrome",
     'assert is_palindrome("aba")==True\nassert is_palindrome("ab")==False\n'
     'assert is_palindrome("")==True'),
    ("写一个 Python 函数 is_prime(n)，判断整数是否为质数。",
     "is_prime",
     'assert is_prime(2)==True\nassert is_prime(9)==False\nassert is_prime(17)==True'),
    ("写一个 Python 函数 factorial(n)，返回 n 的阶乘。",
     "factorial",
     'assert factorial(5)==120\nassert factorial(1)==1'),
    ("写一个 Python 函数 gcd(a, b)，返回最大公约数。",
     "gcd",
     'assert gcd(12, 18)==6\nassert gcd(7, 13)==1'),
    ("写一个 Python 函数 reverse_string(s)，返回反转后的字符串。",
     "reverse_string",
     'assert reverse_string("abc")=="cba"\nassert reverse_string("")==""'),
    ("写一个 Python 函数 max_in_list(xs)，返回列表最大值。",
     "max_in_list",
     'assert max_in_list([3,1,4,1,5])==5\nassert max_in_list([-2,-9])==-2'),
    ("写一个 Python 函数 count_vowels(s)，统计元音字母个数。",
     "count_vowels",
     'assert count_vowels("hello")==2\nassert count_vowels("xyz")==0'),
    ("写一个 Python 函数 fib(n)，返回斐波那契数列第 n 项（fib(1)=1, fib(2)=1）。",
     "fib",
     'assert fib(1)==1\nassert fib(2)==1\nassert fib(7)==13'),
    ("写一个 Python 函数 sum_even(xs)，返回列表里所有偶数之和。",
     "sum_even",
     'assert sum_even([1,2,3,4])==6\nassert sum_even([1,3])==0'),
    ("写一个 Python 函数 dedup(xs)，去掉重复元素并保持原顺序。",
     "dedup",
     'assert dedup([1,2,1,3])==[1,2,3]\nassert dedup([])==[]'),
]


def build(ckpt: str):
    from tokenizers import Tokenizer

    ck = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model"]
    for p in ("module._orig_mod.", "module.", "_orig_mod."):
        if any(str(k).startswith(p) for k in sd):
            sd = {str(k)[len(p):] if str(k).startswith(p) else str(k): v for k, v in sd.items()}
    ac = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    if isinstance(ck.get("arch"), dict):
        ac.update(ck["arch"])
        for a, b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if a in ck["arch"]:
                ac[b] = int(ck["arch"][a])
    model = GPT500(vocab=int(ck.get("vocab") or 65536), d=int(ac["d"]),
                   n_layer=int(ac.get("layers")), n_head=int(ac.get("heads")),
                   n_kv=int(ac.get("kv_heads")), hidden=int(ac["hidden"]),
                   max_seq=4096, modern=True, tie=bool(ac.get("tie", True)))
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda(), Tokenizer.from_file(TOK)


@torch.no_grad()
def gen(model, tok, prompt: str, n: int = 300, temp: float = 0.4) -> str:
    ids = tok.encode(f"问：{prompt}\n答：").ids
    out = list(ids)
    x = torch.tensor([ids], device="cuda")
    o = model(x, None, use_cache=True)
    logits, past = o if isinstance(o, tuple) else (o, None)
    got: list[int] = []
    for _ in range(n):
        lg = logits[:, -1, :].float() / temp
        nxt = torch.multinomial(torch.softmax(lg, dim=-1), 1)
        t = int(nxt.item())
        if t in EOS:
            break
        got.append(t)
        o2 = model(nxt, past, use_cache=True)
        logits, past = o2 if isinstance(o2, tuple) else (o2, past)
    return tok.decode(got, skip_special_tokens=True)


def extract(code: str, fname: str) -> str | None:
    """抽出 `def fname(...)` 到下一个顶层 def 之前的整段。"""
    m = re.search(rf"def\s+{fname}\s*\(", code)
    if not m:
        return None
    body = code[m.start():]
    lines, out, started = body.splitlines(), [], False
    for ln in lines:
        if ln.startswith("def "):
            if started:
                break
            started = True
        out.append(ln)
    return "\n".join(out).rstrip() or None


def run_code(code: str, test: str, timeout: int = 8) -> tuple[bool, str]:
    src = f"{code}\n\n{test}\n"
    path = ""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                         encoding="utf-8") as f:
            f.write(src)
            path = f.name
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout)
        if r.returncode == 0:
            return True, ""
        err = r.stderr.decode("utf-8", "replace").strip().splitlines()
        return False, (err[-1][:80] if err else f"exit {r.returncode}")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:  # noqa: BLE001
        return False, type(exc).__name__
    finally:
        if path:
            pathlib.Path(path).unlink(missing_ok=True)


def evaluate(ckpt: str) -> int:
    model, tok = build(ckpt)
    torch.manual_seed(11)
    passed = 0
    print(f"\n=== {pathlib.Path(ckpt).name} ===")
    for q, fname, test in TASKS:
        txt = gen(model, tok, q)
        code = extract(txt, fname)
        if code is None:
            print(f"✗ {fname:<16} 没抽出函数 | {txt[:50]}")
            continue
        ok, why = run_code(code, test)
        passed += 1 if ok else 0
        print(f"{'✓' if ok else '✗'} {fname:<16} {why or 'asserts 全过'}")
        if not ok:
            print(f"    {code[:100].replace(chr(10), ' / ')}")
    print(f"\n执行通过 {passed}/{len(TASKS)} = {passed / len(TASKS) * 100:.0f}%")
    del model
    torch.cuda.empty_cache()
    return passed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    args = ap.parse_args()
    for c in args.ckpt:
        evaluate(c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
