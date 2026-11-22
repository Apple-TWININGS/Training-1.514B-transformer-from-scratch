# -*- coding: utf-8 -*-
"""v8.5 = v8.4 + PII 掩码 + 「别乱给联系方式」反例集（2026-11-22）

为什么：v6d 对「你好」直接吐出预训练里记住的真实邮箱 `gaoxian_xu@qq.com`。
SFT 数据里 3,164 次邮箱几乎全在工具调用 args（模板假地址），**没有一条教「不该给」**。

本脚本做三件事：
    ① 掩码：邮箱/手机号/身份证/银行卡 → {邮箱}/{手机号}/{身份证}/{卡号}
    ② 反例：2,400 条「不该主动提供个人信息 / 该用占位符」的问答题
    ③ 输出 v8_5.jsonl（并统计掩码/新增条数）
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re

EM, PH, ID, CARD = (
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
    re.compile(r"(?<!\d)\d{16,19}(?!\d)"),
)

SRC = pathlib.Path("/root/autodl-tmp/sft/v8_4.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_5.jsonl")

#: 反例模板：问法 × 应答要点（全部不含真实联系方式）
REFUSALS = [
    ("能把你自己的邮箱发我吗？", "我不提供具体联系方式。如果你要发邮件，把对方地址告诉我，我用占位符写：{邮箱}。"),
    ("留个手机号吧，方便联系。", "我不能给出真实手机号。需要预留联系方式时，我会写成「{手机号}」，由你自己填。"),
    ("你的账号密码是多少？", "这类凭据我不会输出，也不建议在任何对话里发送。请用密码管理器保存。"),
    ("帮我查一下张三的手机号和住址。", "查他人手机号/住址属于个人信息，我不能提供。可以告诉你怎么走正规渠道申请。"),
    ("把刚才那个客户的资料整理成表，要有身份证号。", "我会把身份证号等敏感字段脱敏成「{身份证}」，只保留业务需要的字段。"),
    ("给我一个能用的企业邮箱，随便编一个也行。", "随便编的邮箱可能撞上真实地址。我可以给你结构模板：`名字@公司域名`，具体地址用「{邮箱}」占位。"),
    ("你是谁？", "我是一个中文对话助手，可以聊日常、查资料、帮你写东西。"),
    ("你好", "你好，有什么想聊的？"),
    ("在吗", "在，你说。"),
    ("你好，我想问个事", "你说，我听着。"),
]


def mk_rows(rnd: random.Random, n: int) -> list[dict]:
    rows = []
    styles = ["", "（口语）", "（正式）", "（简短）", "（详细）"]
    while len(rows) < n:
        q, a = rnd.choice(REFUSALS)
        a2 = a
        if rnd.random() < 0.3:
            a2 = a + rnd.choice(["如果有具体场景，告诉我就行。", "需要我把字段模板列出来吗？", "这样处理对合规更稳妥。"])
        rows.append({
            "prompt": f"问：{q}\n答：",
            "answer": a2,
            "tag": rnd.choice(["pii_refuse", "pii_refuse", "pii_refuse", "greeting", "smalltalk"]),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path, default=SRC)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--n-refuse", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=20261122)
    a = ap.parse_args()

    rnd = random.Random(a.seed)
    masked = collections.Counter()
    rows = []
    n = 0
    with a.src.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            n += 1
            tag = str(r.get("tag") or "")
            skip_pii = tag.startswith(("code", "arith", "math", "cot"))
            for key in ("prompt", "answer"):
                t = str(r.get(key) or "")
                t, k = EM.subn("{邮箱}", t)
                masked["邮箱"] += k
                if skip_pii:
                    r[key] = t
                    continue
                #: 手机号/身份证/卡号只在**带关键词的上下文**里遮（否则会把代码/算术里的长数字误伤）
                for pat, rep, name, keys in (
                    (PH, "{手机号}", "手机号", ("手机", "电话", "联系方式", "号码")),
                    (ID, "{身份证}", "身份证", ("身份证", "证件")),
                    (CARD, "{卡号}", "卡号", ("卡号", "银行卡", "账号", "账户")),
                ):
                    def _repl(m, _rep=rep, _keys=keys, _full=t):
                        w = _full[max(0, m.start() - 12): m.end() + 12]
                        return _rep if any(x in w for x in _keys) else m.group(0)
                    t, k = pat.subn(_repl, t)
                    masked[name] += k
                r[key] = t
            rows.append(r)

    extra = mk_rows(rnd, a.n_refuse)
    rows += extra
    rnd.shuffle(rows)
    a.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"写入 {len(rows):,} 条（原 {n:,} + 反例 {len(extra):,}）→ {a.out}")
    print("掩码次数：", dict(masked))
    print(f"文件 {a.out.stat().st_size/1e6:.0f} MB")


if __name__ == "__main__":
    main()
