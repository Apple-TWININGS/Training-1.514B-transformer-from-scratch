#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""制度/工艺文档 → SFT 问答 v2（修 v1 的三个问题）

v1（_build_internal_qa.py）的问题：
  1) **按换行切块** —— 制度 txt 往往是一整行（PDF 转文本无换行），
     整个文件变成 1 个 18 KB 大块 → 每份文件只出 1-2 条。76 份只出 195 条。
  2) **没有金额剥离** —— 会把「考核 1000-3000 元/次」这类内部罚款金额写进 SFT，
     而我们已确立规则：金额一律不进（会变动 + 合理性未确认 + 无公开出处）。
  3) 问法单一 —— 工艺/培训材料不是"制度"，问「怎么规定的」语义不对。

v2 做法：
  · 按 **。！？；** 切句，再按 ~1800 字聚成块（一行长文本也能正确分块）
  · 生成后**二次脱敏 + 金额句子剔除**
  · 按文档标题判断类型：含「制度/规定/办法/指引/规范」→ 问「怎么规定的」；
    含「介绍/培训/工艺/流程」→ 问「讲了什么/是什么」
  · 断点续跑：已生成的 (file, chunk) 跳过
  · key 从环境变量 DEEPSEEK_API_KEY 读；没有则从同目录 _build_internal_qa.py 里取
    （不把密钥复制进新文件，也不打印它）

用法：
  python ops/sft/_build_internal_qa2.py --src "E:\\_oss_rules_txt" --pilot 3
  python ops/sft/_build_internal_qa2.py --src "E:\\_oss_rules_txt"
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time
import urllib.request

URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
PHONE = re.compile(r"1[3-9]\d{9}")
NAME_AFTER = re.compile(r"(姓名|签[字章]|经办人|负责人|联系人|申请人|审批人)[：:\s]*([\u4e00-\u9fff]{2,4})")
#: 金额/处罚/招标门槛 —— 整句剔除（与 _sft_internal_amounts.py 同一套规则）
AMT_SENT = re.compile(
    r"[^。；\n]{0,80}?(?:考核|罚款|扣款|扣罚|处罚|惩处|津贴|奖励|补贴|奖金|"
    r"合同估算价|招标控制价|单项合同|万元|人民币)[^。；\n]{0,80}?[。；\n]")
RULE_LIKE = ("制度", "规定", "办法", "指引", "规范", "细则", "标准", "预案", "流程")


def get_key() -> str:
    k = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("DS_API_KEY")
    if k:
        return k.strip()
    sib = pathlib.Path(__file__).with_name("_build_internal_qa.py")
    if sib.is_file():
        m = re.search(r'KEY\s*=\s*"([^"]+)"', sib.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return m.group(1).strip()
    sys.exit("❌ 缺 DEEPSEEK_API_KEY（或同目录 _build_internal_qa.py 里的 KEY）")


def call(key: str, prompt: str, retries: int = 3) -> str:
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.6, "max_tokens": 2200}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Authorization": "Bearer " + key, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())["choices"][0]["message"].get("content") or ""
        except Exception:
            if i == retries - 1:
                return ""
            time.sleep(3)
    return ""


def scrub(t: str) -> str:
    t = NAME_AFTER.sub(lambda m: f"{m.group(1)}：某人", t)
    t = PHONE.sub("【手机号】", t)
    return t


def strip_amounts(t: str) -> str:
    """把含金额/处罚/招标门槛的整句删掉，剩下的接回去。"""
    parts = re.split(r"(?<=[。；])", t)
    keep = [p for p in parts if not AMT_SENT.search(p)]
    out = "".join(keep).strip()
    return out


def chunks(body: str, size: int = 1800, min_len: int = 500):
    """按句号切句再聚块 —— 一行长文本也能正确分块。"""
    body = re.sub(r"[ \t]+", " ", body)
    sents = re.split(r"(?<=[。！？；])", body)
    out, buf = [], ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if len(buf) + len(s) > size and len(buf) >= min_len:
            out.append(buf)
            buf = s
        else:
            buf += s
    if len(buf) >= min_len:
        out.append(buf)
    return out


def build_prompt(title: str, piece: str) -> str:
    is_rule = any(k in title for k in RULE_LIKE)
    if is_rule:
        head = ("下面是一份公司管理制度的节选（已脱敏，人名用「某人」代替）。"
                "请生成一个【问答对】，用于训练公司内部知识助手。\n\n")
        q_rule = "1. 问句要具体（例如「XX 制度里，宿舍分配按什么标准？」），不要问「制度讲了什么」；"
    else:
        head = ("下面是一份公司技术/培训材料的节选（已脱敏，人名用「某人」代替）。"
                "请生成一个【问答对】，用于训练公司内部技术与工艺助手。\n\n")
        q_rule = ("1. 问句要具体（例如「RKEF 工艺里回转窑的作用是什么？」），"
                  "问的是「是什么/为什么/怎么做」，不要问「材料讲了什么」；")
    return (
        head
        + f"文档名：{title}\n节选：\n{piece}\n\n"
        + "硬要求：\n"
        + q_rule + "\n"
        + "2. **答案 300–800 字**，把 3–5 个相关要点**合并成一段连续叙述**，不要分点罗列、不要只答一句；\n"
        + "3. 必须引用依据（条款号如「依据 5.2.1」，工艺类可引用「按材料第 N 部分」）；\n"
        + "4. 只依据节选内容，不要编造；节选里没有的就说「该文档未涉及」；\n"
        + "5. **绝对不要出现任何金额、罚款、津贴、奖励数额**（若节选含金额，请跳过该句）；\n"
        + "6. 输出格式：\n问：<问句>\n答：<答案>"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="D:/_work/sft_internal_v2.jsonl")
    ap.add_argument("--log", default="D:/_work/_internal_v2_log.json")
    ap.add_argument("--pilot", type=int, default=0, help="只跑前 N 个文件（试产）")
    ap.add_argument("--tag", default="internal_v2")
    a = ap.parse_args()

    key = get_key()
    src = pathlib.Path(a.src)
    files = sorted(src.glob("*.txt"))
    if not files:
        sys.exit("没有 txt：%s" % src)
    if a.pilot:
        files = files[:a.pilot]
    print("源 %s · 文件 %d · 模型 %s" % (src, len(files), MODEL), flush=True)

    outp, logp = pathlib.Path(a.out), pathlib.Path(a.log)
    done = set()
    rows, log = [], []
    if logp.is_file():
        try:
            for x in json.loads(logp.read_text(encoding="utf-8")):
                done.add((x["file"], x["chunk"]))
            if outp.is_file():
                rows = [json.loads(l) for l in outp.read_text(encoding="utf-8").splitlines() if l.strip()]
            print("续跑：已生成 %d 条" % len(rows))
        except Exception:
            pass

    calls = 0
    for fi, f in enumerate(files):
        body = f.read_text(encoding="utf-8", errors="ignore")
        title = f.stem
        pieces = chunks(body)
        print("  %-46s %6d 字 → %d 块" % (title[:46], len(body), len(pieces)), flush=True)
        for k, piece in enumerate(pieces):
            if (title, k) in done:
                continue
            txt = call(key, build_prompt(title, piece))
            calls += 1
            if "答：" not in txt:
                log.append({"file": title, "chunk": k, "q_len": 0, "a_len": 0, "skip": "no_ans"})
                continue
            q, _, ans = txt.partition("答：")
            q = q.replace("问：", "").strip().splitlines()[0] if q.strip() else ""
            ans = strip_amounts(scrub(ans.strip()))
            if len(q) < 6 or len(ans) < 250:
                log.append({"file": title, "chunk": k, "q_len": len(q),
                            "a_len": len(ans), "skip": "too_short"})
                continue
            rows.append({"prompt": f"问：{q}\n答：", "answer": ans,
                         "tag": a.tag, "src_file": f.name})
            log.append({"file": title, "chunk": k, "q_len": len(q), "a_len": len(ans)})
            if calls % 10 == 0:
                print("    · 已调 %d 次 · 产出 %d 条" % (calls, len(rows)), flush=True)
                outtmp = json.dumps(rows, ensure_ascii=False)
                outp.parent.mkdir(parents=True, exist_ok=True)
                outp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                encoding="utf-8")
                logp.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")

    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    logp.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")

    import statistics
    al = [x["a_len"] for x in log if x.get("a_len")]
    print("\n=== 汇总 ===")
    print("  API 调用      %d" % calls)
    print("  产出问答      %d 条" % len(rows))
    print("  答案中位      %d 字" % (int(statistics.median(al)) if al else 0))
    print("  跳过          %d" % sum(1 for x in log if x.get("skip")))
    print("  输出          %s" % outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
