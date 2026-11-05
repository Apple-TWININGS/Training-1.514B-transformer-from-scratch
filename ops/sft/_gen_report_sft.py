"""年报/审计报告 → 风控分析 SFT 生成器。

设计要点（这是和普通 CoT 生成器的区别）
------------------------------------
① **数字必须出自原文**：先从年报里抽出所有数字集合，生成后的答案里出现的数字
   必须全部落在该集合内（或由它们简单运算得出）。越界即拒 —— 这是防编造的核心。
② **七类任务**，长答/短答混合，训练长度适配
③ **有的题故意缺条件**：检验「条件不足时说不确定」而不是硬编
④ 每条答案必须给「结论」，且必须能回指原文

用法
----
    python _gen_report_sft.py --dir D:/年报 --out docs/sft/report_sft.jsonl
    python _gen_report_sft.py --dir ... --tasks abnormal,audit --budget 200
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import random
import re
import time
import urllib.error
import urllib.request

API = "https://api.deepseek.com/chat/completions"

#: ── 七类任务 ──
TASKS = {
    "abnormal": {
        "name": "财务异常识别",
        "prompt": ("下面是{company}的财务摘要。请识别其中**最值得警惕的 {n} 个财务异常**，"
                   "每个异常要说明：①异常现象（引用具体数字）②可能的成因 ③建议进一步核查什么。"),
        "sys": ("你是资深财务尽调顾问。要求：\n"
                "1. 只能使用输入里出现的数字，**绝不允许编造或估算**\n"
                "2. 每个异常都要指出对应的原始数字\n"
                "3. 800–1500 字\n"
                "4. 结尾给一段「结论」，按严重程度排序\n"
                "5. 如果数据不足以判断，明确说「缺少 X 数据，无法判断」"),
        "min_len": 600,
    },
    "cashflow": {
        "name": "现金流质量",
        "prompt": ("请分析{company}的**利润质量与现金流匹配度**："
                   "净利润和经营现金流是否匹配？如果不匹配，可能是什么原因？"),
        "sys": ("你是财务分析师。要求：\n"
                "1. 只用输入里的数字\n"
                "2. 必须计算「经营现金流 / 净利润」比值（如果两者都有）\n"
                "3. 600–1200 字\n"
                "4. 结尾给结论：利润质量「高/中/低」，并说理由"),
        "min_len": 500,
    },
    "related": {
        "name": "关联交易识别",
        "prompt": ("下面材料里有哪些**可能构成关联交易或利益输送**的迹象？"
                   "请逐条列出，并说明为什么可疑、需要核查什么。"),
        "sys": ("你是风控合规专家。要求：\n"
                "1. 只能基于输入材料，不要假设未写明的关联方\n"
                "2. 如果材料里没有关联交易信息，**必须直说「材料中未发现关联交易信息」**，不许编\n"
                "3. 600–1200 字"),
        "min_len": 400,
    },
    "solvency": {
        "name": "偿债与流动性风险",
        "prompt": ("请评估{company}的**短期偿债能力与流动性风险**，"
                   "指出最关键的 2–3 个风险点，并说明触发条件。"),
        "sys": ("你是信用分析师。要求：\n"
                "1. 只用输入里的数字；缺哪个比率就说缺\n"
                "2. 必须区分「已经发生」和「可能发生」\n"
                "3. 700–1300 字\n"
                "4. 结尾给风险等级：高/中/低"),
        "min_len": 500,
    },
    "audit": {
        "name": "审计意见解读",
        "prompt": ("下面是审计报告相关内容。请解读：①审计意见类型 ②关键审计事项说明了什么风险 "
                   "③如果意见不是标准无保留，具体影响是什么。"),
        "sys": ("你是审计专家。要求：\n"
                "1. 准确识别意见类型（标准无保留/带强调事项段/保留/否定/无法表示意见）\n"
                "2. 关键审计事项要解释「审计师为什么关注它」\n"
                "3. 700–1400 字\n"
                "4. 如果输入里没有审计意见，必须直说「本材料未包含审计意见」"),
        "min_len": 400,
    },
    "summary": {
        "name": "一段话风险摘要（短答）",
        "prompt": "用**不超过 120 字**概括{company}最主要的财务风险。",
        "sys": ("你回答极其简洁。要求：\n"
                "1. 不超过 120 字\n"
                "2. 必须点到具体数字\n"
                "3. 一句话说清最严重的问题"),
        "min_len": 40,
        "max_len": 200,
    },
    "json": {
        "name": "结构化 JSON 输出",
        "prompt": ("请把{company}的财务风险输出为 JSON 数组，每个风险一个对象，"
                   '字段为：{"risk":"风险名","level":"高|中|低","evidence":"原文数字","action":"建议动作"}。'
                   "只输出 JSON，不要别的文字。"),
        "sys": ("你只输出合法 JSON，不要任何解释文字、不要 markdown 代码块标记。\n"
                "1. 每个 risk 的 evidence 必须来自输入原文\n"
                "2. 最多 5 条\n"
                "3. 必须是可被 json.loads 解析的数组"),
        "min_len": 100,
        "json_only": True,
    },
}

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?")
CJK = re.compile(r"[\u4e00-\u9fff]")
SENT = "。！？；…\"'）)】」』"


def nums_in(text: str) -> set[str]:
    """抽取文本里的所有数字（归一化：去逗号）。"""
    out = set()
    for m in NUM_RE.finditer(text):
        s = m.group(0).replace(",", "")
        out.add(s.rstrip("%"))
        #: 也接受百分数去掉 % 的形式
        if s.endswith("%"):
            out.add(s.rstrip("%"))
    return out


def answer_numbers_ok(ans: str, allowed: set[str], tol: float = 0.02) -> tuple[bool, str]:
    """答案里的数字是否都能在原文数字集中找到（或能由它们算术得出）。

    宽松策略：只硬拒「明显凭空」的数字——即与 allowed 里任何数字都不接近、
    且不是 allowed 里两数简单运算结果。
    """
    if not allowed:
        return True, ""
    a_nums = set()
    for m in NUM_RE.finditer(ans):
        s = m.group(0).replace(",", "").rstrip("%")
        a_nums.add(s)
    #: allowed 的数值版
    avals = []
    for s in allowed:
        try:
            avals.append(float(s))
        except Exception:
            pass
    #: 允许的运算结果（比值、差值、和）
    derived = set()
    for i, x in enumerate(avals[:200]):
        for y in avals[max(0, i - 20):i + 20]:
            for v in (x - y, x + y, x / y if y else None, x * y / 100):
                if v is not None and abs(v) < 1e9:
                    derived.add(round(v, 2))
    bad = []
    for s in a_nums:
        try:
            v = float(s)
        except Exception:
            continue
        if abs(v) < 10:          #: 小数字（1,2,3 条）不算
            continue
        hit = any(abs(v - x) <= max(abs(x) * tol, 0.01) for x in avals)
        if hit:
            continue
        hit2 = any(abs(v - d) <= max(abs(d) * 0.05, 0.5) for d in derived)
        if hit2:
            continue
        bad.append(s)
    if bad:
        return False, f"编造数字 {bad[:3]}"
    return True, ""


def extract_summary(text: str, max_chars: int = 6000) -> str:
    """取年报里最有信息量的片段：优先含财务关键词的段落。"""
    KEYS = ("营业收入", "净利润", "经营活动产生的现金流量净额", "资产负债率",
            "存货", "应收账款", "毛利率", "归属于", "同比", "审计意见",
            "关键审计事项", "关联交易", "研发投入", "总资产", "净资产")
    paras = [p.strip() for p in re.split(r"\n{2,}|。\n", text) if len(p.strip()) > 30]
    scored = []
    for p in paras:
        sc = sum(1 for k in KEYS if k in p)
        if sc:
            scored.append((sc, len(p), p))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    out, n = [], 0
    for _, _, p in scored:
        if n + len(p) > max_chars:
            break
        out.append(p)
        n += len(p)
    if not out:
        return text[:max_chars]
    return "\n\n".join(out)


def call(key: str, sys_p: str, user_p: str, model: str, max_tok: int = 3000) -> str:
    body = json.dumps({"model": model,
                       "messages": [{"role": "system", "content": sys_p},
                                    {"role": "user", "content": user_p}],
                       "temperature": 0.7, "max_tokens": max_tok}).encode()
    for att in range(3):
        try:
            req = urllib.request.Request(API, data=body, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=240) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503) and att < 2:
                time.sleep(2 ** att * 2)
                continue
            return f"__ERR__HTTP{exc.code}"
        except Exception as exc:
            if att == 2:
                return f"__ERR__{type(exc).__name__}"
            time.sleep(2 ** att)
    return "__ERR__"


def quality_ok(ans: str, task: str, src_nums: set[str]) -> tuple[bool, str]:
    if not ans or ans.startswith("__ERR__"):
        return False, "api"
    t = TASKS[task]
    n = len(ans)
    if n < t["min_len"]:
        return False, f"短({n}<{t['min_len']})"
    if n > t.get("max_len", 4000):
        return False, f"长({n})"
    if task == "json":
        s = ans.strip()
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
        try:
            arr = json.loads(s)
            if not isinstance(arr, list) or not arr:
                return False, "JSON 非数组"
        except Exception:
            return False, "JSON 不合法"
    else:
        #: 必须引用数字（防空话）
        if not any(ch.isdigit() for ch in ans):
            return False, "无数字"
        #: 必须给结论
        if "结论" not in ans and "综上" not in ans and task != "summary":
            return False, "无结论"
        #: 必须像中文
        cj = len(CJK.findall(ans))
        if cj / max(n, 1) < 0.3:
            return False, f"中文少({cj/n*100:.0f}%)"
    #: 数字必须出自原文
    ok, why = answer_numbers_ok(ans, src_nums)
    if not ok:
        return False, why
    return True, ""


def read_text(p: pathlib.Path) -> str:
    suf = p.suffix.lower()
    try:
        if suf == ".txt":
            return p.read_text(encoding="utf-8", errors="replace")
        if suf == ".docx":
            import html
            import zipfile
            with zipfile.ZipFile(p) as z:
                x = z.read("word/document.xml").decode("utf-8", "replace")
            x = re.sub(r"</w:p>", "\n", x)
            return html.unescape(re.sub(r"<[^>]+>", "", x))
        if suf == ".pdf":
            try:
                import pypdf
                r = pypdf.PdfReader(str(p))
                return "\n".join((pg.extract_text() or "") for pg in r.pages[:200])
            except Exception:
                return ""
        if suf in (".html", ".htm"):
            import html
            raw = p.read_text(encoding="utf-8", errors="replace")
            raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
            raw = re.sub(r"<br\s*/?>|</p>", "\n", raw, flags=re.I)
            return html.unescape(re.sub(r"<[^>]+>", "", raw))
    except Exception:
        return ""
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="docs/sft/report_sft.jsonl")
    ap.add_argument("--tasks", default="abnormal,cashflow,related,solvency,audit,summary,json")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--budget", type=float, default=200.0)
    ap.add_argument("--max-reports", type=int, default=200)
    a = ap.parse_args()

    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        print("missing DEEPSEEK_API_KEY")
        return 2

    root = pathlib.Path(a.dir)
    files = [p for p in sorted(root.rglob("*"))
             if p.suffix.lower() in (".txt", ".docx", ".pdf", ".html", ".htm")]
    print(f"找到 {len(files)} 个文件")
    if not files:
        return 1

    tasks = [x.strip() for x in a.tasks.split(",") if x.strip() in TASKS]
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20261105)
    jobs = []
    for p in files[: a.max_reports]:
        text = read_text(p)
        if len(text) < 2000:
            continue
        company = re.sub(r"[_\-].*$", "", p.stem)[:30]
        summary = extract_summary(text)
        snums = nums_in(summary)
        with_n = rng.choice([2, 3, 3, 4])
        for tk in tasks:
            t = TASKS[tk]
            prompt = t["prompt"].format(company=company, n=with_n)
            user = f"{prompt}\n\n【材料】\n{summary}"
            jobs.append((tk, company, user, t["sys"], snums))

    print(f"生成任务 {len(jobs)} 条（{len(set(j[1] for j in jobs))} 家公司 × "
          f"{len(tasks)} 类）")

    stat = {"ok": 0, "rej": 0}
    rej_reasons: dict[str, int] = {}
    chars = 0
    t0 = time.time()
    with out.open("w", encoding="utf-8") as fh, \
         cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(call, key, s, u, a.model): (tk, co, sn)
                for tk, co, u, s, sn in jobs}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            tk, co, sn = futs[fut]
            ans = fut.result()
            ok, why = quality_ok(ans, tk, sn)
            if not ok:
                stat["rej"] += 1
                rej_reasons[why.split("(")[0]] = rej_reasons.get(why.split("(")[0], 0) + 1
                continue
            fh.write(json.dumps({
                "prompt": TASKS[tk]["prompt"].format(company=co, n=3),
                "answer": ans, "tag": f"report_{tk}",
                "src": "deepseek_report", "company": co,
            }, ensure_ascii=False) + "\n")
            fh.flush()
            stat["ok"] += 1
            chars += len(ans)
            if i % 100 == 0:
                cost = chars * 1.5 / 1e6 * 8
                print(f"  {i}/{len(jobs)} · 收 {stat['ok']} · 拒 {stat['rej']} · "
                      f"¥{cost:.0f}/{a.budget:.0f} · {(time.time()-t0)/60:.0f}min",
                      flush=True)
                if cost >= a.budget:
                    print("  达到预算上限")
                    break

    print(f"\n完成：{stat['ok']:,} 条 · {chars/1e6:.2f}M 字 ≈ ¥{chars*1.5/1e6*8:.0f}")
    print(f"拒绝 {stat['rej']} 条，原因分布：")
    for k, v in sorted(rej_reasons.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
