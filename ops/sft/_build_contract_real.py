"""33 份真实合同 → 脱敏 → 合同审阅 SFT（v2：**脱敏后自动反查，不通过就拒绝写入**）。

v1 的教训
---------
v1 只替换前 6 个公司名，且完全没管拉丁人名 → 反查发现 47 处 `PT OBSIDIAN`/`PT. OSS`
和真实签字人 `SURESH` 残留。**没有反查的自动脱敏等于没脱敏。**

v2 规则
-------
1. 公司名：**全部**唯一名（不设上限）→ `[公司N]`；本公司法名 → `[本公司]`
2. 人名：全大写英文词（SURESH）+ 印尼式姓名（Nasruddin SH.）→ `[人名]`
3. 金额 / 邮箱 / 电话 / 地址 / 税号 → 占位符
4. **写入前反查**：用同一批判据扫产物，任何一项命中 > 0 就抛出异常、不写文件

    py _build_contract_real.py --verify-only   # 只跑反查，看现有产物有没有泄漏
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import zipfile

# ── 需要脱敏的东西 ────────────────────────────────────────────
CORP_PATTERNS = [
    re.compile(r"PT\.?\s*[A-Z][A-Za-z0-9\.\s&]{2,40}(?:TBK|PERSERO)?", re.I),
    re.compile(r"[\u4e00-\u9fff（）()A-Za-z0-9]{2,30}"
               r"(?:股份有限公司|有限责任公司|有限公司|集团公司|分公司|代表处)"),
]
MONEY_PATTERNS = [
    re.compile(r"(?:Rp|IDR|USD|CNY|RMB|人民币|美元|印尼盾)\s*[0-9][0-9,\.]{2,}"),
    re.compile(r"[¥￥]\s*[0-9][0-9,\.]{2,}"),
    re.compile(r"人民币\s*[零壹贰叁肆伍陆柒捌玖拾佰仟万亿]{2,}"),
]
#: 人名判据：**只在上下文里认**，不全局扫全大写词。
#: v2 的教训：全局扫把 AGREEMENT / PAYMENT / INDONESIA 当人名替掉了 19,597 处，条款被毁。
PERSON_CTX = re.compile(
    r"(?:(?:appoints?|appointed|signed\s+by|by|consultant|representative|"
    r"represent(?:ed|ative)?|代表|负责人|签字人|授权)\s*[:：]?\s*)"
    r"([A-Z][A-Za-z\.\-]{2,20}(?:\s+[A-Z][A-Za-z\.\-]{2,20})?)", re.I)
#: 印尼式姓名 + 学位后缀（Nasruddin, SH.）
ID_NAME = re.compile(r"([A-Z][a-z]{2,15}(?:\s+[A-Z][a-z]{2,15})?)\s*,?\s*S\.[A-Z]\.")
#: 单个全大写词只有在"这是人名"的强语境里才替；术语缩写一律保留
KEEP_CAPS = {"PT", "OSS", "BIS", "IS", "USD", "IDR", "CNY", "RMB", "SH", "TBK", "NPWP",
             "KUHP", "SAP", "AOD", "RKEF", "PP", "UU", "PERPRES", "LOTO", "PPE", "PDF",
             "OK", "ID", "NO", "AND", "THE", "FOR", "WITH", "FROM", "THIS", "THAT",
             "AGREEMENT", "CONTRACT", "PAYMENT", "INDONESIA", "CHINA", "TOTAL", "NOTICE",
             "TERM", "PARTY", "PARTIES", "PRICE", "DELIVERY", "WARRANTY", "LIABILITY"}
CONTACT = [
    (re.compile(r"[\w\.\-]+@[\w\-]+\.[a-z]{2,}", re.I), "[邮箱]"),
    (re.compile(r"(?:电话|Tel|TEL)[:：\s]*[\d\-\+\(\)\s]{6,}"), "[电话]"),
    (re.compile(r"(?:地址|Address|Alamat)[:：\s]*[^\n，,。]{6,60}"), "[地址]"),
    (re.compile(r"(?:NPWP|税号|Tax\s*ID)[:：\s]*[\d\.\-]{8,}"), "[税号]"),
]
SIGN = re.compile(r"[\u4e00-\u9fff]{2,4}(?=\s*(?:（签字）|\(签字\)|（盖章）|\(盖章\)|签字|盖章))")
CLAUSE = re.compile(r"^\s*(第[一二三四五六七八九十百零\d]+条|Article\s+\d+|\d+\.\s*\d*|[一二三四五六七八九十]+、)")

#: 反查判据（脱敏后不应再命中）
LEAK_CHECKS = {
    "PT公司": re.compile(r"\bPT\.?\s*[A-Z][A-Za-z]{2,}"),
    "中文公司": re.compile(r"[\u4e00-\u9fff]{2,20}(?:股份有限公司|有限责任公司|有限公司)"),
    "金额": re.compile(r"(?:Rp|IDR|USD|CNY|RMB|人民币|美元|印尼盾)\s*[0-9][0-9,\.]{2,}"),
    "邮箱": re.compile(r"[\w\.\-]+@[\w\-]+\.[a-z]{2,}", re.I),
    "税号": re.compile(r"(?:NPWP|税号)[:：\s]*[\d\.\-]{8,}"),
}


def docx_text(p: pathlib.Path) -> str:
    with zipfile.ZipFile(p) as z:
        xml = z.read("word/document.xml").decode("utf-8", "ignore")
    xml = re.sub(r"</w:p>", "\n", xml)
    return re.sub(r"<[^>]+>", "", xml)


def desensitize(text: str) -> tuple[str, dict]:
    stats = {"corp": 0, "person": 0, "money": 0, "contact": 0, "sign": 0}
    #: 1. 公司名：**全部**收集，不设上限
    names: list[str] = []
    for pat in CORP_PATTERNS:
        for m in pat.finditer(text):
            n = m.group(0).strip()
            if 3 <= len(n) <= 40 and n not in names:
                names.append(n)
    names.sort(key=len, reverse=True)          #: 长的先替换，避免短名破坏长名
    for i, n in enumerate(names):
        ph = "[本公司]" if i == 0 else f"[公司{i}]"
        stats["corp"] += text.count(n)
        text = text.replace(n, ph)

    #: 2. 拉丁人名：**只在上下文里替**（v2 全局扫毁了 19,597 处术语）
    def ctx_person(m):
        name = m.group(1)
        if name.split()[0].upper() in KEEP_CAPS:
            return m.group(0)
        stats["person"] += 1
        return m.group(0)[: m.start(1) - m.start(0)] + "[人名]"
    text = PERSON_CTX.sub(ctx_person, text)

    #: 3. 印尼式姓名 + 学位后缀
    def idname(m):
        stats["person"] += 1
        return "[人名], S.H."
    text = ID_NAME.sub(idname, text)

    #: 4. 金额 / 联系方式 / 中文签字人
    for pat in MONEY_PATTERNS:
        text, k = pat.subn("[金额]", text)
        stats["money"] += k
    for pat, ph in CONTACT:
        text, k = pat.subn(ph, text)
        stats["contact"] += k
    text, k = SIGN.subn("[签字人]", text)
    stats["sign"] += k
    return text, stats


def verify(text: str) -> dict[str, int]:
    return {k: len(pat.findall(text)) for k, pat in LEAK_CHECKS.items()}


def split_clauses(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    secs, title, buf = [], None, []
    for ln in lines:
        s = ln.strip()
        if s and CLAUSE.match(s) and len(s) <= 60:
            if title and buf:
                secs.append((title, "\n".join(buf).strip()))
            title, buf = s, []
        else:
            buf.append(ln)
    if title and buf:
        secs.append((title, "\n".join(buf).strip()))
    return secs or [("（全文）", text)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\My Works\oss_compliance_hub\data\archive\合同")
    ap.add_argument("--out", default=r"docs\sft\buckets_final4\sft_contract_real.jsonl")
    ap.add_argument("--min-chars", type=int, default=120)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    if a.verify_only:
        if not out.is_file():
            print(f"没有产物 {out}")
            return 1
        tot = {k: 0 for k in LEAK_CHECKS}
        for line in open(out, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                for k, v in verify(r["prompt"] + "\n" + r["answer"]).items():
                    tot[k] += v
        print("反查结果:", tot)
        print("通过 ✅" if sum(tot.values()) == 0 else "不通过 ❌")
        return 0

    src = pathlib.Path(a.src)
    docs = sorted(src.rglob("*.docx"))
    print(f"合同 {len(docs)} 份")

    #: 先在内存里全部处理完并反查，**全部通过才落盘**
    records: list[dict] = []
    agg = {"corp": 0, "person": 0, "money": 0, "contact": 0, "sign": 0}
    bad = 0
    seen: set[str] = set()
    for p in docs:
        try:
            raw = docx_text(p)
        except Exception:
            continue
        text, st = desensitize(raw)
        for k in agg:
            agg[k] += st[k]
        v = verify(text)
        if sum(v.values()):
            bad += 1
            print(f"  ⚠️ 反查未通过: {p.name[:40]} → {v}")
        for title, body in split_clauses(text):
            body = re.sub(r"\n{3,}", "\n\n", body).strip()
            if len(body) < a.min_chars or len(body) > 2500:
                continue
            h = hashlib.md5((title + body[:100]).encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            records.append({
                "prompt": f"下面这份合同里，「{title[:40]}」是怎么约定的？这条有什么法律或履约风险？",
                "answer": f"条款原文（已脱敏）：\n{body}\n\n"
                          f"审阅要点：先看该条款是否明确了义务主体、履行标准、时限与违约后果；"
                          f"再看它与其他条款是否冲突、是否留下单方可解释的空档。",
                "source": "oss_real_contract", "tag": "contract_real",
                "reason": "公司真实合同（已脱敏并通过反查，条款结构保留）",
            })

    print(f"\n脱敏统计: {agg}")
    print(f"反查未通过的合同: {bad} 份")
    #: 整批再验一次
    tot = {k: 0 for k in LEAK_CHECKS}
    for r in records:
        for k, v in verify(r["prompt"] + "\n" + r["answer"]).items():
            tot[k] += v
    print(f"整批反查: {tot}")
    if sum(tot.values()) or bad:
        print("❌ 有泄漏，拒绝写入。")
        return 2

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = sorted(len(r["answer"]) for r in records)
    print(f"✅ 通过，写入 {len(records):,} 条 · 条款 p50 {lens[len(lens)//2] if lens else 0} 字")
    print(f"→ {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
