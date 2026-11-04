"""生成配比表（Excel）：每个桶的配额、占比、数据来源、可用量、状态。

数据来源要写清楚"从哪来的"，因为这张表是给评审和后续维护看的——
说不清来源的配额，等于埋了个账。
"""
from __future__ import annotations

import json
import pathlib

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

V9 = pathlib.Path(r"D:\_work\quota_v12_snapshot.json")

#: 桶 → (中文名, 数据来源, 可用量token, 状态)
#: 状态：✅ 已就绪 / ⏳ 正在产出 / ⚠️ 待补 / 🔒 已有数据未接
BUCKETS = {
    "code": ("代码", "code_sc(19G) / code_plus / dl_code(4.5B) / dl_code2(3.0B) / "
                     "jihu_java / code_zh / my_code", 11_270_000_000, "✅"),
    "zh_web": ("中文网页", "CommonCrawl 系（ic2_news / forum / mnbvc / zh_extra 等 35 个 profile）",
               12_694_175_169, "✅"),
    "ultrafine_zh": ("高质量中文网页", "openbmb/Ultra-FineWeb-L3 中文子集（千问分类器筛过）",
                     0, "⚠️ 待下载（1,061 GB 全库，按需取 ~3 GB）"),
    "math": ("数学", "math_plus / math_web / math_web2 / arxiv_ml / dl_math(1.0B)",
             3_580_140_399, "✅"),
    "en_other": ("英文网页", "en_dedup / fineweb-edu / skypile / dl_en(2.0B)",
                 2_449_600_112, "✅"),
    "books_zh": ("中文书籍", "guten_books(1,613M) / 教材 OCR(250M) / guten_phil(108M) / books_v5 / books_zh",
                 1_560_000_000, "🔒 guten_* 未接（无掩码），接入后可用"),
    "parallel_zh_en": ("中英平行语料", "UN Parallel(110M) / OPUS-100(50M) / MultiUN / ParaCrawl / "
                        "WikiMatrix / NewsComm / TED2020 / Tanzil / QED",
                       1_100_000_000, "⏳ 转换中"),
    "wiki": ("维基百科", "wiki_zh / wiki_en 等 4 个 profile", 1_131_834_631, "✅"),
    "cot_math": ("CoT 数学推理", "MetaMathQA-395K / MathInstruct / OpenThoughts-114k",
                 500_000_000, "⏳ 转换中"),
    "philosophy_zh": ("哲学", "guten_phil(108M) + 待抓（古籍/诸子百家/西哲译本）",
                      108_000_000, "⚠️ 主要靠待抓"),
    "judgement_zh": ("裁判文书", "MNBVC law 分片 4.06 GB gz（约 680 万份，本地已抽）",
                     4_200_000_000, "⏳ 本机抽 3 分片，续跑中"),
    "annual_report": ("上市公司年报", "巨潮资讯（待抓）", 0, "⚠️ 待抓"),
    "zh_misc": ("中文杂项", "zh_misc 系列", 374_230_483, "✅"),
    "std_gov": ("国标/行标", "openstd.samr.gov.cn 工程建设标准全文（待爬）", 0, "⚠️ 待爬"),
    "zh_pro": ("中文专业语料", "law_zh / law_zh2 / law_gov / md_law / md_gov / md_finance / "
                         "med / ml_zh / dl_ref", 345_503_391, "✅ 已吃满（345M 是全部可用量）"),
    "ind": ("印尼语", "ind（CC-100 类）", 309_002_127, "✅"),
    "dialog": ("对话", "dialog 2 个 profile", 204_355_039, "✅"),
    "novel": ("小说", "novel 1 个 profile", 149_303_955, "✅"),
    "stem_text": ("STEM 文本", "stem_text", 48_002_940, "✅"),
}

#: v1→v12 的变更历史（关键节点）
HISTORY = [
    ("v1", "2026-10-31", "初始 13 桶计划", "30.02B", "覆盖仅 79.7%"),
    ("v3", "2026-11-02", "按实扫可用量重配平", "29.98B", "覆盖 108.5%"),
    ("v4", "2026-11-03", "books_zh 0.46%→1.00%", "29.98B", "教材信息密度最高"),
    ("v5", "2026-11-03", "books_zh→750M（2.2 轮曝光）", "29.98B", "量从 zh_web 富余出"),
    ("v6", "2026-11-04", "code 35.5%→30%，让出 1.65B 均分给 4 个新桶", "29.98B",
     "裁判文书/国标/年报/平行语料"),
    ("v7", "2026-11-04", "code→25%，web+en→40%，books→7%，wiki→3%，parallel→3.3%", "29.98B",
     "采纳评审建议，用 guten_books 补书籍"),
    ("v8", "2026-11-04", "code→**28%**（中间值），新增 ultrafine_zh 8% + philosophy 1.5%，zh_web→23.47%",
     "29.98B", "用千问筛过的高质量网页替换原始网页"),
    ("v12", "2026-11-04", "新增 cot_math 2%（从 math 分出，math 10%→8%）", "29.98B",
     "补推理类文本，直指 500M 的逻辑失败"),
]


def main() -> int:
    q = json.loads(V9.read_text(encoding="utf-8"))["by_bucket"]
    total = sum(q.values())

    wb = Workbook()
    hdr_font = Font(bold=True, color="FFFFFF")
    hdr_fill = PatternFill("solid", fgColor="4472C4")
    warn_fill = PatternFill("solid", fgColor="FFF2CC")
    ok_fill = PatternFill("solid", fgColor="E2EFDA")

    # ===== Sheet 1: 配比总表 =====
    ws = wb.active
    ws.title = "配比总表"
    cols = ["桶", "中文名", "占比", "配额(token)", "数据来源", "可用量(token)",
            "配额/可用", "状态"]
    ws.append(cols)
    for c in range(1, len(cols) + 1):
        ws.cell(1, c).font = hdr_font
        ws.cell(1, c).fill = hdr_fill
        ws.cell(1, c).alignment = Alignment(horizontal="center")

    for k, v in sorted(q.items(), key=lambda kv: -kv[1]):
        zh, src, cap, st = BUCKETS.get(k, (k, "（未登记来源）", 0, "?"))
        ratio = f"{v/cap:.2f} 轮" if cap else "—"
        ws.append([k, zh, round(v / total * 100, 2), int(v), src, int(cap) if cap else 0,
                   ratio, st])
    ws.append(["合计", "", 100.0, int(total), "", "", "", ""])

    #: 状态着色
    for r in range(2, ws.max_row + 1):
        st = str(ws.cell(r, 8).value or "")
        ws.cell(r, 8).fill = ok_fill if st.startswith("✅") else warn_fill
    widths = [18, 16, 8, 16, 62, 16, 12, 34]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"

    # ===== Sheet 2: 变更历史 =====
    ws2 = wb.create_sheet("配额变更历史")
    ws2.append(["版本", "日期", "改了什么", "总量", "依据"])
    for c in range(1, 6):
        ws2.cell(1, c).font = hdr_font
        ws2.cell(1, c).fill = hdr_fill
    for row in HISTORY:
        ws2.append(list(row))
    for i, w in enumerate([8, 12, 58, 10, 44], 1):
        ws2.column_dimensions[get_column_letter(i)].width = w

    # ===== Sheet 3: 关键决策与依据 =====
    ws3 = wb.create_sheet("关键决策依据")
    ws3.append(["决策", "取值", "依据 / 出处"])
    for c in range(1, 4):
        ws3.cell(1, c).font = hdr_font
        ws3.cell(1, c).fill = hdr_fill
    for row in [
        ("总 token 预算", "30B", "用户决定；1.22B 参数 → 24.6× 数据参数比（Chinchilla 最优点 20×）"),
        ("code 占比", "28%", "用户取 25% 与 30% 的中间值；评审提醒削减会伤代码/推理能力"),
        ("books_zh 曝光轮数", "1.35 轮", "配额 2.099B / 可用 1.56B；Muennighoff 2023：4 轮以内≈等量新数据"),
        ("ultrafine_zh 8%", "—", "网页版 DS 建议；Ultra-FineWeb-L3 是千问分类器筛过的中文网页，严格优于原始 CC"),
        ("ultrafine 在 decay 加倍", "×2.0", "建议放最后 5–10% token 配合学习率衰减，'锁住'高质量分布"),
        ("cot_math 2%", "600M", "500M 实测 bench_logic 0/16，失败集中在多步推理；语料缺 CoT 语体"),
        ("philosophy 1.5%", "450M", "用户偏好；哲学文本的论证结构对推理有帮助"),
        ("parallel 3.3%", "989M", "用户要求约 1B；实测 UN 只有 110M，需 MultiUN/ParaCrawl 补"),
        ("zh_pro 不提", "1.15%", "可用量只有 345M，提配额会导致采样不到数据"),
        ("重复方式", "随机有放回", "研究结论：把重复发散到不同 epoch 优于连续重复分片；采样器天然满足"),
    ]:
        ws3.append(list(row))
    for i, w in enumerate([24, 14, 78], 1):
        ws3.column_dimensions[get_column_letter(i)].width = w

    out = pathlib.Path(r"docs\配比表_v12.xlsx")
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print(f"已生成 {out}（3 个 sheet）")
    print(f"  桶 {len(q)} 个 · 总 {total/1e9:.2f}B token")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
