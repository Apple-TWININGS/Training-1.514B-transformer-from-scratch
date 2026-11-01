"""机械校验：2026-10-23 文档更新是否完整、历史块是否保住、表号是否连续。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(r"D:\my_projects\Training-a-transformer-from-scratch")
OK = True


def chk(label: str, cond: bool, extra: str = "") -> None:
    global OK
    print(f"  {'✓' if cond else '✗'} {label}{('  ' + extra) if extra else ''}")
    if not cond:
        OK = False


# ═══ 1. README ═══
print("=== 1. README.md ===")
rd = (ROOT / "README.md").read_text(encoding="utf-8")
chk("事实基线日期已更新到 2026-10-23", "## 事实基线（2026-10-23" in rd)
chk("新块标题存在", "## 2026-10-23 · 续训救援的失败与从零训练的重启" in rd)

#: 历史标题必须一个不少
#: 2026-10-23 精简 README 后：更早的历史块搬到了 docs/历史细节-2026-10.md。
#: 这里分两类断言 —— 留在 README 的，和搬到细节文件的。
_DETAIL = ROOT / "docs" / "历史细节-2026-10.md"
det = _DETAIL.read_text(encoding="utf-8") if _DETAIL.is_file() else ""
HIST_IN_README = [
    "## 事实基线（",
    "## 三条核心发现",
    "## 2026-10-23 · 续训救援的失败与从零训练的重启",
]
for h in HIST_IN_README:
    chk(f"README 标题还在：{h[:34]}…", h in rd)
HIST_MOVED = [
    ("## 2026-10-22 · 复读退化的实测与去重验证", "**2026-10-22**"),
    ('## 2026-10-21 早上（500M 首次出分：**同桶下 500M 明显更聪明**）', "**2026-10-21 早上**"),
    ('## 2026-10-21 更新（补课 7 轮 · 两条"为什么是 0" · 语料 19.4B）', "**2026-10-21 更新**"),
    ("## 2026-10-20 更新（外部基线 · 读长文档 · 代码 SFT · 25B 语料）", "**2026-10-20**"),
]
for title, row in HIST_MOVED:
    chk(f"历史块搬到细节文件：{title[:26]}…", title in det)
    chk(f"  └ 速查表有对应行：{row}", row in rd)

#: 关键数字
NUMS = [
    ("lr=1e-12 对照", "1e-12"),
    ("lr≈0 结果 26.3%", "一字节不差"),
    ("未过滤 94.7%", "94.7%"),
    ("过滤 89.9%", "89.9%"),
    ("seq4096 90.6%", "90.6%"),
    ("lr2e-6 91.5%", "91.5%"),
    ("新分片 92.5%", "92.5%"),
    ("loss 11.3617", "11.3617"),
    ("loss 4.8033", "4.8033"),
    ("降 57.7%", "57.7%"),
    ("随机初始化 rep3 45.7%", "45.7%"),
    ("cpp_plus 实际 13%", "**13%**"),
    ("code_plus 实际 46%", "**46%**"),
    ("NuminaMath 322,233", "322,233"),
    ("Numina 0.384B", "0.384B"),
    ("843,669 篇", "843,669"),
    ("open-web-math 0.236B", "0.236B"),
    ("509,678,080 参数", "509,678,080"),
    ("11.146B token", "11.146B"),
    ("603,969 步", "603,969"),
    ("lr 3e-4", "3e-4"),
    ("35,147 tok/s", "35,147"),
    ("78 小时", "78 小时"),
    ("¥429", "¥429"),
    ("中文 41.7%", "41.7%"),
    ("代码 29.2%", "29.2%"),
    ("英文 20.8%", "20.8%"),
    ("数学 8.3%", "8.3%"),
    ("no_sync +19%", "62,728"),
    ("双卡加速比 1.62×", "1.62×"),
    ("minhash 揪出 en_plus", "en_plus` ↔ `en_plus3"),
    ("7 次 pkill", "7 次"),
]
for label, needle in NUMS:
    chk(f"数字：{label}", needle in rd)

#: 八个小节都在
for sec in ("### 一、续训救援", "### 二、从零训冒烟闸", "### 三、三道闸",
            "### 四、语料审计", "### 五、关键修正", "### 六、从零训的最终配置",
            "### 七、工程坑", "### 八、机器分工"):
    chk(f"小节：{sec}", sec in rd)

# ═══ 2. tables.md ═══
print("\n=== 2. paper/tables.md ===")
tb = (ROOT / "paper" / "tables.md").read_text(encoding="utf-8")
nums = sorted(int(m) for m in re.findall(r"^## Table (\d+)", tb, re.M))
chk("表号连续 1..29", nums == list(range(1, len(nums) + 1)), f"共 {len(nums)} 张，最大 {max(nums)}")
chk("Table 25 存在", "## Table 25" in tb)
chk("Table 26 存在", "## Table 26" in tb)
chk("Table 27 存在", "## Table 27" in tb)
chk("Table 28 存在", "## Table 28" in tb)
chk("Table 29 存在", "## Table 29" in tb)
chk("Table 24（上一轮）未动", "## Table 24 — Corpus audit" in tb)
#: 英文表里不该混中文段落（允许引用中文标记词）
body_new = tb[tb.index("## Table 25"):]
chk("新增部分以英文为主", body_new.count("**") > 40)
for label, needle in [
    ("lr 1e-12 对照", "lr = 1e-12"),
    ("byte-identical", "byte-identical"),
    ("11.3617", "11.3617"),
    ("−57.7%", "57.7%"),
    ("45.7% 随机 rep3", "45.7%"),
    ("128× recovery", "128×"),
    ("6× sampling error", "6×"),
    ("509,678,080", "509,678,080"),
    ("603,969", "603,969"),
    ("35,147", "35,147"),
    ("41.7%", "41.7%"),
    ("29.2%", "29.2%"),
]:
    chk(f"tables 数字：{label}", needle in body_new)

# ═══ 3. PROVENANCE ═══
print("\n=== 3. PROVENANCE.md ===")
pv = (ROOT / "docs/sessions/PROVENANCE.md").read_text(encoding="utf-8")
chk("新小节存在", "### The 2026-10-23 pretraining corpus" in pv)
chk("§1 Code origin 未动", "## 1. Code origin" in pv)
chk("§2 Deliberately excluded 未动", "## 2. Deliberately excluded" in pv)
chk("§3 Corpus and data licensing 未动", "## 3. Corpus and data licensing" in pv)
chk("§4 What \"seeded from\" means 未动", '## 4. What "seeded from" means in practice' in pv)
chk("MNBVC 小节未动", "### MNBVC: how the corpus was deduplicated" in pv)
for label, needle in [
    ("corpus-65k 14.767B", "14.767B"),
    ("自己清洗 3.049B", "3.049B"),
    ("NuminaMath 128×", "128×"),
    ("rep4 分档 0–3/15/65–72/55", "65–72%"),
    ("MinHash 64 元素", "64-element"),
    ("抽样错 6 倍", "6×"),
    ("采样权重 41.7", "41.7%"),
    ("不许 redistribute", "not redistributed"),
]:
    chk(f"provenance：{label}", needle in pv)

# ═══ 4. 训练报告.md ═══
print("\n=== 4. 训练报告.md ===")
rp = (ROOT / "训练报告.md").read_text(encoding="utf-8")
chk("新小节 3.6 存在", "### 3.6 续训救援失败 → 从零重训（2026-10-23）" in rp)
for h in ("## 结论先行", "## 0. 一页速览", "## 1. 从零实现：字符级 GPT",
          "## 2. 分词粒度线（概要）", "## 3. 500M 主线", "## 4. SFT 与人格线",
          "## 5. 能力对照", "## 6. 单位与口径", "## 7. 局限与不声称的东西"):
    chk(f"历史小节还在：{h[:24]}", h in rp)
for label, needle in [
    ("lr=1e-12", "1e-12"),
    ("26.3% 一字节不差", "一字节不差"),
    ("rep3 45.7% 随机", "45.7%"),
    ("509,678,080", "509,678,080"),
    ("603,969", "603,969"),
    ("41.7%", "41.7%"),
    ("单卡更省 ¥0.0395", "0.0395"),
]:
    chk(f"报告：{label}", needle in rp)

# ═══ 5. MNBVC 文档追记 ═══
print("\n=== 5. docs/gpu-training/语料构建-MNBVC任务.md ===")
mn = (ROOT / "docs" / "gpu-training" / "语料构建-MNBVC任务.md").read_text(encoding="utf-8")
chk("追记已加", "2026-10-23 追记" in mn)
chk("指向 README 2026-10-23", "2026-10-23--续训救援" in mn)
chk("原内容未删（第一节还在）", "## 一、MNBVC" in mn)

# ═══ 6. 四处矛盾的消歧声明（2026-10-23 第二轮）═══
print("\n=== 6. 矛盾消歧声明 ===")

#: ① next-800m-moe.md 顶部声明
print("\n  ① docs/next-800m-moe.md —— 800M 形状已被取代")
nm = (ROOT / "docs" / "next-800m-moe.md").read_text(encoding="utf-8")
chk("声明段存在", "已被取代（2026-10-23）" in nm)
chk("声明点名 head_dim 88 的问题", "head_dim = 88" in nm and "不是 64 的倍数" in nm)
chk("声明指向 819,593,216", "819,593,216" in nm)
chk("声明给出替代形状", "d1664" in nm and "heads13" in nm and "head_dim 128" in nm)
chk("声明声明「其余仍有效」", "仍然有效" in nm)
#: 声明必须在正文之前（在「## 0. 一句话」之前）
i_decl = nm.index("已被取代（2026-10-23）")
i_body = nm.index("## 0. 一句话")
chk("声明在正文之前", i_decl < i_body, f"decl@{i_decl} < body@{i_body}")
#: 正文一字不改：原有推荐形状与 MoE 结论仍在
chk("原正文未动（d1408/L30 推荐仍在）", "d1408" in nm and "L30" in nm)
chk("原正文未动（MoE 300–400M 结论仍在）", "300–400M" in nm)

#: ② 训练报告 §3.4 消歧
print("\n  ② 训练报告.md §3.4 —— modern / legacy 不可混用")
chk("§3.4 消歧段存在", "以上是 **modern 臂（M500）** 的配置" in rp)
chk("§3.4 点明 legacy 是 509,678,080 / L26 / untied",
    "`509,678,080 参数 / L26 / untied`" in rp)
chk("§3.4 给出反算依据", "265 个张量" in rp)
chk("§3.4 点明「两者不可混用」", "两者不可混用" in rp)
#: 原句未改（≤ 那句 modern 数字仍在原处）
chk("原 §3.4 参数行未改", "**500,761,600**（非嵌入 416,875,520）· d1280 · L24 · heads16 · kv4 · hidden3456 · **tie=True**" in rp)

#: ③ §3.1 Chinchilla 脚注
print("\n  ③ 训练报告.md §3.1 —— Chinchilla 分母脚注")
chk("§3.1 脚注存在", "`416,875,520` 是 **modern 臂**的非嵌入参数" in rp)
chk("§3.1 脚注给出 legacy 425,789,440", "425,789,440" in rp)
chk("§3.1 脚注给出 8.5B", "**8.5B**" in rp)
chk("§3.1 脚注解释差异来源", "24 vs 26" in rp and "untied embedding" in rp)
#: 原表与原文未改
chk("原 §3.1 表未改（8.3B 仍在）", "| 20 × 非嵌入参数 | 8.3B |" in rp)
chk("原 §3.1 结论未改（取 10B）", "**取 10B**：两个口径都覆盖" in rp)

#: ④ 成本口径：确认无需改动（两条结论都在 §3.6 / 新块）
print("\n  ④ 成本口径 —— 确认已在新写内容里")
chk("§3.6 有单卡/双卡每 token 对比", "0.0395" in rp and "0.0487" in rp)
chk("§3.6 有加速比 1.62×", "1.62×" in rp)
chk("README 新块有 1.62×", "1.62×" in rd)
#: 历史 §3.5 未改（仍是 ¥11.19/h）
chk("历史 §3.5 未改（¥11.19/小时仍在）", "¥11.19/小时" in rp)

#: ⑤ §3.2 口径说明（2026-10-23 最后一次消歧）
print("\n  ⑤ 训练报告.md §3.2 —— 语料口径说明")
chk("§3.2 口径说明存在", "**口径说明（2026-10-23）**" in rp)
chk("§3.2 提到 40 profile", "40 profile / 14.767B" in rp)
chk("§3.2 提到去重后 11.146B / 60 profile", "11.146B / 60 profile" in rp)
chk("§3.2 提到 --mix 与四个占比",
    "`--mix` 显式指定" in rp
    and "中文 41.7%" in rp and "代码 29.2%" in rp
    and "英文 20.8%" in rp and "数学 8.3%" in rp)
chk("§3.2 提到自清洗 3.049B", "自清洗 3.049B" in rp)
chk("§3.2 指向 §3.6 与 README 2026-10-23 块",
    "详见 §3.6" in rp and "2026-10-23 块" in rp)
#: 原标题与原表/原文逐字未改
chk("§3.2 原标题逐字未改", "### 3.2 语料：14.77B / 26 路" in rp)
chk("§3.2 原表格未改（zh/wiki2/classic/news/qa 表头）",
    "| 维度 | zh | wiki2 | classic | news | qa |" in rp)
chk("§3.2 原文未改（corpus-65k 那句）",
    "`corpus-65k`，uint16 落盘、逐路独立分片、`manifest.json` 记账、**追加式**增补（不重切已有 bin）。" in rp)
chk("§3.2 原文未改（体裁实测那句）",
    "原始 7.0B 中文的体裁实测（抽样 33,914 篇）" in rp)
#: 说明必须在标题之后、原正文之前
i_h32 = rp.index("### 3.2 语料：14.77B / 26 路")
i_note = rp.index("**口径说明（2026-10-23）**")
i_old = rp.index("`corpus-65k`，uint16 落盘")
chk("说明位置正确（标题 < 说明 < 原正文）", i_h32 < i_note < i_old,
    f"{i_h32} < {i_note} < {i_old}")

print("\n" + ("=" * 60))
print("✅ 全部校验通过" if OK else "❌ 有失败项，见上面的 ✗")
sys.exit(0 if OK else 1)
