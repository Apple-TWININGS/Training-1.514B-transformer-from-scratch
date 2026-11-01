"""校验精简后的 README：行数、历史块覆盖、**原 README 的每个数字都还在（README 或历史细节里）**。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(r"D:\my_projects\Training-a-transformer-from-scratch")
FULL = ROOT / "docs/sessions/README.full-20261023.md"
NEW = ROOT / "README.md"
DETAIL = ROOT / "docs" / "历史细节-2026-10.md"

OK = True


def chk(label: str, cond: bool, extra: str = "") -> None:
    global OK
    print(f"  {'✓' if cond else '✗'} {label}{('  ' + extra) if extra else ''}")
    if not cond:
        OK = False


full = FULL.read_text(encoding="utf-8")
new = NEW.read_text(encoding="utf-8")
det = DETAIL.read_text(encoding="utf-8")
both = new + "\n" + det

# ═══ 1. 备份与行数 ═══
print("=== 1. 备份与行数 ===")
chk("备份文件存在", FULL.is_file())
n_full = len(full.splitlines())
n_new = len(new.splitlines())
n_det = len(det.splitlines())
chk("备份是 753 行原样", n_full == 753, f"{n_full} 行")
chk("新 README < 400 行", n_new < 400, f"{n_new} 行")
chk("历史细节文件存在且够大", DETAIL.is_file() and n_det > 400, f"{n_det} 行")
print(f"     {n_full} → {n_new} 行（压掉 {n_full - n_new} 行）· 历史细节 {n_det} 行")

# ═══ 2. 五个历史块在速查表里有对应行 ═══
print("\n=== 2. 历史块 → 速查表覆盖 ===")
HIST_DATES = ["2026-10-22", "2026-10-21 早上", "2026-10-21 更新", "2026-10-20"]
for d in HIST_DATES:
    chk(f"速查表有 {d} 行", f"**{d}**" in new)
chk("速查表指向历史细节文件", "docs/历史细节-2026-10.md" in new)
chk("速查表有「更早（时点记录）」行", "更早（时点记录）" in new)
#: 4 个原始块标题逐字出现在细节文件里
for t in ["## 2026-10-22 · 复读退化的实测与去重验证",
          "## 2026-10-21 早上（500M 首次出分：**同桶下 500M 明显更聪明**）",
          '## 2026-10-21 更新（补课 7 轮 · 两条"为什么是 0" · 语料 19.4B）',
          "## 2026-10-20 更新（外部基线 · 读长文档 · 代码 SFT · 25B 语料）"]:
    chk(f"细节文件里标题逐字保留：{t[:26]}…", t in det)

# ═══ 3. 关键数字逐个检查 ═══
print("\n=== 3. 用户点名的关键数字 ===")
KEY = ["26.3", "509,678,080", "11.146", "1.62×", "0.0395", "94.7", "84.7",
       "819,593,216", "41.7", "29.2", "20.8", "8.3", "78 小时", "¥429"]
for k in KEY:
    chk(f"{k}", k in both)

# ═══ 4. 全量数字扫描：原 README 里的所有数字型关键值至少出现一次 ═══
print("\n=== 4. 全量数字扫描（原 README 每个数字至少出现一次）===")
#: 抓「数字 + 可选小数/千分位 + 可选单位/百分号」
PAT = re.compile(r"\d[\d,]*(?:\.\d+)?(?:\s*(?:%|×|tok/s|B|M|GB|小时|h|条|题|步|token|nat|个|分))?")
cands = {}
for m in PAT.finditer(full):
    s = m.group(0).strip()
    #: 过滤掉太短/纯序号的噪声
    if len(s.replace(",", "")) < 3:
        continue
    cands[s] = cands.get(s, 0) + 1
missing = [s for s in cands if s not in both]
print(f"     原 README 提取到 {len(cands)} 个不同数字型串")
if missing:
    print(f"     **{len(missing)} 个在新 README + 细节文件里找不到**：")
    for s in sorted(missing, key=lambda x: (-cands[x], x))[:40]:
        print(f"        {s!r}  (原出现 {cands[s]} 次)")
else:
    print("     全部命中")
chk("所有数字型关键值都还在", not missing, f"缺 {len(missing)} 个")

# ═══ 5. 结构检查 ═══
print("\n=== 5. 结构 ===")
for h in ["## 事实基线（2026-10-23", "## 三条核心发现",
          "## 2026-10-23 · 续训救援的失败与从零训练的重启",
          "## 历史结论速查（2026-10-22 及更早）",
          "## 已经量出来的结论", "## 这份项目回答什么问题",
          "## 坑（当前有效的）", "## 目录结构", "## 跑起来",
          "## 文档索引", "## 许可与来源"]:
    chk(f"章节：{h[:32]}", h in new)
#: 2026-10-23 八个节必须完整
for s in ["### 一、续训救援", "### 二、从零训冒烟闸", "### 三、三道闸",
          "### 四、语料审计", "### 五、关键修正", "### 六、从零训的最终配置",
          "### 七、工程坑", "### 八、机器分工"]:
    chk(f"2026-10-23 小节完整：{s}", s in new)
#: 模型金句链接
chk("顶部有模型金句链接", "> 🗣️ 模型的**原话**" in new and "../模型金句.md" in new)
chk("顶部有历史细节链接", "docs/历史细节-2026-10.md" in new)
chk("文档索引里有模型金句", "docs/reports/模型金句.md" in new)
#: 事实基线表未被删行
chk("事实基线含 509,678,080", "509,678,080" in new)
chk("事实基线含 819,593,216", "819,593,216" in new)
chk("事实基线含 S12 27.8%", "27.8%" in new)

# ═══ 6. 原文守恒：4 个历史块的正文必须逐字出现在细节文件里 ═══
print("\n=== 6. 原文守恒（抽样逐字比对）===")
SPOT = [
    ("R0 五步曲线末行", "| 30,517 | 72 | **89.0%** | 0.142 | 11/20 |"),
    ("MNBVC wiki 留存", "| **wiki** | 10,461,356 | 9,051,593 | **86.5%** |"),
    ("blog 独立验证", "| **blog** | **10.41%** | **0.04%** |"),
    ("S2 期末 28.0%", "| **M500L_S2** | **28.0%**（30/118） | 16.9% | 13.4% | **+14.6** |"),
    ("N336S7 eq 30.8%", "| N336S7 | 12.0% | **18.8%** | 0/24 · 3/37 | **2/10 · 4/13（30.8%）** | 1/8 · 0/25 |"),
    ("Qwen2.5-1.5B 基线", "期中 **26.1%** · 期末 **25.8%** · 读文档 **10/36**"),
    ("1B 规格", "**1.126B 参数**（23 层是 1.171B）"),
    ("每路遍数", "| 中文网页底座（7.00B token） | **0.60 遍** |"),
    ("200M 那条铁律", "**任何一路超过 3 遍一律拒绝起跑**"),
    ("金句原文", "| `xlSFv3wordprob`（336M） | 一个 AI 每天处理几亿个请求"),
    ("硬约束", "文档边界平均每 51 token 一个"),
]
for label, needle in SPOT:
    chk(f"逐字在细节文件里：{label}", needle in det)

print("\n" + "=" * 62)
print(f"{'✅ 全部通过' if OK else '❌ 有失败项'}  ·  新 README {n_new} 行 · 历史细节 {n_det} 行")
sys.exit(0 if OK else 1)
