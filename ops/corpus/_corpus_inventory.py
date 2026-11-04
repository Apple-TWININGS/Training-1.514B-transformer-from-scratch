"""生成**训练语料清单**（`_语料清单.md`）—— 从产物读，不从我脑子里的印象写。

## 为什么要有这个东西

用户问「我们训练语料库里面有详细/大类的清单吗？」—— 之前只有三份零散的东西：
`corpus-65k/manifest.json`（只有 token 数）、`corpus-raw/_drive.log`（只有下载日志）、
SFT 语料的 source 计数（在脚本输出里，没落盘）。**没有一份能一眼看完全貌的**。

而语料清单是**换了人/换了机器之后第一件要看的东西**：
「这 5B token 是从哪来的、什么许可、跑了几遍、最后进训练的是哪些」——
这些答案分散在四处时，实际上等于没有。

## 三类来源，都从产物读

1. **预训练·公开数据集**：repo/label 从 `_corpus_src.py::PROFILES` **import 进来**
   （不是抄一份 —— 抄一份必然漂），token 数读 `_inventory/manifest.json`，
   每片 keep 率读 `_inventory/raw-*.jsonl`（盒子 `corpus-raw/*/_stats.jsonl` 的原件）。
2. **SFT 语料**：读 `sft-qa5-v15.json`，按 `source` 聚合，再按家族分组
   （`corpus:*` / `story:*` / `note:*`）。
3. **明确排除的**：`corpus:kira`（版权）—— 写进清单，免得下一个人以为漏了。

用法：
    python _corpus_inventory.py            # 打印 + 写 _语料清单.md
    python _corpus_inventory.py --check    # 只打印，不写文件
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter, defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

G = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(G))
INV = G / "_inventory"
CORP = pathlib.Path(r"D:\My Works\小模型语料\out")
SFT = CORP / "sft-qa5-v15.json"
#: ⚠️ **产物现在落在项目仓库里**（2026-10-16 搬的，用户：「以后就在这里改，不然都混在一块了」）。
#: 脚本留在 `_dsh_gpu`（工作区），文档搬进 `docs/gpu-training/`。
#: 这里必须跟着改 —— 否则每次重跑都会在旧位置**又生成一份**，
#: 于是「哪一份是正式的」当场变成两个答案（这次要治的正是这个）。
OUT_MD = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch"
                      r"\docs\gpu-training\语料清单.md")

#: 公开数据集的许可（人工核对过 HF 页面；这里写死是有意的 —— 许可不能靠猜、
#: 也不该由脚本去网上现查，见一次记一次）
LICENSE = {
    "zh": "ODC-By（opencsg 标注为开放许可）",
    "en": "ODC-By（FineWeb-Edu 上游 CommonCrawl 条款）",
    "code": "各仓库原许可（codeparrot 只收宽松许可仓库）",
    "wiki-zh": "CC BY-SA 4.0",
    "math": "Apache-2.0（OpenR1-Math 合成数据）",
}


def profiles() -> dict:
    """从 `_corpus_src.py` 直接读源定义 —— 抄一份必然漂。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_cs", G / "_corpus_src.py")
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    except Exception:  # noqa: BLE001  （那个脚本 import 时只定义常量，不该有副作用）
        pass
    return getattr(m, "PROFILES", {})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    L: list[str] = []

    def p(s: str = "") -> None:
        print(s)
        L.append(s)

    prof = profiles()
    man = json.loads((INV / "manifest.json").read_text(encoding="utf-8"))
    tok = {k: v["train_tokens"] for k, v in man["profiles"].items()}
    total = man["total_train_tokens"]
    mix = man.get("mix_actual", {})
    #: 本次训练用的配比与遍数（来自 `_run_500m.sh` 的闸，写在这里便于对照）
    PLAN = {"zh": 0.7, "en": 0.2, "code": 0.1}
    BUDGET = 5e9

    p("# 训练语料清单")
    p()
    p(f"> 由 `_corpus_inventory.py` **从产物生成**（`{man.get('tokenizer', '?')}`、"
      f"`manifest.json`、`corpus-raw/*/_stats.jsonl`、`sft-qa5-v15.json`），"
      f"任何一处变了重跑一次就更新。**不要手改本文件。**")
    p()

    # ── 一、预训练（5B）─────────────────────────────────────────────────
    p("## 一、预训练语料（500M 那一轮在用）")
    p()
    p(f"分词器 **mix65k**（vocab 65,536 · EOS=1 · md5 `{man.get('tokenizer_md5','?')[:12]}`）· "
      f"uint16 落盘 **{total*2/1e9:.2f} GB** · 合计 **{total/1e9:.3f}B token**")
    p()
    p("| 路 | 来源（HF repo） | 内容 | 许可 | 存量 token | 本轮的配比 | 遍数 |")
    p("|---|---|---|---|---|---|---|")
    for k in ("zh", "en", "code"):
        d = prof.get(k, {})
        n = tok.get(k, 0)
        w = PLAN.get(k, 0)
        ep = (w * BUDGET / n) if n else 0
        p(f"| **{k}** | `{d.get('repo','?')}` | {d.get('label','?')} | {LICENSE.get(k,'?')} | "
          f"{n/1e9:.3f} B | {w:.0%} | **{ep:.2f} 遍** |")
    p(f"| （下载过但**没进训练**） | `wikimedia/wikipedia` | 中文维基 | CC BY-SA 4.0 | "
      f"0.181 B（已切分） | 0% | — |")
    p()
    p(f"⚠️ 中文只是「{tok.get('zh',0)/1e9:.3f}B 存量」不够 5B 里的 70%，"
      f"所以中文**重复采 1.28 遍**（`--mix zh:7,en:2,code:1`，启动闸会拒绝 >1.5 遍的配置）。")
    p()

    # 每片明细
    p("### 下载与保真明细（每个源分片一行）")
    p()
    p("| 路 | 分片 | 看到 | 留下 | 留存率 | zst 体积 | 估算 token |")
    p("|---|---|---|---|---|---|---|")
    tot_seen = tot_kept = 0
    for k in ("zh", "en", "code", "wiki-zh", "math"):
        f = INV / f"raw-{k}.jsonl"
        if not f.is_file():
            continue
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            tot_seen += r.get("seen", 0)
            tot_kept += r.get("kept", 0)
            p(f"| {k} | `{pathlib.Path(r.get('file','?')).name}` | {r.get('seen',0):,} | "
              f"{r.get('kept',0):,} | {r.get('keep_pct','?')}% | {r.get('zst_mb','?')} MB | "
              f"{r.get('est_tokens_M','?')} M |")
    p(f"| **合计** | {len(list(INV.glob('raw-*.jsonl')))} 个源的 "
      f"{sum(1 for f in INV.glob('raw-*.jsonl') for _ in f.read_text(encoding='utf-8').splitlines() if _.strip())} 片 | "
      f"{tot_seen:,} | {tot_kept:,} | {tot_kept/max(tot_seen,1)*100:.1f}% | — | — |")
    p()
    p("**丢掉 60% 以上的是「清洗」那一步，不是抓取** —— 这两级要分开看，否则会误判"
      "「源不行」而去换源：")
    p()
    p("| 阶段 | 做什么 | 实测留存 |")
    p("|---|---|---|")
    p(f"| ① 抓取（`_corpus_src.py::keep()`） | 只留 ≥200 字、单字符占比 ≤30%、"
      f"中文档中文占比 ≥5% | **{tot_kept/max(tot_seen,1)*100:.1f}%**（几乎全留） |")
    p("| ② 清洗（`_clean_shards.py`） | SimHash 去重 + 样板行去噪 + 抽正文 + 跨文档行频去模板 | "
      "中文 **47.3%**（677,770 → 320,769 篇/片）；英文/代码更高 |")
    p("| ③ 切分（`_tok65k_shards2.py`） | 用 mix65k 编码、按 7:2:1 截断、uint16 落盘 | "
      "中文每个源分片 0.271B token |")
    p()
    p("⚠️ 中文最后只剩 **2.73B token**（10 个源分片 × 0.271B），而配方要 5B 里的 70%，"
      "所以中文重复采 1.28 遍。**这一条是本次最大的一个「料不够」的妥协**。")
    p()
    #: ── 口径不一致（2026-10-16 补）────────────────────────────────────
    #: 为什么写进**生成器**而不是手改 md：本文件第 92 行写着「不要手改本文件」，
    #: 手改的东西下一次重跑就没了 —— 而这一条恰恰是**最需要留到下一次**的那种。
    p("### ⚠️ 已知的口径不一致：**补数据那六波没有用全局样板行表**")
    p()
    p("| | 最早那 10 个中文分片 | 六波补数据（en/code/更多 zh） |")
    p("|---|---|---|")
    p("| 去模板口径 | 片内去重 **+ 跨文档行频去模板**（依据全局样板行表 `_boiler.txt`） | "
      "**只有片内去模板** |")
    p("| 依据 | `_boiler.txt`（全局行表） | 已不存在（腾盘时与 `corpus-clean/` 一起删了） |")
    p()
    p("**事实链**：`_boiler.txt` 与 `corpus-clean/` 在腾盘那一步被删（交接 2026-10-16 §二）")
    p("⇒ 之后补进来的六波（`corpus-65k` 现在 = **9.852B token**，zh 7.002 / en 2.002 / code 0.849）")
    p("**只能做片内去模板**，拿不到「跨文档反复出现的导航行/页脚/版权行」那张表。")
    p()
    p("**后果（必须一起读，别只看这一条就去重训）**：")
    p()
    p("1. 补进来那部分的**样板行留存量偏高** —— 同一段导航文字在成千上万篇里各留一份，")
    p("   它进不了「去重」（SimHash 判的是整篇），只能在行频那一级拦；")
    p("2. 两部分的清洗**严格程度不同** ⇒ 拿它做「补数据前 vs 后」的对照时，")
    p("   差异里混着**口径差异**这一项，不能全记在「数据量」头上；")
    p("3. 现有 `corpus-65k` 是**已经切好 token 的产物**，改口径要重切，不是加一道后处理。")
    p()
    p("**要恢复一致**：重建 `_boiler.txt`（对 `corpus-raw/` 再跑一遍跨文档行频，")
    p("参数与最初那次相同），再从 `corpus-raw/` 重新清洗、重切 —— 约 **2.4 小时**，")
    p("`corpus-clean/` 已删所以**必须从 raw 重来**（不能只对 65k 分片做增量）。")
    p()

    # ── 二、SFT ────────────────────────────────────────────────────────
    rows = json.loads(SFT.read_text(encoding="utf-8"))["sft"]
    src = Counter(str(r.get("source")) for r in rows)
    fam = defaultdict(int)
    for s, n in src.items():
        fam[s.split(":")[0].split("/")[0]] += n
    ch = sum(len(str(r.get("prompt", ""))) + len(str(r.get("answer", ""))) for r in rows)
    p("## 二、SFT 语料（`sft-qa5-v15.json`）")
    p()
    p(f"**{len(rows):,} 行** · {len(src)} 个 source · 正文约 **{ch/1e6:.1f} M 字符** · "
      f"全部 `kind=continuation`（`prompt` 是上下文，`answer` 是目标）")
    p()
    p("### 按大类")
    p()
    p("| 大类 | 行数 | 占比 | 是什么 |")
    p("|---|---|---|---|")
    DESC = {
        "corpus": "我们自己造/改写的能力语料（问答、格式、推理、常识、情绪、人格…）",
        "story": "**故事正文**（陈深/夜神月那条线，切成「接着往下写」）",
        "note": "**笔记与教材**（大模型、量化、金融数学、天文…，同样切成续写）",
    }
    for f, n in sorted(fam.items(), key=lambda x: -x[1]):
        p(f"| `{f}:` | {n:,} | {n/len(rows)*100:.1f}% | {DESC.get(f,'?')} |")
    p()
    p("### 全部 source（按行数降序）")
    p()
    p("| source | 行数 |")
    p("|---|---|")
    for s, n in src.most_common():
        p(f"| `{s}` | {n:,} |")
    p()

    # ── 三、版本与排除 ─────────────────────────────────────────────────
    p("## 三、语料的版本账与**明确排除**的东西")
    p()
    p("| 版本 | N | 加减 |")
    p("|---|---|---|")
    for name, note in [("v11", "基座"), ("v12", "+夜神月人格批 516 · +4 份故事 701"),
                       ("v13", "+14 份笔记 3,186"), ("v14", "−旧《平行宇宙》59 · +新版 V2 34"),
                       ("v15", "**−kira 516（版权）** · +《结婚与失去》38"),
                       #: ⚠️ v16 那一行原来是「v16 = 加了长答案批把模型教坏了」。
                       #:    2026-10-16 实测**推翻**了那个结论：那个「73 token 没停」来自
                       #:    一条**没有 EOS 分支**的探针（`_probe_box.py`），装置决定的结果。
                       #:    换用同装置的探针后 `xlv16` 是 **186/186 都自己停住**
                       #:    （见 `_probe_eos.py` 与 `研究报告-186道探针-xl v11对照xlv16.md`）。
                       #:    这里只记**加了什么**，不对效果下结论 —— 那是探针的活。
                       ("v16", "全文变换：夜神月→月神 2,393 处 + 去排版垃圾 1,252 处"),
                       ("v17", "+grammar 51 / explain 36+3 / decompose 30 / refuse 30"),
                       ("v18", "**+290 条形状料 ×10 = 2,900 行**（instr_multi 200 / format_len 90）"
                               "· 结构化答案 29.6% → **31.4%**")]:
        f = CORP / f"sft-qa5-{name}.json"
        n = len(json.loads(f.read_text(encoding="utf-8"))["sft"]) if f.is_file() else 0
        p(f"| `{name}` | {n:,} | {note} |")
    p()
    p("⛔ **`corpus:kira`（516 行）已从 v15 起移除**：《死亡笔记》剧情/规则/人物问答，")
    p("版权在期内。生成脚本 `_make_kira_batch.py` 与规范 `_人格_夜神月.md` 留在本地当记录，")
    p("**不进任何语料、不进公开仓库**。将来要公开发布权重，这条不用再摘一次。")
    p()
    p("⚠️ **一条没解决的事**：故事族里「夜神月」这个名字本身仍是版权角色的名字。")
    p("它出现在《兄弟》《平行宇宙》《结婚与失去》等**我们自己写的故事**里，")
    p("本次没有动它（用户没要求）。要公开发布权重前，名字也得换 —— 那时改的是故事正文，")
    p("不是一条 source 能摘掉的。")
    p()
    p("## 四、许可上的边界")
    p()
    p("| 内容 | 能不能公开分发 |")
    p("|---|---|")
    p("| 5 个公开数据集（zh/en/code/wiki/math） | ✅ 各自的原许可允许，注明来源即可 |")
    p("| 我们自己造的语料（`corpus:*`） | ✅ 自有 |")
    p("| 笔记族（`note:*`） | ✅ 大部分是公开资料/教材的整理，**发布前逐份过一遍** |")
    p("| 故事族（`story:*`） | ⚠️ 自有创作，但**角色名**有版权风险（见上） |")
    p("| `corpus:kira` | ⛔ 已移除 |")

    if not a.check:
        OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
        print(f"\n→ 已写 {OUT_MD.name}（{OUT_MD.stat().st_size:,} B）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
