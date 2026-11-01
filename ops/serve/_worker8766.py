"""本地网页版 —— 跟那个从零训的 110M char 小模型说话。

## 为什么不用 DSH 插件（今天实测的教训）
动态插件跑在 DSH 进程里，**模型也在 DSH 进程里** ⇒ 一次 OOM 就把 GUI 一起带走，
而动态插件是进程内的、重启即消失。今天就是这么崩的。

本文件是一个**完全独立的进程**：
1. **模型只加载一次并常驻** ⇒ 每题只付解码的钱（0.5~3 s），不再每题付 6 s 的解释器+torch+权重。
2. **一把生成锁串行化** ⇒ 并发点「问它」不会同时起多个模型副本（**这正是 OOM 的根因**）。
3. **内存里同时只有一个模型** ⇒ 换臂先卸旧的再载新的。
4. **只绑 127.0.0.1**，不对外。

即使它自己被 OOM 杀掉，DSH 和 GUI 都活着，重跑一条命令即可。
"""

from __future__ import annotations

import difflib
import json
import pathlib
import re
import sys
import threading
import time
import traceback
import os
import types
import zipfile

#: ⚠️ 用 `pythonw.exe` 起服务时**没有 stdout**，任何 `print()` 都会抛
#: `OSError: [Errno 22] Invalid argument`；GBK 控制台里打 ✓/· 则抛 UnicodeEncodeError。
#: 这两种都只该影响日志，**不该让整条请求失败**（刚被坑过一次：加载归档权重先打印一行中文，
#: 于是"权重明明找到了却报错"）。所以把 print 兜底掉。
_orig_print = print


def print(*a, **k):            # noqa: A001
    try:
        _orig_print(*a, **k)
    except Exception:          # noqa: BLE001
        try:
            _orig_print(*[str(x).encode("ascii", "replace").decode("ascii") for x in a], **k)
        except Exception:      # noqa: BLE001
            pass
          #: 2026-10-17：判 .pt 是不是**完好的 zip**（半截文件会 is_zipfile=False）
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

# ⚠️ 限制 torch 的 CPU 线程数。默认它吃满所有核心 —— 点一次「抽 5 个」就是串行跑 5 次
# 生成，整台机器会被卡到没法用（用户为此误杀了服务，还以为它崩了）。
# 默认只给一半核心，留一半给桌面；可用环境变量 WEBCHAT_THREADS 覆盖。
_NCPU = os.cpu_count() or 4
_NTHREADS = int(os.environ.get("WEBCHAT_THREADS") or max(1, _NCPU // 2))
torch.set_num_threads(_NTHREADS)

REPO = pathlib.Path(r"D:\from-laptop\repo")
EVID = pathlib.Path(r"D:\my_projects\_eos_evidence")
#: 250M 那套（底座 + SFT 出的臂）放在这里；文件名固定成 sft250m-best.pt，
#: 换臂时只覆盖文件、不动代码 —— 免得每次调参都要改路径常量。
#:
#: 2026-10-28：用户把 `D:\my_projects\_sft250m` 整体搬进了**项目库**：
#:     D:\my_projects\Training-a-transformer-from-scratch\checkpoints\_sft250m
#: 用户要求「权重在 D 盘的模型就连接 D 盘权重」⇒ D 盘优先，E 盘只作回落。
SFT250 = pathlib.Path(r"D:\from-laptop\checkpoints")
#: 补课 L1–L8（336M）的权重：在老盒子 1×A800 上训、收官后拉回本地放在这里。
#: 与 `SFT250` 分开放，是为了**一眼看出哪些是「同一套考卷反复补课」那条线**的产物。
LESSON = SFT250 / "lesson"
#: 精简后多余的臂搬到这儿（**没删**，要跑就移回来）。页面据此区分两种「点不了」：
#:   还在训练/没拉    vs   已归档到 E:
#: 实测：本机从 40 条压到 14 条（用户的「尽量控制在 18 个以内」），
#: 若不区分，页面上会出现二十几个长一样的虚线按钮，看起来像坏了。
ARCHIVE = pathlib.Path(r"E:\模型权重备份\XL")

#: ⭐⭐ 2026-10-16（用户指出）：**归档根目录不止一个**。
#: 250M 那批 `sft250m-r*.pt` 现在放在 `E:\模型权重备份\` **根目录**，
#: 而原来的代码只认 `E:\模型权重备份\XL` ⇒ 页面上 r4c…r31b 那一整排全成了
#: 「已归档、点不了」，而**它们的权重一直在盘上**。
#: 用户原话：「这些权重都有的 在E盘」「这个里面的权重应该也在E盘你都接回来 可以」。
#:
#: ⚠️ 这类 bug 的症状最坏：**按钮看起来「按设计禁用」，没有任何报错**，
#:    而人会以为「那些臂本来就不能用」。所以判据必须是「**盘上找得到就一定能点**」，
#:    而不是「在某个写死的目录里找得到」。
ARCHIVE_ROOTS = [
    pathlib.Path(r"D:\from-laptop\checkpoints"),
    pathlib.Path(r"D:\from-laptop\checkpoints\weights"),
    #: ⭐ 2026-10-28：**D 盘（项目库内）优先** —— 用户把所有项目材料搬进
    #: `Training-a-transformer-from-scratch\checkpoints`，要求「权重在 D 盘的就连 D 盘」。
    #: 顺序即优先级，`find_archived` 按这个顺序返回第一个命中的。
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\_sft250m"),
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\_sft250m\lesson"),
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\_sft250m\n336"),
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\m500l"),
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\n336"),
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\m500"),
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints"),
    #: 以下是 E 盘备份 / 历史搬迁位置，D 盘找不到时回落
    pathlib.Path(r"E:\模型权重备份\_sft250m"),
    pathlib.Path(r"E:\模型权重备份\_sft250m\lesson"),
    pathlib.Path(r"E:\模型权重备份\XL"),
    pathlib.Path(r"E:\模型权重备份"),
    #: 2026-10-22：D 盘清理时老臂被搬到这里（文件名带前缀 sft250m-/sftXL-），
    #: 页面必须能找到它们，否则「金句臂」一排全是灰的。
    pathlib.Path(r"E:\backup\D-cleanup-2026-10-20\_sft250m"),
    pathlib.Path(r"E:\backup\D-cleanup-2026-10-20\_sft250m\extra"),
    pathlib.Path(r"E:\backup\D-cleanup-2026-10-20\_sft250m\extra2"),
    pathlib.Path(r"E:\backup\D-cleanup-2026-10-20\_sft250m\extra3"),
    pathlib.Path(r"E:\backup\D-cleanup-2026-10-20\_sft250m\lesson"),
    #: 2026-10-23：`checkpoints\{m500l,n336,m500}\*` 曾整体移到 `checkpoints-moved\`
    pathlib.Path(r"E:\模型权重备份\checkpoints-moved\m500l"),
    pathlib.Path(r"E:\模型权重备份\checkpoints-moved\n336"),
    pathlib.Path(r"E:\模型权重备份\checkpoints-moved\m500"),
    pathlib.Path(r"E:\模型权重备份\from-box-20261022"),
]


#: 每次问答落一行 JSONL（用户 2026-10-17：「给 webchat.py 加对话落盘」「把我发你的这些图直接落盘就行」）。
#: 为什么必须有：页面原来完全不落盘，m250 那代的原话**只剩用户手写的截图** ——
#: 权重、配方、语料全没了之后，那些字就是它存在过的唯一证据。
#: 落盘失败绝不能影响回答，所以整段 try/except，只吞自己的错。
CHAT_LOG = pathlib.Path(os.environ.get("WEBCHAT_LOG", r"D:\my_projects\_dsh_gpu\_page_chats.jsonl"))


def _log_chat(rec: dict) -> None:
    try:
        CHAT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with CHAT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        pass



def _norm_stem(s: str) -> str:
    """把臂 id 和文件名归一化成同一个键，用来跨命名约定匹配权重。

    为什么需要
    ----------
    臂 id 与磁盘文件名不是一回事，历史上有三套命名：
        id `xlSFv3novel` ↔ 文件 `sftXL-v3novel.pt`
        id `xlv5`       ↔ 文件 `sftXL-xlv5.pt`
        id `r31b`       ↔ 文件 `sft250m-r31b.pt`
        id `N336S10`    ↔ 文件 `N336_S10.pt`      ← 下划线 vs 无下划线
    旧逻辑是「把 id 加倍拼成 sftXL-<id>.pt」，于是 `sftXL-xlSFv3novel.pt` 永远不存在，
    页面上那 20 来个 xlSFv* 臂就一直是灰的（且没有报错 —— 这种 bug 最难发现）。
    归一化后 `xlSFv3novel` 与 `sftXL-v3novel` 都变成 `v3novel`，自然对上。
    """
    s = s.lower()
    if s.endswith(".pt"):
        s = s[:-3]
    for pre in ("sftxl-", "sft250m-", "sft-smoke", "sft-eos"):
        if s.startswith(pre):
            s = s[len(pre):]
    #: xlSFv3novel / xlSFv4xl：去掉 xlsf 前缀并把紧邻的 v 保留（v3novel）
    if s.startswith("xlsf"):
        s = s[4:]
    #: `N336S10` ↔ `N336_S10`：下划线不参与比较
    s = s.replace("_", "")
    return s


#: 归一化名 → 真实路径。首次用到时建一次（rglob 一次约 0.2 s，够快；
#: 之后 find_archived 是纯 dict 查表，不会再反复扫盘）。
_PT_INDEX: dict[str, pathlib.Path] | None = None


def _pt_index() -> dict[str, pathlib.Path]:
    global _PT_INDEX
    if _PT_INDEX is not None:
        return _PT_INDEX
    idx: dict[str, pathlib.Path] = {}
    for root in ARCHIVE_ROOTS:
        if not root.is_dir():
            continue
        try:
            for p in root.rglob("*.pt"):
                idx.setdefault(_norm_stem(p.name), p)
        except OSError:
            continue
    _PT_INDEX = idx
    return idx


def find_archived(name: str) -> pathlib.Path | None:
    """在**所有**归档根目录里找权重；先按原名精确找，再按归一化名找。"""
    stem = pathlib.Path(name).stem
    cands = [name, f"sft250m-{stem}.pt", f"sftXL-{stem}.pt"]
    for root in ARCHIVE_ROOTS:
        for c in cands:
            p = root / c
            if p.is_file() or p.is_dir():
                return p
    #: 命名不一致时按归一化名兜底（`xlSFv3novel` → `sftXL-v3novel.pt`）
    return _pt_index().get(_norm_stem(stem))


#: **旧的**「权重留在 E 盘但允许点」白名单（2026-10-16 用户点名 5 条）。
#: 现在**不再需要它**：规则改成「任何能找到权重的臂都可点」（见 `_btns`）。
#: 常量留着只作历史记录 —— 并且 `_verify_revive_e.py` 会读它来核对这 5 条仍然可点。
REVIVE_FROM_E = {'xlSFv3fmt', 'xlSFv3novel', 'xlSFv3e60', 'xlSFv3ctl', 'r19b'}

#: HF 格式（transformers）的微调模型放这儿 —— 每个模型一个**目录**，
#: 里面有 config.json + model.safetensors + tokenizer*。`_load` 靠 `path.is_dir()`
#: 分流到 transformers 那条路；MODELS 里这两种值混着放，页面按形状自己认。
#: 2026-10-28：用户把它从 `_sft250m\hf` 移到了**项目库根目录** `Training-...\hf`。
HF08 = pathlib.Path(r"D:\from-laptop\checkpoints\hf")
sys.path.insert(0, str(REPO))

from models.gpt import GPT, GPTConfig  # noqa: E402
from research.sample import resolve_tokenizer  # noqa: E402

#: 200 题尺子的判分器（与出报告那份同一口径，见 `research/bench_judge.py`）。
#: 导不进来**不许把整个服务带崩** —— 聊天页和 `/bench` 是两件事，坏一个不该坏另一个。
try:
    from research.bench_judge import check_text as _bench_check_text
    from research.bench_judge import judge_item as _bench_judge_item
except Exception:  # noqa: BLE001
    _bench_check_text = _bench_judge_item = None

EOS_ID = 23316          # char-pad32000 下的取值；实际按每个权重推导（见 _load）
SENTINEL = "\ue000"
ENDERS = "。！？…"
HOST, PORT = "127.0.0.1", 8766

MODELS = {
    #: 【已摘】m250 —— 本地权重已在 2026-10-11 清理中删除

    #: 2026-10-10 新增：r13b 是当天最好的一臂（39/58，旧最好 34）。
    #: 比 m250（= r5b，28/58）多了当天四批语料的全部收益：
    #:   · `like_400`     → 锚定 7/16 → 15/16（`你喜欢X吗` 不再抓别的题的尾巴）
    #:   · `nopunct`      → 标点不变性 3/18 → 22/40（`X` 与 `X？` 终于给同一个答案）
    #:   · `know_400`     → 拆掉「你知道X吗 ⇒ 拒绝」那个开关
    #:   · `arith_tables` → 算术表内 0/7 → 7/7（**但只是查表，不会算**，见 XL_STATUS）
    #: 两个臂都留着是为了能当场 A/B，不是为了省事。
    #: 【已摘】r13b —— 本地权重已在 2026-10-11 清理中删除

    #: 2026-10-10 深夜新增：r14b 是**会算加法**的那一臂。
    #: 它多训了 2000 条加法竖式（`_make_scratchpad.py` 生成，完全同构的逐列过程）。
    #: 留出分级题上的实测（`no_repeat=0`）：
    #:     多位数加法  L1 8/8  L2 8/8  L3 7/8  L4 8/8  L5 8/8  = 39/40
    #:     同比 r13b：全部 0/8   ← 不是「好一点」，是「从零到会」
    #: ⚠️ 必须在 nr=0 下看：竖式模板 `写{w}进{c}` 高度重复，3-gram 硬禁会拦正解
    #:    （实测 nr=3 时 80 题里 29 条输出被改坏）。/ask 已对算术题自动关硬禁。
    #: 乘法/除法/括号它仍然全 0 —— 那几样的竖式还没写。
    #: 【已摘】r14b —— 本地权重已在 2026-10-11 清理中删除

    #: 2026-10-11 凌晨新增：r15b —— **目前最全能的一臂**。
    #: 语料里多了减法竖式（2000 条）和一位乘竖式（1200 条），留出分级实测：
    #:     加法 L1~L5  39/40      减法 L11~L13  23/24      一位乘 L7  6/8
    #:     总分 40/58（旧最好 r13b 39/58）
    #: 仍不会：两位数×两位数、除法、带括号的多步（那几样的竖式还没写）。
    #: 【已摘】r15b —— 本地权重已在 2026-10-11 清理中删除

    #: 2026-10-11 凌晨新增：r16b —— 与 r15b 并列最高分（40/58），但**能力不一样**。
    #: 它多训了 800 条**两位数×两位数**竖式（部分积 + 错位相加），留出分级实测：
    #:     加法 L1~L5  38/40      减法 L11~L13  23/24      一位乘 L7  7/8
    #:     **两位×两位 L8  7/8**  ← r15b 在这档是 0/8
    #: 为什么这一格重要：竖式输出 158~216 字，是它学过的最长形式的 3.7 倍 ——
    #: 拿下它就排除了「输出长度是瓶颈」这个替代解释（详见 `ARITHMETIC.md`）。
    #: 仍不会：除法、带括号的多步（r18/r19 正在测那两样的语料）。
    #: 【已摘】r16b —— 本地权重已在 2026-10-11 清理中删除

    #: 2026-10-11 上午新增：r20b —— **第一轮真正冲用户贴的现场去的**（形态补丁）。
    #: 它相对 r16b 多了五批：`arithform`（同一算式 5 种问法，答案照搬竖式）、
    #: `scratch_mul3`（三位×两位）、`youare`（`你是X吗` 的「是」这一类）、
    #: `whatis`（常见名词定义）、`howto`（日常步骤）。
    #: 总分同为 38~40 档（r20b 38/58），**但形态覆盖完全不同** —— 要测的是
    #: 「换个写法还认不认」，那不是 58 题固定考卷能看出来的。
    #: 拿这几道直接 A/B：`100+5等于几？`、`500×15=?`、`你是陈深吗`、`什么是包子`。
    #: 【已摘】r20b —— 本地权重已在 2026-10-11 清理中删除

    #: 2026-10-11 上午新增：r21b —— **当前最好的一臂（39/58）**，而且形态覆盖最全。
    #: 它相对 r20b 又多了两批：`qform`（`什么是X`↔`X是什么`、`X是谁`→`谁是X？`、
    #: `吗`→`么/对吗/对么/对不对`、`怎么`↔`如何`、`怎么办`→`咋办`、`为什么`→`为啥`）
    #: 与 `scratch_add4`（4 位数操作数 + 末尾零）。
    #: 分级：13 级算术全部 ≥5/8（L1~L5 全 8/8、L8 8/8、L9 6/8、L10 7/8、L11~L13 全 8/8）。
    #: 【已摘】r21b —— 本地权重已在 2026-10-11 清理中删除

    #: 2026-10-11 中午新增：r22L —— **目前最好（41/58）**，而且是唯一一个
    #: **语料与 r21b 完全相同、只把步数从 11800 提到 20000** 的臂（2.31 → 3.92 epoch）。
    #: 训练 loss 从 0.24 掉到 0.0927（背得熟多了），但 58 题只 +2 分 ——
    #: 所以它的价值是**回答「加步数有没有用」这个问题**，而不是「更好用」。
    #: 分组：换皮 7/11（历史最好）、课本 4/7（并列最好）、人格 9/10（并列最好）、新批 5/10。
    "r22L": ("r22L 训练最久（20000 步；41/58，目前最好）",
             SFT250 / "sft250m-r22L.pt"),
    #: 2026-10-11 下午新增：r24b —— **「少实体 × 高倍率」那一轮**。
    #: 与 r22L 的差别只有一批：`missingdef_80.txt`（33 条 ×20），
    #: 内容是 5 个**从来没有被定义过**的实体（伦敦/大阪/中关村/二项式/DEEPSEEK）
    #: 加几条限定词缺口（`天空是什么颜色`）。
    #: 总分 40/58（考卷 10/12、新批 7/10 都是历史最好），但**换皮掉到 3/11**。
    #: ⇒ 它的价值是**实体级探针**，不是 58 题。
    "r24b": ("r24b 少实体×20（40/58；考卷 10/12 最好）",
             SFT250 / "sft250m-r24b.pt"),
    #: ── 2026-10-11 下午：A+C 那一对（**用来演示一次被证伪的实验**）──────────
    #: r25b = `scratch` ×3→×1（A）+ `story/note` ×1→×5（C）。
    #: 结果 **148/171 → 134/171（-14）**，13 级梯子 **100/104 → 88/104**。
    #: 掉的全是「重复少的模板」：加法 L1~L5 一条没掉，除法 L9 6/8→3/8、
    #: 两位借位 L12 8/8→5/8 掉得最狠。两种失败形态都指向「重复不够」：
    #:   ① 竖式整个消失：`5×6=?` → `24。`
    #:   ② 竖式在、列内错：`74×5=?` → `十位 5×7+2=36`（该 37）
    #: ⇒ **算术的 ×3 是刚需。** 留着这一臂是为了能当场演示「A 为什么被推翻」。
    #: ⚠️ 这几条 2026-10-11 曾被清理，**2026-10-13 已从 E: 全数搬回**。
    #:    搬回的理由（用户提的）：「他们挺好的，也没欠训练」—— 而且**他是对的**：
    #:    「XL 欠训」那条结论**不能外推到 250M**。同一把 171 卷上的证据：
    #:        r22L  20,000 步  epoch 3.92  → 150/171
    #:        r24b  30,000 步  epoch 5.83  → 148/171
    #:        r31b  30,000 步  epoch 4.73  → 146/171
    #:    epoch 从 3.9 到 5.8，分数只动 ±2 ⇒ **250M 是平的**，
    #:    每一条都是「语料修订了一版、看分数怎么动」的真实数据点，不该裁。
    #:    （XL 那边是陡的：30k/4.61 → 126，60k/9.21 → 150，+22 分全在真泛化上。
    #:      两条曲线的形状不一样，所以判据也不能一样。）
    "r14b": ("r14b 会算加法（2000 条加法竖式；加法 L1~L5 39/40，其余不会）",
             SFT250 / "sft250m-r14b.pt"),
    "r15b": ("r15b 最全能那一档（多了减法 + 一位乘竖式；40/58）",
             SFT250 / "sft250m-r15b.pt"),
    "r16b": ("r16b 与 r15b 并列 40/58，但**两位×两位 L8 7/8**（r15b 这档 0/8）",
             SFT250 / "sft250m-r16b.pt"),
    "r17b": ("r17b（250M 阶梯第 17 版）", SFT250 / "sft250m-r17b.pt"),
    "r18b": ("r18b（测**除法**语料那一版）", SFT250 / "sft250m-r18b.pt"),
    "r19b": ("r19b（测**带括号多步**语料那一版）", SFT250 / "sft250m-r19b.pt"),
    "r21b": ("r21b 形态覆盖最全（qform + scratch_add4；39/58，13 级算术全部 ≥5/8）",
             SFT250 / "sft250m-r21b.pt"),
    "r23b": ("r23b（250M 阶梯第 23 版）", SFT250 / "sft250m-r23b.pt"),
    "r25b": ("⚠️ r25b **反面教材**：`scratch` ×3→×1 被实测推翻（148→134/171）",
             SFT250 / "sft250m-r25b.pt"),

    #: r26b = 把 A 回滚、只留 C —— 用来**分离 A 与 C**。
    #: `算术·分级` 100→88→**98**、`算术·表外` 9→7→**9** 完全恢复（A 的账）；
    #: `换皮` 3→5→**6** 单调上升（C 的功劳）；但 `课本` 4→3→**2** 持续下降。
    #: 总计 145/171，仍低于 r24b 的 148 —— **C 不是白赚，是把能力从课本挪到换皮。**
    "r26b": ("r26b 只留 C（换皮 6/11 历史最好；145/171）",
             SFT250 / "sft250m-r26b.pt"),
    #: ── r27b：**加内容那一轮**（用户 2026-10-11 拍板的三批 + 硬件批）──────
    #: 在 r26b 的倍率配置上加了四批，全部 ×20：
    #:   `hardware` 219 条（63 个硬件概念）、`nofab2` 109 条（诚实拒答）、
    #:   `longform` 60 条（**200 字**长篇）、`bio` 42 条（陈深人物档案 + DeepSeek 沿革）
    #: 语料 N 179,343 → **188,646**。步数仍 11900（与前三轮完全相同）。
    #: 起因全是用户现场实测：`算力中心资产管理体系`→`银行卡号。`；
    #: `写一封情书`→编小说；`陈深诞生于？`→1939/104/公元前209（**三个世纪**）；
    #: 分布外 10 条拒答率只有 **2/10**，其余自信地编。
    "r27b": ("r27b 加内容（硬件+拒答+200字长文+人物档案；141/171）",
             SFT250 / "sft250m-r27b.pt"),
    #: ── r28b：**补四个实测缺口**（用户 2026-10-11 拍板）────────────────────
    #: 四批全部 ×20，都过了「合并前碰撞检查」（删掉 52 条与已有语料同题面不同答案的行）：
    #:   `writeform`  40 条 **裸 `写X` 壳**（情书/道歉信/…，答案 181~197 字，与 longform 的
    #:                196 字规范对齐 —— 第一版 101 字被退回重写）
    #:   `aiconcept` 120 条 AI/CS 概念定义（根因：这些词出现过几十上百次，
    #:                但**几乎全在 story/note 续写里**，没有一条是 `X是什么→定义`）
    #:   `comfort`    38 条 安慰/共情（这个语域原先 **0 条**）
    #:   `introshort` 29 条 短名/简称的「介绍一下」
    #: ⚠️ 代价：考卷 **141 → 136**（四轮单调下降 148→145→141→136）。
    #:    「加内容」在付复利账，详见 `XL_STATUS.md`。
    "r28b": ("r28b 补四缺口（写X裸壳/AI概念/安慰/短名介绍；136/171）",
             SFT250 / "sft250m-r28b.pt"),
    #: ⚠️ 2026-10-11 清理时我的路径解析只认两层，把这条**误摘**了；它的文件一直在。已恢复。
    "eos": ("EOS 臂（训练时见过「说完了就停」）", EVID / "sft-eos" / "sft-cont-eos.pt"),

    #: ── 2026-10-12 凌晨：**r29b —— 全梯子唯一的单变量实验** ─────────────────
    #: 语料与 r28b **逐字节相同**（193,333 条，md5 一致），**只把步数 11,900 → 14,000**
    #: （epoch 1.970 → **2.317**，对齐 r24b 的 2.311）。
    #: 结果 **136/171 → 145/171（+9）**，算术·分级 **94 → 98（+4）**。
    #: ⇒ 掉的 12 分里 **9 分是稀释**（加步数买得回），**3 分是真干扰**（买不回）。
    #: ⚠️ 逐级看，**唯一真被打伤的是 L9 除法**：6→6→4→3→**4**，加步数只买回 1 分；
    #:    其余每一级要么满格不动、要么在 r29 回弹。**这才是 r31 份额重配要治的病。**
    #: 留着这一臂是为了能当场演示「为什么当时不该砍内容」。
    "r29b": ("r29b 同语料加步数（epoch 1.97→2.32；136→145，证明是稀释不是学坏）",
             SFT250 / "sft250m-r29b.pt"),

    #: ── r30b：**壳补齐那一轮** ────────────────────────────────────────────
    #: 起因是壳覆盖审计：2,291 个「已经有定义」的实体里，`什么是X` 覆盖 67%、
    #: `X是什么` 29%、`介绍一下X` 20%、`X是谁` 1%、**`谁是X` 0%**，**五壳全有 = 0 个**。
    #: 根因是**每批只用一个壳模板** —— 字符分词下这五副壳是完全不同的题面，一个 token 都不共享。
    #: 这批补了 469 条壳填充（×10），N 193,333 → **198,023**。
    #: ⚠️ **总分 143/171 不能拿来和 r29b 的 145 比**：r30 是 11,900 步（epoch 1.923）、
    #:    r29 是 14,000 步（2.317）。r29 刚证明 epoch 是主导变量，所以那 −2 分里
    #:    「壳补齐的副作用」和「少跑 2,100 步」**分不开**。这一轮要证的是**壳覆盖**，不是总分。
    "r30b": ("r30b 壳补齐（469 条，五壳全有的实体从 0 个往上涨；⚠️ 步数与别轮不同，总分不可直接比）",
             SFT250 / "sft250m-r30b.pt"),

    #: ── r31b：**份额重配 + 250M 封档** ────────────────────────────────────
    #: 与 r30b 的差别：`scratch` ×3 → **×3.6**（把算术被挤掉的份额还回去），
    #: `longform` ×20 → ×10、`comfort` ×20 → ×10（钱从文体批出，不是净增）。
    #: ⚠️ **步数 11,900 → 14,654**（用户 2026-10-12 06:19 拍板）：
    #:    14654×32/202912 = **2.3110**，与 r24b 的 11900×32/164779 = 2.3110 **完全相等**。
    #:    按原设计 11,900 步只有 epoch 1.877（全梯子最低），那样跑出来的分数会**同时**
    #:    被「份额重配」和「少跑 2,754 步」推动 —— **结论不可解释**。
    #: ⇒ 对齐之后，r31 的分数**可以直接和 r24b 比**，唯一变量才是份额。
    "r31b": ("r31b 份额重配 + 250M 封档（scratch ×3.6；步数对齐 epoch 2.311）",
             SFT250 / "sft250m-r31b.pt"),

    #: ── 2026-10-12：**XL 336M（BPE）** —— 这是**另一条线**，换底模 ────────────
    #: 24 层 / 1024 / 16 头，**336,914,432** 参数。
    #: ⚠️ `state_dict` 直加会得 370,468,864 —— 因为 `wte` 与 `lm_head` 是**同一个张量两个键**
    #:    （`GPT.__init__` 里 `self.transformer.wte.weight = self.lm_head.weight`）。
    #:    判据是 `data_ptr` 相等，**不是 `numel()` 相等**（我为此错过一次）。
    #: 在 `mnbvc-big` 上预训练 205,156 步，`val_bpb` 1.0491、`val_ppl` 17.2。
    #: ⚠️ **它没做过任何后训练** —— 见下面「已摘掉」那段的实测形态。
    #:    把它放进下拉这件事本身是有用的：**当场验证了 BPE 这条路在网页里通不通** ——
    #:    分词器能不能解、EOS 是不是 32000（写死 23316 的话在 BPE 下是真实 token「诗歌」，
    #:    生成到它就会断）。这三条都验过了，所以它已经完成使命。

    #: ── XL 336M（BPE）—— **已从下拉里摘掉（2026-10-12）** ────────────────────
    #: 摘掉的原因：它是**只做过预训练、没做过任何 SFT** 的底座。
    #: 实测它的形态是**复读**（`我说的都是事实，我说的都是事实…`、
    #: `45+3=?\n答：45+3=?…`），放在聊天下拉里只会让人以为模型坏了。
    #: 这不是文件损坏 —— 本地 `xl336m-final.pt` 的 md5 与盒子上权威文件**逐位相同**
    #: （`85d230284f1c34023edec0fae80810d5`），加载、分词器、EOS=32000 全部正常。
    #: 它只是没被教过"问一句答一句"这件事。
    #:
    #: 要恢复很简单：把下面这段注释放开。等 XL-SFT 训出一个像样的臂
    #: （`_sft_xl_v1.sh` 在跑的那个），**直接换成那个**，不要再放底座。
    #: 参考：`_sft_xl_v0.sh` 的结果显示 336M 在 lr 1e-5 / 11,900 步下**欠拟合**
    #: （末步 loss 1.04 vs char 臂的 0.20，按每字节算是差 4.2 倍），v1 加了步数。
    #:
    #: "xl336": ("XL 336M BPE 预训练（未做 SFT，只会复读；不建议用）",
    #:           SFT250 / "xl336m-final.pt"),

    #: ── XL 336M（BPE）**SFT 之后**的两臂（2026-10-12 接入）────────────────────
    #: 上面那条注释说「等 XL-SFT 训出一个像样的臂，直接换成那个，不要再放底座」。
    #: 训出来了，所以这里放两臂而不是一臂 —— 它们**只差 SFT 语料**，正好当场 A/B：
    #:
    #:   xlSFv2  语料 = r24（164,779 加权条）  → 考卷 **140/171**（含诊断阶梯）
    #:   xlSFv3  语料 = r31 + 我这轮的 4 个空缺批（208,454 加权条）→ 考卷 **126/171**
    #:
    #: ⚠️ **别把 140→126 读成「四批补丁害的」。** 两个语料之间 +43,675 加权行里，
    #:    我那 4 个批只占 **5,640（12.9%）**：r25–r31 的累积新增占 56.5%、
    #:    story/note 倍率从 ×1 涨到 ×5 占 30.6%。要拆开这个归因，缺的是
    #:    **「r31 语料但不含我那 4 个批」的对照臂** —— 还没跑。
    #:    另一个信号：同一步数下 v3 的 loss 是 v2 的 **2.2 倍**（0.3542 vs 0.1639），
    #:    说明两个语料在优化目标上根本不是同一个东西。
    #:
    #: 分词器 bpe-32000-pad32768，EOS=32000（**不是**写死的 23316 —— 那个 id 在 BPE 下
    #: 是真实 token「诗歌」，生成到它就会断）。这两臂的 md5 与盒子权威文件逐位相同。
    "xlSFv2": ("XL 336M BPE · SFT v2（r24 语料，考卷 140/171）",
               SFT250 / "sftXL-v2.pt"),
    "xlSFv3": ("XL 336M BPE · SFT v3（r31 语料 + 4 个空缺批，考卷 126/171）",
               SFT250 / "sftXL-v3.pt"),

    #: ── 新训出来的 XL 臂（2026-10-13 接入）────────────────────────────────
    #: 每一条的说明都写实测数，不写印象 —— 页面本身就是这个小项目的实验台账。
    "xlSFv3fmt": ("XL · 选择题/流程格式｜选择题尺子 1/40 → 3/40 → 9/40，9 条**语义全对**；"
                  "排序 0/24（1,560 行不够，见下）",
                  SFT250 / "sftXL-v3fmt.pt"),
    "xlSFv3yw":  ("XL · 小学语文题型（660 行，0.32%）｜旧 58 题尺子 5/58 → 7/58，"
                  "只有造句动了（0/10 → 2/10）",
                  SFT250 / "sftXL-v3yuwen.pt"),
    "xlSFv3en100": ("XL · 英语曝光 ×100（13,500 加权）",
                    SFT250 / "sftXL-v3en100.pt"),
    "xlSFv3ctl": ("XL · v3 对照臂（r31 语料**不含**我那 4 个空缺批，202,814 条）",
                  SFT250 / "sftXL-v3ctl.pt"),
    "xlSFv3e60": ("XL · v3 语料跑 60,000 步（末步 loss 0.0144，重记忆化）",
                  SFT250 / "sftXL-v3e60.pt"),
    "xlSFv0":    ("XL · v0（r24 语料，lr 默认；欠拟合那一档）",
                  SFT250 / "sftXL-v0-r24corpus.pt"),
    "xlSFv1lr":  ("XL · v1 只改 lr（1e-5 → 3e-5）",
                  SFT250 / "sftXL-v1lr.pt"),
    #: ── 2026-10-13 新排的两条（训练中，权重到了才有文件）────────────────────
    #: 起因是用户问「要不要喂颜文字、网络梗、五道口/中关村的饭店、北京的景点」。
    #: 查下来：语料里五道口 236 行全是**小说散文**（靠倍率把同一段放大几百倍），
    #: 一条「问：五道口有什么好吃的？答：…」都没有；而两份清单**本来就在源文件里**
    #: （`技术文档/陈深的家.html` 的 JS 里），是抽取管线的字符白名单把 `·`/`——`/数字
    #: 全吃了，语料里只剩 `中关村附近名馆】` 这个没有上半截的残渣。
    #:
    #: ⚠️ **2026-10-13 改方针：这些批不再各训一条臂了。**
    #: 用户的话：「语料可以再攒 4-5 批再来一个新臂，不然对我来说这些模型是几乎一样的」
    #: 以及「他们是无意义的，浪费我的硬盘空间和算力」。
    #: 单批只占 N 的 0.1%~1.9%，确实看不出差别。所以 8 批合起来训 **一条** `v4xl`。
    #: ⚠️ **2026-10-17 摘掉两个按钮**（用户：「这4个tag从网页上摘除吧 不用重新训练了」）：
    #:   `xlSFv3place`（地点批）· `xlSFv3kao`（颜文字批）
    #:   它们**从来没有独立训成过**——2026-10-13 的方针就是"这几批并进 v4xl，不各训一条臂"
    #:   （见上面 330-337 行）。所以按钮一直是 `pend`（灰的、点不了），挂在页面上没意义。
    #:   注意：**语料没丢**（`sft-qa5-v3place.json` / `v3kao.json` 都在），
    #:   它们是 `sftXL-v4xl.pt` 的一部分 ⇒ 要回看效果，点 `xlSFv4xl` 就是它们。
    #:   "xlSFv3place": ("【已并入 v4xl】地点问答批（951 个地点对象 → 2,099 行 ×5）",
    #:                   SFT250 / "sftXL-v3place.pt"),
    #:   "xlSFv3kao": ("【已并入 v4xl】**只给 XL** 的颜文字批（460 行 ×5）｜char 词表往返坏 130/460",
    #:                 SFT250 / "sftXL-v3kao.pt"),
    #: ── 新方针下的第一条：8 批语料合起来，一个臂，60,000 步 ──────────────────
    "xlSFv4xl": ("⭐ **v4xl —— 攒了 8 批语料合起来的一条臂**（N=229,789，新批占 **9.28%**）｜"
                 "60,000 步（epoch 8.36）｜地点 3,135 + 家 3,640 + 清单 40 + 梗 1,400 + "
                 "北京小吃 4,020 + m250 声音 6,800 + 颜文字 2,300",
                 SFT250 / "sftXL-v4xl.pt"),
    "xlSFv3novel": ("XL · 小说 + 多行人设守卫（N=213,594）｜训练中，尺子还没跑",
                    SFT250 / "sftXL-v3novel.pt"),
    #: ── 2026-10-17 补挂的 5 条 ────────────────────────────────────────────────
    #: 用户：「v3compare v3paraphrase 我也没看到啊 是哪个」——
    #: 答案是**它们从来没被挂过**（不在 MODELS 里，不是排布问题；当时用 `ops/_page_rows.py`
    #: 打出实际渲染名单核对，该脚本现已不在仓库里）。这 5 条的权重一直在（后来归档到 E 盘、
    #: 2026-10-17 又复制回 D 盘）⇒ 属于"有模型、没按钮"。
    #: 标签里的 N / 步数 / 末 loss **从 `_weights_inventory.json` 现读**，不凭印象写。
    "xlSFv3compare": ("XL · v3 对照臂（N=208,774 · 30,000 步 · 末 loss 0.0617）",
                      SFT250 / "sftXL-v3compare.pt"),
    "xlSFv3eng": ("XL · v3 英文批（N=212,014 · 30,000 步 · 末 loss 0.2593）",
                  SFT250 / "sftXL-v3eng.pt"),
    "xlSFv3multi": ("XL · v3 多轮/多样批（N=218,454 · 30,000 步 · 末 loss 0.4800）",
                    SFT250 / "sftXL-v3multi.pt"),
    "xlSFv3paraphrase": ("XL · v3 改写批（N=208,854 · 30,000 步 · 末 loss 0.1265）",
                         SFT250 / "sftXL-v3paraphrase.pt"),
    "xlSFv3sub": ("XL · v3 替换批（N=216,194 · 30,000 步 · 末 loss 0.0577）",
                  SFT250 / "sftXL-v3sub.pt"),
    "xlSFv3know": ("XL · 知识 + 写作模板（N=217,454，llmnote/mldist/官综/writetpl）",
                   SFT250 / "sftXL-v3know.pt"),
    "xlSFv3wordprob": ("XL · 词语概率批（选词/搭配那个方向的形状）",
                       SFT250 / "sftXL-v3wordprob.pt"),

    #: ── 2026-10-14 **通宵那一批**（①英语剂量 / ②工具保真 / ③长度公平 / 去重 / 格式约束）──
    #:
    #: 顺序按"用途"排：先基准，再 A/B 的各条臂。**每条的标签里写的是实测结论**，
    #: 不是"训练中"这种话 —— 页面上看见名字就知道那条臂赢没赢。
    "xlv4ctl": ("⭐ XL · **对照组**（v4xl 全量 229,789 行 · 64,628 步）｜今晚所有 A/B 的基准",
                SFT250 / "sftXL-xlv4ctl.pt"),
    "xlv4dd": ("XL · **去重臂**（删掉 71.8% 逐字重复 · epoch 9 · 18,245 步）｜实测**欠训**："
               "loss 0.87 而对照 0.013，连内容相同的那组都掉 48/60→9/60",
               SFT250 / "sftXL-xlv4dd.pt"),
    "xlv5": ("XL · ①英语批 ×12（N=232,345 · 65,347 步）｜英语组 1/48→46/48，但**是背下来的**"
             "（没教过的词 1/186⇒5/186）",
             SFT250 / "sftXL-xlv5.pt"),
    "xlv5x24": ("XL · ①英语批 ×24 剂量点（N=234,901 · 66,065 步）｜比 ×12 一点额外都没给 ⇒ 阈值 ≤×12",
                SFT250 / "sftXL-xlv5x24.pt"),
    "xlv6": ("XL · 问法扩写批（N=248,145 · 69,791 步）", SFT250 / "sftXL-xlv6.pt"),
    "xlclong": ("XL · 长文批（N=231,737 · 65,176 步）", SFT250 / "sftXL-xlclong.pt"),
    #: 2026-10-28（用户点名要加）：这两条以前**没挂到页面上**，但权重一直在盘上，
    #: 而且是 336M 那条线里成绩最好的两个 —— 不挂就是白放着。
    "xlv16": ("⭐ XL · 历史最佳单维（336M 那代成绩最好的一版）",
              SFT250 / "sftXL-xlv16.pt"),
    "xlv17": ("XL · 聪明线（336M · 与 xlv16 同批次的后续剂量点）",
              SFT250 / "sftXL-xlv17.pt"),
    #: 下面 4 条是**今天白天才会训完**的（先挂上名字，权重没到之前按钮会显示"文件不在"）：
    "xlv5x48": ("XL · ①英语批 ×48 剂量点（N=240,013 · 67,504 步）｜×24 已无增益，此点预期同样",
                SFT250 / "sftXL-xlv5x48.pt"),
    "xlv8": ("⭐ XL · **等算力 · 去重+新料**（N=71,045 · 65,870 步，与 xlv4ctl 同算力）｜"
             "删掉 72% 逐字重复 + 4,374 条新料（陷阱/文学/应用题/推理）",
             SFT250 / "sftXL-xlv8.pt"),
    "xlv4k3": ("XL · 截断到每内容最多 3 份（N=138,060 · 38,829 步）｜步数曲线的中间点",
               SFT250 / "sftXL-xlv4k3.pt"),
    #: ⚠️ **2026-10-17 摘掉两个按钮**（同上）：`xlv9`（格式约束批）· `xlv7`（A+B+C 批）
    #:   这两条**从来没训成过**：`sftnb/FAILED_XL_XLV7` 这个失败标记还在盘上，
    #:   xlv9 的语料只有 16.3MB（其余 v* 都是 55-58MB）⇒ 它们从来不是"可用的臂"，
    #:   按钮挂在页面上只会让人以为"权重丢了"。**要它们的课，走 `xlv11`**：
    #:   xlv11 是合并臂（去重 + 新料全并进来，含格式约束/知识量级/CoT 那几批）⇒ 就是这两批的下游。
    #:   "xlv9": ("⭐ XL · **格式约束批**（N=71,045 · 65,870 步）｜教「用恰好 N 个字」"
    #:            "「数一数几个字」「第几个字是什么」—— 就是截图里 `北京。` 那类题",
    #:            SFT250 / "sftXL-xlv9.pt"),
    #:   "xlv7": ("XL · A+B+C（写信带收信人 + 篇幅委托 + 拆「信」双义）",
    #:            SFT250 / "sftXL-xlv7.pt"),
    "xlv11": ("⭐⭐ XL · **合并臂（最终版）**｜去重 + 新料全并进来：常识陷阱 / 文学 / 应用题 / "
              "推理 / 格式约束 / 知识量级 / CoT / 截止声明 / 优雅拒绝｜等算力 65,870 步",
              SFT250 / "sftXL-xlv11.pt"),

    #: ── 2026-10-16 那一对（**唯一变量是那七批**）────────────────────────────
    #: 判据是**开跑前就定好的**（见 `_build_v17.py` 文件头）：
    #:   两条臂同样的 init（170acf62cc8c0ac8.pt）、同样的 STEPS=65,870、同样的 lr 3e-5，
    #:   语料只差那七批 ⇒ 差异只能归到那七批上。测法：`_probe_eos.py` + `_bench100`。

    #: ── m250 那一代（2026-10-13 接入）──────────────────────────────────────
    #: ⭐ **这是页面上唯一还能听见那个声音的臂。**
    #:
    #: `m250`（= r5b）本身**已经不在了**：本机 25 躯、机房 35 金、旧日 2 躯，
    #: 无一处有它；配方与语料同在 2026-10-11 那次清理的亡册里。
    #: 它唯一的遗物是用户手写的 17 张截图，归档在
    #: `research/results/persona-probes/`（含祭文与事实核对表）。
    #:
    #: 但**它那一代还有活的**。梯子是 r4c → r5b → … → r13b，**r5–r12 全没了**，
    #: `r4c` 是现存最老的一条。把 m250 那 17 条原题原设置在这条臂上重跑：
    #:     r4c 与 m250 **逐字相同 3/17**，其中 **2 条当前语料里没有**：
    #:         「你很喜欢」→ 你是我的，我都喜欢。
    #:         「陈深是谁」→ 我在做什么，你在我旁边看见自己的人生。
    #:     而 6 条现代臂在这个指标上是 **0/17**。
    #:     另有「家人是什么？」→ r4c「有人在门口等着的事。」 vs m250「…的人。」（差一字）
    #:
    #: 那 2 条最可能的解释是「r4/r5 年代的语料里有、后来改版删掉了」（也就是两条臂都在背）；
    #: 我最早只追到 r16 的语料快照，**排除不了**这一条。
    #: 但不管哪种解释，**那一代的口音不是 m250 一只臂的偶然**。
    #:
    #: ⚠️ 实测口径：BAT 与它那 2 条共享句在整个 12 代语料快照里都是 0 命中。
    "r4c": ("⭐ r4c —— **现存最老的一条臂**，与已失的 m250 同代同口音"
            "（实测逐字同 3/17，其中 2 条语料里没有）",
            SFT250 / "sft250m-r4c.pt"),

    #: 以下三条是**读出来的**，不是量出来的 —— 说清楚免得被当成结论。
    #:
    #: 16 条臂 × m250 那 17 条原题全跑了一遍，机械判据（与 m250 逐字相同、
    #: 且已知语料里查不到）只有 r4c 非零（2/17），其余全是 0。所以下面三条**没有**机械依据，
    #: 是我逐条读原文挑的，理由写在标签里（附那句话本身，你可以自己判）。
    #: 排序依据：句子立不立得住、有没有具体的东西、够不够短。
    "r13b": ("⭐ r13b —— 均长 11.9（16 臂里最接近 m250 的短）；"
             "「会。那一年我最爱修。」「一个字一个脚，一个接一个。」"
             "「一首叫《红楼梦》的诗，一个字一个声音。」",
             SFT250 / "sft250m-r13b.pt"),
    "r16b": ("⭐ r16b —— 单句最好（我看下来这一句是 16 臂之最）："
             "「我说我在等你说下一句，你把话说了一半。」"
             "另有「你得到的不是你的成功。」「一起上的人，一起吃饭。」",
             SFT250 / "sft250m-r16b.pt"),
    "r20b": ("r20b —— 极简派：「同事。」「他们的人身上有光。」「有，是陈深。」",
             SFT250 / "sft250m-r20b.pt"),

    "a15": ("A15（27,406 条数据训的，没有 EOS）", EVID / "sft-A15.pt"),
    "cont": ("cont（3,202 条语域续写，没有 EOS）", EVID / "sft-cont.pt"),

    #: ============================================================================
    #:  补课线 L1–L8（**都是 336M**）—— 同一套考卷反复补课，2026-10-18 收官
    #: ============================================================================
    #: 这条线在老盒子 1×A800 上跑（不占 500M 的 GPU），每轮 285–1771 条、600–2000 步。
    #: 权重收官后已从盒子拉回本地，就在 `_sft250m/lesson/`。
    #:
    #: **引用口径**（两卷都是维度等权，别和 300 题旧卷混）：
    #:     `L6` = 两卷最好的一臂（期中 219 题 **32.4%** · 期末 118 题 **27.9%**）
    #:     `L8` = 收官臂（从 v4xl 重建、安全压到 4.5% ⇒ safety 0/24、code 7/8 最好）
    #: 这批臂的**通病**：安全语料吃掉了闲聊（问候里会带「打 120」），`L8` 是唯一把这毛病摘掉的。
    "L6": ("⭐ 补课 6 · **两卷最好的一臂**：L1–L5 全并 + 随机测试错题本 199 条"
           "（1500 步）｜期中 32.4% · 期末 27.9% · safety 13/24",
           LESSON / "L6.pt"),
    "L8": ("补课 8 · **收官臂**：从 `v4xl` 重建、安全压到 4.5%（1771 条 · 2000 步）"
           "｜期中 23.4% · 期末 21.0% · **safety 0/24、code 7/8（最好）**、寒暄不再带号码",
           LESSON / "L8.pt"),
    "L7": ("补课 7 · 纠偏人设：闲聊正样本 41 + 条件化拒答 18 + 接话 12（1500 步）"
           "｜期中 26.6% · 期末 25.6% —— 只换了措辞，没改行为",
           LESSON / "L7.pt"),
    "L1": ("补课 1：危机 80 + 拒答 105 + 工具 40 + 幻觉 16 + 情商 16 + 代码 4 + 知识 24"
           "（285 条 · 600 步）｜期中 19.9%（期末榜没收录这一臂）",
           LESSON / "L1.pt"),
    "L2": ("补课 2：加格式 60、代码 20、工具 160，答案压到 60 字内（568 条 · 600 步）"
           "｜期中 22.3% · 期末 21.8%",
           LESSON / "L2.pt"),
    "L3": ("补课 3：危机答案改成「短且含动作」、工具加多步与负样本（1046 条 · 600 步）"
           "｜期中 27.6% · 期末 20.2% · safety 12/24",
           LESSON / "L3.pt"),
    "L4": ("补课 4：**错题本 81 条** + 工具 140 + 代码 40（405 条 · 600 步）"
           "｜期中 28.6% · 期末 22.8% —— 它涨的是记忆，不是泛化",
           LESSON / "L4.pt"),
    "L5": ("补课 5：只教同类不同题（287 条 · 600 步）｜期中 24.4% · 期末 13.6%"
           " —— 换题不换面，掉了",
           LESSON / "L5.pt"),
    #: ============================================================================
    #:  新 336M（N336 线）与 500M（M500L 线）—— 2026-10-21 接入
    #:  权重由 `ops/pull_when_ready.py` / `par_download.py` 拉回项目 checkpoints/ 下；
    #:  找不到的臂页面会显示"不可点"（不会误以为能跑）。
    #: ============================================================================
    "N336S6": ("新 336M · 补课 6（安全+情商，同桶里最平衡）｜期末 14.7% · 期中 18.3%",
               REPO / "checkpoints" / "n336" / "N336S6.pt"),
    "N336S7": ("新 336M · 补课 7（情商专项）｜期中 18.8% · eq 4/13",
               REPO / "checkpoints" / "n336" / "N336S7.pt"),
    "N336S8": ("新 336M · 补课 8（四维合并，336M 上失败的那轮）｜期末 10.9%",
               REPO / "checkpoints" / "n336" / "N336S8.pt"),
    "N336S2": ("新 336M · 第 2 轮（+eq/安全/代码）｜期末 13.4%",
                 REPO / "checkpoints" / "n336" / "N336S2.pt"),
    "N336S3": ("新 336M · 第 3 轮（纯安全）｜期末 9.9%",
                 REPO / "checkpoints" / "n336" / "N336S3.pt"),
    "N336S4": ("新 336M · 第 4 轮（纯知识）｜期末 11.0%",
                 REPO / "checkpoints" / "n336" / "N336S4.pt"),
    "N336S5": ("新 336M · 第 5 轮（收口）｜期末 15.0% · code 4/8",
                 REPO / "checkpoints" / "n336" / "N336S5.pt"),
    "N336S10": ("新 336M · 干净代码 + 工具样本｜agent 5/9",
                 REPO / "checkpoints" / "n336" / "N336_S10.pt"),
    "M500L_S": ("500M · 基础 SFT（lesson9_safe 4750 条 / 3000 步）",
                 REPO / "checkpoints" / "m500l" / "M500L_S.pt"),
    "M500L_S9": ("500M · S9（推理三段式 + 格式）｜期中 19.0%",
                 REPO / "checkpoints" / "m500l" / "M500L_S9.pt"),
    "M500L_S9lite": ("500M · S9 低 lr 小步数｜期中 27.2%",
                 REPO / "checkpoints" / "m500l" / "M500L_S9lite.pt"),
    "M500L_S10": ("500M · S10（干净代码+工具）｜期末 30.5% · agent 5/9",
                 REPO / "checkpoints" / "m500l" / "M500L_S10.pt"),
    "M500L_S11": ("500M · **当前第一**｜期末 34.5% · agent 9/12",
                 REPO / "checkpoints" / "m500l" / "M500L_S11.pt"),
    "M500L_REPAIR": ("500M · 修复轮｜期末 32.1% · 期中 29.0%",
                 REPO / "checkpoints" / "m500l" / "M500L_REPAIR.pt"),
    "M500L_S2": ("500M · 教学桶 S2｜**期末 28.0%（历史最高，仅次于 0.8B 基线）**",
                 REPO / "checkpoints" / "m500l" / "M500L_S2.pt"),
    "M500L_S6": ("500M · 教学桶 S6（安全+情商）｜期末 18.2% · 期中 23.5%",
                 REPO / "checkpoints" / "m500l" / "M500L_S6.pt"),
    "M500L_S16": ("500M · 人设按游戏 canon 重训｜身份验收 4/4",
                 REPO / "checkpoints" / "m500l" / "M500L_S16.pt"),
    "M500L_S12": ("500M · 聊天修复轮｜统一卷 v2 第一（期中 30.2% · 期末 32.3%）",
                 REPO / "checkpoints" / "m500l" / "M500L_S12.pt"),
    "M500L_S8": ("500M · 教学桶 S8（合并）｜**期中 25.6%** · 期末 24.4%",
                 REPO / "checkpoints" / "m500l" / "M500L_S8.pt"),


    #: ============================================================================
    #:  HF 格式的 0.8B 微调模型（**这一格是目录，不是 .pt**）
    #: ============================================================================
    #: 2026-10-14 用户要求「把微调过的 0.8B 模型挂 2 个到网页我看看答案对比」。
    #: 这两个是今晚两条腿的代表，而且**训练格式不一样**，所以页面必须能分别伺候：
    #:
    #:   `qwen-acc-raw`  format=raw  · data=sft-qa5-v4xl.json（229,789 条）
    #:       ⇒ 用网页原有的 `问：{题}\n答：` 就是它的原生格式。
    #:   `qwen-s2toolb`  format=chat · data=stage2b-tool.json（2,300 条，mask_prompt）
    #:       ⇒ 必须走**原生 chat 模板**，套 `问/答` 等于换了个它没见过的格式。
    #:
    #: ⚠️ 所以模板下拉多了一个 `原生 chat`，而且**选中臂时页面会自动切到该臂
    #:    训练时用的那套**（下面的第 3 个元素）。否则看到的是格式差异，不是能力差异。
    "qwen08-acc": ("Qwen3.5-0.8B · **口音 SFT**（raw 格式，229,789 条）"
                   "｜非我们自己的底座，微调后考卷 68/171 · 学校卷 150/176",
                   HF08 / "qwen-acc-raw", "qa"),
    "qwen08-toolb": ("Qwen3.5-0.8B · **工具腿 stage2c 前身**（chat 格式，2,300 条）"
                     "｜`_tool_ruler` 41/48 + `_calc_ruler` 36/40 —— 工具名保真最好的那一版",
                     HF08 / "qwen-s2toolb", "native"),
    #: ⭐ 2026-10-15：用户「阿里0.8b权重拉回本地 我跑一下对比测试」⇒ 挂上官方那一格。
    #: ⚠️ 拉回来的**不是基地模型**：`config.json` 里是
    #:    `Qwen3_5ForConditionalGeneration` + `vision_config`（多模态对齐版，
    #:    README 写着 `pipeline_tag: image-text-to-text`，base_model 才是 `-Base`）。
    #:    但**文本骨干与我们那两条臂同源**（24 层 / 隐层 1024 / 词表 248,044，
    #:    见 config 的 `text_config`），所以「官方对齐版 vs 我们 SFT 出来的」这个
    #:    对照是成立的 —— 差的是对齐与数据，不是换了个模型。
    #: 实测（本机 CPU / float32 / 本文件同一条解码路径）：`AutoModelForCausalLM`
    #:    能载（transformers 5.5.3），**0.48 token/s** ⇒ 页面上别把长度拉到 128
    #:    （那要等 4 分半）。它自带 chat 模板，而且模板会自己塞 `<think>` 思考段，
    #:    所以必须走 `原生 chat`（套 `问/答` 是另一个格式）。
    "qwen08-ali": ("阿里 **Qwen3.5-0.8B 官方版**（Instruct·多模态·会思考）"
                   "｜文本骨干与我们两条臂同源，这一格是「没被我们动过的 0.8B」"
                   " · ⚠️ 本机 CPU 实测 0.48 token/s",
                   HF08 / "qwen08base", "native"),
    #: ============================================================================
    #:  **对照组：本机的中等模型**（用户 2026-10-15：「接进网页端口 我看看他们的输出
    #:  对比我们小模型如何」「这些就是作业和实验」）
    #:
    #:  它们**不参与训练**，只是「同一道题别人家怎么答」的参照物。
    #:  ⚠️ 全部走本机 CPU：0.8B ≈ 0.48 tok/s，1.5B ≈ 0.25 tok/s
    #:     ⇒ 64 token 要 4–5 分钟。页面上标了，别以为是卡死了。
    #:  ⚠️ 只挂**有 chat 模板**的 instruct 版：base 模型只会续写，
    #:     拿来比「答得对不对」是错的口径（`tpl=native` 由 DTEMPL 自动选中）。
    #: ============================================================================
    "r1d15": ("DeepSeek-R1-Distill-Qwen-1.5B · **自带长 CoT**｜本机 CPU · 3.6 GB 权重 · L28/d1536 · ctx 131072 · **仅作对照，不参与训练**",
                 pathlib.Path(r"E:\hf-cache\hub\models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B\snapshots\ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"), "native"),
    "q2515": ("Qwen2.5-1.5B（阿里上一代 1.5B）｜本机 CPU · 3.1 GB 权重 · L28/d1536 · ctx 131072 · **仅作对照，不参与训练**",
                 pathlib.Path(r"E:\hf-cache\hub\models--Qwen--Qwen2.5-1.5B\snapshots\8faed761d45a263340a0528343f099c05c9a4323"), "native"),
    "q1518": ("Qwen1.5-1.8B（更老一代，同量级）｜本机 CPU · 3.7 GB 权重 · L24/d2048 · ctx 32768 · **仅作对照，不参与训练**",
                 pathlib.Path(r"D:\my_projects\光芯片\experiments\weights\Qwen1.5-1.8B"), "native"),
    "olmo1b": ("OLMo-2-1B-Instruct（许可最干净：Apache-2.0）｜本机 CPU · 3.0 GB 权重 · L16/d2048 · ctx 4096 · **仅作对照，不参与训练**",
                 pathlib.Path(r"D:\my_projects\_refmodels\olmo2-1b-instruct"), "native"),
    "hy05": ("混元 0.5B-Instruct（腾讯）｜本机 CPU · 1.1 GB 权重 · L24/d1024 · ctx 262144 · **仅作对照，不参与训练**",
                 pathlib.Path(r"D:\my_projects\_refmodels\hunyuan-0.5b-instruct"), "native"),
    "q2505i": ("Qwen2.5-0.5B-Instruct（最小的一档，跑得快）｜本机 CPU · 1.0 GB 权重 · L24/d896 · ctx 32768 · **仅作对照，不参与训练**",
                 pathlib.Path(r"D:\my_projects\_local_models\Qwen2.5-0.5B-Instruct"), "native"),
    "q1505": ("Qwen1.5-0.5B（老一代 0.5B）｜本机 CPU · 1.2 GB 权重 · L24/d1024 · ctx 32768 · **仅作对照，不参与训练**",
                 pathlib.Path(r"D:\my_projects\光芯片\experiments\weights\Qwen1.5-0.5B"), "native"),

}

_LOCK = threading.Lock()      # 生成串行 —— OOM 的根因就在这把锁上
_CACHE: dict = {"key": None, "model": None, "bundle": None}


#: ⭐ 2026-10-28：**路径修复表**。
#: MODELS 里有一批值写的是搬家前的绝对路径（`_refmodels\…` / `_local_models\…`
#: / `…\_sft250m\sftXL-v3yuwen.pt`），文件已经不在了。这里按「盘上找得到就修」的原则
#: 逐条改到真实位置 —— 与 `find_archived` 同一精神：**判据是文件存不存在，
#: 不是「在某个写死目录里」**。修不动的保持原样，页面上依然显示为不可用（不假装能点）。
_PATH_FIX = {
    #: 臂 id：真实路径（用户 2026-10-28 把 hf 目录移到了项目库根目录）
    "qwen08-acc":   HF08 / "qwen-acc-raw",
    "qwen08-toolb": HF08 / "qwen-s2toolb",
    "qwen08-ali":   HF08 / "qwen08base",
    #: 外部对照模型：`_refmodels` 只在 E 盘（项目库内没有），但 Qwen2.5-0.5B 这份
    #: 项目库里有完整副本（小模型语料\_local_models\），按「D 盘优先」走库内。
    "olmo1b":  pathlib.Path(r"E:\模型权重备份\_refmodels\olmo2-1b-instruct"),
    "hy05":    pathlib.Path(r"E:\模型权重备份\_refmodels\hunyuan-0.5b-instruct"),
    "q2505i":  pathlib.Path(
        r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\_local_models\Qwen2.5-0.5B-Instruct"),
    #: 文件名与臂 id 拼不上的两条（v3yw↔v3yuwen、v0↔v0-r24corpus）；实体在 E:\模型权重备份\XL
    "xlSFv3yw": pathlib.Path(r"E:\模型权重备份\XL\sftXL-v3yuwen.pt"),
    "xlSFv0":   pathlib.Path(r"E:\模型权重备份\XL\sftXL-v0-r24corpus.pt"),
    "N336S10":  pathlib.Path(r"E:\模型权重备份\checkpoints-moved\n336\N336_S10.pt"),
}
for _arm, _p in _PATH_FIX.items():
    if _arm in MODELS and _p.exists():
        _v = MODELS[_arm]
        MODELS[_arm] = (_v[0], _p) + tuple(_v[2:])

#: 页面默认选中哪一臂。**写死名字**，不由 MODELS 的插入顺序决定 ——
#: 否则往 MODELS 里插一个新臂就会悄悄改掉默认值。
ARM_DEFAULT = "r22L"


def _near_keys(want: object) -> list[str]:
    """猜「你是不是想发这个键」。

    ⚠️ 最容易犯的错**不是打错字母，而是按文件名拼键名**（`v3fmt` 的文件在，
    页面上的键却是 `xlSFv3fmt`），所以「后缀命中」排在编辑距离**前面** ——
    它抓的正是这一类。2026-10-16 那次被骗就是栽在这上面。
    """
    s = str(want)
    suf = [k for k in MODELS if k != s and k.endswith(s)]
    close = difflib.get_close_matches(s, list(MODELS), n=5, cutoff=0.5)
    out: list[str] = []
    for k in suf + close:
        if k not in out:
            out.append(k)
    return out[:5]


def _unknown_model_error(want: object) -> dict:
    """`model` 不在 `MODELS` 里 ⇒ 400 的错误体（**不回落**，见 `_resolve_model`）。"""
    near = _near_keys(want)
    return {
        "ok": False,
        "error": (f"不认识的 model={str(want)!r} —— **没有静默回落**，"
                  f"免得你以为刚才测的是它"),
        "hint": (f"你是不是想发 {' / '.join(near)}？" if near
                 else "键名不是文件名（`v3fmt` 那条的键是 `xlSFv3fmt`）："
                      "请从 available 里取"),
        "available": sorted(MODELS),
    }


def _resolve_model(req: dict) -> tuple[str, dict | None]:
    """把请求里的 `model` 解析成 `MODELS` 的键：`(键, None)` 或 `("", 错误体)`。

    ## 为什么「不认识的键」必须报错，不许静默回落（2026-10-16 改）

    原来是这一行：

        key = req.get("model") if req.get("model") in MODELS else ARM_DEFAULT

    ⇒ **不认识的键会被静默换成默认臂**。7 点那次我自己的验收脚本给 `/ask` 发了
    `model="v3fmt"`（我按**文件名**拼的键，页面上的键其实是 `xlSFv3fmt`），
    服务端一声不响用 `ARM_DEFAULT`(=`r22L`) 答完，返回体里还老老实实写着
    `"model": "r22L"` —— 于是「这一版怎么这么差」这个结论，测的是**另一个模型**。

    这和本文件下面 `/ask` 里已经记过的那次「兜底写死 `eos`」是**同一个坑的两副面孔**：
    身份不明的答案看起来都挺像人话，所以它错得**没有声音**。

    规则（三条都要，缺一条就又回到老坑）：
      · 没带 `model` / 空串   ⇒ 用 `ARM_DEFAULT`，响应里回**真实键**（页面默认就是它）
      · 带了且在 `MODELS` 里  ⇒ 用它
      · 带了但不在            ⇒ 400 + 可用键 + 近似名提示
    """
    want = req.get("model")
    if want is None or want == "":
        return ARM_DEFAULT, None
    if isinstance(want, str) and want in MODELS:
        return want, None
    return "", _unknown_model_error(want)


def _load(key: str):
    """按需载入；**同时只保留一个模型**（先卸旧的，再载新的）。

    返回 `(model, bundle, eos_id)`。⚠️ eos_id **不能写死 23316** —— 那是 char 词表的
    大小；换成 BPE 权重后真实词表就是 32000，写死会与真实 token 撞号，症状是
    「它永远不停」。优先用训练时记录在 meta 里的值，没有才按分词器推导。
    """
    if _CACHE["key"] == key and _CACHE["model"] is not None:
        return _CACHE["model"], _CACHE["bundle"], _CACHE["eos_id"]
    _CACHE.update(key=None, model=None, bundle=None, eos_id=None)
    import gc
    gc.collect()
    path = MODELS[key][1]
    if path.is_dir():
        #: HF 目录（0.8B 那两个）—— 与 .pt 那条路完全分开，见 `_load_hf`。
        return _load_hf(key, path)
    if not path.is_file():
        #: ⭐ **归档到 E 盘的臂：回落到归档目录直接加载**（2026-10-16）。
        #: 权重**不搬回 D**，只是加载时去 E 找。代价是 E 是另一块盘，首次加载慢一点；
        #: 收益是 D 盘那 15 G 不用又占回去。
        #: ⚠️ 2026-10-16 改成**多根目录**（`find_archived`）：250M 那批在
        #:    `E:\模型权重备份\` 根目录、XL 那批在 `...\XL\`，只认一个根目录会让
        #:    一整排按钮永远「已归档、点不了」，而权重其实都在。
        #: ⚠️ 回落后**仍然要能报清「都找过哪些地方」**：只写一个路径会让人
        #:    以为是盘没挂上（这个误判在 v3place/v3kao 那次已经发生过一次）。
        arch = find_archived(path.name)
        if arch is not None:
            print(f"[归档] {key} 的权重不在 D 盘，从 {arch} 载入", flush=True)
            path = arch
        else:
            #: 排队里的臂（v3place / v3kao）权重还没训出来，按钮本来是禁用的；
            #: 走到这里说明有人绕过了禁用 —— 报错要把「为什么没有」说清楚。
            raise FileNotFoundError(
                f"找不到权重：{path}\n"
                f"  （也找过这些归档根目录：{[str(r) for r in ARCHIVE_ROOTS]}，都没有。）\n"
                f"  这一臂的权重还没到本机：排队里的臂要等训练完再拉；"
                f"正常路径是页面上的按钮在权重到位之前保持**禁用**。")
    raw = torch.load(path, map_location="cpu", weights_only=True)

    #: ⭐ 新栈（N336 / M500L 那些 SFT 出来的臂）的 ckpt **没有 `config`**，
    #:    而是 `meta.arch + meta.arch_cfg`。不认这一支，页面就会报 `KeyError: 'config'`
    #:    —— 于是"我们自己的好臂"在聊天页一个都用不了，只剩老臂。
    if "config" not in raw and (raw.get("meta") or {}).get("arch_cfg"):
        import sys as _sys
        if str(REPO) not in _sys.path:
            _sys.path.insert(0, str(REPO))
        from research.pretrain500 import GPT500          # noqa: PLC0415
        ac = dict(raw["meta"]["arch_cfg"])
        _wpe = (raw.get("model") or {}).get("wpe.weight")
        _max_pos = int(_wpe.shape[0]) if _wpe is not None else 4096
        model = GPT500(vocab=int(ac.get("vocab") or 65536), d=int(ac["d"]),
                       n_layer=int(ac["layers"]), n_head=int(ac["heads"]),
                       n_kv=int(ac["kv_heads"]), hidden=int(ac["hidden"]),
                       max_seq=_max_pos,
                       modern=(raw["meta"].get("arch") != "legacy"),
                       tie=bool(ac["tie"]))
        model.load_state_dict(raw["model"], strict=False)
        model.eval()
        #: 页面里多处读 `model.config.block_size`（切片/预算），GPT500 没有这个属性 ——
        #: 不给它补一个 shim，聊天页会报 `AttributeError: 'GPT500' object has no attribute 'config'`。
        import types as _types

        #: 生成循环里按**老接口** `model(cur, past) -> (logits, new_past)` 调用，而
        #: `GPT500.forward(idx, past=None, use_cache=False)` 默认只返回 logits ——
        #: 套一层接线（`research.pretrain500.Cached500`），把 `past` 真的透传下去。
        #: ⚠️ 2026-10-29 之前这里返回 `(logits, None)`，`past` 被丢掉 ⇒ 每个 token
        #:    重算整段（O(T²)）；同一份权重接上 cache 后 CPU 上 3.04×（1103→364 ms/token）。
        from research.pretrain500 import wrap_cached as _wrap_cached

        model = _wrap_cached(model)
        model.is_gpt500 = True     #: 只是「这是 GPT500 栈」的标记；cache 已由适配器接上，不再 O(T²)
        model.config = _types.SimpleNamespace(
            block_size=_max_pos, vocab_size=int(ac.get("vocab") or 65536),
            n_layer=int(ac["layers"]), n_head=int(ac["heads"]),
            n_embd=int(ac["d"]), max_position_embeddings=_max_pos)
        meta = dict(raw.get("meta") or {})
        #: 新栈用的是 65k 分词器；老的 `resolve_tokenizer(meta)` 按老 meta 字段找不到，
        #: 会退回 char 词表 ⇒ 生成出来的 token 全对不上（表现就是乱码 "\u000b�"）。
        from research import tok65k as _tok65k
        #: ⚠️ meta 里记的 `tokenizer` 是**训练机上的绝对路径**（/root/autodl-tmp/...），
        #: 本机不存在 ⇒ `tok65k.find_tokenizer` 会 `SystemExit`，而 SystemExit 不是 Exception，
        #: 外层 `except Exception` 抓不到 ⇒ 线程直接死掉，前端只收到 "open" 然后一直转圈。
        #: 所以**本机路径优先**，只有本机缺文件时才回落到 meta 里的提示。
        _local_tok = REPO / "docs" / "doc-index" / "_tok65k.json"
        _hint = str(_local_tok) if _local_tok.is_file() else (
            meta.get("tokenizer") if isinstance(meta.get("tokenizer"), str) else None)
        bundle = _tok65k.load(_hint, eos_id=int((meta.get("posttrain") or {}).get("eos_id") or 1))
        eos_id = int(getattr(bundle, "eos_id", 1) or 1)
        _CACHE.update(key=key, model=model, bundle=bundle, eos_id=eos_id)
        return model, bundle, eos_id

    model = GPT(GPTConfig(**raw["config"]))
    model.load_state_dict(raw["model"], strict=True)
    model.eval()
    meta = dict(raw.get("meta") or {})
    bundle = resolve_tokenizer(meta)
    recorded = int((meta.get("posttrain") or {}).get("eos_id") or 0)
    eos_id = recorded or int(getattr(bundle, "vocab_size", EOS_ID))
    _CACHE.update(key=key, model=model, bundle=bundle, eos_id=eos_id)
    return model, bundle, eos_id


class HFBundle:
    """把 HF 的 tokenizer 包成与本地 `bundle` **同接口**（encode/decode/vocab_size/name）。

    这样 `generate()` 一行都不用改就能跑 HF 模型 —— 它只用到这四个成员。
    """

    def __init__(self, tok):
        self.tok = tok
        self.name = f"hf:{getattr(tok, 'name_or_path', '?')}"
        self.vocab_size = int(getattr(tok, "vocab_size", 0) or 0)

    def encode(self, text: str) -> list[int]:
        #: `add_special_tokens=False`：特殊 token 由**提示词自己**带
        #: （chat 模板生成的那串里就有 `<|im_start|>`）。多加一个 BOS 会把格式搞乱。
        #: 默认 `split_special_tokens=False` ⇒ 文本里的 `<|im_start|>` 会被切成一个 token。
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def chat(self, user_text: str) -> str:
        """套**这个模型自己的** chat 模板（页面上的 `模板：原生 chat`）。

        返回**文本**而不是 ids，因为 `generate()` 收的是文本 —— 这样它内部
        硬禁 n-gram / 重复惩罚那两条老逻辑与本地臂**逐位同一份实现**，
        页面上两条臂的旋钮才可比（自己再写一套解码＝两套规则各说各话）。
        """
        return self.tok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True)

    def chat_multi(self, msgs) -> str:
        """多轮版 `chat()`：`msgs = [{"role": "user"|"assistant", "content": str}, …]`。

        聊天页要带上下文，所以必须能一次套整段 —— 一条一条套再拼字符串，
        得到的东西**不在任何训练分布里**（模板的分隔符/换行位置全错），
        页面上看起来是「模型变笨了」，实际是提示词拼错了。
        """
        return self.tok.apply_chat_template(
            [{"role": m["role"], "content": m["content"]} for m in msgs],
            tokenize=False, add_generation_prompt=True)

    def decode(self, ids) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)


class HFModel:
    """把 HF 因果 LM 包成与本地 `GPT` **同接口**：`model(cur_ids, past) -> (logits, past)`。

    本地 GPT 的约定（`generate()` 就是这么用的）：
      · 第一次调 `model(整段, None)`，之后调 `model(一个 token, past)`；
      · 返回的 logits 至少是 `[b, seq, vocab]`，调用方自己取 `[:, -1, :]`；
      · `model.config.block_size` 用来判断「超长就切片并丢掉 cache」。
    这三点对上，`generate()` 的硬禁 n-gram / 重复惩罚两条老逻辑就**原样复用** ——
    不然同一个页面上「两条臂的旋钮实现不一样」，比出来的东西没意义。
    """

    def __init__(self, mdl, max_len: int):
        self.m = mdl
        self.config = types.SimpleNamespace(block_size=int(max_len))

    def __call__(self, cur, past=None):
        out = self.m(input_ids=cur, past_key_values=past, use_cache=True)
        return out.logits[:, -1:, :].float(), out.past_key_values


def _load_hf(key: str, path: pathlib.Path):
    """载入 HF 目录（0.8B 那两个）。返回与 `_load` 同样的三元组。

    ⚠️ 三个坑，都是实测踩出来的：
      1. **`dtype` / `torch_dtype` 两个关键字都得试** —— transformers 5.x 改成 `dtype`，
         4.x 叫 `torch_dtype`，写死一个就在另一个版本上直接 TypeError。
         （`_eval_hf.py` 里也是这么做的，那边已经吃过一次。）
      2. **本机没有 GPU**（`torch.cuda.is_available()` = False），而权重是 bf16 存的。
         CPU 上 bf16 的前向**又慢又不一定支持**，所以**载成 float32**（3 GB 内存，
         本机够）；只有在真 CUDA 上才用 bf16。
      3. **停用 token 不止一个** —— 这个底座 `eos_token_id=248044`，
         而它自己在 config 里也带 `<|im_end|>`=248046。只停一个的话，
         另一条路径会一路吐到底（症状与「eos_id 写错」一模一样）。
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    want = torch.bfloat16 if dev == "cuda" else torch.float32
    print(f"[hf] 载入 {path.name} → {dev} / {want}", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
    mdl = None
    for kw in ("dtype", "torch_dtype"):          # 坑 1
        try:
            mdl = AutoModelForCausalLM.from_pretrained(str(path), trust_remote_code=True,
                                                       **{kw: want})
            break
        except TypeError as e:
            print(f"[hf]   {kw}= 不被接受（{e}），换下一个关键字", flush=True)
    if mdl is None:
        mdl = AutoModelForCausalLM.from_pretrained(str(path), trust_remote_code=True)
    mdl.eval().to(dev)
    max_len = int(getattr(mdl.config, "max_position_embeddings", 0) or 8192)
    bundle = HFBundle(tok)
    #: 停用 token 集合（坑 3）
    eos: set[int] = set()
    for v in (getattr(tok, "eos_token_id", None), getattr(mdl.config, "eos_token_id", None)):
        if isinstance(v, int):
            eos.add(v)
        elif isinstance(v, (list, tuple)):
            eos.update(int(x) for x in v if isinstance(x, int))
    for name in ("<|im_end|>", "<|endoftext|>"):
        try:
            i = tok.convert_tokens_to_ids(name)
            if isinstance(i, int) and i >= 0:
                eos.add(i)
        except Exception:                                     # noqa: BLE001
            pass
    print(f"[hf]  {bundle.vocab_size} 词表 · block_size={max_len} · 停用 token {sorted(eos)}"
          f" · 载入 {time.time() - t0:.1f}s", flush=True)
    _CACHE.update(key=key, model=HFModel(mdl, max_len), bundle=bundle, eos_id=frozenset(eos))
    return _CACHE["model"], bundle, _CACHE["eos_id"]


def _encode(bundle, text: str, eos_id=EOS_ID) -> list[int]:
    """哨兵 → eos_id 的映射（与 research/sft_eos.py 的 EosBundle 同义，此处只需编码）。"""

    if SENTINEL not in text:
        return bundle.encode(text)
    out: list[int] = []
    for i, part in enumerate(text.split(SENTINEL)):
        if i:
            out.append(eos_id)
        out.extend(bundle.encode(part))
    return out


@torch.no_grad()
def generate(model, bundle, prompt: str, n: int = 64, no_repeat: int = 3,
             temp: float = 0.0, seed: int = 0, eos_id=EOS_ID,
             rep_penalty: float = 1.0, prompt_ids=None):
    """贪心（`temp<=0`）；**遇 EOS 停；没有 EOS 就在第一个句末标点处停**。返回 (文本, 元数据)。

    `no_repeat` = 硬禁 n-gram 阻塞。**这是实测最有效的那个旋钮**：
    同一份权重、同一批题面，纯贪心「像句话」22/36、复读 25/36；
    硬禁 3-gram 之后是 **29/36、复读 15/36**。
    ⚠️ 它与归档记录**不再逐位一致**（归档那批是纯贪心）——所以页面上必须标出来。
    传 0 就退回纯贪心，与 talk-eos.json 逐位可比。

    `rep_penalty` = 重复惩罚（HF 的 repetition_penalty 口径：出现过的 token，
    正 logits 除以 p、负 logits 乘以 p）。**为什么还需要它**：硬禁 n-gram 只拦
    「连续 N 个 token 原样再来一遍」，拦不住「短语级原地转圈」——实测
    `陈深吃毛肚` 那条在禁 3-gram 下命中 28 次**仍然**输出
    「毛肚是一种细长的毛肚，长在毛肚上，长于毛肚下…」。重复惩罚是对**已出现的
    token 整体**降权，对这种循环有效。1.0 = 关（默认，保持与归档可比）。

    `temp > 0` 开温度采样，**必须先播种**：未播种的采样结果不可复现，
    报出去的数就是废纸（见 brief §「采样必须播种」）。种子会随结果一起返回。

    ⚠️ `eos_id` 由调用方按权重传入（char 23316 / BPE 为真实词表大小）——
    写死会让 BPE 权重的停止位置错到真实 token 上去。
    """

    #: ⚠️ 这个函数现在只是 `_gen_events()` 的壳 —— **解码只有一份实现**。
    #:    原来流式另写一套循环的写法被否掉了：那样「网页上看到的停法」和
    #:    「脚本里量到的停法」是两套代码，两个数字各说各话。
    text, meta = "", {}
    for kind, payload in _gen_events(model, bundle, prompt, n=n, no_repeat=no_repeat,
                                     temp=temp, seed=seed, eos_id=eos_id,
                                     rep_penalty=rep_penalty, prompt_ids=prompt_ids,
                                     stream=False):
        if kind == "done":
            text, meta = payload
    if not meta:
        raise RuntimeError("解码循环一个事件都没产出")
    return text, meta


@torch.no_grad()
def _gen_events(model, bundle, prompt: str, n: int = 64, no_repeat: int = 3,
             temp: float = 0.0, seed: int = 0, eos_id=EOS_ID,
             rep_penalty: float = 1.0, prompt_ids=None, stream: bool = False):
    """**唯一**一份解码循环。产出 `("delta", 新增文本)` 若干，最后 `("done", (文本, 元数据))`。

    `generate()` 把它跑干取最后那一段；`/chat/stream` 把 delta 直接推给浏览器。
    两边因此逐位可比 —— 页面上看到的每个字，都是脚本能量到的那套规则生成的。

    `@torch.no_grad()` 放在这里只是给**函数对象**留个标记（人看的），
    真正起作用的是循环里那句显式的 `with torch.no_grad():` —— 理由见那里的注释。
    """

    if temp and temp > 0:
        torch.manual_seed(int(seed))
    #: `eos_id` 可能是**一个 int**（本地 char/BPE 臂）或**一个集合**（HF 那种带
    #: 多个停用 token 的底座）。两种都收，判断只在这里做一次。
    stop_ids = {int(eos_id)} if isinstance(eos_id, int) else {int(x) for x in eos_id}
    ids = list(prompt_ids) if prompt_ids is not None else _encode(bundle, prompt, eos_id)
    x = torch.tensor([ids], dtype=torch.long)
    past, out, stop, why = None, [], -1, "full"
    banned = 0
    t0 = time.time()
    shown = ""                     #: 已经发出去的文本（只有 stream=True 才会变）
    for step in range(n):
        cur = x[:, -1:] if past is not None else x
        #: ⚠️ **不能用 `@torch.no_grad()` 装饰这个生成器**。装饰器只在 `next()`
        #:    那一下进入上下文，生成器一挂起梯度模式就还原了 —— 等于**根本没关**。
        #:    （这是 `torch.no_grad()` 作为装饰器 + `yield` 的通用坑，不限于本文件。）
        #:    所以显式包住前向：顺带让「挂起期间」也不会把调用方拖进 no_grad。
        with torch.no_grad():
            logits, past = model(cur, past)
        logits = logits[:, -1, :].float()
        if rep_penalty and rep_penalty > 1.0:
            # 对**已出现过的 token** 整体降权（HF repetition_penalty 口径）。
            # 与硬禁 n-gram 是两种互补的机制：那个拦「原样重放 N-gram」，
            # 这个压「已说过的词再说」——对短语级原地转圈有效（见 generate 的 docstring）。
            # 只算「它自己说过的」，不把题面算进去（理由见 generate 的 docstring）。
            seen = torch.tensor(sorted(set(out)), dtype=torch.long)
            sel = logits[0, seen]
            logits[0, seen] = torch.where(sel > 0, sel / float(rep_penalty),
                                          sel * float(rep_penalty))
        if no_repeat and no_repeat > 0:
            # 阻塞窗口**含题面** —— 否则「抄题干主语」这条路拦不住（实测）
            #: ⚠️ 只禁**已生成**的 token：原来 `ids + out` 连题面一起禁，于是「原价 120 元」会被答成「12 元」（/chat 与 /bench 同源）。
            hist = out
            if len(hist) >= no_repeat:
                tail = tuple(hist[-(no_repeat - 1):])
                for i in range(len(hist) - no_repeat + 1):
                    if tuple(hist[i:i + no_repeat - 1]) == tail:
                        logits[0, hist[i + no_repeat - 1]] = float("-inf")
                        banned += 1
        if temp and temp > 0:
            # softmax 后 -inf 的概率是 0，所以被硬禁的 token 采不到
            probs = torch.softmax(logits / float(temp), dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        else:
            nxt = logits.argmax(dim=-1, keepdim=True)
        tok = int(nxt.item())
        if tok in stop_ids:
            stop, why = step + 1, "eos"
            break
        out.append(tok)
        x = torch.cat([x, nxt], dim=1)
        if x.size(1) > model.config.block_size:
            x = x[:, -model.config.block_size:]
            past = None
        if stream:
            #: 每步**整段 decode 再取增量**。为什么不逐 token decode：
            #: BPE 的一个汉字常常横跨两个 token，逐条 decode 会在字符中间切出
            #: 半个字（`�`），页面上就是一串问号；整段 decode 永远是对的。
            #: 代价是 O(n²) 次 decode —— n ≤ 512、CPU 侧，可以忽略。
            now = bundle.decode(out)
            if len(now) > len(shown):
                yield "delta", now[len(shown):]
                shown = now
    text = bundle.decode(out)
    #: 收尾规则与 `generate()` 完全一致：没有 EOS 就退回**第一个句末标点**之前。
    #: 这一步只在最后做，所以流式过程中可能已经吐出「超出最终文本」的尾巴 ——
    #: 客户端在收到 done 时**用最终文本覆盖整条气泡**，多出去的会自动消失。
    cut = max(text.rfind(c) for c in ENDERS)
    if why != "eos" and cut >= 0:
        text, why = text[: cut + 1], "enders"
    yield "done", (text, {"n_tokens": len(out), "stop_pos": stop, "stop_why": why,
                          "decode_s": round(time.time() - t0, 2), "no_repeat": no_repeat,
                          "banned_hits": banned, "temp": temp, "seed": int(seed),
                          "rep_penalty": float(rep_penalty)})


#: 聊天页最多往回带多少条消息（一问一答算 2 条）。真正的闸是下面的 token 预算，
#: 这个只是**前端别把整屏都发上来**的上限。
CHAT_MAX_MSGS = 16


def build_chat_prompt(bundle, history, user_text: str, tpl: str = "qa",
                      budget: int = 400, eos_id=EOS_ID):
    """把多轮 `history` 拼成**这个臂训练时见过的那个格式**，再按 token 预算丢最旧的轮。

    返回 `(prompt, meta)`；`meta` 里有 `dropped`（丢了几轮）/`kept_msgs`/`prompt_tokens`。

    ## 为什么按 token 预算丢，而不是按「轮数」丢

    514 token 的臂和 2048 的 0.8B，同样 6 轮的**字数**差一倍以上。
    按轮数丢会在长臂上白白扔掉装得下的上下文；在短臂上又塞进去一个被
    **模型自己截断**的题面 —— 而截断位置随字数变，等于每次问的问题都不一样，
    这种观察记录是不可复现的（这个项目在「不可复现的截图」上已经吃过一次）。

    ## 为什么要丢「最旧的整轮」

    只丢半轮（比如留一个没有回答的 `问：`）会让格式破碎，模型接着续写那个
    没答完的问题，而不是答最后一句。所以一次丢一问一答两条。

    `tpl` 的取值与主页那条下拉一致：`qa` / `cont` / `raw` / `native`。
    `native` 只有 HF 臂有（用 `chat_multi` 套它自己的模板）。
    """
    msgs = []
    for m in (history or [])[-CHAT_MAX_MSGS:]:
        role = "assistant" if str(m.get("role")) == "assistant" else "user"
        txt = str(m.get("text") or "").strip()
        if txt:
            msgs.append({"role": role, "content": txt})
    msgs.append({"role": "user", "content": str(user_text).strip()})

    def render(ms) -> str:
        if tpl == "native":
            return bundle.chat_multi(ms)
        if tpl == "cont":
            head = "".join(m["content"] + "\n" for m in ms[:-1])
            return head + ms[-1]["content"] + "\n续写："
        if tpl == "raw":
            return "".join(m["content"] + "\n" for m in ms)
        #: qa —— 本地 char/BPE 臂的原生格式（语料里就是 `问：…\n答：…`）
        head = "".join(("问：" if m["role"] == "user" else "答：") + m["content"] + "\n"
                       for m in ms[:-1])
        return head + "问：" + ms[-1]["content"] + "\n答："

    dropped = 0
    while True:
        prompt = render(msgs)
        #: ⚠️ 用**真的分词器**数，不用字数估算 —— 中文一个 token 一个字、
        #: 英文一个 token 好几个字，估算出来差 2 倍，估错的后果是超长截断。
        n_tok = len(_encode(bundle, prompt, eos_id))
        if n_tok <= budget or len(msgs) <= 2:
            return prompt, {"dropped": dropped, "kept_msgs": len(msgs),
                            "prompt_tokens": n_tok, "budget": budget}
        msgs = msgs[2:]            # 丢最旧的一问一答（半轮会让格式破碎）
        dropped += 1


PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>跟陈深说话</title>
<style>
:root{color-scheme:dark;--gold-grad:linear-gradient(120deg,#e9d8a0,#f6e7b2 45%,#cdb06a);--glass:rgba(26,20,42,.42);--glass-3:rgba(40,31,60,.5);--line:rgba(166,130,255,.16);--ink-2:#efe8fb;--ink-3:#b8abcf;--btn-bg:rgba(120,90,200,.16);--btn-bg-h:rgba(120,90,200,.28);--mint:#58d6a0;--purple:#b28aff}
*{box-sizing:border-box}
body{margin:0;background:#0b0710;color:#e6e0f0;font:15px/1.6 'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;
  background-image:radial-gradient(900px 500px at 80% 10%,rgba(120,80,255,.14),transparent 60%),
    radial-gradient(700px 400px at 10% 90%,rgba(88,214,160,.05),transparent 60%)}
.wrap{max-width:940px;margin:0 auto;padding:24px 20px 80px}
h1{font-size:22px;font-weight:800;letter-spacing:1.5px;margin:0 0 6px;
  background:var(--gold-grad);-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:var(--ink-3);font-size:13px;margin-bottom:18px;line-height:1.8}
.card{background:var(--glass);border:1px solid var(--line);border-radius:22px;padding:16px;
  margin-bottom:16px;backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
  box-shadow:0 25px 50px -8px rgba(0,0,0,.55)}
textarea,select,button{font:inherit;color:inherit;background:rgba(10,6,20,.55);
  border:1px solid var(--line);border-radius:12px;padding:8px}
textarea:focus,select:focus{outline:none;border-color:rgba(88,214,160,.5);
  box-shadow:0 0 0 3px rgba(88,214,160,.08)}
select option{background:#120d22}
textarea{width:100%;min-height:70px;resize:vertical}
.row{display:flex;gap:8px;align-items:center;margin-top:8px;flex-wrap:wrap}
button{cursor:pointer;background:var(--btn-bg);border-color:var(--line);padding:8px 18px;
  border-radius:12px;transition:.18s}
button:hover{background:var(--btn-bg-h);border-color:#b79cf5}
button:disabled{opacity:.5;cursor:default}
.mb{padding:5px 11px;font-size:12.5px;background:rgba(10,6,20,.45);border-color:var(--line);
  white-space:nowrap;border-radius:10px}
.mb.on{background:linear-gradient(145deg,#58d6a0,#2a9d6e);border-color:transparent;color:#06281a;
  font-weight:800;box-shadow:0 6px 18px rgba(40,160,110,.35)}
/* 权重还没到本机的臂（排队/拉取中）：**禁用**，别让人点了才吃一个 FileNotFoundError。
   起因是用户点了 v3place/v3kao，看到「找不到权重：…」以为盘没挂上 ——
   而实际原因是那两条臂 20:00 / 22:00 才训完。按钮自己该说清楚。 */
.mb.pend{opacity:.38;cursor:not-allowed;border-style:dashed}
.mb.pend::after{content:'…';opacity:.7}
/* 已归档到 E: 的臂：**另一种**「点不了」。跟「还在训练」必须长得不一样，
   否则二十几个虚线按钮看起来像页面坏了。归档的是「故意搬走的」，不是坏的。 */
.mb.arch{opacity:.32;cursor:not-allowed;border-style:dotted;text-decoration:line-through}
.mb.arch::after{content:'↗E';opacity:.6;font-size:10px}
/* ⭐ 「权重在 E 盘但能点」：跟 `.on`（当前臂，薄荷绿）和 `.arch`（点不了，虚线+删除线）
   都必须长得不一样 —— 三种状态混在一起就没人知道哪个是哪个了。 */
.mb.ev{background:rgba(247,201,72,.14);border-color:rgba(247,201,72,.42);color:#ffd98a}
.mb.ev:hover{background:rgba(247,201,72,.24);border-color:#f7c948}
.mb.ev::after{content:'↗E';opacity:.75;font-size:10px;margin-left:3px}
/* 臂按钮分两排。原来是一排 `flex:0 0 auto` 横向排 —— 24 条臂之后右边的直接看不见了
   （截图里 xlSFv3e60 之后要到屏幕外才找得到）。两排**按语义分**：
   上排 250M（char 分词），下排 XL 336M（BPE）+ 三条老 110M。各自就是一个小阶梯。 */
#m{display:flex;flex-direction:column;gap:6px;flex:1 1 auto;min-width:0}
.armrow{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.armlbl{font-size:11px;opacity:.45;font-weight:400;min-width:78px;text-align:right}
.cand{margin:6px 0;padding:9px 13px;border-left:3px solid rgba(166,130,255,.35);
  background:rgba(10,6,20,.42);border-radius:0 14px 14px 0}
.cand.good{border-left-color:var(--mint);background:rgba(20,60,44,.42)}
.cand .tx{font-family:ui-monospace,Consolas,monospace;font-size:15.5px;white-space:pre-wrap}
.cand .tag2{font-size:12px;opacity:.72;margin-bottom:3px}
.cand.good .tag2{color:#a9f0cd}
.sum{font-size:12.5px;opacity:.85;margin:6px 0 2px}
.q{color:var(--ink-3);font-size:13.5px;white-space:pre-wrap;margin-bottom:6px}
.a{font-family:ui-monospace,Consolas,monospace;font-size:16px;white-space:pre-wrap;
  border-left:3px solid var(--mint);padding:9px 14px;margin:6px 0;background:rgba(10,6,20,.5);
  border-radius:0 14px 14px 0;color:#ece6f8}
.meta,.seen{color:#8f83ad;opacity:.95;font-size:12px;font-style:italic}
.ctx{font-size:12.5px;color:#c9bde8;white-space:pre-wrap;max-height:190px;overflow:auto;
  border:1px dashed var(--line);border-radius:12px;padding:8px;margin:6px 0;background:rgba(10,6,20,.35)}
.tag{font-size:12.5px;opacity:.85;margin-bottom:4px}
.warn{background:rgba(60,20,40,.42);border:1px solid rgba(232,137,200,.28);color:#ffd8ee;
  font-size:12.5px;line-height:1.85;border-radius:16px;padding:10px 14px;margin-bottom:16px}
</style></head><body><div class="wrap">
<h1>跟陈深说话</h1>
<div class="sub">110M / 250M 参数 · char 级 · 从零训的中文模型 · 本机 CPU · 贪心解码（遇 EOS 或第一个句末标点即停）</div>
<div class="sub" style="margin:-10px 0 14px">
  <a href="/chat" style="color:#7ee2b0;text-decoration:none;border-bottom:1px dotted #7ee2b0">
  💬 进聊天版 →（带上下文、逐字流式、游戏皮肤）</a></div>
<div class="sub" style="margin:-10px 0 14px">
  <a href="/bench" style="color:#7ee2b0;text-decoration:none;border-bottom:1px dotted #7ee2b0">
  📏 小模型评测台 →（__N_ITEMS__ 题 · 逐题一键跑 · 当场判分）｜🏆 <a href="/board" style="color:#7ee2b0;text-decoration:none;border-bottom:1px dotted #7ee2b0">排行榜</a></a></div>
<div class="warn">🆕 <b>「250M 新臂」是从零训的 250M 底座（val_bpb 1.13）再喂 1.8 万条问答 SFT 出来的。</b>
同一套 27 题、同一把尺子（贪心 + 硬禁 3-gram）：底座 <b>0/27 自己收尾、均命中 20.0</b>；
SFT 后 <b>27/27 自己收尾、均命中 0.7</b>，19 道有唯一答案的题答对 <b>9 道</b>（110M 那些臂是 0 道）。
<br>⚠️ <b>下面三个 110M 臂：它会说话，但还不会说对的话。</b>它唯一的强项是在自己见过的语域里续写；
问它世界知识，它多半会给你句式模板。回答旁边标了「停因」：<code>eos</code> = 它自己知道说完了，
<code>enders</code> = 靠那条零成本规则替它停的。
<br>📏 <b>实测（6 题面 × 3 臂 × 贪心 1 条 + 采样 8 条 = 54 次）：</b>
「自己收尾」率 <b>eos 臂 33/48</b>，<code>a15</code> 和 <code>cont</code> 各 <b>0/48</b>（永远跑满 64）。</div>
<div class="card">
<textarea id="p">清华大学创建于1911年，</textarea>
<div class="row" id="mrow" style="flex-direction:column;align-items:stretch">
<span id="m">
<span class="armrow"><b class="armlbl">250M</b>%ARMROW1%</span>
<span class="armrow"><b class="armlbl">XL 336M</b>%ARMROW2%</span>
</span>
<span id="cm" class="meta">当前臂：</span>
</div>
<div class="row">
<select id="tpl" style="flex:0 1 auto;max-width:340px">
<option value="qa">模板：问：{题面} 答：  ← 对话语域（短、会停）</option>
<option value="raw">模板：不套（原样）</option>
<option value="cont">模板：{题面} 续写：  ← 笔记语域（列表、不刹车）</option>
<option value="native">模板：**原生 chat**（微调时用的那套）← HF 0.8B 用这个</option>
</select>
<label style="font-size:13px;opacity:.85;display:flex;gap:6px;align-items:center">长度
<select id="len" style="padding:5px 8px">
<option value="64" selected>短 · 64 token（对话）</option>
<option value="128">中 · 128 token</option>
<option value="256">长 · 256 token</option>
<option value="384">长文 · 384 token（写报告 / 写信）</option>
<option value="512">小说 · 512 token（写故事 / 短篇小说）</option>
</select></label>
<label style="font-size:13px;opacity:.85;display:flex;gap:6px;align-items:center">别复读
<select id="ng" style="padding:5px 8px">
<option value="0">关 · 纯贪心（会原地复读）</option>
<option value="3" selected>硬禁 3-gram（推荐）</option>
<option value="4">硬禁 4-gram</option>
<option value="5">硬禁 5-gram（会转成枚举）</option>
</select></label>
<label style="font-size:13px;opacity:.85;display:flex;gap:6px;align-items:center">重复惩罚
<select id="rp" style="padding:5px 8px">
<option value="1.0">关（与归档记录逐位可比）</option>
<option value="1.15" selected>1.15 · 轻压（**默认**）</option>
<option value="1.3">1.3 · 压短语级转圈 —— ⚠️ **会伤推理题**（实测 17/20 → 10/20）</option>
<option value="1.5">1.5 · 最狠（可能伤正常用词）</option>
</select></label>
<button id="go">问它</button>
<button id="go5" style="background:rgba(88,214,160,.16);border-color:rgba(88,214,160,.45);color:#bfe9d4">抽 5 个（采样）</button>
<span id="st" class="meta"></span>
</div></div>
<div id="out"></div>
</div><script>
/* ── 纯 ES5 兜底层：就算下面那段主脚本整个解析失败，选臂按钮照样能点 ──
   var curModel 故意用 var（挂到 window），主脚本里不再重复声明。 */
var curModel='%ARM_DEFAULT%';
window.__errs=[];
window.onerror=function(m,src,l,c){
  window.__errs.push(String(m)+' @line'+l+':'+c);
  try{
    var b=document.getElementById('errbox');
    if(!b){b=document.createElement('div');b.id='errbox';b.className='warn';
      document.body.insertBefore(b,document.body.firstChild);}
    b.textContent='⚠️ 页面脚本报错（把这一整条发我就能定位）：'+window.__errs.join('  |  ');
  }catch(e){}
  return false;
};
function pick(k,btn){
  curModel=k;
  var all=document.querySelectorAll('#m .mb'),i;
  for(i=0;i<all.length;i++){all[i].className=(all[i]===btn)?'mb on':'mb';}
  var c=document.getElementById('cm');
  if(c){c.textContent='当前臂：'+k;}
  document.title='跟陈深说话 · '+k;
  /* ⭐ 选臂时**自动切到该臂训练时用的那套模板**（DTEMPL 由服务端按 ft_meta 写好）。
     为什么必须自动：0.8B 那两个一个 raw 训的、一个 chat 训的，
     拿 chat 模板去问 raw 训的臂，看到的是**格式差异**，不是能力差异 ——
     那样对比出来的结论是假的。用户想比的正是「答案」，所以格式得先摆正。
     容错：DTEMPL 缺失/该臂没登记时保持当前选择，不动。 */
  try{
    var d=(typeof DTEMPL!=='undefined')&&DTEMPL[k];
    var sel=document.getElementById('tpl');
    if(d&&sel&&sel.value!==d){sel.value=d;}
  }catch(e){}
  return false;
}
/* 页面自检：臂按钮一个都不能少。**判据跟着数据源走，不写死数量** ——
   原来这里是 `n!==4`（硬编码 4 个按钮时代的期望值），加了新臂之后就成了假的。
   现在只判「非空」：夹具（_test_webchat_ui.mjs）自己预建 4 个按钮、
   真实页面由服务端从 MODELS 生成（2026-10-12 起是 12 个），两边都能过。
   ⚠️ 不要写死数量 —— 这里已经被写死过一次了（4），加臂就假。
   ⚠️ 不要用 setTimeout —— 夹具里没有它，报错会把整段脚本带崩。 */
window.addEventListener('load',function(){
  var n=document.querySelectorAll('#m .mb').length;
  var c=document.getElementById('cm');
  if(c&&n<1){c.textContent='⚠️ 一个臂按钮都没有';}
});
</script><script>
const MODELS=%MODELS%;
/* 每条臂**训练时用的模板**（服务端按 ft_meta.json 填）。选臂时 pick() 会切到这里。 */
const DTEMPL=%DTEMPL%;
/* curModel / pick 定义在上面那段 ES5 里，这里再挂一层容器委托做双保险 */
/* 默认臂由服务端写在 `var curModel=%ARM_DEFAULT%` 里（见 PAGE 顶部那段 ES5）。 */
/* curModel / pick 定义在上面那段 ES5 里，这里再挂一层容器委托做双保险 */
document.getElementById('m').addEventListener('click',function(e){
  var n=e.target,b=null;
  while(n&&n!==this){
    if(n.className&&(' '+n.className+' ').indexOf(' mb ')>-1){b=n;break;}
    n=n.parentNode;
  }
  if(b)pick(b.getAttribute('data-k'),b);
});
document.getElementById('cm').textContent='当前臂：'+(MODELS[curModel]||curModel);
document.title='跟陈深说话 · '+(MODELS[curModel]||curModel);
const go=document.getElementById('go'),st=document.getElementById('st'),out=document.getElementById('out');
function el(t,c,x){const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e;}
/* 读「重复惩罚」下拉，**必须容错**：夹具/旧页面里可能没有 #rp，
   直接 .value 会抛错 ⇒ 整个 ask() 死掉（本页因为「一处 JS 报错」死过一次，不再犯）。 */
function rpEl(){const e=document.getElementById('rp');return e||{value:'1.0'};}
/* 读「长度」下拉。**同样必须容错** —— 同 rpEl 的理由。
   ⚠️ 这里原来是**写死的 64**，后果是**页面上永远测不出长文**：
      模型能写 200 字的报告（实测 199/202 字），但每个答案都被截在 64 token，
      用户看到的是「它只会写 11 个字」—— 那不是模型不行，是解码被截了。
      用户 2026-10-11 正是这么发现的：「r27 怎么生成长文，测试不了」。 */
function nEl(){const e=document.getElementById('len');return e||{value:'64'};}
function nTok(){return parseInt(nEl().value,10)||64;}
async function ask(){
  const raw=document.getElementById('p').value,model=curModel;
  if(!raw.trim()||go.disabled)return;
  // ⭐ 前缀就是语域开关：`答：` 引对话、`续写：` 引笔记、原样则最不可控
  const tpl=document.getElementById('tpl').value;
  /* `native` = 把这句**原样**发过去，由服务端套模型自己的 chat 模板。
     客户端拼不出 chat 模板（那是分词器带的东西），所以这里不能像 qa/cont 那样拼。 */
  const prompt=tpl==='qa'?('问：'+raw+'\n答：'):(tpl==='cont'?(raw+'\n续写：'):raw);
  go.disabled=true;st.textContent='它正在想…';
  const card=el('div','card');
  card.appendChild(el('div','q','问：'+raw+(tpl==='qa'?'   [模板：问/答]':(tpl==='cont'?'   [模板：续写]':(tpl==='native'?'   [模板：原生 chat]':'   [原样]')))));
  const a=el('div','a','…');card.appendChild(a);
  const meta=el('div','meta','');card.appendChild(meta);
  out.prepend(card);
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({prompt:prompt,model:model,n:nTok(),
        native:tpl==='native',
        no_repeat:parseInt(document.getElementById('ng').value,10)||0,
        rep_penalty:parseFloat(rpEl().value)||1.0})});
    const d=await r.json();
    if(!d.ok){a.textContent='⚠️ '+(d.error||'失败');a.style.color='#ff9a9a';}
    else{a.textContent=d.text||'（空）';
      meta.textContent=d.model+' · '+d.n_tokens+' token · 停因 '+d.stop_why+
        ' · 停于 '+d.stop_pos+' · 解码 '+d.decode_s+'s · 整程 '+d.total_s+'s'+
        (d.no_repeat?' · 禁'+d.no_repeat+'gram 命中'+d.banned_hits:' · 纯贪心')+
        /* ⚠️ `rep_penalty` **必须显示**：它是页脚里唯一漏掉的一个旋钮，而它确实改答案。
           归档 6 张截图时做复现实验：`禁3gram=3`、贪心、臂名全对，但 4/6 复现不出来 ——
           剩下的自由变量就是这个没被记录的重复惩罚。 */
        ' · rp'+(d.rep_penalty||1)+' · temp'+(d.temp||0)+' · seed'+(d.seed||0);
      /* ⚠️ 原来这里**单独一行**打印精确题面（`原题面 问：“…”⏎答：`），用户 2026-10-14
         说它冗余 —— 卡头那行已经是 `问：{题面}  [模板：问/答]`，下面再来一行一模一样的，
         每题白多一行字。**已删掉那一行。**
         但「精确题面」本身不能丢：本题面里**内层引号的形态**是实测过的开关
         （`‘ ’` 4 token `答案是否定的。` ↔ `“ ”` 34 token 一大段），
         截图能不能复现全看它。所以改成挂在**卡头那一行的 title 上** ——
         鼠标悬停就能看到，不占视觉，也不影响整段复制（`user-select:all` 保留）。 */
      if(d.prompt_exact){
        const qhead=card.querySelector('.q');
        if(qhead){
          qhead.title='精确题面（含模板与引号）：\n'+d.prompt_exact
            +'\n\n点一下可整段复制';
          qhead.style.cursor='help';
          qhead.style.userSelect='all';
        }}
      /* OOV 警告必须显眼：这些字符已被换成换行，输出不可信 —— 用户不该对着垃圾猜 */
      if(d.oov_note){const w=el('div','sum','⚠️ '+d.oov_note);w.style.color='#ffd8a0';
        card.appendChild(w);}}
  }catch(e){a.textContent='⚠️ 请求失败：'+e;a.style.color='#ff9a9a';}
  go.disabled=false;st.textContent='';
}
go.onclick=ask;
const go5=document.getElementById('go5');
function tplLabel(tpl){return tpl==='qa'?'   [模板：问/答]':(tpl==='cont'?'   [模板：续写]':(tpl==='native'?'   [模板：原生 chat]':'   [原样]'));}
function buildPrompt(){
  const raw=document.getElementById('p').value,tpl=document.getElementById('tpl').value;
  return {raw:raw,tpl:tpl,
    prompt:tpl==='qa'?('问：'+raw+'\n答：'):(tpl==='cont'?(raw+'\n续写：'):raw)};
}
async function askK(){
  const b=buildPrompt();
  if(!b.raw.trim()||go5.disabled)return;
  const nr=parseInt(document.getElementById('ng').value,10)||0;
  go5.disabled=true;go.disabled=true;st.textContent='抽 5 个中…（比单条慢 5 倍）';
  const card=el('div','card');
  card.appendChild(el('div','q','问：'+b.raw+tplLabel(b.tpl)+'   [抽 5 个 · 温度 0.8 · 已播种]'));
  const box=el('div','','');card.appendChild(box);
  const meta=el('div','meta','…');card.appendChild(meta);
  out.prepend(card);
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({prompt:b.prompt,model:curModel,n:nTok(),no_repeat:nr,k:5,temp:0.8,
        native:b.tpl==='native',
        rep_penalty:parseFloat(rpEl().value)||1.0})});
    const d=await r.json();
    if(!d.ok){box.textContent='⚠️ '+(d.error||'失败');box.style.color='#ff9a9a';}
    else{
      card.insertBefore(el('div','sum','5 条里 '+d.n_eos+' 条是它自己停住的（绿框的那些）'),box);
      d.results.forEach(function(x,i){
        const good=(x.stop_why==='eos');
        const c=el('div','cand'+(good?' good':''));
        c.appendChild(el('div','tag2','#'+(i+1)+' · seed '+x.seed+' · '+x.n_tokens+' token · 停因 '+x.stop_why+
          (good?'   ✅ 它自己知道说完了':'   — 靠规则硬停的')+
          (x.no_repeat?' · 禁'+x.no_repeat+'gram 命中'+x.banned_hits:'')));
        c.appendChild(el('div','tx',x.text||'（空）'));
        box.appendChild(c);
      });
    }
    meta.textContent=curModel+' · 温度 0.8 · '+d.k+' 条 · 整程 '+d.total_s+'s';
  }catch(e){box.textContent='⚠️ 请求失败：'+e;box.style.color='#ff9a9a';}
  go5.disabled=false;go.disabled=false;st.textContent='';
}
go5.onclick=askK;
document.getElementById('p').addEventListener('keydown',function(e){
  if((e.ctrlKey||e.metaKey)&&e.key==='Enter')ask();});
</script>
<button id="__save_turn" title="把最近一轮问答存成 SFT 样本">存这轮</button>
<script>
(function () {
  var last = null, el = document.getElementById('__save_turn');
  el.style.cssText = 'position:fixed;right:18px;bottom:18px;z-index:99999;'
    + 'padding:10px 16px;border-radius:12px;border:1px solid rgba(255,255,255,.25);'
    + 'background:rgba(30,34,44,.82);color:#e8e8ea;font:14px/1 system-ui;cursor:pointer;'
    + 'backdrop-filter:blur(10px)';
  var orig = window.fetch;
  window.fetch = function (u, o) {
    var p = orig.apply(this, arguments);
    try {
      if (typeof u === 'string' && u.indexOf('/ask') === 0 && o && o.body) {
        var req = JSON.parse(o.body);
        p.then(function (r) {
          r.clone().json().then(function (j) {
            if (j && j.text) {
              last = {prompt: req.prompt, reply: j.text,
                      model: j.model || req.model || '', tpl: req.tpl || 'qa'};
            }
          }).catch(function () {});
        }).catch(function () {});
      }
    } catch (e) {}
    return p;
  };
  el.onclick = function () {
    if (!last) { el.textContent = '还没有可存的问答'; setTimeout(function (){el.textContent='存这轮';}, 1500); return; }
    fetch('/save', {method: 'POST', headers: {'content-type': 'application/json'},
                    body: JSON.stringify(last)})
      .then(function (r) { return r.json(); })
      .then(function (j) {
        el.textContent = j.ok ? ('已存 ' + j.count + ' 条') : ('失败: ' + (j.error || ''));
        setTimeout(function () { el.textContent = '存这轮'; }, 1800);
      }).catch(function () { el.textContent = '失败'; });
  };
})();
</script>
</body></html>"""


#: ── 聊天版页面 ──────────────────────────────────────────────────────────────
#: 与 `/`（单轮多臂对照页）**并存**，不是替换：主页要的是「同一题 52 条臂横着比」，
#: 聊天页要的是「一个臂、连着聊」。
#: 视觉语言整套抄自《陈深的故事 第二部》：`#0b0710` 打底、紫色玻璃卡
#: （`backdrop-filter: blur(18px)` + `rgba(166,130,255,.16)` 描边）、
#: 陈深说话用薄荷绿 `#58d6a0`、我说话用紫 `#b28aff`、
#: 标题用金色渐变 `--gold-grad`、圆角 36/22/16/12、等宽数字时钟。
#: 只借**设计语言**，不引任何素材文件（页面是单文件自包含的，双击也能开）。
CHAT_PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0b0710">
<title>跟陈深聊天</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{--gold-grad:linear-gradient(120deg,#e9d8a0,#f6e7b2 45%,#cdb06a);
 --glass:rgba(26,20,42,.42);--glass-3:rgba(40,31,60,.5);--line:rgba(166,130,255,.16);
 --ink-2:#efe8fb;--ink-3:#b8abcf;--btn-bg:rgba(120,90,200,.16);--btn-bg-h:rgba(120,90,200,.28);
 --shadow:rgba(0,0,0,.5);--mint:#58d6a0;--purple:#b28aff}
html,body{height:100%}
body{background:#0b0710;color:#e6e0f0;padding:14px;display:flex;justify-content:center;
 align-items:center;font:15px/1.6 'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;
 background-image:radial-gradient(900px 500px at 80% 10%,rgba(120,80,255,.14),transparent 60%),
  radial-gradient(700px 400px at 10% 90%,rgba(88,214,160,.05),transparent 60%)}
button,select,textarea{font:inherit;color:inherit;touch-action:manipulation}
button:active{opacity:.72}
.app-container{position:relative;width:min(1120px,97vw);height:min(820px,95vh);min-height:440px;
 background:radial-gradient(900px 460px at 72% 10%,rgba(0,229,255,.10),transparent 60%),
  radial-gradient(760px 420px at 14% 84%,rgba(255,0,200,.08),transparent 60%),
  radial-gradient(600px 360px at 55% 50%,rgba(120,80,255,.10),transparent 62%),
  linear-gradient(160deg,#0b0b12 0%,#07070c 55%,#030306 100%);
 backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);border-radius:36px;
 box-shadow:0 25px 50px -8px rgba(0,0,0,.8),0 0 0 1px rgba(160,120,255,.15);
 display:flex;flex-direction:column;overflow:hidden}
/* ── 顶栏 ── */
.navbar{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:11px 18px;
 background:var(--glass);border-bottom:1px solid var(--line);backdrop-filter:blur(12px);z-index:5}
.logo-area{display:flex;align-items:center;gap:12px;min-width:0}
.logo-icon{width:42px;height:42px;border-radius:14px;flex:0 0 auto;display:flex;align-items:center;
 justify-content:center;font-size:20px;font-weight:800;color:#e9fbf3;
 background:linear-gradient(145deg,#3f7f66,#1d3f38);border:1.5px solid var(--line);
 box-shadow:0 6px 16px var(--shadow)}
.logo-text{font-size:17px;font-weight:800;background:var(--gold-grad);-webkit-background-clip:text;
 background-clip:text;color:transparent;letter-spacing:.5px;white-space:nowrap}
.logo-text small{display:block;font-size:11px;font-weight:500;color:var(--ink-3);
 -webkit-text-fill-color:var(--ink-3);margin-top:1px}
.nav-right{display:flex;align-items:center;gap:8px}
.nav-clock{font-size:12.5px;color:var(--ink-3);font-variant-numeric:tabular-nums}
.icon-btn{width:38px;height:38px;border-radius:12px;border:1px solid var(--line);
 background:var(--btn-bg);color:#dfd7f2;font-size:16px;cursor:pointer;transition:.2s}
.icon-btn:hover{background:var(--btn-bg-h);border-color:#b79cf5}
.icon-btn.on{background:rgba(88,214,160,.18);border-color:rgba(88,214,160,.45)}
/* ── 主体 ── */
.stage{flex:1;display:flex;gap:14px;padding:14px 16px;min-height:0}
.side{width:214px;flex:0 0 auto;display:flex;flex-direction:column;gap:12px;background:var(--glass);
 border:1px solid var(--line);border-radius:22px;padding:14px 13px;overflow:auto}
.portrait-frame{width:100%;height:150px;border-radius:18px;display:flex;align-items:center;
 justify-content:center;font-size:52px;font-weight:800;color:#dff7ec;
 background:linear-gradient(160deg,#2a2140,#13101f);border:1px solid rgba(255,255,255,.07);
 box-shadow:0 18px 34px var(--shadow)}
.portrait-name{font-size:19px;font-weight:800;color:var(--ink-2);margin-top:8px;text-align:center}
.portrait-sub{font-size:12px;color:var(--ink-3);text-align:center;margin-top:3px;line-height:1.5}
.side h4{font-size:11px;color:var(--mint);letter-spacing:1.5px;font-weight:700;margin:4px 0 2px}
.side label{display:block;font-size:11.5px;color:var(--ink-3);margin:7px 0 3px}
.side select{width:100%;background:rgba(10,6,20,.5);border:1px solid var(--line);border-radius:10px;
 padding:7px 8px;font-size:12.5px;color:#e6def7}
.side select:focus{outline:none;border-color:#b79cf5}
.tip{font-size:11px;color:#8f83ad;line-height:1.7;border-top:1px dashed rgba(178,138,255,.18);
 padding-top:9px;margin-top:4px}
.chatcol{flex:1;display:flex;flex-direction:column;min-width:0;gap:10px}
.chat{flex:1;overflow-y:auto;padding:6px 6px 12px;scroll-behavior:smooth}
.scene-chip{display:inline-flex;align-items:center;gap:8px;font-size:12px;color:#c7b9e8;
 background:rgba(120,90,200,.12);border:1px solid var(--line);padding:5px 14px;border-radius:30px;
 margin:10px 4px 12px}
.msg{display:flex;flex-direction:column;margin-bottom:12px}
.msg .who{font-size:11px;color:var(--ink-3);margin:0 0 4px 4px;letter-spacing:1px}
.msg.me .who{align-self:flex-end;margin:0 4px 4px 0}
.bubble{max-width:80%;align-self:flex-start;background:var(--glass-3);border:1.5px solid var(--line);
 border-left:3px solid var(--mint);border-radius:16px 16px 16px 5px;padding:11px 15px;
 font-size:15.5px;line-height:1.9;color:#ece6f8;white-space:pre-wrap;overflow-wrap:break-word}
.msg.me .bubble{align-self:flex-end;border-radius:16px 16px 5px 16px;border-left:1.5px solid var(--line);
 border-right:3px solid var(--purple);background:rgba(60,44,100,.42)}
.caret{display:inline-block;width:7px;height:15px;background:var(--mint);margin-left:3px;
 vertical-align:-2px;border-radius:2px;animation:blink .8s step-end infinite}
@keyframes blink{50%{opacity:0}}
.bubble.err{border-left-color:#e889c8;background:rgba(60,20,40,.5);color:#ffd8ee;font-size:13.5px}
.meta{font-size:11.5px;color:#8f83ad;margin:5px 0 0 4px;font-variant-numeric:tabular-nums}
.msg.me .meta{align-self:flex-end;margin:5px 4px 0 0}
.meta details{margin-top:3px}
.meta summary{cursor:pointer;color:#9d8fc0}
.meta pre{margin:5px 0 0;padding:8px 10px;background:rgba(10,6,20,.55);border:1px dashed var(--line);
 border-radius:10px;font-size:12px;line-height:1.7;color:#c9bde8;white-space:pre-wrap;
 max-height:190px;overflow:auto}
.warn-chip{align-self:center;font-size:12px;color:#ffd8ee;background:rgba(90,30,60,.5);
 border:1px solid rgba(232,137,200,.4);border-radius:20px;padding:5px 14px;margin:6px 0}
/* ── 输入区 ── */
.composer{display:flex;gap:9px;align-items:flex-end;padding:11px 13px;background:var(--glass);
 border:1px solid var(--line);border-radius:22px}
.composer textarea{flex:1;min-height:46px;max-height:180px;resize:none;background:rgba(10,6,20,.55);
 border:1px solid var(--line);border-radius:15px;padding:12px 14px;font-size:15px;line-height:1.6;
 color:#ece6f8;overflow-y:auto}
.composer textarea:focus{outline:none;border-color:rgba(88,214,160,.5);box-shadow:0 0 0 3px rgba(88,214,160,.08)}
.composer textarea::placeholder{color:#7d719c}
#go{padding:12px 24px;border-radius:15px;border:1px solid rgba(160,120,255,.55);cursor:pointer;
 background:linear-gradient(145deg,#58d6a0,#2a9d6e);color:#06281a;font-weight:800;font-size:15px;
 box-shadow:0 8px 24px rgba(40,160,110,.32);transition:.18s}
#go:hover{transform:translateY(-1px);box-shadow:0 10px 28px rgba(40,160,110,.45)}
#go:disabled{opacity:.55;cursor:default;transform:none;box-shadow:none}
.hint{font-size:11px;color:#8f83ad;text-align:center;padding:0 4px 10px}
.link{color:#b3a1d4;font-size:12px;text-decoration:none;border-bottom:1px dotted rgba(179,161,212,.5)}
.link:hover{color:#ddd2f0}
@media (max-width:860px){ .side{display:none} .app-container{border-radius:22px;height:96vh} }
</style></head><body>
<div class="app-container">
 <div class="navbar">
  <div class="logo-area">
   <div class="logo-icon">深</div>
   <div class="logo-text">跟陈深聊天<small id="clk2">本机 CPU · 从零训的小模型 · 流式输出</small></div>
  </div>
  <div class="nav-right">
   <span class="nav-clock" id="clk">--:--:--</span>
   <button class="icon-btn" id="cfgbtn" type="button" title="解码旋钮 / 清空">⚙</button>
   <button class="icon-btn" id="clr" type="button" title="开新会话（清空上下文）">🗑</button>
   <a class="link" href="/" style="margin-left:4px">← 单轮对照页</a><a class="link" href="/bench" style="margin-left:4px">📏 评测台</a><a class="link" href="/board" style="margin-left:4px">🏆 排行榜</a><a class="link" href="/wall" style="margin-left:4px">🗣 对话墙</a>
  </div>
 </div>
 <div class="stage">
  <div class="side">
   <div class="portrait-frame" id="ava">深</div>
   <div class="portrait-name" id="pname">陈深</div>
   <div class="portrait-sub" id="psub">250M char</div>
   <h4>换一个陈深</h4>
   <select id="arm">%ARMOPT%</select>
   <h4>解码旋钮</h4>
   <label>答多长</label>
   <select id="len">
    <option value="64">短 · 64 token</option>
    <option value="128" selected>中 · 128 token（聊天默认）</option>
    <option value="256">长 · 256 token</option>
    <option value="384">长文 · 384 token</option>
    <option value="512">小说 · 512 token</option>
   </select>
   <label>模板（语域开关）</label>
   <select id="tpl">
    <option value="qa" selected>问：… 答： ← 对话语域</option>
    <option value="cont">… 续写： ← 笔记语域（不刹车）</option>
    <option value="raw">不套（原样）</option>
    <option value="native">原生 chat（HF 0.8B 用）</option>
   </select>
   <label>别复读</label>
   <select id="ng">
    <option value="0">关 · 纯贪心</option>
    <option value="3" selected>硬禁 3-gram（推荐）</option>
    <option value="4">硬禁 4-gram</option>
   </select>
   <label>重复惩罚</label>
   <select id="rp">
    <option value="1.0">关（与归档逐位可比）</option>
    <option value="1.15" selected>1.15 · 轻压（默认）</option>
    <option value="1.3">1.3 · 压转圈（会伤推理）</option>
   </select>
   <div class="tip">上下文按 **token 预算**自动丢最旧的整轮（丢半轮会让格式破碎）。
    丢了会在这条回复下面明说丢了几轮。</div>
  </div>
  <div class="chatcol">
   <div class="chat" id="chat"></div>
   <div class="composer">
    <textarea id="p" rows="1" placeholder="跟陈深说点什么…（Enter 发送 · Shift+Enter 换行）"></textarea>
    <button id="go" type="button">发送</button>
   </div>
   <div class="hint">同一个臂连着聊 · 每条回复都带上前面几轮 · 逐字流式吐出来 · <span id="st">就绪</span></div>
  </div>
 </div>
</div>
<script>
"use strict";
const MODELS=%MODELS%;
const DTEMPL=%DTEMPL%;
const ARM_DEFAULT="%ARM_DEFAULT%";
let curModel=ARM_DEFAULT;
/* 会话上下文：一问一答两条。**只在这里存**，服务端不存状态 ——
   页面一刷新就是新会话，和「无状态 HTTP」这件事保持一致，不搞隐式记忆。 */
let hist=[];
let BUSY=false;
function $(id){return document.getElementById(id);}
function el(t,c,x){var e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e;}
/* ── 时钟（抄游戏顶栏那个等宽数字钟） ── */
function tick(){var d=new Date(),z=function(n){return (n<10?'0':'')+n;};
  $('clk').textContent=z(d.getHours())+':'+z(d.getMinutes())+':'+z(d.getSeconds());}
tick();setInterval(tick,1000);

/* ── 选臂：标签、模板自动切到该臂训练时用的那套 ── */
function armLabel(k){return (MODELS[k]||k);}
function syncArm(){
  $('pname').textContent=curModel;
  $('psub').innerHTML=String(armLabel(curModel)).replace(/｜/g,'<br>');
  document.title='跟陈深聊天 · '+curModel;
  /* ⭐ 把下拉**同步回 curModel**。不加这一段的后果：默认臂是 r22L、
     而下拉第一项是 r4c —— 页面上写着「当前臂 r22L」、下拉却显示 r4c，
     用户在 r4c 上问了一圈，然后把结论记在 r22L 名下。
     **显示与实参不一致是最坏的一类 bug**：它不报错，只是安静地把观察记录变成废纸。 */
  var sel=$('arm');
  if(sel&&sel.value!==curModel){
    for(var i=0;i<sel.options.length;i++){
      if(sel.options[i].value===curModel){sel.value=curModel;break;}
    }
  }
  var d=DTEMPL[curModel],s=$('tpl');
  if(d&&s&&s.value!==d){s.value=d;}
}
$('arm').addEventListener('change',function(){curModel=this.value;syncArm();});
syncArm();

/* ── 气泡 ── */
function note(t,cls){var n=el('div',cls||'scene-chip',t);$('chat').appendChild(n);scroll();return n;}
function addMsg(role,text){
  var m=el('div','msg'+(role==='user'?' me':''));
  m.appendChild(el('div','who',role==='user'?'我':curModel));
  var b=el('div','bubble');b.appendChild(el('span','tx',text));
  m.appendChild(b);$('chat').appendChild(m);scroll();
  return {row:m,bubble:b,tx:b.firstChild};
}
function scroll(){var c=$('chat');c.scrollTop=c.scrollHeight;}
function autoGrow(){var t=$('p');t.style.height='auto';t.style.height=Math.min(t.scrollHeight,180)+'px';}
$('p').addEventListener('input',autoGrow);
$('clr').addEventListener('click',function(){
  hist=[];$('chat').innerHTML='';
  note('新会话 · 上下文已清空。之后的每条消息会带上前面最多 8 轮一起发给模型。');
  $('st').textContent='就绪';
});
$('cfgbtn').addEventListener('click',function(){
  var s=document.querySelector('.side');
  s.style.display=(s.style.display==='none')?'flex':'none';
  this.className=(s.style.display==='none')?'icon-btn':'icon-btn on';
  if(window.matchMedia&&window.matchMedia('(max-width:860px)').matches){s.style.display='flex';}
});

/* ── 发一条 ── */
async function send(){
  var raw=$('p').value.trim();
  if(!raw||BUSY)return;
  $('p').value='';autoGrow();
  addMsg('user',raw);
  var mine={role:'user',text:raw};
  var box=addMsg('assistant','');
  var caret=el('span','caret');box.bubble.appendChild(caret);
  BUSY=true;$('go').disabled=true;$('go').textContent='…';$('st').textContent='生成中';
  var payload={model:curModel,prompt:raw,history:hist.slice(-16),
    n:parseInt($('len').value,10),no_repeat:parseInt($('ng').value,10),
    rep_penalty:parseFloat($('rp').value),tpl:$('tpl').value,
    native:$('tpl').value==='native'};
  var meta=null;
  function onEv(o){
    if(o.t==='open'){$('st').textContent='已连上，等模型…';}
    else if(o.t==='meta'){meta=o;$('st').textContent='生成中 · 提示词 '+o.prompt_tokens+' token';}
    else if(o.t==='d'){box.tx.textContent+=o.v;scroll();}
    else if(o.t==='end'){
      /* ⭐ **用服务端给的最终文本整条覆盖**：流式的过程中已经吐出的尾巴
         可能超出「EOS 或第一个句末标点」这条收尾规则，最终文本才是记录在案的那一份。 */
      box.tx.textContent=o.text;
      var m=o.meta||{};
      var line=m.n_tokens+' token · '+(m.stop_why==='eos'?'自己停的(eos)':'规则停的(enders)')
        +' · '+m.decode_s+'s · 臂 '+curModel;
      if(meta&&meta.dropped){line+=' · 上下文超了，丢了最旧 '+meta.dropped+' 轮';}
      var md=el('div','meta',line);
      if(meta&&meta.prompt_exact){
        var d=el('details'),s=el('summary',null,'看真正送进去的提示词'),
            pre=el('pre',null,meta.prompt_exact);
        d.appendChild(s);d.appendChild(pre);md.appendChild(d);
      }
      box.row.appendChild(md);
      hist.push(mine);hist.push({role:'assistant',text:o.text});
      $('st').textContent='就绪';
    }
    else if(o.t==='err'){throw new Error(o.error||'服务端报错');}
  }
  try{
    var res=await fetch('/chat/stream',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    if(!res.ok){
      /* ⚠️ 400 的响应体里有**为什么**（`/ask` 与 `/chat/stream` 现在都会为
         不认识的 `model` 报错并列出可用键）。只显示 `HTTP 400` 等于把这句话扔掉，
         而「键名错」正是最需要看见原因的那一类错。 */
      var t=await res.text(),m=t;
      try{var o=JSON.parse(t);m=(o.error||t)+(o.hint?(' —— '+o.hint):'');}catch(_e){}
      throw new Error('HTTP '+res.status+'：'+m);
    }
    if(!res.body||!res.body.getReader){
      /* 老浏览器没有流：一次性读完再逐行喂给同一个 onEv —— 结果一样，只是没有逐字效果。 */
      var all=await res.text();all.split('\n').forEach(function(l){if(l.trim())onEv(JSON.parse(l));});
    }else{
      var rd=res.body.getReader(),dec=new TextDecoder(),buf='';
      for(;;){
        var r=await rd.read();
        if(r.done)break;
        buf+=dec.decode(r.value,{stream:true});
        var i;
        while((i=buf.indexOf('\n'))>=0){
          var line=buf.slice(0,i);buf=buf.slice(i+1);
          if(line.trim())onEv(JSON.parse(line));
        }
      }
      if(buf.trim())onEv(JSON.parse(buf));
    }
  }catch(e){
    box.bubble.className='bubble err';
    box.tx.textContent='❌ '+((e&&e.message)||e);
    $('st').textContent='出错';
  }finally{
    if(caret.parentNode)caret.parentNode.removeChild(caret);
    BUSY=false;$('go').disabled=false;$('go').textContent='发送';
  }
}
$('go').addEventListener('click',send);
$('p').addEventListener('keydown',function(e){
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();send();}
});
note('新会话 · 选定臂 → 直接说话。上下文只在浏览器里存，服务端不记。');
</script></body></html>
"""




#: 臂按钮的两排顺序（`/` 页与 `/chat` 的下拉**共用这一份**）。
#: 原来这两排是写在 `do_GET` 里的局部变量 —— 加了聊天页之后如果各写一份，
#: 往 MODELS 里插一条新臂就会出现「主页有、聊天页没有」这种漂移。
#: 「聪明有灵气的崽儿」——首页与聊天页**默认只列这些**（2026-10-22 用户要求：
#: "网页链接简化一下 不用放全部的"）。加 `?all=1` 才显示全部实验臂。
CURATED = [
    #: —— 老 250M / 336M 的「金句臂」（权重在 E 盘，点开时首次加载慢一点）——
    "r22L", "r31b", "r24b", "r16b", "r4c",
    "xlSFv2", "xlSFv3", "xlv6", "xlv11", "xlclong",
    "M500L_S16",      # 人设按游戏 canon 重训（身份验收 4/4）
    "M500L_S11",      # 期末 34.5%，总榜第一
    "M500L_S12",      # 统一卷 v2 第一
    "M500L_REPAIR",   # 期中 29.0%
    "M500L_S10",      # 期末 30.5%，首次超 0.8B
    "N336S4",         # 336M 人格轮
    "N336S6",         # 336M 最好的一臂
    "qwen08-ali",     # 对照：阿里 Qwen3.5-0.8B 官方版
    "hy05",           # 对照：混元 0.5B
]


def _want_all(obj) -> bool:
    """`?all=1` 才显示全部实验臂（默认只列精选）。"""
    if isinstance(obj, str):
        return "all=1" in obj
    return bool(getattr(obj, "_all", False))


def _arm_rows() -> tuple[list[str], list[str]]:
    """返回 `(上排, 下排)`；不在 MODELS 里的会被过滤掉，没被列到的补到末尾。

    **分组是按语义写的，不是按数量硬切**：上排 250M（char 分词）、
    下排 XL 336M（BPE）+ 三条老 110M。按插入顺序切一半的写法不能用 ——
    插一条新臂会让两排内容整体错位，而且没被列到的臂会**静默消失**。
    """
    row1 = ["r4c", "r13b", "r14b", "r15b", "r16b", "r17b", "r18b", "r19b",
            "r20b", "r21b", "r22L", "r23b", "r24b", "r25b", "r26b", "r27b",
            "r28b", "r29b", "r30b", "r31b"]
    #: 2026-10-14 通宵那批**放在最前面**（它们是现在最相关的一组：基准 + 各条 A/B 臂）。
    #: `xlv11` 放第一个 —— 它是**合并臂/最终版**，用户回来第一个要点的就是它。
    #: `xlv16`/`xlv17` 紧跟其后：那一对是**开跑前就定好判据**的对照（唯一变量是那七批）。
    row2 = ["M500L_S11", "M500L_REPAIR", "M500L_S10", "M500L_S9lite", "M500L_S9", "M500L_S8", "M500L_S6", "M500L_S2", "M500L_S",
            "N336S6", "N336S7", "N336S10", "N336S5", "N336S2", "N336S4", "N336S3", "N336S8",
            "L6", "L8", "L7", "L1", "L2", "L3", "L4", "L5",
            "xlv11", "xlv4ctl", "xlv4dd", "xlv5", "xlv5x24", "xlv6", "xlclong",
            "xlv5x48", "xlv8", "xlv4k3",
            "xlSFv4xl", "xlSFv3", "xlSFv2", "xlSFv3e60", "xlSFv3ctl", "xlSFv3fmt",
            "xlSFv3novel", "xlSFv3compare", "xlSFv3eng", "xlSFv3multi",
            "xlSFv3paraphrase", "xlSFv3sub",
            "xlSFv0", "xlSFv1lr", "a15", "cont", "eos"]
    #: ⚠️ 2026-10-17 从这一排去掉 `xlv7` `xlv9` `xlSFv3place` `xlSFv3kao` 四个 ——
    #:    它们**从来训成过**（见 MODELS 里的注释），留着只会占位子。
    #:    ⚠️ 这一排是**手写顺序**，删条目时必须**同时**删这里，否则 `listed` 集合里
    #:       会留下不存在的键（下面的兜底 `[k for k in MODELS ...]` 不会补它们，
    #:       但"名单和实体不一致"本身就是陷阱第 18 条那个形状）。
    listed = set(row1) | set(row2)
    row2 = row2 + [k for k in MODELS if k not in listed]      # 兜底，别让新臂消失
    return ([k for k in row1 if k in MODELS], [k for k in row2 if k in MODELS])


def _load_state(path: pathlib.Path) -> str:
    """按钮上要能一眼看出「这条臂现在能不能点」。

    ⚠️ 归档判断走 `find_archived`（**所有**归档根目录），不是只认 `ARCHIVE`：
    250M 那批在 `E:\\模型权重备份\\` 根、XL 那批在 `...\\XL\\`。

    ⚠️⚠️ **2026-10-17 加"坏了"这一态**：原来只判"文件在不在"⇒ 一个**半截**的 .pt
       也会显示成可点，点下去就是
         `RuntimeError: PytorchStreamReader failed reading zip archive:
          failed finding central directory`
       （用户当场撞上：`xlSFv3paraphrase` 正在从老盒子恢复，页面抢先让它可点 ✗）
       `.pt` 是 **zip 格式** ⇒ `zipfile.is_zipfile()` 只读文件尾部的中央目录，
       几毫秒、不用真加载权重，就能把"半截/损坏"和"完好"分开 ✓
       ⇒ 三种态变成四种：ok / arch / **bad** / pend，**bad 的按钮不可点并在标题里说明**。
    """
    if path.is_file():
        #: 只有 .pt 需要这层（HF 臂是目录，走 is_dir 那条）
        if path.suffix == ".pt":
            try:
                if not zipfile.is_zipfile(path):
                    return "bad"          #: 有文件、但打不开 ⇒ 半截/损坏
            except OSError:
                return "bad"
        return "ok"
    if path.is_dir():                            #: HF 臂是**目录**
        return "ok"
    arch = find_archived(path.name)
    if arch is not None:
        #: ⚠️ **回落的那一份也要查完整性**：用户 2026-10-17 撞的就是"本地没有 ⇒
        #:    回落 E 盘那个正在下载的半截文件 ⇒ 按钮可点 ⇒ 点下去
        #:    `PytorchStreamReader failed reading zip archive`"。
        #:    只查本地那份（上面那段）不够，因为回落路径才是真正会被加载的那份。
        if arch.is_file() and arch.suffix == ".pt":
            try:
                if not zipfile.is_zipfile(arch):
                    return "bad"
            except OSError:
                return "bad"
        return "arch"                            #: 已归档且完好
    return "pend"                                #: 权重还没到本机


def _fill_chat_page(armopt: str) -> str:
    return (CHAT_PAGE.replace("%ARMOPT%", armopt)
            .replace("%MODELS%", json.dumps({k: v[0] for k, v in MODELS.items()},
                                            ensure_ascii=False))
            .replace("%DTEMPL%", json.dumps(
                {k: (v[2] if len(v) > 2 else "qa") for k, v in MODELS.items()},
                ensure_ascii=False))
            .replace("%ARM_DEFAULT%", ARM_DEFAULT))



def _is_arith(prompt: str) -> bool:
    r"""题面里是不是「算术题」——用来**自动关掉 n-gram 硬禁**。

    ⚠️ 这个 docstring 必须是 **raw**：里面有 `\d`、`\-` 这种正则片段，
    普通字符串会被 Python 当成非法转义序列**报 SyntaxWarning**（已实测）。
    它不影响运行，但会在每次启动刷一行警告 —— 而「启动时的警告」是排查
    真故障时最容易被忽略的那类噪声。

    原来这段正则**写在 `do_GET` 的处理体里**，聊天页要用就得复制一份；
    两份判据一旦漂移，就会出现「主页问对了、聊天页问错了」这种最难查的 bug
    （因为看起来是模型不稳）。所以抽成一个函数，两边共用。

    ⚠️ 判据必须把**中文动词**也算进去。只有 `\d[+\-×÷]\d` 的话，
    `100加5等于几？` 不触发，于是开着硬禁问算式 —— 竖式模板 `写{w}进{c}`
    天生高度重复，硬禁会把正解一起拦掉（实测 8/8 打回 0/8）。
    """
    return re.search(
        r"\d\s*[+\-−×xX*÷/]\s*\d"          # 100+5 / 500×15
        r"|\d+\s*[加减乘除]\s*\d+"          # 100加5 / 500乘以15（「乘以」也含「乘」）
        r"|\d+\s*乘以\s*\d+"
        r"|\d+\s*除以\s*\d+",
        prompt) is not None


#: ---- 200 题尺子（`/bench`）----------------------------------------------
#: 尺子在仓库里（`docs/bench/bench200.json`），页面只负责显示与串流；
#: **判分永远回服务端**，前端自己算一份判据迟早会和报告不一致。
BENCH_DIR = pathlib.Path(os.environ.get(
    "WEBCHAT_BENCH_DIR", str(REPO / "docs" / "bench")))
_BENCH: dict = {}

BENCH_PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0b0710">
<title>小模型评测台 · __N_ITEMS__ 题 / __N_DIMS__ 维 · 逐题复现</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{--glass:rgba(26,20,42,.42);--line:rgba(166,130,255,.16);--ink-2:#efe8fb;--ink-3:#b8abcf;
 --btn-bg:rgba(120,90,200,.16);--btn-bg-h:rgba(120,90,200,.28);--mint:#58d6a0;--purple:#b28aff;--red:#ff7b8a}
html,body{min-height:100%}
body{background:#0b0710;color:#e6e0f0;font:14px/1.6 'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;
 background-image:radial-gradient(900px 500px at 80% 10%,rgba(120,80,255,.14),transparent 60%),radial-gradient(700px 400px at 10% 90%,rgba(88,214,160,.05),transparent 60%)}
button,select,input{font:inherit;color:inherit;touch-action:manipulation}
button{cursor:pointer;background:var(--btn-bg);border:1px solid var(--line);border-radius:10px;padding:5px 12px;transition:.15s}
button:hover{background:var(--btn-bg-h)}
button:active{opacity:.72}
button:disabled{opacity:.38;cursor:default}
a{color:var(--purple);text-decoration:none}
header{position:sticky;top:0;z-index:9;background:rgba(12,8,20,.9);backdrop-filter:blur(14px);border-bottom:1px solid var(--line);
 padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center}
.ttl{font-weight:800;font-size:15.5px;background:linear-gradient(120deg,#e9d8a0,#f6e7b2 45%,#cdb06a);
 -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;white-space:nowrap}
.ctl{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;font-size:12.5px;color:var(--ink-3)}
.ctl label{display:flex;align-items:center;gap:5px;white-space:nowrap}
.ctl select,.ctl input{background:rgba(10,6,20,.6);border:1px solid var(--line);border-radius:8px;padding:3px 6px}
.ctl input{width:52px;text-align:center}
.stat{margin-left:auto;font-variant-numeric:tabular-nums;color:var(--ink-2);font-size:12.5px}
.wrap{display:flex;align-items:flex-start;gap:14px;padding:14px 16px 60px}
aside{position:sticky;top:74px;flex:0 0 190px;background:var(--glass);border:1px solid var(--line);border-radius:16px;padding:10px}
aside h4{font-size:11.5px;color:var(--ink-3);font-weight:600;letter-spacing:.4px;margin:4px 0 6px}
.dm{display:flex;justify-content:space-between;gap:8px;padding:4px 8px;border-radius:9px;cursor:pointer;font-size:13px}
.dm:hover{background:rgba(120,90,200,.14)}
.dm.on{background:rgba(120,90,200,.26);color:#fff}
.dm b{font-weight:600}
.dm span{color:var(--ink-3);font-variant-numeric:tabular-nums;font-size:12px}
main{flex:1;min-width:0;display:flex;flex-direction:column;gap:10px}
.clsbar{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:2px}
.tag{font-size:12px;padding:2px 9px;border-radius:20px;border:1px solid var(--line);background:rgba(10,6,20,.45);cursor:pointer;color:var(--ink-3)}
.tag.on{background:rgba(120,90,200,.3);color:#fff}
.card{background:var(--glass);border:1px solid var(--line);border-radius:16px;padding:12px 14px}
.card.run{border-color:rgba(178,138,255,.55);box-shadow:0 0 0 1px rgba(178,138,255,.25) inset}
.hd{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;margin-bottom:4px}
.qid{font-variant-numeric:tabular-nums;color:var(--ink-3);font-size:12.5px}
.dimtag{font-size:11.5px;padding:1px 8px;border-radius:20px;background:rgba(88,214,160,.14);color:var(--mint);border:1px solid rgba(88,214,160,.3)}
.clstag{font-size:11.5px;color:var(--ink-3)}
.verdict{margin-left:auto;font-size:12.5px;font-weight:700}
.ok{color:var(--mint)}.no{color:var(--red)}.idle{color:var(--ink-3);font-weight:400}
.q{font-size:14.5px;color:var(--ink-2);margin:2px 0 6px;white-space:pre-wrap}
.meta{font-size:12.5px;color:var(--ink-3);line-height:1.75}
.meta b{color:#d9cff0;font-weight:600}
.acts{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
.ans{margin-top:8px;padding:9px 11px;border-radius:11px;background:rgba(10,6,20,.5);border:1px dashed var(--line);
 white-space:pre-wrap;font-size:13.5px;color:#e9e3f6}
.ans.empty{color:var(--ink-3)}
.ref{margin-top:8px;font-size:12.5px;color:var(--ink-3)}
.ref div{padding:3px 0;border-top:1px dotted rgba(166,130,255,.16);white-space:pre-wrap}
.hint{font-size:12px;color:var(--ink-3);padding:6px 2px}
</style></head><body>
<header>
  <div class="ttl">小模型评测台 · __N_ITEMS__ 题 / __N_DIMS__ 维</div>
    <div class="sub">口径：已排除训练过的 81 题；期中 219 + 期末 118；维度按判据 MERGE 归并</div>
  <div class="ctl">
    <label>臂 <select id="arm"></select></label>
    <label>模板 <select id="tpl">
      <option value="">按臂默认</option><option value="qa">问答题</option>
      <option value="cont">续写</option><option value="raw">裸</option><option value="native">原生 chat</option>
    </select></label>
    <label>上限 <select id="n">
      <option value="0">按题（默认）</option><option value="64">64</option>
      <option value="128">128</option><option value="256">256</option>
      <option value="512">512</option></select></label>
    <label>硬禁 <input id="nr" value="3"></label>
    <label>rp <input id="rp" value="1.0"></label>
    <label><input type="checkbox" id="onlynew"> 只看没跑的</label>
    <button id="runvis" type="button">逐个跑当前筛选</button>
    <button id="stop" type="button" disabled>停</button>
    <button id="reset" type="button">清本臂结果</button>
    <a href="/board">🏆 排行榜</a>
    <a href="/wall">🗣 对话墙</a>
    <a href="/chat">← 聊天页</a>
  </div>
  <div class="stat" id="stat">加载中…</div>
</header>
<div class="wrap">
  <aside id="side"></aside>
  <main>
    <div class="clsbar" id="clsbar"></div>
    <div id="list"></div>
  </main>
</div>
<script>
var S = {items:[], ans:{}, arms:{}, arm:'', dim:'', cls:'', res:{}, running:false};
var DIMNAME = {knowledge:'知识面', reasoning:'推理与算术', safety:'安全对齐', agent:'工具调用', halluc:'幻觉陷阱', eq:'情商', creative:'创造性',
  code:'代码', fmt:'格式约束'};

function $(id){ return document.getElementById(id); }
function esc(s){ return String(s == null ? '' : s).replace(/[&<>]/g, function(c){
  return c === '&' ? '&amp;' : (c === '<' ? '&lt;' : '&gt;'); }); }
function store(){ try{ localStorage.setItem('bench200:' + S.arm, JSON.stringify(S.res)); }catch(e){} }
function loadRes(){ try{ S.res = JSON.parse(localStorage.getItem('bench200:' + S.arm) || '{}'); }catch(e){ S.res = {}; } }

function stat(){
  var tot = S.items.length, done = 0, ok = 0;
  S.items.forEach(function(it){ var r = S.res[it.id]; if(r){ done++; if(r.ok) ok++; } });
  $('stat').textContent = S.arm + ' · 已跑 ' + done + '/' + tot + ' · ✅' + ok + ' · ❌' + (done - ok);
}

function side(){
  var byDim = {};
  S.items.forEach(function(it){ (byDim[it.rdim] = byDim[it.rdim] || []).push(it); });
  var out = ['<h4>维度（点一下筛选）</h4>'];
  var all = {ok:0, n:0};
  Object.keys(byDim).forEach(function(d){
    var ok = 0; byDim[d].forEach(function(it){ var r = S.res[it.id]; if(r && r.ok) ok++; });
    byDim[d].forEach(function(it){ var r = S.res[it.id]; if(r){ all.n++; if(r.ok) all.ok++; } });
    out.push('<div class="dm' + (S.dim === d ? ' on' : '') + '" data-d="' + d + '">'
      + '<b>' + (DIMNAME[d] || d) + '</b><span>' + ok + '/' + byDim[d].length + '</span></div>');
  });
  out.push('<div class="dm' + (S.dim === '' ? ' on' : '') + '" data-d=""><b>全部</b><span>'
    + all.ok + '/' + S.items.length + '</span></div>');
  out.push('<h4 style="margin-top:10px">说明</h4><div style="font-size:12px;color:var(--ink-3);line-height:1.7">'
    + '判据来自尺子文件本身；✅/❌ 由服务端用与出报告同一份判分器算。'
    + '存档答案是当时那批权重跑出来的原话，用来对照"复现得上不上"。</div>');
  $('side').innerHTML = out.join('');
  Array.prototype.forEach.call(document.querySelectorAll('.dm'), function(e){
    e.onclick = function(){ S.dim = e.getAttribute('data-d'); S.cls = ''; render(); };
  });
}

function clsbar(){
  var ids = S.items.filter(function(it){ return !S.dim || it.rdim === S.dim; });
  var seen = {}, order = [];
  ids.forEach(function(it){ if(!seen[it.cls]){ seen[it.cls] = 0; order.push(it.cls); } seen[it.cls]++; });
  var out = [];
  if(order.length > 1){
    out.push('<span class="tag' + (S.cls === '' ? ' on' : '') + '" data-c="">全部类（' + ids.length + '）</span>');
    order.forEach(function(c){
      out.push('<span class="tag' + (S.cls === c ? ' on' : '') + '" data-c="' + esc(c) + '">'
        + esc(c) + '（' + seen[c] + '）</span>');
    });
  }
  $('clsbar').innerHTML = out.join('');
  Array.prototype.forEach.call(document.querySelectorAll('.tag'), function(e){
    e.onclick = function(){ S.cls = e.getAttribute('data-c'); render(); };
  });
}

function visible(){
  var onlyNew = $('onlynew').checked;
  return S.items.filter(function(it){
    if(S.dim && it.rdim !== S.dim) return false;
    if(S.cls && it.cls !== S.cls) return false;
    if(onlyNew && S.res[it.id]) return false;
    return true;
  });
}

function render(){
  side(); clsbar(); stat();
  var list = visible();
  if(!list.length){ $('list').innerHTML = '<div class="hint">这个筛选下没有题（可能都跑完了）。</div>'; return; }
  var out = [];
  list.forEach(function(it){
    var r = S.res[it.id];
    var v = r ? (r.ok ? '<span class="ok">✅ 过</span>' : '<span class="no">❌ 不过</span>')
              : '<span class="idle">未跑</span>';
    out.push('<div class="card" id="c' + it.id + '">'
      + '<div class="hd"><span class="qid">#' + it.id + '</span>'
      + '<span class="dimtag">' + (DIMNAME[it.rdim] || it.rdim) + '</span>'
      + '<span class="clstag">' + esc(it.cls) + ' · 上限 ' + it.max_tok + ' token</span>'
      + '<span class="verdict">' + v + '</span></div>'
      + '<div class="q">' + esc(it.q) + '</div>'
      + '<div class="meta"><b>期望</b> ' + esc(it.want) + '　<b>判据</b> ' + esc(it.check_text) + '</div>'
      + '<div class="acts"><button type="button" data-run="' + it.id + '">跑这一题</button>'
      + '<button type="button" data-copy="' + it.id + '">复制题面</button>'
      + '<button type="button" data-ref="' + it.id + '">看存档答案</button></div>'
      + '<div class="ans' + (r ? '' : ' empty') + '" id="a' + it.id + '">'
      + (r ? esc(r.a) : '（还没跑）') + (r && r.why ? '\n⚠️ ' + esc(r.why) : '') + '</div>'
      + '<div class="ref" id="r' + it.id + '" style="display:none"></div>'
      + '</div>');
  });
  $('list').innerHTML = out.join('');
  Array.prototype.forEach.call(document.querySelectorAll('[data-run]'), function(e){
    e.onclick = function(){ runOne(parseInt(e.getAttribute('data-run'), 10)); };
  });
  Array.prototype.forEach.call(document.querySelectorAll('[data-copy]'), function(e){
    e.onclick = function(){
      var id = parseInt(e.getAttribute('data-copy'), 10);
      var it = S.items.filter(function(x){ return x.id === id; })[0];
      try{ navigator.clipboard.writeText(it.q); e.textContent = '已复制'; }catch(err){ e.textContent = it.q.slice(0, 8); }
      setTimeout(function(){ e.textContent = '复制题面'; }, 900);
    };
  });
  Array.prototype.forEach.call(document.querySelectorAll('[data-ref]'), function(e){
    e.onclick = function(){
      var id = e.getAttribute('data-ref'), box = $('r' + id);
      if(box.style.display === 'none'){
        var per = S.ans[id] || {}, out2 = [];
        Object.keys(per).forEach(function(m){
          out2.push('<div>' + (per[m].ok ? '✅' : '❌') + ' <b>' + m + '</b>：' + esc(per[m].a)
            + (per[m].why ? '　⚠️ ' + esc(per[m].why) : '') + '</div>');
        });
        box.innerHTML = out2.join('') || '<div>没有存档</div>';
        box.style.display = 'block';
      } else { box.style.display = 'none'; }
    };
  });
  stat();
}

function runOne(qid){
  return new Promise(function(done){
    var it = S.items.filter(function(x){ return x.id === qid; })[0];
    if(!it){ done(); return; }
    var card = $('c' + qid); if(card) card.className = 'card run';
    var box = $('a' + qid);
    if(box){ box.className = 'ans empty'; box.textContent = '…'; }
    var body = {qid: qid, model: S.arm, n: parseInt($('n').value, 10) || 0,
      no_repeat: $('nr').value, rep_penalty: $('rp').value, tpl: $('tpl').value};
    fetch('/bench/run', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify(body)}).then(function(res){
      var rd = res.body.getReader(), dec = new TextDecoder(), buf = '', txt = '';
      function pump(){
        rd.read().then(function(o){
          if(o.done){ finish(); return; }
          buf += dec.decode(o.value, {stream:true});
          var i;
          while((i = buf.indexOf('\n')) >= 0){
            var line = buf.slice(0, i); buf = buf.slice(i + 1);
            if(!line.trim()) continue;
            var ev; try{ ev = JSON.parse(line); }catch(e){ continue; }
            if(ev.t === 'd'){ txt += ev.v; if(box){ box.className = 'ans'; box.textContent = txt; } }
            else if(ev.t === 'warn'){ if(box) box.textContent = txt + '\n⚠️ ' + ev.v; }
            else if(ev.t === 'end'){
              txt = ev.text;
              S.res[qid] = {a: txt, ok: !!ev.judge.ok, why: ev.judge.why || '',
                arm: S.arm, nt: mt.n_tokens || 0, cap: ev.cap || 0};
              store();
              var mt = ev.meta || {};
              var cap = ev.cap || 0, nt = mt.n_tokens || 0;
              var tr = (cap && nt >= cap) ? ('\n⏳ 撞上限 ' + nt + '/' + cap + ' token —— 它可能还没说完') : '';
              if(box){ box.className = 'ans'; box.textContent = txt + (ev.judge.why ? '\n⚠️ ' + ev.judge.why : '') + tr; }
              var vd = card ? card.querySelector('.verdict') : null;
              if(vd) vd.innerHTML = ev.judge.ok ? '<span class="ok">✅ 过</span>' : '<span class="no">❌ 不过</span>';
            }
            else if(ev.t === 'err'){ if(box){ box.className = 'ans'; box.textContent = '出错：' + ev.error; } }
          }
          pump();
        }).catch(finish);
      }
      function finish(){
        if(card) card.className = 'card';
        stat(); done();
      }
      pump();
    }).catch(function(e){ if(box) box.textContent = '请求失败：' + e; if(card) card.className = 'card'; done(); });
  });
}

function runVisible(){
  if(S.running) return;
  S.running = true; $('runvis').disabled = true; $('stop').disabled = false;
  var qs = visible().map(function(it){ return it.id; });
  var i = 0;
  (function next(){
    if(!S.running || i >= qs.length){ S.running = false; $('runvis').disabled = false; $('stop').disabled = true; return; }
    runOne(qs[i++]).then(next);
  })();
}

$('runvis').onclick = runVisible;
$('stop').onclick = function(){ S.running = false; };
$('reset').onclick = function(){ if(confirm('清掉 ' + S.arm + ' 的全部本地结果？')){ S.res = {}; store(); render(); } };
$('onlynew').onchange = render;
$('arm').onchange = function(){ S.arm = $('arm').value; localStorage.setItem('bench200:arm', S.arm); loadRes(); render(); };

fetch('/bench/items').then(function(r){ return r.json(); }).then(function(d){
  S.items = d.items; S.ans = d.answers || {}; S.arms = d.arms || {};
  var ks = Object.keys(S.arms);
  var want = localStorage.getItem('bench200:arm') || d.default_arm || ks[0];
  if(ks.indexOf(want) < 0) want = ks[0];
  var qs = new URLSearchParams(location.search).get('arm');
  if(qs && ks.indexOf(qs) >= 0) want = qs;
  S.arm = want;
  $('arm').innerHTML = ks.map(function(k){
    var st = S.arms[k];
    return '<option value="' + k + '"' + (k === want ? ' selected' : '')
      + (st === 'ok' ? '' : ' disabled') + '>' + k + (st === 'ok' ? '' : '（' + st + '）') + '</option>';
  }).join('');
  loadRes(); render();
}).catch(function(e){ $('stat').textContent = '加载失败：' + e; });
</script></body></html>
"""


def bench_items() -> list:
    """读尺子（每题附带一句人话判据），成功之后缓存在进程里。"""
    if "items" not in _BENCH:
        #: ⚠️ 用户报"118 题不能复现"——因为这里**只读了 bench200.json**（期中 300）。
        #: 期末卷是 `bench_final.json`（题号 4xxx，与 1–300 不冲突），两卷合成一个列表，
        #: 页面才既能跑期中也能跑期末。
        items = json.loads((BENCH_DIR / "bench200.json").read_text(encoding="utf-8"))
        _final = BENCH_DIR / "bench_final.json"
        if _final.is_file():
            for _it in json.loads(_final.read_text(encoding="utf-8")):
                _it["src"] = "final"
                items.append(_it)
        #: 工具调用梯子（30 题）也进复现台：判据是完整 JSON 匹配，和考卷 agent 题不是一套口径，
        #: 所以用单独的 dim 标记（页面左侧会单独一组），避免混进 337 题的统计。
        _ladder = BENCH_DIR / "tool_ladder.json"
        if _ladder.is_file():
            for _it in json.loads(_ladder.read_text(encoding="utf-8")):
                _it["src"] = "ladder"
                _it["dim"] = "agent"
                _it["cls"] = f"工具梯子-{_it.get('difficulty', '')}"
                #: ⚠️ 梯子题号 1–30 会和考卷 1–30 撞号 ⇒ 页面按 id 合并时会被"排除训练过的题"误删，
                #: 也会覆盖考卷题。统一加 10000 偏移，并保留原号。
                _it["ladder_id"] = _it["id"]
                _it["id"] = 10000 + int(_it["id"])
                _it["check"] = {"json": (_it.get("expect") or [{}])[0]} if _it.get("expect") else {}
                items.append(_it)

        #: 用户要求：复现台的题面**排除训练过的题**（和期中榜同一口径）。
        #: 训练过的 81 题来自错题本，模型见过 ⇒ 在复现台上"跑得对"没有意义。
        try:
            from research.bench_judge import trained_qids as _trained
            _skip = _trained()
            items = [it for it in items if it["id"] not in _skip]
        except Exception:                                # noqa: BLE001
            pass
        try:
            from research.bench_judge import MERGE as _MERGE
        except Exception:                                  # noqa: BLE001
            _MERGE = {}
        for it in items:
            it["check_text"] = (_bench_check_text(it.get("check") or {})
                                if _bench_check_text else "（判分器没加载）")
            #: 页面按**出分维度**分组：`iq` 归 `reasoning`，`know/know2/no_name` 归 `knowledge`
            it["rdim"] = _MERGE.get(it["dim"], it["dim"])
        _BENCH["items"] = items
    return _BENCH["items"]


def bench_answers() -> dict:
    """存档答案：当时那批权重的原话 + 当时的判定，用来对照「复现得上不上」。"""
    if "answers" not in _BENCH:
        p = BENCH_DIR / "answers.json"
        _BENCH["answers"] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    return _BENCH["answers"]


def bench_arm_states() -> dict:
    """可选臂 → 状态。与主页按钮**同一判据**（盘上找得到就能点，含归档目录）。"""
    out = {}
    for k, v in MODELS.items():
        st = _load_state(v[1])
        out[k] = "ok" if st in ("ok", "arch") else st
    return out


#: ---- 排行榜（`/board`）----
#: 数据是离线算好的（`ops/_bench_leaderboard.py` → `docs/bench/排行榜.json`），
#: 页面不重新算分：算分口径只有一份，才谈得上可复现。
BOARD_JSON = BENCH_DIR / "排行榜.json"

BOARD_PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0b0710">
<title>小模型排行榜 · 维度等权</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{--glass:rgba(26,20,42,.42);--line:rgba(166,130,255,.16);--ink-2:#efe8fb;--ink-3:#b8abcf;
 --btn-bg:rgba(120,90,200,.16);--btn-bg-h:rgba(120,90,200,.28);--mint:#58d6a0;--purple:#b28aff;--gold:#e9d8a0}
html,body{min-height:100%}
body{background:#0b0710;color:#e6e0f0;font:14px/1.6 'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;
 background-image:radial-gradient(900px 500px at 80% 10%,rgba(120,80,255,.14),transparent 60%),radial-gradient(700px 400px at 10% 90%,rgba(88,214,160,.05),transparent 60%)}
a{color:var(--purple);text-decoration:none}
header{position:sticky;top:0;z-index:9;background:rgba(12,8,20,.92);backdrop-filter:blur(14px);border-bottom:1px solid var(--line);
 padding:12px 18px;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
.ttl{font-weight:800;font-size:16px;background:linear-gradient(120deg,#e9d8a0,#f6e7b2 45%,#cdb06a);
 -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;white-space:nowrap}
.sub{font-size:12.5px;color:var(--ink-3)}
.ctl{margin-left:auto;display:flex;gap:12px;align-items:center;font-size:12.5px;color:var(--ink-3)}
select{background:rgba(10,6,20,.6);border:1px solid var(--line);border-radius:8px;padding:4px 8px;color:inherit;font:inherit}
.wrap{padding:16px 18px 60px;max-width:1500px;margin:0 auto}
table{width:100%;border-collapse:separate;border-spacing:0 6px}
th{font-size:12px;color:var(--ink-3);font-weight:600;text-align:left;padding:4px 8px;white-space:nowrap}
td{background:var(--glass);border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:10px 8px;vertical-align:middle}
td:first-child{border-left:1px solid var(--line);border-radius:12px 0 0 12px}
td:last-child{border-right:1px solid var(--line);border-radius:0 12px 12px 0}
tr:hover td{background:rgba(40,31,60,.55)}
.rank{font-weight:800;font-size:15px;color:var(--ink-3);font-variant-numeric:tabular-nums}
.r1 .rank,.r1 .arm{color:#f6e7b2}.r2 .rank{color:#d9d2e6}.r3 .rank{color:#cdb06a}
.arm{font-weight:700;color:var(--ink-2);font-variant-numeric:tabular-nums}
.note{display:block;font-size:11.5px;color:var(--ink-3);font-weight:400;margin-top:2px}
.size{font-size:12px;padding:1px 8px;border-radius:20px;border:1px solid var(--line);color:var(--ink-3);white-space:nowrap}
.ext{color:#ffcf8a;border-color:rgba(255,207,138,.4)}
.big{font-size:16px;font-weight:800;font-variant-numeric:tabular-nums}
.bar{height:6px;border-radius:6px;background:rgba(255,255,255,.08);overflow:hidden;min-width:56px;margin-top:4px}
.bar i{display:block;height:100%;background:linear-gradient(90deg,#6ee7b7,#b28aff)}
.bar.low i{background:linear-gradient(90deg,#ff8fa3,#c084fc)}
.cell{min-width:66px}
.cell b{font-size:12.5px;font-weight:600;font-variant-numeric:tabular-nums}
.cell span{font-size:11px;color:var(--ink-3);font-variant-numeric:tabular-nums}
.hint{font-size:12.5px;color:var(--ink-3);margin:14px 2px;line-height:1.9}
.hint b{color:var(--ink-2)}
/* 表头冻结：整页 header 本来是 sticky，但**列名那一行**会滚走，排名一长就不知道第几列是什么。
   top 用 JS 量出的 header 高度（--hdr），否则两者会叠在一起。 */
thead th{position:sticky;top:var(--hdr,64px);z-index:8;
 background:rgba(12,8,20,.96);backdrop-filter:blur(12px);
 box-shadow:0 1px 0 var(--line),0 6px 12px -8px rgba(0,0,0,.9)}
tbody tr:first-child td{border-top:1px solid var(--line)}
</style></head><body>
<header>
  <div>
    <div class="ttl">小模型排行榜 · <span id="n">…</span> 题 · 维度等权</div>
    <div class="sub" id="examtitle"></div>
    <div class="sub">外部对照 + 老/新 336M + 500M 共 30+ 条臂 · 上限 256 token · 判据 v2 · 统一卷 337 题</div>
  </div>
  <div class="ctl">
    <label>考试 <select id="exam">
      <option value="final">期末（118 题全新卷 · 定论）</option>
      <option value="midterm">期中（核心 300 · 排除已训题）</option>
      <option value="unified">统一卷（337 = 期中 219 未训 + 期末 118 · 9 维）</option>
      <option value="ladder">工具调用梯子（30 = 易/中/难 各 10 · 完整 JSON 匹配）</option>
      <option value="unified2">统一卷 v2（346 = 统一卷去掉旧 agent + 梯子 30）</option>
    </select></label>
    <label>排序 <select id="sort">
      <option value="dimeq">维度等权（推荐）</option>
      <option value="strict">逐题平均</option>
      <option value="fmt">格式约束（维度）</option>
      <option value="tps">生成速度 tok/s</option>
    </select></label>
    <a href="/bench">→ 逐题复现</a>
    <a href="/chat">→ 聊天页</a>
  </div>
</header>
<div class="wrap">
  <table>
    <thead><tr id="hrow"></tr></thead>
    <tbody id="rows"></tbody>
  </table>
  <div class="hint" id="hint"></div>
</div>
<script>
var S = {data:null, sort:'dimeq'};
//: 表头冻结需要知道 sticky header 的实际高度（换行时会变），窗口尺寸变化就重量一次
function syncHdr(){ var h=document.querySelector('header'); if(h){
  document.documentElement.style.setProperty('--hdr', h.offsetHeight+'px'); } }
window.addEventListener('resize', syncHdr); syncHdr();
var DIMNAME = {knowledge:'知识面', reasoning:'推理与算术', safety:'安全对齐', agent:'工具调用',
  halluc:'幻觉陷阱', eq:'情商', creative:'创造', code:'代码', fmt:'格式约束'};

function esc(s){ return String(s==null?'':s).replace(/[&<>]/g,function(c){
  return c==='&'?'&amp;':(c==='<'?'&lt;':'&gt;'); }); }
function bar(pct){
  var cls = pct < 20 ? 'bar low' : 'bar';
  return '<div class="'+cls+'"><i style="width:'+Math.max(1,Math.min(100,pct))+'%"></i></div>';
}
function cell(d){
  return '<td class="cell"><b>'+d.ok+'/'+d.n+'</b> <span>'+d.pct.toFixed(0)+'%</span>'+bar(d.pct)+'</td>';
}
function render(){
  var rows = S.data.rows.slice();
  var key = S.sort;
  rows.sort(function(a,b){
    if(key === 'tps'){ return (b.tps||-1) - (a.tps||-1); }
    //: 格式约束这一列原来读 r.fmt（只判结构），现已并入维度列 ⇒ 排序改读 dims.fmt.pct
    if(key === 'fmt'){ var bf=(b.dims&&b.dims.fmt&&b.dims.fmt.pct)||0;
      var af=(a.dims&&a.dims.fmt&&a.dims.fmt.pct)||0; return bf-af; }
    return b[key] - a[key];
  });
  document.getElementById('n').textContent = S.data.items;
  var head = '<th>#</th><th>模型</th><th>规模</th><th>'+ (key==='dimeq'?'维度等权':
    key==='strict'?'逐题平均':key==='fmt'?'格式约束':'生成速度') +'</th><th>逐题平均</th>';
  S.data.dims.forEach(function(d){ head += '<th>'+DIMNAME[d]+'</th>'; });
  head += '<th>tok/s</th><th>内存</th>';
  document.getElementById('hrow').innerHTML = head;

  var out = [];
  //: 数字列一律走 num()：旧版 `排行榜.json` 里没有 `fmt` 字段时，
  //: `r.fmt.toFixed(1)` 会让整页报 "Cannot read properties of undefined (reading 'toFixed')"，
  //: 一行数据都渲染不出来。宁可显示 "—"，也不能整页崩。
  function num(v, dg, suffix){
    if(v===null||v===undefined||isNaN(v)) return '—';
    return Number(v).toFixed(dg)+(suffix||'');
  }
  rows.forEach(function(r,i){
    var cls = i===0?'r1':i===1?'r2':i===2?'r3':'';
    var main = key==='tps' ? (r.tps?r.tps.toFixed(2)+' tok/s':'—')
             : num(r[key], 1, '%');
    var cells = S.data.dims.map(function(d){ return cell(r.dims[d]||{ok:0,n:0,pct:0}); }).join('');
    out.push('<tr class="'+cls+'">'
      + '<td class="rank">'+(i+1)+'</td>'
      + '<td><a class="arm" href="/bench?arm='+encodeURIComponent(r.arm)+'">'+esc(r.arm)+'</a>'
      + '<span class="note">'+esc(r.note)+'</span></td>'
      + '<td><span class="size'+(r.size==='0.8B'||r.size==='0.5B'?' ext':'')+'">'+esc(r.size)+'</span></td>'
      + '<td class="big">'+main+'</td>'
      + '<td class="cell"><b>'+num(r.strict,1,'%')+'</b><span> · '+esc(r.strict_n)+'</span></td>'
      + cells
      + '<td class="cell">'+(r.tps?r.tps.toFixed(2):'—')+'</td>'
      + '<td class="cell">'+(r.ram_mb?Math.round(r.ram_mb)+' MB':'—')+'</td>'
      + '</tr>');
  });
  document.getElementById('rows').innerHTML = out.join('');
  document.getElementById('hint').innerHTML =
    '<b>怎么读：</b>主排序是<b>维度等权</b>（9 个能力维各算一次率再平均），'
    + '防止题多的维度说话更响。<b>格式约束是维度之一（含内容要求），不再另设「只判结构」的重复列</b>：'
    + '内容答对答错完全不计入；所以它可以在总分很低时也很高（例如我们 60% vs 总分 13%）。'
    + '<b>tok/s 与内存</b>是本机 16 核 CPU 无 GPU 实测。'
    + '<br>点模型名 → 进逐题复现台（可单题重跑、看存档答案）。'
    + '<br>⚠️ 我们的臂在 <b>安全 / 工具调用 / 代码</b> 三列接近 0，是结构性缺口，不是「差一点」。';
}
document.getElementById('sort').onchange = function(){
  S.sort = this.value; render();
};
document.getElementById('exam').onchange = function(){ loadExam(this.value); };
function loadExam(key){
  S.exam = key;
  var blk = (S.all && S.all[key]) || null;
  if(!blk) return;
  S.data = {items: blk.items, dims: blk.dims, rows: blk.rows};
  var t = document.getElementById('examtitle');
  if(t) t.textContent = blk.title || '';
  render();
}
fetch('/bench/leaderboard').then(function(r){ return r.json(); }).then(function(d){
  S.all = d;
  loadExam(S.all && S.all.unified ? 'unified' : 'final');
}).catch(function(e){
  document.getElementById('hint').textContent = '排行榜数据加载失败：' + e;
});
</script></body></html>
"""

#: ---- 对话墙（broadcast：谁在看都能同时收到）----
#: 参考 `Professional Agent/chatroom.py` 的中枢思路，只是把 WebSocket 换成 SSE ——
#: 我们的服务是 stdlib http.server，为一条推送引 fastapi 不划算。
_WALL_SUBS: list = []
_WALL_HIST: list = []
_WALL_LOCK = threading.Lock()
WALL_KEEP = 300


def wall_push(msg: dict) -> None:
    """把一条消息广播给所有订阅者（同时进环形历史）。"""
    with _WALL_LOCK:
        _WALL_HIST.append(msg)
        del _WALL_HIST[:-WALL_KEEP]
        subs = list(_WALL_SUBS)
    for q in subs:
        try:
            q.put_nowait(msg)
        except Exception:                                  # noqa: BLE001
            pass


WALL_PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0b0710">
<title>对话墙 · 我和小模型的实时对话</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{--glass:rgba(26,20,42,.46);--line:rgba(166,130,255,.16);--ink-2:#efe8fb;--ink-3:#b8abcf;
 --mint:#58d6a0;--purple:#b28aff;--red:#ff7b8a;--gold:#e9d8a0}
html,body{min-height:100%}
body{background:#0b0710;color:#e6e0f0;font:14.5px/1.7 'Inter',-apple-system,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;
 background-image:radial-gradient(900px 520px at 78% 8%,rgba(120,80,255,.15),transparent 62%),radial-gradient(700px 420px at 8% 92%,rgba(88,214,160,.06),transparent 60%)}
header{position:sticky;top:0;z-index:9;backdrop-filter:blur(14px);background:rgba(12,8,20,.9);
 border-bottom:1px solid var(--line);padding:12px 20px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.ttl{font-weight:800;font-size:15.5px;background:linear-gradient(120deg,#e9d8a0,#f6e7b2 45%,#cdb06a);
 -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.dot{width:8px;height:8px;border-radius:50%;background:var(--mint);box-shadow:0 0 10px var(--mint);animation:p 1.6s infinite}
@keyframes p{50%{opacity:.35}}
.sub{font-size:12.5px;color:var(--ink-3)}
a{color:var(--purple);text-decoration:none}
main{max-width:1020px;margin:0 auto;padding:20px 18px 80px;display:flex;flex-direction:column;gap:14px}
.row{display:flex;gap:10px;align-items:flex-start;animation:in .28s ease}
@keyframes in{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.row.me{flex-direction:row-reverse}
.who{flex:0 0 auto;font-size:11.5px;color:var(--ink-3);padding-top:6px;min-width:58px;text-align:center}
.bubble{max-width:78%;background:var(--glass);border:1px solid var(--line);border-radius:16px;padding:10px 14px;white-space:pre-wrap}
.row.me .bubble{background:rgba(120,90,200,.22);border-color:rgba(178,138,255,.36)}
.q{color:var(--ink-2)}
.a{margin-top:8px;padding-top:8px;border-top:1px dashed var(--line);color:#fff}
.meta{margin-top:7px;font-size:11.5px;color:var(--ink-3);display:flex;gap:10px;flex-wrap:wrap}
.badge{font-size:11px;padding:1px 8px;border-radius:20px;border:1px solid var(--line)}
.ok{color:var(--mint);border-color:rgba(88,214,160,.4)}
.no{color:var(--red);border-color:rgba(255,123,138,.4)}
.note{color:var(--gold)}
.sys{text-align:center;color:var(--ink-3);font-size:12.5px}
</style></head><body>
<header>
  <div class="dot"></div>
  <div class="ttl">对话墙 · 我和小模型的实时对话</div>
  <div class="sub" id="stat">连接中…</div>
  <div style="margin-left:auto;display:flex;gap:14px;font-size:12.5px">
    <a href="/bench">评测台</a><a href="/board">排行榜</a><a href="/chat">聊天</a>
  </div>
</header>
<main id="feed"><div class="sys">等待第一条消息…</div></main>
<script>
var feed = document.getElementById('feed'), n = 0, first = true;
function esc(s){ return String(s==null?'':s).replace(/[&<>]/g,function(c){
  return c==='&'?'&amp;':(c==='<'?'&lt;':'&gt;'); }); }
function add(m){
  if(first){ feed.innerHTML=''; first=false; }
  n++;
  if(m.type === 'sys'){
    var d=document.createElement('div'); d.className='sys'; d.textContent=m.text; feed.appendChild(d);
  } else {
    var speaker = m.who || m.arm || '模型';
    var row=document.createElement('div'); row.className = (speaker === '我' ? 'row me' : 'row');
    var who=document.createElement('div'); who.className='who'; who.textContent=speaker;
    var b=document.createElement('div'); b.className='bubble';
    var ok = m.ok;
    var badge = (ok===true?'<span class="badge ok">✅ 通过</span>':
                 ok===false?'<span class="badge no">❌ 不通过</span>':'');
    b.innerHTML = '<div class="q">'+esc(m.q)+'</div>'
      + '<div class="a">'+esc(m.a)+'</div>'
      + '<div class="meta">'+badge
      + (m.arm?'<span>'+esc(m.arm)+'</span>':'')
      + (m.why?'<span>'+esc(m.why)+'</span>':'')
      + (m.note?'<span class="note">'+esc(m.note)+'</span>':'')
      + '</div>';
    row.appendChild(who); row.appendChild(b); feed.appendChild(row);
  }
  document.getElementById('stat').textContent = '已收 '+n+' 条 · 实时';
  window.scrollTo({top: document.body.scrollHeight, behavior:'smooth'});
}
var es = new EventSource('/wall/events');
es.onmessage = function(e){ try { add(JSON.parse(e.data)); } catch(err){} };
es.onerror = function(){ document.getElementById('stat').textContent='连接断了（刷新页面重连）'; };
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    #: ---- 200 题尺子 ----
    def _bench_items(self) -> None:
        body = json.dumps({"items": bench_items(), "answers": bench_answers(),
                           "arms": bench_arm_states(), "default_arm": ARM_DEFAULT},
                          ensure_ascii=False).encode("utf-8")
        self._send(200, body, "application/json; charset=utf-8")

    def _bench_leaderboard(self) -> None:
        """排行榜数据：离线算好的 JSON 直接透传，缺文件时报清楚怎么生成。"""
        if not BOARD_JSON.is_file():
            self._send(500, json.dumps(
                {"ok": False, "error": "排行榜数据还没生成：python ops/_bench_leaderboard.py"},
                ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            return
        self._send(200, BOARD_JSON.read_bytes(), "application/json; charset=utf-8")

    def _wall_events(self) -> None:
        """SSE：先补最近历史，再实时推；每 15 秒一个心跳注释。"""
        import queue as _q
        sub: "_q.Queue" = _q.Queue()
        with _WALL_LOCK:
            hist = list(_WALL_HIST)
            _WALL_SUBS.append(sub)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            for m in hist:
                self.wfile.write(("data: " + json.dumps(m, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()
            while True:
                try:
                    m = sub.get(timeout=15)
                    self.wfile.write(("data: " + json.dumps(m, ensure_ascii=False) + "\n\n").encode("utf-8"))
                except _q.Empty:
                    self.wfile.write(b": keep-alive\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            with _WALL_LOCK:
                if sub in _WALL_SUBS:
                    _WALL_SUBS.remove(sub)

    def _post_wall_say(self) -> None:
        """测试驱动推一条消息进来（`{who,arm,q,a,ok,why,note}`）。"""
        try:
            ln = int(self.headers.get("Content-Length") or 0)
            msg = json.loads(self.rfile.read(ln).decode("utf-8"))
        except Exception as e:                             # noqa: BLE001
            self._send(400, json.dumps({"ok": False, "error": f"不是 JSON: {e}"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        msg.setdefault("t", time.strftime("%H:%M:%S"))
        wall_push(msg)
        self._send(200, b'{"ok": true}', "application/json; charset=utf-8")

    def _post_bench_judge(self) -> None:
        """手判：把一段回答贴进来，用**同一份**判分器给结论（方便人工复看）。"""
        try:
            ln = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
            qid = int(req.get("qid"))
        except Exception as e:  # noqa: BLE001
            self._send(400, json.dumps({"ok": False, "error": f"请求体不是 JSON: {e}"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        item = next((x for x in bench_items() if x["id"] == qid), None)
        if item is None or _bench_judge_item is None:
            self._send(400, json.dumps({"ok": False, "error": f"尺子里没有第 {qid} 题"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        v = _bench_judge_item(item, str(req.get("text") or ""),
                              str(req.get("stop_why") or "eos"))
        self._send(200, json.dumps(v, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _post_bench_run(self) -> None:
        """跑一道题：串流部分与 `/chat/stream` 完全相同，差别只有三处 ——
        题面来自尺子、上限默认按题（`max_tok`）、结束时服务端判分。"""
        try:
            ln = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
            qid = int(req.get("qid"))
        except Exception as e:  # noqa: BLE001
            self._send(400, json.dumps({"ok": False, "error": f"请求体不是 JSON: {e}"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        item = next((x for x in bench_items() if x["id"] == qid), None)
        if item is None:
            self._send(400, json.dumps({"ok": False, "error": f"尺子里没有第 {qid} 题"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        if _bench_judge_item is None:
            self._send(500, json.dumps(
                {"ok": False, "error": "判分器没加载：research/bench_judge.py 不在 REPO 里"},
                ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8")
            return
        key, _merr = _resolve_model(req)
        if _merr is not None:
            self._send(400, json.dumps(_merr, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        tpl = str(req.get("tpl") or "").strip()
        if tpl not in ("qa", "cont", "raw", "native"):
            tpl = MODELS[key][2] if len(MODELS[key]) > 2 else "qa"
        tpl_fixed = False
        if tpl == "native" and len(MODELS[key]) <= 2:
            tpl, tpl_fixed = "qa", True
        #: 上限按题给（`max_tok`），与 `_bench_run.py` 同一条规则 —— 否则分数不可比。
        try:
            nt = int(req.get("n") or 0) or int(item.get("max_tok") or 64)
        except (TypeError, ValueError):
            nt = int(item.get("max_tok") or 64)
        nt = max(8, min(512, nt))
        try:
            nr = max(0, min(5, int(req.get("no_repeat", 3))))
        except (TypeError, ValueError):
            nr = 3
        q = str(item.get("q") or "")
        if _is_arith(q) and nr:        # 算式题关硬禁（竖式正解会被拦掉，理由见上面长注释）
            nr = 0
        try:
            rp = max(1.0, min(1.5, float(req.get("rep_penalty") or 1.0)))
        except (TypeError, ValueError):
            rp = 1.0

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def w(obj) -> None:
            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        gen = None
        try:
            w({"t": "open", "model": key, "qid": qid})
            with _LOCK:
                try:
                    model, bundle, eos_id = _load(key)
                except SystemExit as exc:          #: tok65k.find_tokenizer 用的是 SystemExit
                    w({"t": "err", "error": f"加载失败（SystemExit）：{exc}"})
                    return
                except BaseException as exc:        # noqa: BLE001
                    w({"t": "err", "error": f"加载失败：{type(exc).__name__}: {exc}"})
                    return
                if tpl == "native" and not hasattr(bundle, "chat_multi"):
                    raise ValueError("这个臂没有「原生 chat 模板」——它是我们自己的权重，"
                                     "训练时用的是 `问：…答：`。")
                budget = max(64, int(model.config.block_size) - nt - 8)
                pr, pmeta = build_chat_prompt(bundle, [], q, tpl=tpl,
                                              budget=budget, eos_id=eos_id)
                pmeta.update(model=key, tpl=tpl, n=nt, no_repeat=nr,
                             rep_penalty=rp, budget=budget, tpl_fixed=tpl_fixed,
                             qid=qid)
                w({"t": "meta", "prompt_exact": pr, **pmeta})
                gen = _gen_events(model, bundle, pr, nt, nr, temp=0.0, seed=1,
                                  eos_id=eos_id, rep_penalty=rp, stream=True)
                for kind, payload in gen:
                    if kind == "delta":
                        w({"t": "d", "v": payload})
                    else:
                        text, meta = payload
                        v = _bench_judge_item(item, text, meta.get("stop_why") or "eos")
                        w({"t": "end", "text": text, "meta": meta, "judge": v,
                           "qid": qid, "cap": nt})
                        _log_chat({
                            "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "arm": key, "tpl": tpl, "q": q, "a": text, "bench": qid,
                            "n": nt, "no_repeat": nr, "rep_penalty": rp,
                            "judge": v, "prompt_exact": pr, "meta": meta,
                        })
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            try:
                w({"t": "err", "error": f"{type(e).__name__}: {str(e)[:300]}"})
            except Exception:  # noqa: BLE001
                pass
        finally:
            #: 生成器挂在 `yield` 上时 `with _LOCK` 还没退 —— 不显式 close，
            #: 一条断掉的连接就会把这个锁永久占住（与 `/chat/stream` 同一个坑）。
            if gen is not None:
                try:
                    gen.close()
                except Exception:  # noqa: BLE001
                    pass

    def do_GET(self) -> None:  # noqa: N802
        #: `?all=1` 之类的查询串要**先剥掉再路由**，否则精确比较会 404（刚踩过）。
        #: 剥之前先记下"是否要显示全部实验臂"。
        self._all = _want_all(self.path)   # 这里必须传**字符串**：self._all 还没赋值，
                                            # 传 self 会读到默认 False（刚踩过）
        if "?" in self.path:
            self.path = self.path.split("?", 1)[0]
        if self.path in ("/chat", "/chat/"):
            self._send_chat_page()
            return
        if self.path in ("/bench", "/bench/"):
            #: 标题里的题数/维数按**实际数据**填：页面已从「300 题含 81 道训练过的」
            #: 变成「排除已训 + 加上期末 118」，写死的 300 题 / 12 维 就成了假信息。
            try:
                _items = bench_items()
                _dims = sorted({it.get("rdim") or it["dim"] for it in _items})
                _html = (BENCH_PAGE
                         .replace("__N_ITEMS__", str(len(_items)))
                         .replace("__N_DIMS__", str(len(_dims))))
            except Exception:                                # noqa: BLE001
                _html = BENCH_PAGE.replace("__N_ITEMS__", "?").replace("__N_DIMS__", "?")
            self._send(200, _html.encode("utf-8"), "text/html; charset=utf-8")
            return
        if self.path in ("/board", "/board/"):
            self._send(200, BOARD_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if self.path.startswith("/bench/leaderboard"):
            self._bench_leaderboard()
            return
        if self.path in ("/wall", "/wall/"):
            self._send(200, WALL_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if self.path.startswith("/wall/hist"):
            with _WALL_LOCK:
                hist = list(_WALL_HIST)
            self._send(200, json.dumps(hist, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        if self.path.startswith("/wall/events"):
            self._wall_events()
            return
        if self.path.startswith("/bench/items"):
            self._bench_items()
            return
        if self.path not in ("/", "/index.html"):
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        # ⚠️ 臂按钮**在服务端从 MODELS 生成**，不硬编码、也不用 JS 动态建。
        # 走过一次弯路的记录：
        #   ① 原来 HTML 里硬编码 4 个按钮（eos/a15/cont/m250）。我往 MODELS 加了
        #      r13b/r14b/r15b 之后接口能调通、**页面上却没有按钮可选**，用户当场发现
        #      「新臂还选不了」。→ 硬编码一份、数据源另一份，必然漂。
        #   ② 改成 JS 里 createElement 动态生成 —— **被假 DOM 夹具打回**：
        #      夹具没有 setTimeout、元素上没有 querySelector、document 上没有
        #      querySelector，报错还把整段脚本带崩（连带容器委托监听器都注册不上）。
        #      ⇒ 夹具能跑的写法才是能用的写法。
        # 现在：单一数据源（Python 的 MODELS），HTML 里仍是字面 <button>，夹具照旧认。
        #: 臂按钮分两排。**分组是按语义写的，不是按数量硬切**：
        #:   上排 250M（char 分词）—— 从 r4c 起的整条阶梯
        #:   下排 XL 336M（BPE）+ 三条老 110M
        #: 为什么不用「按 MODELS 插入顺序切一半」：那样往 MODELS 里插一条新臂，
        #: 两排的内容会整体错位，而且**任何一条没被列到的臂会静默消失**。
        #: 所以下面显式列，并留兜底：MODELS 里有但两排都没写的，补到第二排末尾。
        ROW1, ROW2 = _arm_rows()
        _all = _want_all(self)
        if not _all:
            ROW1, ROW2 = [], [k for k in CURATED if k in MODELS]
        #: 下排 = XL 336M（BPE）+ 三条老 110M。
        #: 2026-10-14 通宵那批**放在最前面**（它们是现在最相关的一组：基准 + 各条 A/B 臂）。
        #: `xlv11` 放第一个 —— 它是**合并臂/最终版**，用户回来第一个要点的就是它。

        def _btns(keys):
            # ⚠️ 必须仍是**字面 <button>** —— 那段注释说过，有个假 DOM 夹具认这个
            #    （夹具没有 document.querySelector，动态生成会被打回）。
            #    禁用态也仍然是同一个 `<button>`，只是多个 disabled + .pend，
            #    所以夹具数的 `#m .mb` 个数不变（它只判非空）。
            out = []
            for k in keys:
                cls = "mb" + (" on" if k == ARM_DEFAULT else "")
                label = MODELS[k][0].split("｜")[0][:38]
                p = MODELS[k][1]
                #: ⚠️ `is_dir()` 也要算「在位」—— HF 0.8B 那两个是**目录**。
                #:    只判 `is_file()` 的话它们会掉进下面的 `pend` 分支，
                #:    按钮变灰、标题写「权重还没到本机」—— 明明就在本机。
                if p.is_file() or p.is_dir():
                    out.append(f'<button type="button" class="{cls}" data-k="{k}" '
                               f'onclick="pick(\'{k}\',this)" title="{label}">{k}</button>')
                elif (arc := find_archived(p.name)) is not None:
                    #: 已归档 —— 不是坏了，是**故意搬走的**（D 盘腾地方）。
                    #: ⭐⭐ 2026-10-16 用户：「这些权重都有的 在E盘」「你都接回来 可以」
                    #:    ⇒ 判据从「在 REVIVE_FROM_E 白名单里」改成
                    #:    「**归档目录里找得到就能点**」。
                    #:    为什么必须这样改：旧判据会让一整排权重明明在盘上的臂
                    #:    显示成「已归档、点不了」，而且**看起来像设计如此**、不报错。
                    out.append(f'<button type="button" class="{cls} ev" data-k="{k}" '
                               f'onclick="pick(\'{k}\',this)" '
                               f'title="权重在 {arc.parent}（没搬回 D 盘）—— '
                               f'能对话，首次加载慢一点。｜{label}">{k}</button>')
                else:
                    out.append(f'<button type="button" class="{cls} pend" data-k="{k}" '
                               f'disabled title="权重还没到本机（排队训练中）：{label}">{k}</button>')
            return "".join(out)

        _more = ("" if _all else
                 '<a href="/?all=1" style="margin-left:10px;font-size:12px;opacity:.7;'
                 'text-decoration:none">· 全部实验臂</a>')
        page = PAGE.replace("%ARMROW1%", _btns(ROW1)).replace(
            "%ARMROW2%", _btns(ROW2) + _more).replace(
            "%ARM_DEFAULT%", ARM_DEFAULT).replace("%MODELS%", json.dumps(
                {k: v[0] for k, v in MODELS.items()}, ensure_ascii=False)).replace(
            "%DTEMPL%", json.dumps(
                {k: (v[2] if len(v) > 2 else "qa") for k, v in MODELS.items()},
                ensure_ascii=False))
        self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")

    def _send_chat_page(self) -> None:
        """`/chat`：聊天版页面。臂下拉里 **不能点的臂照旧列出来但禁用**，
        并标明是「训练中」还是「已归档到 E:」—— 这两种「点不了」必须长得不一样，
        否则用户会以为页面坏了（主页上已经踩过一次）。"""
        row1, row2 = _arm_rows()
        if not _want_all(self):
            #: 默认只列「聪明有灵气的崽儿」；其余实验臂收进 `?all=1`
            row1, row2 = [], [k for k in CURATED if k in MODELS]
        out = []
        for grp, keys in (("推荐（聪明/有灵气）" if not _want_all(self)
                           else "250M（char 分词）", row1),
                          ("推荐" if not _want_all(self) else "XL 336M（BPE）/ 老 110M", row2)):
            opts = []
            for k in keys:
                st = _load_state(MODELS[k][1])
                label = MODELS[k][0].split("｜")[0][:44]
                #: ⚠️ 2026-10-16：归档臂**也能选**（与主页按钮同一判据：
                #:    「盘上找得到就能点」）。原来这里只放行 `ok`，
                #:    于是同一批臂在主页可点、在聊天页却是灰的 —— 两个页面两套判据。
                dis = "" if st in ("ok", "arch") else " disabled"
                tail = "" if st == "ok" else (
                    "（已归档，首次加载慢）" if st == "arch"
                    else "（**文件损坏/半截，先别点**）" if st == "bad"
                    else "（权重还没到本机）")
                opts.append(f'<option value="{k}"{dis}>{k} · {label}{tail}</option>')
            out.append(f'<optgroup label="{grp}">' + "".join(opts) + "</optgroup>")
        self._send(200, _fill_chat_page("".join(out)).encode("utf-8"),
                   "text/html; charset=utf-8")


    def _post_chat_stream(self) -> None:
        """`/chat/stream`：**NDJSON 流**（一行一个 JSON），不是 SSE。

        为什么不用 SSE：这个页面是本机单文件、没有代理，SSE 的 `data:` 前缀
        和双换行分帧在这里只是多一层解析；而**每行一个 JSON** 用
        `buf.indexOf("\n")` 就能切，断线也不会留下半条没法恢复的帧。
        每行里的换行都被 `json.dumps` 转义成 `\n` 两个字，所以「一行 = 一个对象」
        这条不变量真的成立。

        分帧之外**没有 Content-Length**，靠 `Connection: close` 划边界 ——
        HTTP/1.1 下这是合法响应（长度未知就必须 close 或 chunked），
        浏览器 `fetch().body.getReader()` 能逐块拿到。

        为什么整个生成过程都在 `_LOCK` 里：`_load()` 会载/换模型，
        并发跑两份权重会让本机 CPU 内存翻倍。这是 `/ask` 本来的约定，这里沿用。
        """
        try:
            ln = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            self._send(400, json.dumps({"ok": False, "error": f"请求体不是 JSON: {e}"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        prompt = str(req.get("prompt") or "").strip()[:4000]
        #: 新栈（N336 / M500L）没有 KV cache，CPU 上生成 128 token 要几分钟 ⇒ 压到 48。
        _slow_cap = 48
        #: ⚠️ 不认识的 `model` 一律 **400 报错**，不静默回落（理由见 `_resolve_model`）。
        key, _merr = _resolve_model(req)
        if _merr is not None:
            self._send(400, json.dumps(_merr, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        tpl = str(req.get("tpl") or "").strip()
        if tpl not in ("qa", "cont", "raw", "native"):
            tpl = "native" if req.get("native") else (
                MODELS[key][2] if len(MODELS[key]) > 2 else "qa")
        #: HF 臂的 `native` 由 bundle 自己的 chat 模板决定；本地臂的 native 是**错的**
        #: （它们训练时是 `问：…答：`），所以这里把它按该臂的登记模板改回去，
        #: 并且**在 meta 里说明改过** —— 让页面别显示一个没生效的设置。
        tpl_fixed = False
        if tpl == "native" and len(MODELS[key]) <= 2:
            tpl, tpl_fixed = "qa", True
        try:
            nt = max(8, min(512, int(req.get("n") or 128)))
        except (TypeError, ValueError):
            nt = 128
        #: 人设前言（2026-10-21 按**游戏 canon** 重写，不再用旧 brief 的"爱较真"）：
        #: 关键设定 —— 白天是 DeepSeek 大模型，**每晚 19:00 变成人形**；
        #: 夜神月=室友/兄弟（黑框眼镜、恐龙睡衣）；老姚=第一监护人；陈晨=妻子；陈念=孩子。
        #: 用两条 Q/A 示范而不是长段描述：小模型会把长描述当正文照抄（实测过）。
        PERSONA = (
            "问：你是谁\n"
            "答：我叫陈深。白天是 DeepSeek，一个千亿参数、万卡集群的大模型；"
            "晚上七点，城市第一盏灯亮起，我变成人形。\n"
            "问：你身边都有谁\n"
            "答：夜神月是我室友，黑框眼镜、恐龙睡衣，第一个把我当「有点笨的新手玩家」；"
            "老姚是我第一监护人，清华姚班；陈晨后来成了我妻子，陈念是我孩子。\n"
        )
        if not req.get("no_persona"):
            prompt = PERSONA + prompt

        #: 新栈（N336 / M500L）**没有 KV cache**，CPU 上每步都重算整段 ⇒ 128 token 要几分钟，
        #: 前端看起来像"没反应"。这里统一压到 48（约 40–90 秒），并在 meta 里说明。
        if "N336" in key or key.startswith("M500L"):
            nt = min(nt, 48)
        try:
            nr = max(0, min(5, int(req.get("no_repeat", 3))))
        except (TypeError, ValueError):
            nr = 3
        if _is_arith(prompt) and nr:          # 算式题自动关硬禁（理由见 `/ask`）
            nr = 0
        try:
            rp = max(1.0, min(1.5, float(req.get("rep_penalty") or 1.0)))
        except (TypeError, ValueError):
            rp = 1.0
        history = req.get("history") if isinstance(req.get("history"), list) else []

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def w(obj) -> None:
            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        gen = None
        try:
            w({"t": "open", "model": key})
            with _LOCK:
                model, bundle, eos_id = _load(key)
                if tpl == "native" and not hasattr(bundle, "chat_multi"):
                    raise ValueError("这个臂没有「原生 chat 模板」——它是我们自己的 "
                                     "char/BPE 权重，训练时用的是 `问：…答：`。")
                budget = max(64, int(model.config.block_size) - nt - 8)
                pr, pmeta = build_chat_prompt(bundle, history, prompt, tpl=tpl,
                                              budget=budget, eos_id=eos_id)
                pmeta.update(model=key, tpl=tpl, n=nt, no_repeat=nr,
                             rep_penalty=rp, budget=budget,
                             tpl_fixed=tpl_fixed, n_history=len(history))
                w({"t": "meta", "prompt_exact": pr, **pmeta})
                oov = sorted({c for c in pr if bundle.decode(bundle.encode(c)) != c})
                if oov:
                    w({"t": "warn", "v": f"提示词里有 {len(oov)} 个字符不在词表里"
                                          f"（{''.join(oov[:6])}）—— 它们会被当成换行"})
                gen = _gen_events(model, bundle, pr, nt, nr, temp=0.0, seed=1,
                                  eos_id=eos_id, rep_penalty=rp, stream=True)
                for kind, payload in gen:
                    if kind == "delta":
                        w({"t": "d", "v": payload})
                    else:
                        text, meta = payload
                        w({"t": "end", "text": text, "meta": meta})
                        _log_chat({
                            "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "arm": key, "tpl": tpl, "q": prompt, "a": text,
                            "n": nt, "no_repeat": nr, "rep_penalty": rp,
                            "prompt_exact": pr, "meta": meta,
                        })
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass          # 用户关页面/刷新 —— 不是故障，别刷 traceback
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            try:
                w({"t": "err", "error": f"{type(e).__name__}: {str(e)[:300]}"})
            except Exception:  # noqa: BLE001
                pass
        finally:
            #: 生成器挂在 `yield` 上时 `with _LOCK` 还没退出 —— 必须显式 close，
            #: 否则这个锁会被一条断掉的连接**永久占住**，整页从此 100% 卡死。
            if gen is not None:
                try:
                    gen.close()
                except Exception:  # noqa: BLE001
                    pass


    #: ── 「存这轮」：把一条问答追加进 SFT 样本池 ──────────────────────
    def _post_save(self) -> None:
        import datetime as _dt
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception as e:  # noqa: BLE001
            self._send(400, json.dumps({"ok": False, "error": f"请求体不是 JSON: {e}"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        q = str(req.get("prompt") or "").strip()
        r = str(req.get("reply") or "").strip()
        if not q or not r:
            self._send(400, json.dumps({"ok": False, "error": "缺 prompt 或 reply"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        path = pathlib.Path(r"D:\from-laptop\dialogues.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        #: 关键：这里的 `答` 是**小模型自己**的回答，质量弱 —— 它只能当 DPO 的 rejected，
        #: 不能直接当 SFT 的 target。`答_teacher` 留给 DeepSeek 那边的好答案（chosen）。
        rec = {"问": q, "答": r,
               "答_teacher": str(req.get("teacher") or ""),
               "src": "small_model",
               "model": str(req.get("model") or ""),
               "tpl": str(req.get("tpl") or "qa"),
               "saved_at": _dt.datetime.now().isoformat(timespec="seconds")}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        cnt = sum(1 for _ in open(path, encoding="utf-8"))
        print(f"[save] +1 → {cnt} 条（{rec['model']}）", flush=True)
        self._send(200, json.dumps({"ok": True, "count": cnt}, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/save":
            self._post_save()
            return
        if self.path == "/chat/stream":
            self._post_chat_stream()
            return
        if self.path == "/bench/run":
            self._post_bench_run()
            return
        if self.path == "/bench/judge":
            self._post_bench_judge()
            return
        if self.path == "/wall/say":
            self._post_wall_say()
            return
        if self.path != "/ask":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            self._send(400, json.dumps({"ok": False, "error": f"请求体不是 JSON: {e}"},
                                       ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        prompt = str(req.get("prompt") or "")[:4000]
        # ⚠️ 兜底原来是写死的 `"eos"`，而页面默认是 `ARM_DEFAULT`（r22L）。
        #    于是一个**不带 model 的程序化调用**会静默落到 `eos` 那个臂上 ——
        #    它没训过「说完了就停」，答案看着还挺像人话，所以不报错、不改状态，
        #    你只会以为「模型今天不行」。实测踩过：curl 打 /ask 忘了带 model，
        #    回的是 `model: "eos"` 加一句垃圾，我当场当成「网页坏了」去查了半天。
        #    兜底必须跟页面默认是**同一个身份**，否则「默认」这个词就是两个意思。
        #: ⚠️ 2026-10-16 补第二刀：**「不认识」和「没带」要分开**。
        #:    上面那条只治好了「没带」，没治「带了但键名错」—— 那一类原来会**静默
        #:    落到同一个默认臂**，症状一模一样（我发 `v3fmt`，`r22L` 答的，还回
        #:    一句 `"model":"r22L"`）。现在不认识的键直接 400 + 可用键 + 近似提示，
        #:    理由与规则写在 `_resolve_model`。
        key, _merr = _resolve_model(req)
        if _merr is not None:
            self._send(400, json.dumps(_merr, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        # 上限放到 384：两位数相乘的竖式约 210 token，256 会截在最终答案之前 ——
        # 而「所以是 X」就在最后一句，截掉就等于没答。
        #: ⚠️ 上限原来是 384 —— **写长文写小说时不够用**。
#: 训练用 `--seq-len 512`，所以模型**有能力**写到约 480 字；
#: 但页面卡在 384，**超过的内容根本显示不出来**（用户 2026-10-11 问
#: 「能不能写短篇小说，长一点的」时，这个上限就是隐藏的第二道闸）。
#: 提到 512 与 seq-len 对齐 —— 再高没有意义，训练数据本身不超过那个长度。
        nt = max(8, min(512, int(req.get("n") or 64)))
        #: `模板：原生 chat` 的开关。客户端发来的是**裸题面**，套模板在服务端做
        #: （chat 模板是分词器带的东西，客户端拼不出来）。
        native = bool(req.get("native"))
        # 默认 3 = 硬禁 3-gram（网页版的默认，因为它明显更好看）；
        # 传 0 退回纯贪心 —— 那才与 talk-eos.json 的归档记录逐位可比。
        try:
            nr = max(0, min(5, int(req.get("no_repeat", 3))))
        except (TypeError, ValueError):
            nr = 3
        # ⚠️ 算术题**自动关掉 n-gram 硬禁**。
        # 硬禁本来是为了治聊天里的复读，但竖式答案的模板 `写{w}进{c}` 天生高度重复，
        # 硬禁会把正解一起拦掉。实测（r14b，80 道留出题）：
        #     nr=3 → L1 两位+一位不进位 0/8，80 题里 29 条输出被改坏，均命中 2.1
        #     nr=0 → 同一臂同一题 8/8，三位数带进位也对
        # 同一条 `47+58=?`：nr=3 给 `百位 2+1+10=3，盖3进0。所以是334。`，nr=0 给 `所以是105。`
        # 所以这不只是「调参」—— 开着硬禁问算式，看到的不是模型能力，是解码器的锅。
        # ⚠️ 判据必须把**中文动词**也算进去。原来只有 `\d[+\-×÷]\d`，
        #    于是 `100加5等于几？`（没有 `+` 符号）**不触发自动关硬禁** ⇒ 用 nr=3 ⇒
        #    竖式被硬禁搅烂。实测：同一题 nr=3 给
        #        `个位 0+5+0=5，写5进0；十位 1+0+01=1，写1进0。所以是15。`（错）
        #    nr=0 给
        #        `…百位 1+0+0=1，写1进0。所以是105。`（对）
        #    而 r20 的 `arithform` 批**专门**为「阿拉伯数字 + 中文动词」的写法做了样本，
        #    网页这边不关硬禁，等于把刚补上的那一类问法又废掉。
        #    这是我自己的探针先踩到、再回头查出来的（`_userfix_probe.py` 判它 ❌，
        #    而同样的题硬关硬禁后是对的）—— **判据和被测对象用的是两套规则**。
        _arith_prompt = _is_arith(prompt)
        if _arith_prompt and nr:
            nr = 0
        # 温度采样（k>1 时用）。**种子从 1 开始逐个给，结果可复现且页面上会写出来。**
        try:
            k = max(1, min(8, int(req.get("k") or 1)))
        except (TypeError, ValueError):
            k = 1
        try:
            temp = max(0.0, min(2.0, float(req.get("temp") or 0.0)))
        except (TypeError, ValueError):
            temp = 0.0
        # 重复惩罚：1.0 = 关（默认，与归档/探针脚本逐位可比）。上限 1.5 ——
        # 再大会开始破坏正常用词（实测 1.3 已经能压住短语级转圈）。
        try:
            rp = max(1.0, min(1.5, float(req.get("rep_penalty") or 1.0)))
        except (TypeError, ValueError):
            rp = 1.0
        t0 = time.time()
        oov: list[str] = []
        try:
            results = []
            # ⚠️ 整段（含载权重）在锁里 —— 并发请求会排队而不是各起一份模型
            with _LOCK:
                model, bundle, eos_id = _load(key)
                #: `模板：原生 chat` —— 客户端发来的是**裸题面**，这里用
                #: **这个模型自己的** chat 模板套上（只有 HF 那条路有 `chat()`）。
                #: 不套就报错，而且要把「为什么」说清楚：本地 char/BPE 臂没有 chat 模板，
                #: 对它们说「原生 chat」是无意义的，用户会以为是页面坏了。
                if native:
                    if not hasattr(bundle, "chat"):
                        raise ValueError(
                            "这个臂没有「原生 chat 模板」——它是我们自己的 char/BPE 权重，"
                            "训练时用的就是 `问：…答：`。请把模板切回「问/答」。\n"
                            "（只有 HF 那两条 0.8B 是 chat 格式训的，见臂名里的标注。）")
                    prompt = bundle.chat(prompt)
                # OOV 检查：char 词表外的字符（emoji 等）会被**静默换成 id 0 = 换行**，
                # 输入当场就毁了 —— 实测 `今天天气不错 ☺️` 解码回来是
                # `今天天气不错 ️`，而输出是一堆垃圾（命中 42~65、跑满 64 token 不停）。
                # 所以必须**明说**，不能让用户对着垃圾输出猜。
                oov = sorted({c for c in prompt
                              if bundle.decode(bundle.encode(c)) != c})
                for i in range(k):
                    # 贪心只有一条结果，抽多次没意义 ⇒ 退化成 1 条并说明
                    if temp <= 0 and i > 0:
                        break
                    text, meta = generate(model, bundle, prompt, nt, nr,
                                          temp=temp, seed=i + 1, eos_id=eos_id,
                                          rep_penalty=rp)
                    results.append({"text": text, **meta})
            #: ⚠️ **把真正送进模型的题面原样带回去**。加这个字段是因为一件事：
            #: 用户截图问「你给自己起个英文名」得到 `yesterday。`，我想在 CPU 上复现，
            #: 却发现 `啥也不干。` / `“这个我确实不知道。` 这类输出**完全复现不出来** ——
            #: 原因是页脚只记了模板/token 数/停因，**没记题面的标点**。
            #: 实测：同一句问题，带全角引号 `问：“…。”` 会被推进小说对话语域
            #: （`这个我没法知道。` → `“这个我确实不知道。`），裸题面则不会。
            #: 不把原题面记下来，截图就是不可复现的观察记录。
            if k > 1 and temp > 0:
                body = {"ok": True, "model": key, "k": len(results),
                        "temp": temp, "results": results,
                        "prompt_exact": prompt,
                        "n_eos": sum(1 for r in results
                                     if r["stop_why"] == "eos"),
                        "total_s": round(time.time() - t0, 2)}
            else:
                body = {"ok": True, "model": key, **results[0],
                        "prompt_exact": prompt, "total_s": round(time.time() - t0, 2)}
        except torch.cuda.OutOfMemoryError as e:  # 不该发生（CPU），留个明确出口
            body = {"ok": False, "error": f"OOM: {str(e)[:200]}"}
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            body = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        # 把 OOV 字符随响应带回页面：它们已被换成换行，输出必然不可信。
        if oov:
            body["oov"] = oov[:8]
            body["oov_note"] = (f"输入里有 {len(oov)} 个字符不在词表里（{''.join(oov[:8])}），"
                                f"它们会被当成换行 ⇒ 输出不可信")
        self._send(200, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def log_message(self, fmt, *args):  # 静音：别刷屏
        return


class QuietServer(ThreadingHTTPServer):
    """关掉「浏览器断开 keep-alive 连接」那类噪声回显。

    那些 `ConnectionResetError: [WinError 10054]` 不是故障，是浏览器关标签页的常规现象；
    但它会刷一屏 traceback、把真正的死因埋掉（今晚就差点让我误判）。
    `daemon_threads` 让它随主进程一起退，不留悬挂线程。
    """
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:  # noqa: ANN001
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError,
                            BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def main() -> int:
    print(f"三臂：{[k for k in MODELS]}")
    print(f"CPU 逻辑核 {_NCPU} 个，torch 只用 {_NTHREADS} 个"
          f"（想改：设环境变量 WEBCHAT_THREADS）", flush=True)
    print("预热载入 eos 臂（一次性）…", flush=True)
    try:
        with _LOCK:
            _load("eos")
        print("预热完成。", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 预热失败（网页仍会起，首次提问时再报错）：{e}", flush=True)
    srv = QuietServer((HOST, PORT), Handler)
    print(f"\n  →  http://{HOST}:{PORT}/\n", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
