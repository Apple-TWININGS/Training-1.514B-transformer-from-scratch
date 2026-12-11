# 代码与专项桶抽检（v8ianneal-fixed2）— 2026-12-11

> 机器：002（`autodl-container-304c4b8481-b1c13239`）。
> 对象：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/`（uint16 token 流，EOS=1，tokenizer65k）。
> **全程只读**：未写 fixed2 目录、未动训练进程（A 退火 PID 578080 只做 `ps`/`grep` 观察，未碰 GPU）。
> 抽检时间 2026-12-11 08:39–08:55。

## 0. 一句话结论

- **4 个代码桶里 3 个可用**：`new_foreign_code` 可读 98.3%、`code_pairs` 可读 96.7%（配对结构 100%、相关率 91.7%）、`extra_multilang_code` 60/60 篇是对应语言真实代码。
- **`replay_code` 实质不可用**：815.49M token（代码桶 34.9% token / 42.1% 采样权重），**Python 语法可通过率 0/60，扩样 300 篇仅 1 篇**；文档内部是"跨文件粘连"（`assertPluginInstalleddropout`、`toolsEncodingWriter`、完整 import 块后直接接别的文件函数体）。该损坏**继承自 `corpus-v21/code_add`**（同样 0/60），同源的 `corpus-v21/dl_code` 是 86.7% 干净——不是 fixed2 清洗引入，也不是 tokenizer 问题（v21 中文桶解码正常）。
- **`code_pairs` 是"源码 + `# tests` + 测试代码"的结构，且配对内容真的相关**：60/60 有 `# repo:`/`# file:`/`# tests` 三段，55/60 的测试段引用源文件定义或直接 import 源模块；误配形态集中在 `models/views/utils/forms/tests` 这类通用 basename。
- **`new_subject`（116.1M token，权重 158.9M）质量中低**：100% 单行、52% 英文且 PDF 空格丢失（`thisequations`/`arrangedforClauser`）、68% 尾部断句——是 1024-token 硬切的书页。
- **`new_k12` 复核通过但有小瑕**：可读 91.7%，1024-token 硬切导致 13.3% 头部断句、10% 文档含 CJK Ext-A OCR 噪声字。
- **6 个 0 权重桶全部验证为 QA/指令/工具轨迹/自仓库格式，归零正确**（manifest `sample_weight=0`，采样器直接读该字段）。

## 1. 抽检方法与口径

### 1.1 抽样

- 从分片随机位置开 1M-token 窗口，在窗口内按 EOS 切出**完整文档**再随机取篇（避免用窗口边界当"中段开头"）。
- 每桶 60 篇：`replay_code` / `new_foreign_code` / `code_pairs` / `new_k12` / `new_subject`；`extra_multilang_code` 按 `cpp / java / go / rust` 各 15 篇 = 60；0 权重桶各 10 篇。
- 扩样：`replay_code`、`new_foreign_code` 各 300 篇（ast 复核）；`code_pairs` 260 对（相关率）；`new_k12`、`new_subject` 各 120 篇（文本缺陷复核）。
- 解码：`tokenizers 0.23.2` + `/root/autodl-tmp/tokenizer65k/tokenizer.json`；`/root/miniconda3/bin/python`。

### 1.2 判据定义

| 指标 | 定义 |
|---|---|
| 可读率（代码桶） | 有结构（`import/def/class/#include/package/fn`）∧ 括号平衡（净差 ≤2、不出现负深度）∧ 末行不是续行 ∧ 无 U+FFFD ∧ ≥8 非空行；**Python 另加 py3 `ast.parse`**（带 py2 语法的文档单独统计，不混进 0 分） |
| 可读率（文本桶） | 文末 80 字符内以句末标点收尾（`。！？.!?；;：:」』`）∧ 无 U+FFFD ∧ ≥150 字符 |
| license 残留 | 前 30 行、注释/docstring 行命中 `copyright / license / SPDX / Licensed under / GNU / Apache / MIT / BSD` |
| test 混入 | 前 40 行命中 `def test_`、`class Test`、`unittest`、`pytest/mock`、`describe(/it(`、`@Test`、`func Test`、`#[test]`、`setUp`、`# tests` |
| 中段开头 | 首个非空行以 `)]},;:=+*&\|<>?.` 开头 / 以 `else\|elif\|except\|finally\|catch\|end` 开头 / 代码桶行首缩进 / 文本桶首字符是标点或英文小写（"头部断句"） |
| 重复率 | 同批 8-gram（词级）shingle Jaccard：报告 J≥0.8 的文档对占比、最大值；另做全文 sha1 精确重复 |

> 说明：`_code_clean_stats.json` 的"中段开头"只查首行；本轮的 replay_code 问题不在首行，而在**文档中段**，因此另加了 ast + 括号平衡两个"内部完整性"指标。

## 2. 总表

| 桶 | 抽样数 | 可读率 | license 残留率 | test 混入率 | 中段开头率 | 重复率 | 结论 |
|---|---:|---:|---:|---:|---:|---|---|
| `replay_code` | 60（+300 扩样） | **11.7%**（Python ast **0/60**；300 篇 1/300） | 0% | **31.7%** | 0%（但 38.3% 括号不平衡，中段粘连） | 0%（max J 0.039，exact 0） | **不可用（P0）** |
| `new_foreign_code` | 60（+300 扩样） | 98.3%（ast 86.7%；8 篇失败：7 篇 py2 + 1 篇 tab/space） | 0% | 15.0% | 0% | 0%（max J 0.122） | 可用，清 test 残留 |
| `code_pairs` | 60（+260 对） | 96.7%（ast 89.8%） | **46.7%** | 100%（配对结构，设计如此） | 0% | 0%（exact 0，max J 0.043） | 可用；补剥 license |
| `extra_multilang_code` | 15×4 | 自动 80%（cpp 53.3 / java 100 / go 66.7 / rust 100）→ **人工 60/60 是有效代码** | 0% | 0% | 0% | 0%（max J 0） | 可用 |
| └ cpp | 15 | 15/15（自动 53.3% 是首 120 行漏判） | 0% | 0% | 0% | 0% | 可用 |
| └ java | 15 | 15/15 | 0% | 0% | 0% | 0% | 可用（1 篇 cregit 元数据 dump） |
| └ go | 15 | 15/15 | 0% | 0% | 0% | 0% | 可用 |
| └ rust | 15 | 15/15 | 0% | 0% | 0% | 0% | 可用 |
| `new_k12` | 60（+120 复核） | 91.7%（120 篇：末句收尾 89.2%） | 0% | 0% | 13.3%（120 篇口径） | 0%（max J 0） | 可用；硬切/OCR 小瑕 |
| `new_subject` | 60（+120 复核） | **30.0%**（68% 尾部断句） | 0% | 0% | 20%（120 篇口径） | 0%（max J 0） | **中低（P1）** |

> 文本桶若沿用代码口径（≥8 行）会把 100% 单行的 `new_subject` 误判成不可读，所以 k12/subject 用"末句收尾"口径。

## 3. 逐桶发现

### 3.1 `replay_code` — 不可用（P0）

**证据 1：Python 语法几乎全坏，且失败原因不是 py2。**
60 篇里 58 篇判为 Python、`py_ast` 全 False（300 篇扩样仅 1 篇过）；58 篇里 **40 篇不带任何 py2 标记也照样失败**，错误是 `unterminated string literal @line 23`、`unmatched ')' @line 10`、`unexpected indent @line 16`、`'(' was never closed @line 23` → 是**文档内结构损坏**，不是老代码语法风格。

**证据 2：损坏形态是"两个不同文件粘在一起"，原样片段：**

```python
# part-004（unbalanced, test:def test_）
    def test_entry_point(self):
        self.assertPluginInstalleddropout(output)      # "assertPluginInstalled" + "dropout(output)"
      num_elem = math_ops.reduce_mean(math_ops.to_float(output > 0))   # 换成 tensorflow 另一个文件

# part-002
from wagtail.wagtailsnippets.models import register_snippet
    """                                                # import 块后直接接别的文件的函数体
    for child in children:
        if child.month: ...

# part-000
from seisflows.tools.tools import exists, findpath
from seisflows.toolsEncodingWriter(stdout) as stdout:   # "seisflows.tools" + "EncodingWriter"
```

**证据 3：根因在 `corpus-v21/code_add`，不在 fixed2。**

| 层 | 抽样 | ast 通过 | 结论 |
|---|---:|---:|---|
| `fixed2/replay_code` | 100 | **0.0%** | 现状 |
| `code18d/replay_code`（fixed2 的输入） | 100 | 0.0% | 继承 |
| `corpus-v21/code_add` | 60 | **0.0%** | 根因层（样例：`from django.db import models\n this IM username")`） |
| `corpus-v21/dl_code` | 60 | **86.7%** | 同源但干净 |
| `corpus-v21/law_zh`（tokenizer 对照） | 10 | 中文解码正常 | 排除 tokenizer 不匹配 |

`code_add/state.json` 写明：source=`dl_code+dl_code2`，note=`块级去重 + 真脏 token 过滤`——**块级去重重组时把不同文件的行/词粘在一起**。fixed2 的 rule5 只看首行、`_code_lang_stats` 只看前 1200 token，所以这条链路一直没被发现。

**其他指标**：括号不平衡 38.3%（23/60）；test 标记 31.7%（19/60：`def test_` 11、import-test-fw 5、`class Test` 1、`unittest` 1、`setUp` 1）——清洗的 test 规则只看前 3 行，测试文件若以 module docstring/license 开头就漏检；license 0%（已剥）。

**影响**：815.49M token / 508.5M 采样权重（42.1% 代码权重）。若按 ast 过滤，只剩约 0.3% 文档（≈2.4M token）→ **该桶对 CPT 是负资产，不是"低质但能用"**。

### 3.2 `new_foreign_code` — 可用

- 可读 98.3%，py3 ast 86.7%（60 篇 Python 里 8 篇失败：7 篇是 py2 语法——`Missing parentheses in call to 'print'`、`multiple exception types must be parenthesized`；1 篇 tab/space 混用缩进），`py2_markers>0` 的文档占 11.7%。
- license 0%（rule 1 已剥）；中段开头 0%；重复 0%（max J 0.122）。
- **test 残留 15%（9/60）**：`def test_` 2、import-test-fw 4、`class Test` 2、`unittest` 1；确实是测试文件/测试类进了正文，建议把 test 判定从"前 3 行"放宽到"前 3 行 + 首个 class/def 前"。
- 样例：homeassistant notify 组件（`import voluptuous as vol` + 平台注册）、py2 urwid TUI（`class Qinfo: def __init__`）、LAMMPS `Install.py`（`from __future__ import print_function`）。

### 3.3 `code_pairs` — 结构合规、配对相关，但 license 未剥

- **结构 100%**：60/60 篇都以 `# repo: <repo>` + `# file: <source path>` 开头，并以独立一行 `# tests` 分隔；测试段全部非空（median 317 行，min 26 行），`test_has_test_def` 85%（其余是 nose/unittest 风格或纯 assert 脚本）。
- **相关性 91.7%**：60 篇里 55 篇的测试段引用了源文件定义的 `def/class`，或直接 `import` 源模块（同名 stem）；260 对扩样 214/260（82.3%）双命中、258/260（99.2%）至少命中 refs/stem、**完全无关仅 2/260（0.77%）**。
- **license 残留 46.7%（28/60）**：`# Copyright ...` + `# Licensed under the Apache License, Version 2.0` 块（TensorFlow / OpenStack / Mirantis / Apple 等）。code_pairs 构建只做 copyleft 过滤（`is_copyleft`），**没做 rule 1 的版权头剥离**——与 replay/foreign 的处理不一致。
- 长度：中位 6,926 token/篇；14/60 >20k token，最长 87,666（tensorflow `keras/backend.py` + 其测试）。
- fork 重复风险：10 对里 3 对来自 tensorflow fork（`ghchinoy/tensorflow`、`asimshankar/tensorflow`、`alexgorban/models`），正文近重复风险存在（本轮 exact 0/60，因为 repo 头/路径不同 + 抽到不同文档）。
- 权重 254.3M > token 210.0M → **1.21 遍重复**，不建议再加权。

### 3.4 `extra_multilang_code` — 可用

- 610.07M token：cpp 200.0M / java 150.0M / go 130.0M / rust 130.0M（`_multilang_stats.json`）。
- 60 篇人工读：全部是对应语言的真实代码（`#include`/`package`/`import java`/`func`/`pub fn`/`impl`），import/函数边界完整，无半截；license 0%、test 0%、中段开头 0%、重复 0%。
- 自动检测的 `other` 是"只看前 120 行"的漏判（例：`void EditorPlugin::add_custom_type(...)` 是标准 C++ 却被判 other）；用全篇语言标记复核 80 篇/语言，零标记文档仍是本语言代码（如 `pub const MINT_PUBLIC: &'static str`）。
- 唯一杂项：java 1/80 是 cregit 元数据 dump（`begin_unit|revision:0.9.5;language:Java;...`），内容仍是 Java 源码，可接受。
- 许可说明：源是 `AI-ModelScope/starcoderdata`（The Stack v1.2），本地 parquet 无 per-file license 列，**无法逐文件复核许可**，只能依赖上游 permissive 过滤（与 `_multilang_stats.json` 一致）。

### 3.5 `new_k12` — 可用，硬切 + OCR 小瑕

- 60 篇：可读 91.7%（5 篇尾部断句、2 篇 <150 字符）；120 篇复核：末句收尾 89.2%、头部断句 13.3%、单行 52.5%、英文文档 14.2%、CJK Ext-A 噪声字 10% 文档（共 19 字）、中位 1,702 字。
- 规律：几乎全是 **1024-token 硬切段**（ntok 集中在 1001–1024），尾部按句末标点回收过，所以尾部大多完整；但**头部是从教材中段切进去的**：`（第 2 题）`、`}}=...`、`文化管理类教材的编者多为...`、`是半径等于球的半径的一个圆面.`。
- OCR 噪声：`广袲`（广袤）、`磅礡`（磅礴）、`锖炼`（锻炼）、`胠二头肌`（肱二头肌）、`頒强`（顽强）、`㭉人` 等，密度低（约 19/10 万字）。
- 内容本身是教材正文（数学例题/物理欧姆定律/体育/语文/英语阅读/地理），结构（`## 探究`、`$$` 公式、题号）多数可读。

### 3.6 `new_subject` — 中低（P1）

- 116.15M token / 采样权重 158.91M（1.37 倍上采样）；120 篇复核：**100% 单行**、英文 52%、尾部断句 68%（末句收尾仅 31.7%）、头部断句 20%、Ext-A 0。
- 内容确实是学科书（物理：光子末次散射/量子力学 eigenket/quark mass/Laplace 方程；CS：CS:APP 中文译本、C++ 模板、存储层次、图形学），但被 **1024-token 硬切**，且英文源**丢空格**：

```
thisequations
requiresmoretechnical apparatus
arrangedforClauser toworkwithStuartFreedman
Setting the first (r-independent) term tozeroresults in thefollowing equatio
```

- 中文段也有 OCR/编码错（`干御`/`深人更低的层次`/`保(8.2.12）式`）。
- 结论：作为 CPT 语料"能读但质量低"；英文占一半且空格丢失，对英文能力是反效果。建议按句边界重切、只留中文段，或降到很低权重。

## 4. `code_pairs` 配对相关性：10 对样本（3 好 3 差）

| # | repo | source → test | 判定 | 依据 |
|---|---|---|---|---|
| 0 | ghchinoy/tensorflow | `tensorflow/python/keras/backend.py` → 其测试（doc 内不带测试路径） | **好** | 同目录配对；test 开头即 `"""Tests for Keras backend."""`；引用源文件 188 个定义里的 `batch_dot/batch_flatten/argmax...` |
| 1 | ryanpstauffer/RheingoldGraph-Prototype | `src/rheingoldgraph/session.py` → 其 pytest 测试 | **好** | test `from rheingoldgraph.session import Session`，用 Session/note/line API |
| 2 | wilddog64/littlechef | `littlechef/runner.py` → 其测试 | **好** | test `from littlechef import runner`，直接驱动 `runner._readconfig()` |
| 3 | pitbulk/python3-saml | `src/onelogin/saml2/auth.py` → 其 unittest 测试 | **好** | test `from onelogin.saml2.auth import OneLogin_Saml2_Auth`，用 `OneLogin_Saml2_Auth_Test` |
| 4 | knewstadt/stackalytics | `stackalytics/processor/record_processor.py` → 其测试 | **好** | test `from stackalytics.processor import record_processor`；引用 `RecordProcessor._process_member` 等 |
| 5 | franga2000/django-machina | `machina/apps/forum_conversation/forms.py` → forum_moderation 的测试 | **差** | test 导入 `machina.apps.forum_moderation.forms.TopicMoveForm`，与源文件不是同一模块；只是 basename `forms` 命中（rule-b 误配） |
| 6 | asimshankar/tensorflow | `tensorflow/python/util/nest.py` → 其测试 | **好** | test 开头 `"""Tests for utilities working with arbitrarily nested structures."""`；引用 `flatten_up_to` 等 |
| 7 | ayarshabeer/django-rest-framework-jwt | `rest_framework_jwt/authentication.py` → 其测试 | **好** | test 引用 `JSONWebTokenAuthentication`，import `rest_framework_jwt.authentication` |
| 8 | alexgorban/models | `research/object_detection/predictors/convolutional_keras_box_predictor.py` → 其测试 | **好** | test `from object_detection.predictors import convolutional_keras_box_predictor as box_predictor` |
| 9 | ysekky/chainer | `chainer/dataset/convert.py` → 其测试 | **好** | test 用 `dataset.concat_examples`（定义就在 `convert.py`），模块级 import |

**补充「差」的证据（260 对扩样里 2 例，误配形态一致）：**

| repo | source | test（错配） | 错因 |
|---|---|---|---|
| sbt9uc/osf.io | `website/models.py`（全站 models 聚合） | `website/addons/figshare/tests/test_model.py` | basename `models` 误配：repo 里同名 `models.py` 很多，"最近后缀"选错 |
| Tchanders/socorro | `webapp-django/crashstats/api/views.py` | `crashstats/crashstats/tests/test_views.py` | basename `views` 误配：test 实际测 `crashstats/crashstats/views.py` |

**结论**：`# tests` 配对结构可靠（100%），内容相关率高（60 篇 91.7%；260 对里 258 对至少命中 refs/stem = 99.2%，完全无关 2/260 = 0.77%）。误配只有一种形态——**rule b（repo 内 basename 最近后缀匹配）在 `models/views/utils/forms/tests` 这类通用模块名上会配错**；`test_<name>.py` / `tests/` 目录规则（rule a）配对是好的。

## 5. 0 权重桶：10 篇/桶 片段证明归零正确

**证据链：**
1. `manifest.json` 里 6 桶 `sample_weight` 全 = 0（token 仍在盘上，只是采样权重 0）；
2. 采样器直接读该字段：`ops/train/_v2_sampler.py:26` `float(info["sample_weight"]) if "sample_weight" in info else float(info["train_tokens"])`，0 权重不会被 `random.choices` 选中（本轮按 manifest 口径 + v2 采样器代码确认；未审计实际 launch 参数，也不该动正在跑的 A run）；
3. 内容抽样 10 篇/桶，全部是 QA/指令/自仓库格式，不是可以直接进 CPT 的正文。

| 桶 | token | sample_weight | 10 篇判型 | 代表片段（原样） |
|---|---:|---:|---|---|
| `replay_math` | 830.08M | 0 | 数学题解/COT（含 code-solution 变体） | `问题：Let $\mathbf{A}$ be a $2 \times X matrix...` / `解答：...` / `The answer is: 2`；`<|begin_of_thought|> Okay, so I need to use the rearrangement inequality...` |
| `agent_traj` | 286.29M | 0 | 工具调用轨迹（BFCL/合成 CSV 任务） | `【任务】读取 data/stat.csv...【第1步】思考：... 调用：{"tool": "read_file", ...}【观察】{"ok": true, ...}【回答】...` |
| `instr` | 199.85M | 0 | user/assistant 指令对话（写作/问答/多轮） | `user: Design and execute a fundraising event...` / `assistant: Title: Art for Kindness ...` |
| `table_rag` | 407.10M | 0 | 表格问答（CSV 表 + 计算过程 + 答案） | `表1：折扣明细（单位：元）\n项目,原价,折扣\n...\n四项折后价合计是多少？` |
| `new_law_zh` | 38.56M | 0 | 法律问答（问/答 + 法条） | `问：【法律咨询】离婚诉讼期间女方能否要回陪嫁款` / `答：... 法律依据：《中华人民共和国民法典》第一千零六十三条...` |
| `new_project_code` | 34.33M | 0 | 自仓库文件 dump（JSON 结果/文档/源码） | `# repo: GEV-SASA\n# path: GEV-SASA/results/flex_speed.json` / `# repo: Training-a-transformer-from-scratch\n# path: .../ops/eval/_gen610_hf.py` |

**结论**：这 6 个桶分别是"题解/工具轨迹/指令对话/表格问答/法律问答/自仓库"，直接进 CPT 会教"问答模板、工具格式、背自己仓库"，**移出（权重归零）是对的**。两点提醒：
- 桶目录仍挂在 manifest 里（token 还在盘上），若后续换用别的配额/采样入口，要确保它们仍不进配额；
- `new_project_code` 里有 1.27M token 是自仓库**源码**（`ops/eval/_gen610_hf.py` 等），如果要补代码量，可以脱敏/改写后单独入库，而不是整桶归零后浪费掉。

## 6. 结论：代码桶能否支撑「代码维 ≥12/25」

**供给量足够，但当前形状不行、且有一个 P0 污染源。**

- 代码桶合计 **2,339.5M token / 1,207.7M 采样权重**；去掉 replay_code 后仍有 **1,524.0M token（65.1%）可用**，权重口径 **699.2M（57.9%）**。
- 2026-12-05 审计指出的"语料 99.85% 是 Python、缺 C++/Java/Go/Rust ~608M"的缺口**已经被 `extra_multilang_code` 填上**（610.07M，cpp/java/go/rust 各 130–200M，质量可用）。这是本轮最正面的变化。
- 三个可用代码桶：可读 96.7–98.3%、重复 ≈0、license 已剥（code_pairs 除外）、中段开头 0。**语法/API 先验的 CPT 供给是够的。**
- 但"12/25"要成立，必须先做三件事：
  1. **P0：`replay_code` 重建或丢弃**。它按 manifest 带 508.5M 权重（42.1% 代码权重）进梯度，而 99.7% 文档语法是坏的；按 ast 过滤只剩 ≈2.4M token，等于废桶。可行重建：用 `corpus-v21/dl_code`（实测 ast 86.7%）+ `dl_code2` 直接走 file-level 清洗，**不要经过 `code_add` 的块级去重**（或把 replay_code 整体从 manifest 摘掉）。
  2. **P1：`code_pairs` 补 rule 1（license 头剥离）**，46.7% 文档开头是版权块；同时它 1.21 遍重复，不要再上调权重。
  3. **P1：`new_subject` 重切**：1024-token 硬切 + 英文空格丢失，当前 30% 可读；至少按句边界重切、只留中文段。
- 还缺什么（数据侧，供配方参考）：
  - 610 代码维是"题 → 单函数实现 + assert 执行"的分布；当前代码桶是**文件级源码**，`code_pairs` 是"源码 + 测试"，**没有"题目→实现"配对**（那部分在 SFT 的 `sft_code`/题解里）。CPT 只能供语法/API 先验，12/25 的分数主要取决于 SFT 与执行型数据，不能指望 CPT 语料单扛。
  - `code_pairs` 100% Python，缺 **Java/Go/Rust 的测试配对**；`extra_multilang_code` 只有源码没有测试。
  - `replay_code` 修复后应重抽一轮；本报告对它的结论只到"目前不可用"。

## 7. 最严重 3 个问题（给 lead）

1. **`replay_code` 815M token 语法损坏**（0/60 可解析），根因在 `corpus-v21/code_add` 的块级去重粘连；fixed2 的清洗规则（只看首行/前 1200 token）抓不到，需重建或摘除。
2. **`code_pairs` 46.7% 文档开头带 copyright/license 块**（构建时只过滤 copyleft、没剥头），与 replay/foreign 不一致；另有 fork 重复（TF fork）与 1.21 倍重复。
3. **`new_subject` 116M token 是 1024-token 硬切书页**：100% 单行、52% 英文且空格丢失、68% 尾部断句，权重 158.9M 偏高。

## 8. 复现

- 脚本（002）：`/root/_qcheck/{analyze.py, peek.py, dbg.py, dbg2.py, probe4.py, probe5.py, probe6.py, pairs_bad.py}`。
- 产物（002）：`/root/_qcheck/out/{results.json, pairs_manual.txt, pairs_bad.txt, zero_weight.txt, suspicious_code.txt}`。
- 本地副本：`_qcheck/out/`（未 commit）。
- 本轮只读；未修改 fixed2 任何文件、未写 manifest、未动训练进程。
