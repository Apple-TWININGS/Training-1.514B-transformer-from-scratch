# cpt_v19 — old_mnbvc 软广强规则过滤 + old_core_code license/secret 行级掩码 — 2026-12-21

> 机器：002。源（只读）：`/root/autodl-tmp/corpus-knowledge-cpt/cpt_v18_mix/`（`old_mnbvc` 22 shards 符号链接自 cpt_v17_mix/mnbvc；`old_core_code` 4 shards 链接自 cpt_v17_mix/core_code）。
> 输出：`/root/autodl-tmp/corpus-knowledge-cpt/cpt_v19/`（`old_mnbvc/`、`old_core_code/`、`manifest.json`、`_v19_stats.json`、`_v19_qa20.json`）。
> tokenizer：`/root/autodl-tmp/tokenizer65k/tokenizer.json`（vocab 65,536，EOS=1，uint16）。**未动源、未训练、未 commit。**
> 用户确认：CWT 剔除；其他桶过滤/掩码后重新抽检 → 本报告为 `old_mnbvc` / `old_core_code` 两个桶的 v19 清洗。

## 0. 一句话结论

| 桶 | 输入 docs / tokens | 输出 docs / tokens | 变化 |
|---|---:|---:|---:|
| **old_mnbvc**（整篇丢软广/招生/设备推销/SEO） | 1,426,253 / 827,493,447 | **1,344,668 / 778,045,927** | −81,585 docs（5.72%）/ −49,447,520 tok（5.98%） |
| **old_core_code**（行级 `<MASKED>` license/secret + re-tokenize） | 615,352 / 619,729,163 | **615,352 / 617,558,675** | −2,170,488 tok（0.35%）；掩码 206,321 行 / 75,174 docs；0 篇丢弃 |
| **合计** | 2,041,605 / 1,447,222,610 | **1,960,020 / 1,395,604,602** | |

全部 shard 独立校验 PASS（`EOS 数==文档数`、`size==tokens×2`、末 token=EOS、无相邻 EOS）；两桶各抽检 20 篇：`old_mnbvc` 0 篇命中强规则、`old_core_code` 0 篇残留 license/secret 行（1/20 篇可见 `<MASKED>`，与全量掩码文档率 12.2% 一致）。
`manifest.json` 仅含本次两个 profile（`old_mnbvc`、`old_core_code`）；其它 v18 桶（new_*、old_wiki/old_en/old_math/old_multicode）未由本报告改动，cpt_v19 其余目录/合册由 lead 汇总。

## 1. 交付物

```
002:/root/autodl-tmp/corpus-knowledge-cpt/cpt_v19/
├── manifest.json / manifest.mnbvc_code.json
├── _v19_stats.json                    (两桶全部统计+规则; 含 mnbvc_filter/ code_mask 明细)
├── _v19_qa20.json                     (独立校验 + 两桶各 20 篇抽检)
├── old_mnbvc/  22 shards, 与源同名 v8i2_mnbvc_clean__new_zh_mnbvc-000..022.bin
│              合计 1,344,668 docs / 778,045,927 tok / 1,556,091,854 B
└── old_core_code/  4 shards: clean__part-000..003.bin
               合计 615,352 docs / 617,558,675 tok / 1,235,117,350 B
```
- 分 shard 明细：
  - old_mnbvc 输出（前几 shard）：000 938,059 tok / 1,950 docs；001 23,937,995 / 53,709；002 49,899,897 / 94,158；003 1,065,781 / 1,196；004 67,309,548 / 109,266；… 22/22 verify ok，合计 778,045,927 tok / 1,344,668 docs（逐 shard 见 `_v19_stats.json`）。
  - old_core_code：000 175,037,143 / 174,587 docs；001 175,526,856 / 174,588；002 175,652,356 / 175,231；003 91,342,320 / 90,946；verify 全 ok。
- 脚本：`002:/root/autodl-tmp/corpus-knowledge-cpt/_v19_build/`（`v19_audit_mnbvc.py`、`v19_audit_code.py`、`v19_trial*.py` 本地、`v19_mnbvc_filter.py`、`v19_code_mask.py`、`v19_manifest_qa.py`、`v19_mask_audit.py`）；本地缓存 `.cache/v19/`。

## 2. old_mnbvc — 审计（400 篇均匀随机抽样；全池 1,426,253 docs）

抽样方法：按篇均匀（22 shards 按 doc 加权随机）；解码全文后套候选规则。单类候选命中（相互可重叠）：

| 候选组 | 命中 docs /400 | 观察 |
|---|---:|---|
| template（小编/下面就来/希望对…） | 6 | [21] 扫地机器人软文、[30] 飘窗装修 SEO、[61] 减肥、[136] 蜂蜜、[280] ML 教程、[337] 脑梗健康 SEO → 真假混合 |
| study_abroad（留学网/留学小编/中介…） | 0 | 样本无；仍保留在规则（lead 点名） |
| enroll（招生/报名/成考…） | 1 | [346] 武汉科技大学成人高考招生软文 → 真 |
| franchise（加盟/招商/代理…） | 2 | [200] 一点点奶茶加盟 → 真；[138] 体育页“加盟代理富力” → 误伤 |
| factory（我厂/本公司/厂家…） | 25 | 约 7–8 成是公司/设备软广；[179] 动漫、[203] 包装机械行业稿、[222] 中石油、[233] 家电稿、[287] 脑机接口、[292] mysql、[351] 永贵机修、[371] 投行、[377] 互联网+ 为正常新闻/技术文被宽词（本公司/生产厂家/我司/生产销售）误伤 |
| device（主营/产品特点/适用范围/批发/现货…） | 16 | [35] 岗亭、[187]/[211]/[261]/[301] 设备软文 → 真；[222] 油价文（“现货均价”）、[278] 股指文 → 误伤 |
| seo（有哪些/怎么办/最新版/延伸阅读/在线观看…） | 36 | 真假混合：[313]/[316] 盗版视频页、[343] 租车 SEO → 真；[32] 红酒新闻、[118] 论坛问答、[130] 森林灾害、[242] 区块链稿、[375] 体温计 tips → 误伤 |
| contact（电话/微信/QQ/二维码/扫码…） | 10 | 多误伤（[18] 二维码报道、[55] 联系方式、[181] 技术文、[260] 诺基亚新闻）；真：[74] 拼车站、[70] KTV 招聘、[399] POS 代理 |

**规则设计取舍**：试过“弱词组合”（我公司/本公司 + 产品/设备…；小编 + seo 等）——400 篇里误杀 87 篇（21.8% docs）且大量是正常新闻/技术文（阿斯顿马丁、阿斯顿、嵩山、工业革命、雷军专访、机器学习、区块链、诺基亚新闻、脑机接口、互联网+…）→ **弃用组合规则**，只保留“单条强短语命中即整篇 drop”的高精度强规则（lead 点名短语 + 样本验证过的真广告短语）。因此是 **高精度、召回偏保守**。

### 2.1 最终强规则（6 类，任一命中整篇丢；不命中则 token 原样拷贝，不重编码）

| 类别 | 代表短语（完整正则见 `_v19_stats.json.old_mnbvc.rules`） | 命中 docs（any） | 首命中 docs | 首命中 tokens |
|---|---|---:|---:|---:|
| A_intl_enroll | 出国留学网/留学小编/留学网/留学中介/留学规划师/留学顾问、招生简章/招生对象/招生老师/招生计划/招生热线/招生电话/报名热线/报名电话/报名从速/火热报名/名额有限/正在招生、成人高考/自考本科/学历提升 | 3,764 | 3,764 | 2,243,672 |
| B_franchise | 加盟代理/加盟费用/加盟条件/加盟优势/加盟热线/招商热线/招商加盟/诚招代理/代理加盟/火爆招商 | 3,514 | 3,506 | 2,376,547 |
| C_equip_sales | 我厂/本厂/厂家直销/厂家直供/厂家批发/厂家供应/源头厂家/工厂直销、主营产品/公司主营/专业从事/专业生产/主要生产/经销批发、支持定制/来样定制/非标定制/免费打样、终身售后/售后无忧、一站式采购、现货供应/现货销售 | 33,745 | 33,628 | 18,227,470 |
| D_contact_cta | 欢迎来电/欢迎垂询/来电咨询/咨询电话/订购热线/订购电话/服务热线/客服热线/24小时服务热线/联系电话、在线咨询/免费咨询/免费技术咨询、加微信/加我微信/微信号[:：]/微信咨询/微信同号/客服微信、QQ咨询/QQ[:：]\s*\d/QQ群/QQ号 | 12,233 | 10,652 | 6,979,814 |
| E_seo_template | 下面就来具体介绍/希望对大家有所帮助/希望对您有所帮助/希望对你有帮助/小编为大家（介绍）/下面小编/下面就来为大家/下面为大家详细介绍/小编就为大家/小编推荐、在线观看/高清完整版/免费下载/破解版/官方版/APP下载/正版下载/资源下载/免费观看、相关推荐/相关文章/推荐阅读 | 18,097 | 17,162 | 12,254,162 |
| F_company_claim | 本公司、经营范围 | 17,609 | 12,873 | 7,365,855 |
| **合计（首命中去重）** | | — | **81,585** | **49,447,520** |

（any 命中可跨类重复，不能相加；首命中为唯一归属，合计=81,585 docs / 49,447,520 tok。）

### 2.2 结果

- **drop 81,585 docs（5.72%）/ 49,447,520 tokens（5.98%）**；保留 **1,344,668 docs / 778,045,927 tokens**（保留 docs 94.28% / token 94.02%）。
- Drop Top（首命中）：C_equip_sales 33,628 docs / 18.23M tok；E_seo_template 17,162 / 12.25M；F_company_claim 12,873 / 7.37M；D_contact_cta 10,652 / 6.98M；A_intl_enroll 3,764 / 2.24M；B_franchise 3,506 / 2.38M。
- 22/22 shard `verify.ok`（size==2×tokens、EOS==docs、末 EOS、无相邻 EOS）。
- 耗时 32.7 s（12 worker；decode 827M tokens + 正则，纯 drop 不重编码）。
- **20 篇新抽检**（seed 20261295）：`docs_with_flag = 0/20`（强规则 0 命中），平均 937.4 token（最短 181，最长 5,827）。
  - 但**人工复核诚实备注**：20 篇里仍有约 6–7 篇带软广/推广气质而**未命中**强规则，如：`Apple浏览人数…点击“爱站数据”“Chinaz数据”`（站长统计 SEO 页）、`Hotels.com` 促销、`卓越柏奕府“奕”式产品…` 地产软文、`想赚外快的看这里！京科在线教育…` 招生推广、`2021中国SaaS大会…` 活动推广、`三和环境（上海）设计有限公司…` 公司介绍、`出乒乓球拍…出售` 交易帖、设备说明文等。说明：强规则**高精度但召回有限**；本轮按 lead“别误杀正常新闻/技术文”的要求没有加“我公司+产品/设备”这类弱组合（前面试验会误杀 20%+）。若允许再砍 1–3% 正常稿可再上弱组合；当前为保守版。
  - 其余正常内容示例：极智嘉 Geek+ 物流报道、建筑结构规范、清管阀技术、西游记解读、上海衍庆里建筑、精索静脉曲张科普、四色定理晶体研究、疫情通报、Steam 游戏随笔、乒乓球拍出售等。

## 3. old_core_code — 审计（160 篇均匀随机抽样；全池 615,352 docs / 619,729,163 tok）

160 篇抽样（line 级，`v19_audit_code.py`）：
- 含 license/copyright/SPDX/GPL 候选行：**11/160 docs、17 行**；例：`__copyright__ = '(C) 2012, Victor Olaya'`、`license="MIT",`、`LICENSE = "GPLv2"`、`__license__ = "BSD - see LICENSE file in top-level directory"`、`# Copyright 2002-2016, Robert Sedgewick and Kevin Wayne.`、`# This file is part of TensorArtist.`、`General Public License for more details.`、`copyright='Copyright 2015 Roberto Guido',`、`license_type=Gtk.License.GPL_3_0,`（初始候选也误把 `LICENCE` 文件名/`copyright.tex` 文件名等命中——属 license 相关行，掩码可接受）。
- 含 password/secret_key/api_key/accessKey 等敏感关键词行（去掉了 `pass` 关键字误报后，`v19_mask_audit.py` 精化）：**15/160 docs、37 行**；例：`def __init__(self, username, password, allow_insecure=False):`、`password = params.get("password")`、`storage_apiClient = asposestoragecloud.ApiClient.ApiClient(apiKey, appSid, True)`、`user = User(request.form['email'], request.form['password'])`、`password = forms.CharField(label=('Password'),`、`bcrypt.check_password_hash(admin.password, form.password.data)`、`from rest_framework.authtoken.models import Token`（token 仅出现在 import，**未**纳入掩码）、`# password` 等。
- 初版把 `pass` 当 password 前缀 → 大量误报（36 docs/106 行）；已改为 `password|passwd|passwort`，`pwd=os.getcwd()` 这类非口令行不掩码；`token`/`tokens`/`secret` 单字不列入（避免把 `tokenizer.tokenize()`、`tokens = [...]` 之类大面积掩掉；仅保留 `access_token|auth_token|client_secret|secret_key|access_key|api_key|private_key|credentials|Bearer …|BEGIN PRIVATE KEY`）。
- 精化规则在 160 篇上：**docs_masked 26/160（16.25%）**（lic 11、sec 15，both 0）；lic 17 行 + sec 37 行；被掩码 26 篇 tokens 25,204→24,655（−549）。

### 3.1 最终掩码规则（逐行；命中行整行替换为 `<MASKED>`）

- `LIC`（re.I）：`license/licence/licensed/licensing`、`SPDX`、`copyright`、`©`、`(c) 20xx`、`all rights reserved`、`permission is hereby granted`、`redistribution and use`、`without warranties`、`merchantability`、`fitness for a particular`、`GNU (General|Lesser|Affero)`、`GPL/LGPL/AGPL/MPL`、`Apache License`、`MIT License`、`BSD License`、`Mozilla Public License`、`This program is free software`、`This file is part of`、`See the License`、`Free Software Foundation`、`Eclipse Public License`、`Source Code Form`、`General Public License`、`Public License`。
- `SEC`（re.I）：`password|passwd|passwort`、`secret_key|secretkey|api_key|apikey|access_key|accesskey|access_token|auth_token|private_key|privatekey|client_secret|credentials?`（词边界）、`BEGIN … PRIVATE KEY`、`Bearer <10+ chars>`。
- 命中任一条的行 → 整行替换为 `<MASKED>`（保留行数/换行；不保留原缩进内容）；未命中行原样。
- 文档有 ≥1 行被掩码 → 整篇重新 tokenize（`add_special_tokens=False`，过滤 special id 0–3 后追加 EOS=1）；无掩码的文档**直接拷贝原 token 字节**（避免 drift）。
- 掩码后 doc <20 token 才丢（`MIN_TOK_AFTER=20`）；本次 **0 篇丢弃**（最短篇 107 token）。

### 3.2 结果

- **docs_masked = 75,174 / 615,352（12.21%）**；**lines_masked = 206,321**（LIC 45,580 行 + SEC 160,749 行 − 同行 both 8）；即 lic 行 45,572 distinct、sec 行 160,741 distinct。
- tokens：**619,729,163 → 617,558,675（−2,170,488，−0.350%）**；docs 数不变 615,352（0 篇丢弃）；masked docs 的 token 75,626,879 → 73,456,391（−2,170,488，与总量一致）。
- 分 shard：000 tokens 175,644,553→175,037,143（masked docs 21,313 / lines 57,832 / lic 13,093 / sec 44,740）；001 176,141,817→175,526,856（21,341 / 58,280 / 12,769 / 45,513）；002 176,278,518→175,652,356（21,506 / 59,735 / 12,904 / 46,833）；003 91,664,275→91,342,320（11,014 / 30,474 / 6,814 / 23,663）；4/4 verify ok（min_doc 139/107/130/110；no_adjacent_eos true）。
- 耗时 **134.4 s**（8 chunk 进程，逐 shard 两半并行；含 re-tokenize）。

## 4. 校验 + 抽检汇总（`_v19_qa20.json`）

| 桶 | shard verify | tokens | docs | QA 20 篇 |
|---|---|---:|---:|---|
| old_mnbvc | 22/22 ok | 778,045,927 | 1,344,668 | 0/20 强规则命中；平均 937.4 tok（181–5,827）；人工仍见 ~6–7 篇未命中软广（见 §2.2） |
| old_core_code | 4/4 ok | 617,558,675 | 615,352 | 0/20 残留 lic/sec 行；平均 1,003.4 tok；1/20 篇显示 `<MASKED>`（掩码率 12.2%，一致） |

- 每个 shard 校验项：`size == 2×tokens`、`EOS count == docs`、末 token=EOS、无相邻 EOS（最短文档见各表）；`manifest.total_train_tokens=1,395,604,602`、`total_docs=1,960,020` 与重读一致。
- code 抽检示例（前几篇）：`vc-mustplay small-board hex solver`、`from flask import Flask`、`def checksum_single_line(...)`、`from pyfluka...` 等正常 Python 代码，无 license/password 残留；第 15 篇可见 1 行 `<MASKED>`。
- 掩码 doc 示例（审计样本）：`__license__ = "BSD - see LICENSE file in top-level directory"` → `<MASKED>`；`# Copyright 2002-2016, Robert Sedgewick and Kevin Wayne.` → `<MASKED>`；`def __init__(self, username, password, ...)` → `<MASKED>`；`api_client = ApiClient(apiKey, appSid, True)` → `<MASKED>`。

## 5. 局限 / 建议

1. **old_mnbvc 强规则为高精度保守版**：只丢“lead 点名/样本验证过的强短语”，弱信号软广（如“爱站数据/Chinaz 站长统计页”、地产软文、活动推广、交易帖、设备说明文）仍会漏 ~若干%；如实见 §2.2 QA。若要更高召回，可再跑一轮弱组合（但 400 抽样上会多丢 20%+ 正常稿，需要 lead 授权阈值）。`QQ` 仅匹配 QQ 号/群/咨询形式（裸 `QQ` 会误伤 QQ 音乐/空间等技术稿）。
2. **old_core_code 掩码**：按行替换后这些行不可执行（预期）；未列 `token`/`tokens`/`secret` 单字，避免把 `tokenizer.tokenize()`、`tokens = [...]` 大面积掩掉——若要求更激进可加；`pwd=os.getcwd()` 不掩码。未改非掩码行的 id（原样拷贝），掩码行使其文档重编码 token 数下降 0.35%。
3. 未处理 `cpt_v18_mix` 其它桶（new_cwt/new_english/new_encyclopedia/new_reasoning/old_wiki/old_en/old_math/old_multicode）；本次未训练、未 commit。

## 6. 复现（002）

```bash
cd /root/autodl-tmp/corpus-knowledge-cpt/_v19_build
/root/miniconda3/bin/python -W ignore v19_audit_mnbvc.py     # 400 篇抽样审计
/root/miniconda3/bin/python -W ignore v19_audit_code.py      # 160 篇抽样审计
/root/miniconda3/bin/python -W ignore v19_mnbvc_filter.py    # 强规则过滤 22 shards (32.7s)
/root/miniconda3/bin/python -W ignore v19_code_mask.py       # 行级掩码+重编码 4 shards (134.4s)
/root/miniconda3/bin/python -W ignore v19_manifest_qa.py     # manifest/_v19_stats/_v19_qa20
```
