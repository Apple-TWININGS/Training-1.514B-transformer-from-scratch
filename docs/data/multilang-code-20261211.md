# 多语言代码补充（C++ / Java / Go / Rust）— 2026-12-11

> 机器：002（`autodl-container-304c4b8481-b1c13239`，112 核 / 1TB 内存，`/root/autodl-tmp` 124G 可用）。
> 输出：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/extra_multilang_code/{cpp,java,go,rust}/clean__part-000.bin`
> 统计：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/_multilang_stats.json`（78,413 B，含每语言 20 条样本）
> tokenizer：`/root/autodl-tmp/tokenizer65k/tokenizer.json`，EOS=1（`<|eos|>`），PAD=0（`<|pad|>`），vocab 65,536，uint16。
> **未改动** `ckpt_v7_full` 及任何训练进程；**未 commit**；未触碰其他桶。

## 0. 一句话结论

四语言共 **610.07M 内容 token（不含 EOS）/ 265,717 篇 / 1.22 GB**，落成 4 个单片 bin；含 EOS 共 **610.33M token**。
**四语言全部达标**（C++ 200.00M / Java 150.07M / Go 130.00M / Rust 130.00M），**缺口 0**。
逐片校验 5 项全 PASS：`size//2 == tokens_incl_eos`、`EOS 数 == 文档数`、`内容 token + EOS == 文件 token`、空文档 0、最短文档 200 token。
这批数据正好补上 `code-clean-20261211.md` §0 估算的 **≈608M** C++/Java/Go/Rust 缺口。

## 1. 接力说明（上一任为何"失败"）

上一任的产物**数据部分是完整的**，只是收尾崩了：

- 四条 bin 于 06:37–06:38 全部写盘成功，`_stats/*.json` 也已写；
- 崩溃点 `ml_build.py:554` 是**纯格式化 bug**：`100 * stats["drop_rate"]`，而 `drop_rate` 是 dict，抛 `TypeError: unsupported operand type(s) for *: 'int' and 'dict'`；
- 该行在写盘、写 stats **之后**执行，所以只丢了汇总 JSON 和报告，**没有丢数据**；`_multilang_stats.json` 当时确实不存在（父代理看到"空"即此时窗口）。

本轮做的事：① 修掉该 bug（`stats["drop_rate"]["docs"]`，`ast.parse` 通过）；② **不信任原代码路径，写独立校验器重算**；③ 生成 `_multilang_stats.json`；④ 独立重采 20 样本/语言；⑤ 本报告。

## 2. 数据源与 license 口径

| 项 | 值 |
|---|---|
| 数据集 | `AI-ModelScope/starcoderdata`（`bigcode/starcoderdata` 的镜像 = The Stack v1.2 去重版） |
| 下载通道 | `hf-mirror.com`（HF_ENDPOINT），共下 10 个 parquet / **3.2 GB** 到 `/root/autodl-tmp/_ml/pq/` |
| 实际取用 | 每语言**仅用 shard-00 一个分片**（1.3× 目标已够，`ml_build.py` 自动停止拉取后续分片） |
| license 依据 | 上游 StarCoderData 已做 opt-out + permissive-license 过滤（BigCode 侧完成） |
| **license 可复核性** | ⚠️ **本地 parquet 无 license 列**（schema 只有 `content / id / max_stars_repo_name / max_stars_repo_path / max_stars_count`），**无法逐文件复核** license 字段；本地只做 license 头文本剥离（规则 1） |

> **GPL/AGPL/LGPL 丢弃**：只能依赖上游 StarCoderData 的 permissive-only 过滤，本轮**无法在本机二次证伪**。若要求"逐文件可证"，需要换带 `license` 列的 The Stack v2 或 `bigcode/the-stack-dedup`（含 `detected_license` 字段），成本另计。

## 3. 清洗规则（与现有代码桶对齐）

| # | 规则 | 实现口径 |
|---|---|---|
| 0 | 剥 The Stack 元数据标签 | 头部 `<reponame>` / `<filename>` / `<gh_stars>` 标签剥掉；**filename 保留作 test 判定信号**，不写入正文 |
| 1 | license 头剥离 | 前 40 行内命中 license/copyright/SPDX/GPL/Apache/本作品采用 等 30+ 标记 → 剥顶部连续头块（含注释外壳/空行，不剥 `"""` `'''` docstring 开头） |
| 2 | test 文件丢弃 | 路径命中 `tests?/spec/__tests__/test_/conftest`；或前 40 行正文命中通用 pytest/unittest/mock/`class Test`/`def test_` | 语言专项：Java `org.junit`/`@Test`/`*Tests`/`extends TestCase`；Go `package *_test`/`"testing"`/`func Test*`/testify；Rust `#[test]`/`#[cfg(test)]`/`mod tests`；C++ gtest/gmock/catch/doctest/Boost.Test/`TEST(` |
| 3 | 碎片丢弃 | 清洗后 **<8 个非空行 或 <200 token**（含空文档） |
| 4 | 中段开头丢弃 | 首个非空行：以 `)]},;:=+*&|<>?.` 开头 / `else|elif|catch|finally|except|end` 开头 / 闭括号多于开括号 / 行首缩进 / 含 U+FFFD |
| 5 | 精确去重 | `sha1(清洗后文本前 4KB + "\|" + token 数)`，文档顺序保留首篇 |
| 6 | 编码 | 同一 tokenizer65k 重新 encode → uint16，每篇后写 EOS=1，单语言单片封顶目标 token |

## 4. 交付总表（token 口径：内容，不含 EOS）

| 语言 | 目标 | **内容 token** | 含 EOS token | 文档数 | 字节 | tokens/byte | 达标 | 分片 |
|---|---:|---:|---:|---:|---:|---:|:--:|---|
| C++ | 200.00M | **200,002,543** | 200,067,953 | 65,410 | 400,135,906 | 0.4998 | ✅ | 1 |
| Java | 150.00M | **150,065,521** | 150,162,540 | 97,019 | 300,325,080 | 0.4997 | ✅ | 1 |
| Go | 130.00M | **130,000,387** | 130,056,677 | 56,290 | 260,113,354 | 0.4998 | ✅ | 1 |
| Rust | 130.00M | **130,000,062** | 130,047,060 | 46,998 | 260,094,120 | 0.4998 | ✅ | 1 |
| **合计** | 610.00M | **610,068,513** | **610,334,230** | **265,717** | **1,220,668,460** | 0.4998 | ✅ | 4 |

> 内容 token + EOS 数 = 含 EOS token：`610,068,513 + 265,717 = 610,334,230` ✓；`1,220,668,460 // 2 = 610,334,230` ✓。
> C++ 比目标多 2,543 token（0.001%）：封顶逻辑是"内容 token 累加跨过目标后停止"，末尾整篇不再截断，避免切碎文档。

## 5. 校验（独立校验器，不复用 `ml_build.py` 的判定路径）

| 语言 | `size%2==0` | `size//2==含EOS` | `EOS数==文档数` | 空文档 | 连续 EOS | 首 token≠EOS | 末 token=EOS | id ∈ [0,65536) | 最短文档 |
|---|:--:|:--:|:--:|--:|:--:|:--:|:--:|:--:|--:|
| C++ | ✅ | ✅ | ✅ 65,410 | 0 | 无 | ✅ | ✅ | ✅ | 200 |
| Java | ✅ | ✅ | ✅ 97,019 | 0 | 无 | ✅ | ✅ | ✅ | 200 |
| Go | ✅ | ✅ | ✅ 56,290 | 0 | 无 | ✅ | ✅ | ✅ | 200 |
| Rust | ✅ | ✅ | ✅ 46,998 | 0 | 无 | ✅ | ✅ | ✅ | 200 |

全 PASS（`all_ok=true`），`gaps={}`。SHA-256（供训练侧校验）：

```
cpp   dae54690773605627c79edb17ff148b6e9c2415e7083954d61a40ad076ab5760
java  6994d13ef231a73d56a51d61a0afccc0111a10eb39d3fb0254bb28dc58946d12
go    65417419e2db268feea457b6e567042e5ac33d226dd2e7df4f12f27c45ab57a5
rust  98b7d10598b4339f9be202e7f5753e77f27cc2d2ca110ce0148b59f9f5000c28
```

## 6. 丢弃分布（全量精确 · 文档数）

| 原因 | C++ | Java | Go | Rust |
|---|---:|---:|---:|---:|
| 输入文档 | 132,366 | 230,711 | 195,856 | 153,386 |
| license 剥头（**不丢篇**） | 50,103 篇 / 1,017,468 行 | 59,168 篇 / 855,403 行 | 38,744 篇 / 384,173 行 | 16,898 篇 / 184,731 行 |
| test 丢弃 | 10,086（路径 2,704 / 正文 8,755） | 28,409（6,285 / 27,000） | 35,178（7,851 / 33,954） | 15,808（3,391 / 14,087） |
| 碎片丢弃 | 18,096（<200tok 13,678 / <8行 4,418） | 44,024（33,714 / 10,310） | 29,022（22,063 / 6,959） | 26,151（14,904 / 11,247） |
| 中段开头 | 3,252（缩进 2,795 / 标点 333 / UTF8 95 / 括号 27 / 续关键字 2） | 1,374（1,062 / 106 / 196 / 10 / 0） | 563（519 / 37 / 3 / 4 / 0） | 397（314 / 43 / 26 / 14 / 0） |
| 精确重复 | 2 | 0 | 3 | 0 |
| **过滤后池** | **100,932 篇** | **156,904 篇** | **131,093 篇** | **111,030 篇** |
| 截断进 bin（封顶） | 65,410（64.8%） | 97,019（61.8%） | 56,290（42.9%） | 46,998（42.3%） |

> 各原因**可重叠**（一篇可同时命中 test 与碎片），故分项相加与池数差 0–3 篇；
> 过滤后池 token（脚本日志，仅四舍五入误差）：C++ ≈312.6M、Java ≈239.8M、Go ≈303.7M、Rust ≈302.9M，合计 ≈1,059M，按目标截断后交付 610.07M。
> 字符保留率（精确）：C++ 82.42%、Java 78.19%、Go 80.36%、Rust 90.62%。
> **口径提醒**：`_stats/*.json` 的 `input.tokens_per_char` 有除零口径瑕疵（分子是截断后 token、分母是过滤后全池字符），故本报告不使用该字段；`drop_rate.tokens_est` 实际等价于"1 − 字符保留率"，可作 token 级近似。

## 7. 文档长度分布（内容 token，进 bin 后）

| 语言 | min | p10 | p50 | p90 | max | mean |
|---|---:|---:|---:|---:|---:|---:|
| C++ | 200 | 300 | 1,041 | 5,872 | 1,020,250 | 3,057 |
| Java | 200 | 268 | 708 | 2,977 | 379,767 | 1,546 |
| Go | 200 | 288 | 875 | 3,774 | 535,979 | 2,309 |
| Rust | 200 | 321 | 1,121 | 5,293 | 577,250 | 2,766 |

> 最长文档是合法的超大单文件（生成式 pb/合并源文件），未做二次切分——与现有代码桶口径一致。

## 8. 样本（每语言 20 条，全文见 `_multilang_stats.json`）

每语言 20 条**等距抽样**（按文档序号均匀分布，覆盖头/中/尾），字段 `doc_index / doc_frac / tokens / text`（text 截断 300 字符）。各取 2 条示例：

**C++**（`doc 0`，1,048 tok）
```cpp
using namespace std;
bool Button_Events::handle_button_event_game (string button_event, Window* parent_window, bool& window_opened_on_top) {
    if (button_event == "game_over") {
        Window_Manager::close_all_windows();
        if (Game::is_score_high()) {
```

**C++**（`doc 3443`，502 tok）
```cpp
#pragma once
#include<utility>
namespace pnc {
	template <
		typename TVectorRef,
		typename TVector = std::remove_reference_t<TVectorRef>,
		typename TConstant = typename TVector::data_type,
```

**Java**（`doc 0`，1,548 tok）
```java
package org.dashbuilder.dataset;

import java.util.List;
import java.util.ArrayList;

/**
 * A set of constraints over the structure of a DataSet instance.
 */
public class DataSetConstraints<T> {
    public static final int ERROR_COLUMN_TYPE = 100;
```

**Java**（`doc 5106`，770 tok）
```java
package gov.ca.cwds;

import edu.umd.cs.findbugs.annotations.SuppressFBWarnings;
import gov.ca.cwds.rest.api.domain.PerryException;
import gov.ca.cwds.rest.api.domain.auth.UserAuthorization;
```

**Go**（`doc 0`，583 tok）
```go
package codebuild

import (
	"github.com/awslabs/goformation/v4/cloudformation/policies"
)

// Project_VpcConfig AWS CloudFormation Resource (AWS::CodeBuild::Project.VpcConfig)
```

**Go**（`doc 2963`，2,922 tok）
```go
package web3

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"crypto/sha256"
```

**Rust**（`doc 0`，1,430 tok）
```rust
use crate::interactive::{
    widgets::{
        Entries, EntriesProps, Footer, FooterProps, Header, HelpPane, HelpPaneProps, MarkPane,
        MarkPaneProps, COLOR_MARKED,
    },
    AppState, DisplayOptions, FocussedPane,
};
```

**Rust**（`doc 2474`，220 tok）
```rust
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Deserialize, Serialize)]
pub struct Peer {
    pub peer_id: Vec<u8>,
    pub keypair: Vec<u8>,
}
```

样本质量：4 语言均为**完整可编译单元级别的真实源码**（含 package/imports/类型定义），无 test 残留、无 license 头、无中段截断开头。

## 9. 已知瑕疵与风险（须知）

1. **单分片取样**：每语言只用 shard-00（~1GB/片）。已实测该分片**仓库名非有序、近似乱序**（C++ shard-00 含 **67,350 个唯一 repo** / 132,366 篇，约 2.0 篇/repo；Java 131,443 repo；Go 103,326；Rust 61,742），因此仍是**准随机 repo 切片**，不是"按字母表前段"的偏置切片。残余风险：同 repo fork 的**近重复**（非全文精确重复）无法用 sha1 去掉，这是 The Stack 的固有属性。
2. **BOM / CRLF 残留**：少量文件带 UTF-8 BOM（解码可见 `\ufeff`）或 CRLF 行尾，属正常源文件形态，会各占 1–2 token；未强制归一化（现有代码桶规则也未要求）。
3. **license 只能依赖上游**（见 §2），无法逐文件复核；若有硬性 GPL 排除要求，需换带 `detected_license` 的 v2 源重做。
4. 文档未按函数边界切分，超大单文件（最大 1.02M token）保留原样。

## 10. 文件清单与复现

```
corpus-v2-full-v8ianneal-fixed2/
├── _multilang_stats.json                     78,413 B  ← 本任务交付统计（含 20 样本/语言）
└── extra_multilang_code/
    ├── cpp/clean__part-000.bin               400,135,906 B
    ├── java/clean__part-000.bin              300,325,080 B
    ├── go/clean__part-000.bin                260,113,354 B
    ├── rust/clean__part-000.bin              260,094,120 B
    └── _stats/{cpp,java,go,rust}.json        每语言完整过滤账 + 随机 20 样本
```

002 上的脚本：`/root/autodl-tmp/_ml/` — `ml_dl.sh`（下载）、`ml_build.py`（清洗+编码，已修 bug）、`validate_ml.py`（独立校验）、`aggregate_ml.py`（汇总）。

```bash
# 复现（002）
python ml_build.py --lang cpp  --target 200000000 --workers 24
python ml_build.py --lang java --target 150000000 --workers 24
python ml_build.py --lang go   --target 130000000 --workers 24
python ml_build.py --lang rust --target 130000000 --workers 24
python validate_ml.py && python aggregate_ml.py
```

耗时：每语言 164–172 s（24 worker，含 parquet 解析 + 过滤 + 编码），四语言合计 ≈11.3 min 计算 + 3.2GB 下载。

## 11. 结论与建议

- 610M 多语言代码**已交付并独立校验通过**，可直接并入 v8i-anneal 配比；建议按语言桶整体采样，不与 `replay_code`（≈99.85% Python）混切。
- 若后续要提高质量：① 换 `the-stack-dedup`（带 `detected_license`）做逐文件 license 复核；② 跨 shard 混合取样降低 fork 近重复；③ 按函数/AST 边界打包提升样本密度。三者均需新增 1–3 小时，本轮未做（目标已达标且 2 小时预算内）。
