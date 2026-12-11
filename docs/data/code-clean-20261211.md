# 代码桶清洗（replay_code / new_foreign_code）— 2026-12-11

> 机器：002（`autodl-container-304c4b8481-b1c13239`，112 核 / 1TB）。
> 源（**只读**）：`/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d/{replay_code,new_foreign_code}/`（uint16 token 流，EOS=1，tokenizer `/root/autodl-tmp/tokenizer65k/tokenizer.json`）。
> 输出（**新目录**）：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/{replay_code,new_foreign_code}/clean__part-*.bin` + `_code_clean_stats.json`、`_code_lang_stats.json`。
> 未改动源目录、未 commit、未触碰正在跑的 ① 训练进程。

## 0. 一句话结论

两个代码桶清洗后 **947,996 篇 / 1,519.44M token**（原 1,134,754 篇 / 1,980.60M），保留率 **83.5% 文档 / 76.7% token**；12% 权重（763.2M）下 **0.502 遍**，无重复学习风险。
**v2 的 test↔source 配对与 repo 级路径去重无法实现**：bin 里没有路径/仓库元数据（纯 uint16 流）。**语言真相是 ≈99.85% Python**（JS/TS 0.005%、C/C++ 0.02%、Java/Go/Rust 0.004%），"Python+JS 60% / 四语言 40%"无法用再平衡达成，需另补约 **608M token** 的 C++/Java/Go/Rust 语料。

## 1. 规则（已实现）

| # | 规则 | 实现口径 |
|---|---|---|
| 1 | license 头剥离 | 前 30 行内命中 license/copyright 等 30+ 标记 → 删除顶部连续头块（含 shebang/coding/空行/注释外壳；不删 docstring 开头），再清掉顶部残余 license 散文行 |
| 2 | test 文件剔除 | 剥 license 后看**前 3 行**：`test_`/`tests/`/`spec/`/`__tests__`/`test.py`/`.test.js`/`conftest`、`import pytest|unittest|mock`、`class Test*`/`def test_*`、"Tests for" docstring → 整篇丢弃 |
| 3 | 文件级去重 | `sha1(清洗后文本前 4KB + "\|" + token 数)`，文档顺序保留第一篇（全桶全局去重） |
| 4 | 碎片丢弃 | 清洗后 <8 个非空行 或 <200 token |
| 5 | 中段开头丢弃 | 首个非空行：以 `)]},;:=+*&|<>?.` 开头 / `else|elif|catch|finally|except|end` / 闭括号多于开括号 / 有行首缩进 / 文本含 U+FFFD → 丢弃（逐篇统计丢因） |
| 6 | 编码一致 | decode → 过滤 → 用**同一 tokenizer65k** 重新 encode → uint16，每篇后写 EOS=1（源 replay_code 的 id 来自另一版 BPE，重编码后全部归一为 tokenizer65k 规范 id） |

v2 追加规则（按 lead 要求 v2-lite 执行）：
- test↔source 配对、repo 级路径去重：**不可实现**，见 §4；
- 语言统计/再平衡：只统计与报告，不改 token 数，见 §4.3/§5；
- 函数边界打包：跳过（需 parser，实现+验证 >20 分钟；且语料 99% 为 Python，收益有限）。

## 2. 清洗前后总表

| 项 | replay_code 前 → 后 | new_foreign_code 前 → 后 | 合计 前 → 后 |
|---|---:|---:|---:|
| 文档数 | 369,899 → **253,376** | 764,855 → **694,620** | 1,134,754 → **947,996** |
| token（内容，不含 EOS） | 1,199.63M → **815.49M** | 780.97M → **703.95M** | 1,980.60M → **1,519.44M** |
| 保留率（doc / token） | 68.50% / 67.98% | 90.82% / 90.14% | 83.54% / 76.72% |
| 中位文档长度 | 2,303 → **2,295** | 839 → **830** | — |
| p10 / p90（清洗后） | 520 / 7,139 | 394 / 1,941 | — |
| 分片 | 4×200M + 1×15.5M | 3×200M + 1×104.0M | 9 片 |

> token 口径：文档内容（**不含 EOS**），源值=源 token 数；清洗后值=tokenizer65k 重编码后的规范 token 数。逐片校验：`EOS 数 == 文档数` 且 `文件 token 数 == 内容 token + EOS 数`，9 片全部 PASS。

## 3. 丢弃/剥除分布（全量精确）

| 原因 | replay_code | new_foreign_code | 合计 |
|---|---:|---:|---:|
| license 剥除（**不丢篇**） | 154,596 篇（41.8%）、1,474,542 行、≈19.44M token | 49,822 篇（6.5%）、343,148 行、≈3.95M token | 204,418 篇（18.0%）、1,817,690 行、≈23.39M token |
| test 丢弃 | 35,102 篇 / 113.91M token | 67,942 篇 / 70.76M token | 103,044 篇 / 184.67M token |
| 中段开头丢弃 | 72,621 篇 / 260.79M token | 837 篇 / 0.93M token | 73,458 篇 / 261.73M token |
| 　└ indent / utf8 / unbal / punct / contkw | 55,782 / 6,514 / 4,335 / 4,250 / 1,740 | 394 / 114 / 66 / 263 / 0 | 56,176 / 6,628 / 4,401 / 4,513 / 1,740 |
| 碎片丢弃 | 8,800 篇 / 1.76M token | 1,051 篇 / 0.43M token | 9,851 篇 / 2.19M token |
| 文件级重复 | **0 篇** | 405 篇 / 0.49M token | 405 篇 / 0.49M token |

> 说明：审计说的 replay_code "7.8% 文件级重复"是**前 64-token 近重复**；全文精确重复实测≈0，与审计 §3.6"大桶全文精确重复 0.00–0.05%"一致。
> 账目差：1,980.60M − 1,519.44M = 461.16M，其中 test 184.67 + midstart 261.73 + short 2.19 + dup 0.49 = 449.08M，其余 ~12M 为源/重编码 token 口径差与 license 估计误差。

## 4. v2 三条限制（实测证据）

### 4.1 test↔source 配对不可行（bin 无 path/repo 元数据）

- 证据 1：`/root/_build_replay_code_clean.py` 从 `/root/autodl-tmp/corpus-v21/{code_add,dl_code2}` 的 **.bin** 用 `np.fromfile(uint16)` 直接切 token 写回；`new_foreign_code` 来自 `new_ext/bins` 的 .bin。整条上游链路（corpus-v21/*、v8h/*、new_ext/bins/*）**只有 uint16 bin，没有带 path 的 jsonl/manifest**。
- 证据 2：解码抽样 250 篇/桶：首行约 **0.4%** 是 `# path` 式路径注释，正文不含 repo/文件路径；无法按 repo 前缀把 `tests/` 与同目录源码配对。
- 证据 3：若仅按 import 模块名做内容匹配，跨 repo 误配率高，会把不相关 test 拼进 source，不建议在切 A 前做。

**若未来拿到带 repo 路径的原始 jsonl（如 starcoderdata 原始数据）可做真配对**：
- test 文件先过 license 剥离 + 中段开头 + 碎片后：replay 存活 **87.2%**（抽样 6.97M/8.00M token，20.5% test 有 license 头被剥、11.5% 中段开头被丢、1.4% 碎片）；foreign 存活 **99.9%**。
- 配对上限 **+169.9M token**（replay +99.2M + foreign +70.7M），即 1,519.44M → ≈1,689.3M；文档数不会暴涨——test 并入 source 后独立文档数最多 **-103,044 篇**（若 test 当独立文档保留则 +103,044 篇，但那不是配对定义）。

### 4.2 repo 级去重：只能做全文精确去重

- `vendor/`、`build/`、`dist/`、`node_modules/`、`.git/`、`third_party/` 路径整段剔除：**无路径，无法执行**（无法量化）。
- 精确全文去重实测：**replay 0 token，foreign 0.49M token（0.07%）**；审计的 7.8% 是前缀近重复，不适用全文 sha1。

### 4.3 语言分布真相：≈99.85% Python

内容语法分类（无扩展名/无路径，每篇解码前 1200 token 打分）+ 独立标记复核（跨全桶每桶约 2.5 万篇抽样，12.9 万/11.0 万篇）：

| 语言 | 清洗后 token | 占比 |
|---|---:|---:|
| Python | 1,517,132,375 | **99.848%** |
| JS/TS | 75,929 | 0.005% |
| C/C++ | 328,456 | 0.022% |
| Java | 7,886 | 0.0005% |
| Go | 8,392 | 0.0006% |
| Rust | 1,818 | 0.0001% |
| 其他（HTML/SQL/shell/文本） | 1,885,519 | 0.124% |

复核（首 1500 token 独立标记）：
- replay：严格 Python 标记 64.29% + 未严格命中但含 Python 特征 34.55% = **98.84%**；`#include` 全桶抽样仅 **16 篇/129,057 篇**；JS 特征 1 篇。
- foreign：68.18% + 31.19% = **99.36%**；`#include` 12 篇/110,221 篇；JS 特征 3 篇。
- 结论：审计中 "Python/JS/C++ 混合" 不成立——Mozilla/Bitcoin 相关内容主要是 **license 头**与 **Python 测试框架**；这两个桶实质是 Python-only 桶。

**语言再平衡（Python+JS→60%、C++/Java/Go/Rust→40%）无法实现**：四语言合计仅 0.35M token（0.023%）。40%×763.2M = 305.2M 权重，需要约 **880 遍**，不可能；若要在 1 遍内凑出 40% 质量占比，需另补约 **607.8M token** 的 C++/Java/Go/Rust 语料。

## 5. 权重与遍数（供切 A 核对）

代码桶最终 **1,519.44M token**（6.36B 采样预算）：

| 代码权重 | 权重 token | 遍数 = 权重 / 1,519.44M |
|---:|---:|---:|
| 8% | 508.8M | 0.335 |
| 10% | 636.0M | 0.419 |
| **12%（当前）** | **763.2M** | **0.502** |
| 15% | 954.0M | 0.628 |
| 20% | 1,272.0M | 0.837 |
| 23.9% | 1,520.0M | 1.000 |

> 12% 下只跑 0.50 遍，不存在重复学习；若想 1 遍，代码权重需提到 **23.9%**（1.52B）。

## 6. 20 篇留存样本（前 200 字符）

> 随机抽样（全桶按篇均匀），完整 20 篇/桶见 `_code_clean_stats.json` 的 `buckets.*.samples`。

**replay_code（10 篇）**
```
[0] tok=1564  """SQLAlchemy util functions.""" from contextlib import contextmanager import logging import time from .const import DA
[1] tok=431   from chainer importformat(self.id), [Register(STATUS_LINK), Float, Float] )) for kex, value in l   ← 内部粘连（见 §7）
[2] tok=1643  # -*- coding: utf-8 -*- """ *************************************************************************** Raster data=u
[3] tok=1034  # -*- coding: utf-8 -*- import numpy as np import pytest from pandas._libs.tslib import iNaT import pandas as pd
[4] tok=5038  #-*- coding: utf-8 -*- import os DEBUG = True TEMPLATE_DEBUG = DEBUG ADMINS = ( # ('Your Name', 'your_email
[5] tok=8563  from __future__ import unicode_literals import json import re from .common import Info) double_clicks = 0
[6] tok=343   # -*- coding: utf-8 -*- """ sphinx.builders ~~~~~~~~~~~~~~~ Builder superclass for all builders. impor
[7] tok=4534  \x9f\xb0\xf9\x10\x1c\x30\x7f\x7e\x2d\xe2\xd9\x36\xdc\xf7\xf4\x43\ \xae\xf2\xaa\xd0\x69\xb8\x7b\xd1\x43\xf8\xef\x03   ← 转义 dump（见 §7）
[8] tok=4043  import os import numpy as np import pandas as pd from tyssue import config, Sheet, SheetGeometry from tyssue.generat
[9] tok=3601  from pygame.locals import K_1text to HTML converter in Python. Usage: ./markdown.py textfile.markdown Calling:   ← 内部粘连
```

**new_foreign_code（10 篇）**
```
[0] tok=631   #! /usr/bin/python ''' Given numRows, generate the first numRows of Pascal's triangle. For example, given numRows = 5,
[1] tok=882   # -*- coding: UTF-8 -*- ''' SECTION - IMPORTS ''' import multiprocessing import datetime import requests
[2] tok=1742  import pygame # works best with error #  ## #   ## #   # #   wayne w #colours black = [ 0, 0, 0 ] white = [255,255
[3] tok=467   from django.conf.urls import url # # This contains the link for the app to communicate to. Not accessable from website. #
[4] tok=2211  # -*- coding:utf-8 -*- ''' Library for generating XML as a stream without first building a tree in memory. Basic usage::
[5] tok=649   # -*- coding: utf-8 -*- import os import shutil from radric.exceptions import OSException class Writer(object)
[6] tok=1242  import os from configparser import ConfigParser from os.path import isfile from os.path import join PLATFORM_CONFIG_NAM
[7] tok=1683  # Unit 6: Fun with Words """ A portmanteau word is a blend of two or more words, like 'mathelete', which comes from 'math
[8] tok=905   import copy from crontab import CronTab import logging import time class Scheduler(object): """Runs at a regul
[9] tok=1018  #!/usr/bin/env python import xmltodict import re from datetime import datetime, timedelta from argparse import ArgumentPar
```

## 7. 风险与已知缺陷

1. **文档内部粘连无法修复（源格式缺陷）**：源 bin 是多文件 token 打包（文件间无换行分隔），同一篇文档内部会出现 `from chainer importformat(self.id)`、`from pygame.locals import K_1text to HTML converter` 这类行中拼接；规则 5 只能丢弃"整篇从行中开始"的文档，**无法修复文档内部**。20 篇抽样中 2 篇可见。这是源语料生成方式（v8i4 打包）的固有问题，需重新从原始文本按文件边界切分才能根治。
2. **转义 dump 残留**：前 800 token 含 ≥4 段连续 `\xNN` 的文档 replay 占 **3.67% 篇 / 4.11% token**、foreign 占 0.22%/0.30%。多数是二进制转义串（hexdump/恶意样本解码器字符串），部分是合法 Python `bytes` 字面量，未剔除；如需更干净可加第 7 条过滤（代价是误删少量 malware 分析类代码）。
3. **无路径元数据**：无法做 repo 配对、vendor/build/dist/node_modules 剔除、按扩展名统计语言；语言为内容启发式（Python 占比误差约 ±0.5pp）。
4. **去重口径**：`sha1(前 4KB + token 数)` 只抓全文精确重复；裁剪/拼接不同的近似重复不算 dup。
5. **函数边界打包未做**：需 parser/函数切分，>20 分钟且 Python-only 收益有限，按任务允许跳过。
6. **test 判定只看前 3 行**（按任务口径）：测试内容但前 3 行无 test 线索的文档会保留；审计广口径（2KB 内容含 unittest/pytest/TestCase 等）约 39%，远大于本口径，二者不要混用。

## 8. 产物与复现

- 清洗 bin：`corpus-v2-full-v8ianneal-fixed2/{replay_code,new_foreign_code}/clean__part-*.bin`（9 片，均校验通过）。
- 校验：逐片 `EOS==docs`、`size/2==tokens+docs` 全 PASS；另抽 1,800 篇做 `encode(decode(ids))==ids` 往返校验，**0 失配**（输出 id 已是 tokenizer65k 规范 id）。
- 统计：`_code_clean_stats.json`（含 v2 限制/语言/权重/逐桶样本）、`_code_lang_stats.json`。
- 脚本：`/root/autodl-tmp/fix2_work/clean_all.py`（清洗+并行+归并+校验）、`lang_stats.py`（语言）、`pair_est.py`（配对上限）、`check_lang2.py`（标记复核）、`junk_scan.py`（转义 dump）、`v2_stats.py`（汇总）、`verify_rt.py`（往返校验）。
- 源目录全程只读；输出为新目录；未 commit；清洗与 ① 训练 2 进程并行，训练进程（`_train_1b_v2_smoke.py`，PID 445977/445978）全程在跑、未重启。
