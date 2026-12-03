# agent_traj preview（12 条）

## sample 1（4553 字）

```
【任务】执行python D:\_ocr_shard2.py --root D:\from-laptop\books --shard 2 --of 3
【第1步】
调用：{"tool": "pwsh", "args": {"command": "Test-Path D:\\_ocr_shard2.py; Test-Path D:\\from-laptop\\books", "description": "Check script and books dir exist"}}
【观察】Error: SetNamedSecurityInfoW failed (Win32 5): grantWrite(D:\from-laptop)
【第2步】
思考：The sandbox failed to set ACL on the workspace dir. Hmm. "SetNamedSecurityInfoW failed (Win32 5): grantWrite(D:\from-laptop)". This is a sandbox ACL issue. There's a skill: diagnose-windows-sandbox-acl. Let me load it. Actually first maybe retry? The error suggests the harness failed to grant write on D:\from-laptop. Let me use the skill.
调用：{"tool": "skill", "args": {"name": "diagnose-windows-sandbox-acl"}}
【观察】Error: ENOENT: no such file or directory, open 'C:\Users\夜神月~1\AppData\Local\Temp\dsh-acl-skill-K3Tz9L\SKILL.md'
【第3步】
思考：The skill itself is missing. So we can't load it. Let me try diagnosing manually. First, check the ACL of D:\from-laptop. Actually the error occurred before running command — the sandbox setup for workspace-write mode failed to grant write ACL. Let me try to inspect ACLs using a read-only command? But read-only mode may also fail? Let's try. Actually, maybe I can run with danger-full-access approval? But approval policy is ask; the escalation requires user approval. Let me first diagnose: check…
调用：{"tool": "pwsh", "args": {"command": "whoami; (Get-Acl D:\\from-laptop).Owner; (Get-Acl D:\\from-laptop).Access | Format-Table IdentityReference,FileSystemRights,AccessControlType -AutoSize", "description": "Inspect ACL on workspace directory"}}
【观察】Error: SetNamedSecurityInfoW failed (Win32 5): grantWrite(D:\from-laptop)
【第4步】
思考：Every pwsh command fails because the sandbox tries to grant write on workspace at setup. So worksp
```

## sample 2（3242 字）

```
【任务】视觉转写吧 我们要做的有多少书？之前规则啥样
…（中间步骤省略）
【第6步】
思考：Now I understand the layout: - 1,791 PDFs total, 506 已有文字层提取文本 (_txt_from_pdf), 1,038 在 OCR 清单里（A 40 + B 998），剩余 247 个可能不在这两处（或重复/被过滤）。 - OCR 清单：94,929 页选中。 The user asks "我们要做的有多少书？之前规则啥样" — 1038 本，规则 A档40本全扫 + B档998本每12页取3页。 Now, "视觉转写吧" — they want visual transcription. With 94,929 pages that's impossible. So I need to say clearly: 视觉转写只能覆盖极小一部分 — 比如每天 100-200 页量级。So the practical framing: pick a target subset. I should propose concrete options with page counts: - A 档 40 本 = 25,834 页（太多） - 单一…
调用：{"tool": "pwsh", "args": {"command": "$py=@'\nimport csv, collections, statistics\nrows=list(csv.DictReader(open(r\"D:\\from-laptop\\books\\_ocr_worklist.csv\",encoding=\"utf-8-sig\")))\ncat=collections.Counter(); pages=collections.Counter(); sel=collections.Counter()\nfor r in rows:\n    c=r[\"path\"].split(\"_语料_20261027\")[-1].lstrip(\"\\\\/\").split(\"\\\\\")[0]\n    cat[c]+=1; pages[c]+=int(r[\"pages\"]); sel[c]+=int(r[\"sel_pages\"])\nprint(f\"{'类别':10s} {'书':>5s} {'总页':>8s} {'选中页':>8s}\")\nfor c in sorted(cat):\n    print(f\"{c:10s} {cat[c]:5d} {pages[c]:8,d} {sel[c]:8,d}\")\nprint(f\"{'合计':10s} {sum(cat.values()):5d} {sum(pages.values()):8,d} {sum(sel.values()):8,d}\")\nsmall=[r for r in rows if int(r[\"sel_pages\"])<=30]\nprint(f\"\\n选中页 <=30 的书: {len(small)} 本, 共 {sum(int(r['sel_pages']) for r in small):,} 页\")\nfor r in sorted(small,key=lambda r:int(r[\"sel_pages\"]))[:12]:\n    print(\"  \", r[\"tier\"], r[\"sel_pages\"], r[\"pages\"], r[\"title\"][:40])\nprint(\"\\nA 档 40 本:\")\nfor r in rows:\n    if r[\"tier\"]==\"A\": print(\"  \", r[\"pages\"], r[\"path\"].split(\"_语料_20261027\")[-1].lstrip(\"\\\\/\").split(\"\\\\\")[0], r[\"title\"][:44])\n'@\nSet-Content -Path D:\\from-laptop\\_wl_stats2.py -Value $py -Encoding
```

## sample 3（2741 字）

```
【任务】那先OCR然后你检查 然后改呢？
…（中间步骤省略）
【第6步】
思考：Checker works. It flags: - 1 file with 3 chars (empty/short) - the 863 真题+答案解析 one - 1 file with cjk_low (BEC 教材, English book → 0 CJK is fine! false positive: English books). Need to handle English books: cjk_low should only flag when the book is expected Chinese. Use worklist title? Hard. Better: only flag cjk_low if latin ratio also low (i.e., neither CJK nor Latin). Let me refine: cjk_low = cjk_ratio < 0.35 AND latin_ratio < 0.35. Let me update the checker. Also "覆盖率 7/1036" is fine. Now rep…
调用：{"tool": "edit", "args": {"file_path": "D:\\from-laptop\\_ocr_check.py", "old_string": "        cjk = len(re.findall(r\"[\\u4e00-\\u9fff]\", txt))\n        r = by_stem.get(f.stem)\n        sel = int(r[\"sel_pages\"]) if r and r.get(\"sel_pages\") else 0\n        cpp = n / sel if sel else 0.0\n        cjk_ratio = cjk / n if n else 0.0\n        flags = []\n        if n < 100:\n            flags.append(\"empty\")\n        if sel and cpp < a.min_chars_per_page:\n            flags.append(\"short\")\n        if n >= 100 and cjk_ratio < a.min_cjk:\n            flags.append(\"cjk_low\")", "new_string": "        cjk = len(re.findall(r\"[\\u4e00-\\u9fff]\", txt))\n        latin = len(re.findall(r\"[A-Za-z]\", txt))\n        r = by_stem.get(f.stem)\n        sel = int(r[\"sel_pages\"]) if r and r.get(\"sel_pages\") else 0\n        cpp = n / sel if sel else 0.0\n        cjk_ratio = cjk / n if n else 0.0\n        latin_ratio = latin / n if n else 0.0\n        flags = []\n        if n < 100:\n            flags.append(\"empty\")\n        if sel and cpp < a.min_chars_per_page:\n            flags.append(\"short\")\n        # 英文书 CJK 占比天然为 0，只有中英文都很低才算乱码\n        if n >= 100 and cjk_ratio < a.min_cjk and latin_ratio < a.min_cjk:\n            flags.append
```

## sample 4（2018 字）

```
【任务】视觉转写：A 档每本 6 页（封面/目录/首章/公式页/图表页）≈ 240 页 ≈ 100 万 token ≈ ¥2–15，用来定质量基准、补 OCR 明显掉字的书 你这个也OK 同意
…（中间步骤省略）
【第6步】
思考：User: "我建议把视觉转写全部花在有公式的地方 不花在封面目录" — put all visual transcription budget into formula pages, not cover/TOC. So revise: sample = formula-heavy pages only. Per book, need to locate formula pages. How to find formula pages cheaply? Option A: OCR first (already running for shard 2 / 13 A books), then compute per-page math density from OCR text: ratio of chars in [=+−×÷∑∫√∂∇αβγθλμνπσφψω≤≥≈≠→←∞·] and digits, short line lengths, low CJK ratio → rank pages. Option B: For books without OCR: contact sheet…
调用：{"tool": "pwsh", "args": {"command": "python D:\\from-laptop\\_vision_render.py --book 3 --sheet 55,84 2>&1 | Select-Object -Last 2", "description": "Render 30-page contact sheet for formula page picking"}}
【观察】p0337 1600x2263 -> _txt_vision\ѧ¸̳_¸̳_(Կ)_(Z-Library)\p0337.png
  ƴ 30 ҳ -> _txt_vision\ѧ¸̳_¸̳_(Կ)_(Z-Library)\sheet_0055_0084.png
【回答】对照完了。同一页，我的转写 vs 你现在跑的 RapidOCR（原参数、dpi150）：

| 页面 | 内容类型 | 相似度 | 说明 |
|---|---|---|---|
| p1 | 封面（竖排艺术字） | **0.62** | OCR 基本读不出书名 |
| p10 | 目录（纯中文） | **0.98** | 几乎完美，只有个别标点 |
| p60 | 正文 + 公式 | **0.87** | 正文对，公式塌 |
| p73 | 公式页（7 个编号公式） | **0.85** | 见下 |

**关键差异不是"字错得多"，是"结构丢了"**。p73 实测：

- ✅ 公式编号 **7/7 全部命中**（2.53–2.59），中文正文错字率约 1–2%（「引入」→「引人」、「亥姆霍兹」→「亥姆霍兹亥」）
- ✅ 单行行内公式能对：`xx' = ff'`、`f/f'=n/n'`、`VW = 1` 都正确
- ❌ **显示公式完整率约 3/7**：
  - `V = y'/y = -f/x = -fs'/(f's)` → 被拆成 4 行碎片：`V =y'` / `--fs'` / `y` / `f's'`，`x` 直接丢了
  - `W = -s/s'` → `W：` + 后面跟一串 `S` `T` `H`
  - `yn tan u = y'n' tan u'`（亥姆霍兹公式）→ **`'nue,u,h = nueuh`**，完全不可用
  - 图注、图里的 `h` `H` `H'Q'` 混进正文，行序错乱
- ❌ 上下标、分式、积分号、希腊字母体基本不保留

**代价对比**：RapidOCR 4–7 秒/页，我 60–120 秒/页，慢 **20–30 倍**。

**所以策略应该是分工，不是二选一**：
1. 正文交给 OCR（0.98 足够做语料）
2. 公式页/公式行用我补——但我不用盲扫，可以先用 OCR 文本自动*
```

## sample 5（2726 字）

```
【任务】问了 他这样说：这方案 **OK，而且他的实测正好证实了我之前的判断**——但有一处必须改。

 

## 精度差多少（用他的数）

 

| 维度 | RapidOCR（我现在跑的） | 他的视觉转写 |

|---|---|---|

| 纯中文正文（p10 目录） | **0.98** | ≈1.00 |

| 正文+公式（p60） | 0.87 | ≈1.00 |

| 公式页（p73） | 0.85 但**结构塌** | ≈1.00 |

| **显示公式完整率** | **3/7 = 43%** | **7/7 = 100%** |

| 上下标/分式/积分/希腊字母 | 基本不保留 | 全保留 |

| 速度 | 4–7 s/页 | 60–120 s/页（**慢 20–30 倍**） |

 

结论很清楚：**正文 OCR 够用（0.98 做语料没问题），公式必须走视觉**。他说的"不是字错得多，是结构丢了"是对的——`V = -fs'/(f's)` 被拆成 4 行、`yn tan u` 变成 `nueuh`，这种数据喂进去只会教坏模型。

 

## 一处必须改：公式标记不能只看 OCR 文本

 

他提议「用 OCR 文本自动标出公式行（短行 + `= ∫ ∑ √` 密度高）」。问题是——**那些符号在 OCR 里已经没了**：`∫`→`f`、`∑`→`E`、`√`→`v'`。用被破坏的文本去判断哪里被破坏，必然漏掉最烂的页。

 

改成两级：

 

```

① 页级：380px 缩略图拼版，视觉判断「这页有没有显示公式」  ← 他已经在做的，成本极低

② 区域级：对判为公式页的，用 rapidocr 返回的行框裁出「公式候选区」

          （行高偏小 + 非中日韩字符占比高 + 含 = + - / 的短行）

③ 只把这些裁出来的小图送视觉模型转 KaTeX，正文用 OCR 文字

```

 

这样他不用读整页、只读小图，**token 还能再降一个数量级**（我估 5–10×），而且页级筛选是纯视觉、不依赖 OCR 的残骸。

 

## 整合契约（我这边会做）

 

- 他的产物按**页**给：`{"page": 73, "display": ["V=\\frac{y'}{y}=...", ...]}`，用他已经有的 `<!-- p.NNN -->` 对齐

- 我这边组装：**正文保留 OCR 文字，只在对应页插入他的 LaTeX 块**，页序不乱

- 防撞车：整本认领用 `_claimed.csv`（已做），页面级用 `_claim_<书名>.json` 记录已转页…
…（中间步骤省略）
【第6步】
调用：{"tool": "read_image", "args": {"file_path": "D:\\from-laptop\\books\\_txt_vision\\_scan_guangxue\\strips\\strip_p0075.png"}}
【观察】<path>D:\from-laptop\books\_txt_vision\_scan_guangxue\strips\strip_p0075.png</path>
<type>image</type>
<content>
image/png image, 599x2255 px, 66459 bytes
</content>
【回答】先给结论：**区域裁切这条路走通了，但召回率还不够**，我不打算瞒着。

**OCR 主任务**（顺带汇报）：第 1 本《光学》421 页跑完，45.1 分钟 → **6.4 秒/页**（比空载 4.3 秒慢，因为我的实验在抢 CPU），全程 0.16 页/秒 → shard 2 约 55 小时。

**公式区域提取**（试了 4 版，前 3 版都是废的）：

| 版本 | 做法 | 结果 |
|---|---|---|
| v1 | 按 det 行框逐行裁 | 分式被劈成分子/分母两张图 |
| v2 | 按宽度筛正文 | 整条公式被当正文丢
```

## sample 6（3281 字）

```
【任务】[SCHEDULE REMINDER]
This is a scheduled message from the user
schedule_id_json: "schedule-32078d18-641c-4f7a-a380-8b27271febe0"
occurrence_at: 2026-10-28T10:35:40.853Z
reminder_prompt_json: "检查 OCR shard2 进度：读 D:\\from-laptop\\books\\_ocr_logs\\shard2.log 尾部、统计 _txt_ocr 新增数量、跑 python D:\\from-laptop\\_ocr_check.py，向用户简报速度/可疑书，必要时调整参数或补视觉转写。"
【第1步】
思考：This is my own scheduled reminder firing. I should check OCR progress, run the checker, and report briefly. Keep it short since the user hasn't answered the pending question. Let me run the checks.
调用：{"tool": "pwsh", "args": {"command": "Get-Content D:\\from-laptop\\books\\_ocr_logs\\shard2.log -Encoding utf8 -Tail 4; \"---\"; $n=(Get-ChildItem D:\\from-laptop\\books\\_txt_ocr -Filter *.txt).Count; \"txt 总数: $n\"; Get-Process -Id 14764 -ErrorAction SilentlyContinue | ForEach-Object { \"子进程 CPU {0:N0}s / 内存 {1:N0}MB\" -f $_.CPU, ($_.WorkingSet64/1MB) }", "description": "Check OCR log and output count"}}
【观察】===== run #1 start 2026-10-28 17:49:04 (done=6) =====
[shard 2/3] 书 346 本 · 待扫 31,511 页
  [1/346] [A] 光学新概念物理教程 新概念物理教程 (赵凯华)   421/ 421 页 331234 字 | ok 1 skip 0 fail 0 | 0.16 页/s | 45.1 min
---
txt 总数: 8
子进程 CPU 23,134s / 内存 770MB
【第2步】
思考：Still on book 2 (chemistry? no—book 2 is 电磁学 527 pages, ~56 min at 0.16 p/s). Currently ~1h07 since start; book 1 took 45 min; book 2 should finish around 18:34+... let me compute: start 17:49, book1 done ~18:34, book 2 (527p) at 6.4s/p = 56 min → ~19:30. Now it's ~18:36 (reminder due 18:35). So book 2 in progress. Let me run the quality checker (quick) and report. Also check no crash. The checker takes a few seconds.
调用：{"tool": "pwsh", "args": {"command": "python D:\\from-laptop\\_ocr_check.py --top 6 2>&1 | Select-Object -First 14; \"--- OCR 文本抽样(光学 p.10 附近) ---\"; python 
```

## sample 7（3289 字）

```
【任务】3 OCR掉公式的全补 不是明显
…（中间步骤省略）
【第6步】
思考：pix2tex works! Output: `V\,=-\,\frac{n\,s^{\prime}}{n^{\prime}s}.\qquad... (2\,.\,27)` It even captured the equation number (2.27) though with the \qquad padding. Quality: correct formula, with prime notation as ^{\prime}. Minor issues: trailing \qquad padding and the number formatting. Exit code 1? The stderr shows download progress; exit code 1 maybe because... the process printed latex then exit 1? Odd. Possibly a KeyboardInterrupt or the last print? Actually output shows "latex: ..." then ex…
调用：{"tool": "pwsh", "args": {"command": "$env:PYTHONIOENCODING='utf-8'; $py=@'\nimport time, pathlib\nfrom PIL import Image\nfrom pix2tex.cli import LatexOCR\nm = LatexOCR()\nd = pathlib.Path(r\"D:\\from-laptop\\books\\_txt_vision\\_scan_guangxue\\r40_80\")\nfor p in (60, 61, 62):\n    files = sorted(d.glob(f\"p{p:04d}_r*.png\"))\n    print(f\"--- p{p} ({len(files)} 块) ---\", flush=True)\n    t0 = time.time()\n    for f in files:\n        im = Image.open(f)\n        t = time.time()\n        out = m(im)\n        print(f\"  {f.name} {time.time()-t:5.2f}s  {out[:110]}\", flush=True)\n    print(f\"  页合计 {time.time()-t0:.1f}s\", flush=True)\n'@\nSet-Content -Path D:\\from-laptop\\_test_pix2tex2.py -Value $py -Encoding utf8\npython D:\\from-laptop\\_test_pix2tex2.py 2>&1 | Select-String -NotMatch \"it/s|Mb/s|B/s\"", "description": "Measure pix2tex speed and quality on 3 pages", "timeoutMs": 1200000}}
【观察】C:\Users\夜神月GSK\AppData\Roaming\Python\Python312\site-packages\albumentations\__init__.py:24: UserWarning: A new versio
n of Albumentations is available: 2.0.8 (you have 1.4.24). Upgrade using: pip install -U albumentations. To disable aut
omatic update checks, set the environment variable NO_ALBUMENTATIONS_UPDATE to 1.
  check_for_updates()
```

## sample 8（1999 字）

```
【任务】Agent 379ef05b-f558-4e0b-b5be-0510986e7ab8 sent a message: 
OCR 校对完成（赵凯华《光学》p0066–p0070，5 页），已写入：
D:\from-laptop\books\_txt_vision\光学新概念物理教程_新概念物理教程_(赵凯华)_(Z-Library)\_sub_66_70.json

每页条数（display 公式）：
- p66: 0 条（全为正文与图，无独立公式；图注：图 2-15 焦面的性质，另记 a 物方焦面 / b 像方焦面）
- p67: 0 条（"例题1"题设为行内文字，非显示公式；图注：图 2-16、图 2-17）
- p68: 10 条（例题1 的三种解法：高斯公式 → 放大率 → 牛顿公式 → 总放大率；均无右侧公式编号，故未加 \tag）
- p69: 0 条（仅例题2 文字与图 2-19）
- p70: 0 条（仅性质(1)–(7) 的正文列举与图 2-20）

总条数：10 条。标「% 存疑」：1 条（p68 第 9 条）。存疑原因：印刷体显示 "V_2 = -x_2'/f_2 = -+2(正立)"，扫描件多出一个负号；按数据 x_2'=80.0、f_2=-40.0 应为 +2，故输出 = +2 并加注存疑。

figures 数组共 10 条图注（p66:3、p67:2、p68:1、p69:1、p70:3），图内标注（a/b/c/d 分图说明）未混入公式。
…（中间步骤省略）
【第6步】
调用：{"tool": "subagent", "args": {"description": "Transcribe formulas p81-90", "prompt": "你是 OCR 校对员。把赵凯华《光学》扫描页里的**显示公式**转成 LaTeX。\n\n目录（每页一张 PNG，1600x2263）：\nD:\\from-laptop\\books\\_txt_vision\\光学新概念物理教程_新概念物理教程_(赵凯华)_(Z-Library)\n\n处理页码：p0081.png 到 p0090.png（共 10 页，文件名四位补零）\n\n规则：\n1. read_image 逐页看图。\n2. 只收**独立成行的显示公式**（含编号、居中、分式、方程组）。正文句子里的行内公式不要。\n3. 标准 LaTeX：\\frac、\\sqrt、\\begin{cases}...\\end{cases}、上下标 _{}^{}；右侧编号写成 \\tag{2.48}。\n4. 图注（「图 2-21 …」）不进公式，放 figures 数组；图内 a/b/c/d 标注不要。\n5. 不确定的条目在 LaTeX 末尾加 \"  % 存疑\"。\n\n输出到：\nD:\\from-laptop\\books\\_txt_vision\\光学新概念物理教程_新概念物理教程_(赵凯华)_(Z-Library)\\_sub_81_90.json\n\n格式：\n[\n {\"page\": 81, \"display\": [\"...\"], \"figures\": [\"图 2-21 ...\"]},\n ...\n]\n\n完成后 send_message 汇报：每页公式条数、总数、存疑数。不要贴全文。"}}
【观察】started subagent d63cc2c1-e1bb-4a82-b703-a1e5788f5dd1
【回答】现在流水线定型了，第一次真正并行开跑：

**已验证的链路**（不靠切块、不靠 pix2tex）：
```
PDF → 渲 1600px 整页 PNG → 子代理读图 → LaTeX JSON → 合并进 formulas.json
```
- 子代理质量：p68 十条公式我逐条比对原图，**10/10 全对**，还发现了印刷体 `-+2` 笔误
- 已合并：**11 页 / 38 条公式**（含 p66–70 的图注归类）
- 刚停掉切块路由（CPU 还给 OCR），因为切块不可靠、整页读才是稳的

**正在并行**：3 个子代理同时转 p71–80 / p81–90 / p91–100（共 30 页）

```

## sample 9（5158 字）

```
【任务】我电脑快没电了 先少并发一点大哥 不然又自动关机了
【第1步】
思考：User: computer running low on battery, reduce concurrency so it doesn't auto-shutdown. Immediate actions: 1. Reduce concurrency — I have 3 subagents running. They're doing vision reads (network/API calls mostly), but rendering and any local CPU work adds load. The main CPU hog is the OCR job (8 cores at 100%) plus my renders. 2. Advise/act: pause or stop the OCR job? It's the biggest power draw. Also check power settings (battery level, power plan). Important: preserve work. The OCR job is resum…
调用：{"tool": "pwsh", "args": {"command": "$b = Get-CimInstance Win32_Battery; \"电量: $($b.EstimatedChargeRemaining)%  状态: $($b.BatteryStatus)  (2=接通电源,1=放电)\"; (Get-CimInstance -Namespace root\\wmi -ClassName BatteryFullChargedCapacity -ErrorAction SilentlyContinue).FullChargedCapacity; Get-Process python -ErrorAction SilentlyContinue | Select-Object Id,@{n='CPU';e={[math]::Round($_.CPU)}},@{n='MB';e={[math]::Round($_.WorkingSet64/1MB)}} | Format-Table -AutoSize", "description": "Check battery level and python load"}}
【观察】电量: 6%  状态: 2  (2=接通电源,1=放电)
77920

   Id CPU  MB
   -- ---  --
18420   0 194
【第2步】
思考：Battery 6% but status=2 (接通电源, plugged in / AC). Hmm, Win32_Battery BatteryStatus 2 = "AC power, charging"? Values: 1=Discharging, 2=AC. So it's plugged in with 6% charge — charging presumably. But python process list shows only one python (18420) — the OCR child may have died? Let me check: earlier OCR child was PID 14764. Now only 18420 with 0 CPU. Did the OCR supervisor die? Let me check log. Also 3 subagents running (they're harness-side, not python processes locally). Given 6%, actions: 1.…
调用：{"tool": "pwsh", "args": {"command": "Get-Content D:\\from-laptop\\books\\_ocr_logs\\shard2.log -Encoding utf8 -Tail 4; \"---\"; Get-Proc
```

## sample 10（2606 字）

```
【任务】Agent 41bf1017-c48d-4d1e-8c81-0544f509fc86 sent a message: 
OCR 完成（赵凯华《光学》p0081–p0090）。输出文件：D:\from-laptop\books\_txt_vision\光学新概念物理教程_新概念物理教程_(赵凯华)_(Z-Library)\_sub_81_90.json（JSON 已用 ConvertFrom-Json 校验通过）。

每页公式条数（display）：
p81: 2（2.65 w=y/s₀；2.66 w'=y/f）
p82: 2（2.67 M=w'/w；2.68 M=s₀/f）
p83: 4（2.69 M=w'/w；2.70 M=(y₁/f_E)/(y/s₀)=V_oM_E；V_o=-Δ/f_o 无编号；2.71 M=-s₀Δ/(f_of_E)）
p84: 2（2.72 M=w'/w；2.73 M=-f_o/f_E）
p85: 2（2.74 D=dδ/dλ；角色散展开式 D=dδmin/dλ=…=2sin(α/2)/cos((α+δmin)/2)·dn/dλ，该式书中无编号，排在页末并续到 p86 首行）
p86: 2（cos((α+δmin)/2)=cos i₁=√(1-sin²i₁)=√(1-n²sin²i₂)=√(1-n²sin²(α/2))，无编号；2.75 D=2sin(α/2)/√(1-n²sin²(α/2))·dn/dλ）
p87: 0
p88: 0
p89: 0
p90: 0

合计：display 14 条，figures 13 条，存疑 0 条。
图注已单独入 figures（2-36 至 2-48，p87/p88/p90 各 2 张，图内 a/b 标注未收）。仅显示公式收录，正文行内公式（如 p81 的 0⩾x⩾-f²/(s₀-f) 判据、p84 的 w=-y₁/f_o 等）未收。微分算子统一写作 \mathrm{d}。
…（中间步骤省略）
【第6步】
思考：Now p73 has 9 entries. Total: 30 pages, 75 formulas. Next: continue batches 91-100 skipped? Wait, 91-100 wasn't done (agent a808cc09 was interrupted). And pages 101-110 rendered but not yet transcribed. 111-130 rendered. Current covered pages: 60-90 (except 65? and 91-100 missing). Let me list covered: 60,61,62,63,64,66,67,68,69,70,71..90. Missing 65, 91-100. Plan: launch 2 agents: 91-100 and 101-110. Keep battery in mind (15%). Then 111-120, 121-130. Let me launch 2 now. Also I should spot chec…
调用：{"tool": "subagent", "args": {"description": "Transcribe formulas p91-100", "prompt": "你是 OCR 校对员。把赵凯华《光学》扫描页里的**显示公式**转成 LaTeX。\n\n目录：\nD:\\from-laptop\\books\\_txt_vision\\光学新概念物理教程_新概念物理教程_(赵凯华)_(Z-Library)\n\n处理页码：p0091.png 到 p0100.png（共 10 页，文件名四位补零）\n\n规则：\n1. read_image 逐页看图。\n2. 只收**独立成行的显示公式**（编号式、居中式、分式、方程组）。正文句子里的行内公式不要。\n3. 标准 LaTeX：\\frac、\\sqrt、\\begin{cases}...\\end{cases}、上下标 _{}^{}；右侧编号写成 \\tag{2.76}。\n4. 图注（「图 2-49 …
```

## sample 11（2882 字）

```
【任务】Agent 7ee7fd54-4c5e-4d12-aac5-dd1c6a307f71 sent a message: 
OCR 校对完成（赵凯华《光学》p0101–p0110，10 页），输出文件：
D:\from-laptop\books\_txt_vision\光学新概念物理教程_新概念物理教程_(赵凯华)_(Z-Library)\_sub_101_110.json

每页条数（display / figures）：
p101: 7 / 0  （式 2.82–2.88 全带 \tag）
p102: 4 / 0  （含两条无编号居中式 + 2.89、2.90）
p103: 2 / 1  （本章提要「傍轴条件」两行；图 2-65）
p104: 9 / 0  （单个折射球面焦距/物像距/放大率、薄透镜 cases 焦距式、磨镜者公式、高斯/牛顿/放大率各式）
p105: 8 / 0  （高斯、牛顿、V、W、拉格朗日-亥姆霍兹、齐明点 QC/Q'C、阿贝正弦条件）
p106: 7 / 0  （投影仪、照相机、眼睛、放大镜、显微镜、望远镜、棱镜摄谱仪色散本领）
p107: 9 / 1  （消色差 d 公式、惠更斯/拉姆斯登目镜比、亮度/照度/主观亮度各式；思考题 2-1 图）
p108: 0 / 3  （全为思考题文字；图：思考题 2-6、2-7、2-9）
p109: 0 / 1  （全为习题文字；图：习题 2-7）
p110: 0 / 3  （习题 + 两张数据表，按规则未当公式；图：习题 2-10、2-11、2-17）

总计：显示公式 46 条，图注 9 条，存疑 1 条（p107 拉姆斯登目镜比「f1:f2:d = 1:1:1 或 1:1:2/3」的末项写法，已加 "  % 存疑"）。

判定说明（供后续统一口径参考）：只收独立成行、以公式为主体的行；纯叙述句里的行内式（如 p107「主观亮度 ∝ 进入瞳孔的总光通量」、p104「(3) 密接透镜组：光焦度 P=1/f…」）未收；p103「本章提要」中以大括号排版的 (2)(3)(4) 条目内容为中文定义文字而非数学组，也未收；p110 的两张填空表按表格处理，未转 LaTeX。原带行内标签的显示式保留为 \text{…} 前缀（如 \text{高斯公式}\qquad …）。
【第1步】
思考：p101-110 done with 46 formulas. Great. Now merge, and launch next batch (111-120, 121-130). But keep concurrency ~2. Also check p91-100 agent still running. Let me merge and launch 111-120 (1 agent) to keep concurrency at 2 (91-100 still running + 111-120). Let me merge first, then launch.
调用：{"tool": "pwsh", "args": {"command": "$env:PYTHONIOENCODING='utf-8'; python D:\\from-laptop\\_merge_sub.py", "description": "Merge latest subagent outputs"}}
【观察】新增页: [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
总页数: 40  公式总数: 121
页列表: [60, 61, 62, 63, 64, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
【第2步】
思考：Merged: 40 pages, 121 formulas. p91-100 still missing (agent 6c5361a1 running). Next: la
```

## sample 12（5441 字）

```
【任务】Agent 279c4e9c-9c13-4f50-8f2b-a08ec2f5fe86 sent a message: 
已完成 p0111–p0120 公式校对，输出：D:\from-laptop\books\_txt_vision\光学新概念物理教程_新概念物理教程_(赵凯华)_(Z-Library)\_sub_111_120.json（JSON 已校验可解析，格式与 _sub_101_110.json 一致）。

每页 display 条数：
111: 0（习题页，无显示公式，figures 3）
112: 1 (f, f' 焦距公式)
113: 2 (D'=D0/|M|, D'=2s0 n u0/|M|)
114: 2 (tan u0'=D1/2a, D'=2s0 n sin u0/|M|)
115: 0（仅习题文字）
116: 6 (3.1–3.5 及复振幅/复数表示行)
117: 2 (3.6, 3.7)
118: 6 (复振幅叠加行 + I(P) 展开 aligned 三行 + 3.8, 3.9, I(P)≠…, 3.10)
119: 5 (φ1/φ2 cases 组 + 3.11, 3.12, 3.13a, 3.13b)
120: 2 (φ10/φ20 + 3.14)

总数：display 26 条；figures 共 16 条（图3-1~3-7、习题 2-24/2-27/2-28/2-29/2-30/2-35/2-36/2-50/2-51）。
存疑：4 条，全部在 p116 —— 原图 (3.1)(3.2)(3.3) 及复数表示行中 A(P)、E0(P)、H0(P) 后的方括号前无 "cos"，但同页复数形式 e^{±i[ωt−φ]} 与之对应，且 p118 的 cos 排版正常，故按物理含义补为 \cos[...] 并标 % 存疑，请人工复核。向量 E、H 用 \boldsymbol。
【第1步】
思考：p111-120 done: 26 formulas, 4 存疑 (they added cos where image lacked it — hmm, they modified the source, that's a concern: they said "按物理含义补为 \cos[...] 并标 % 存疑". For a faithful transcription, that's wrong — should transcribe as printed and note. But it's flagged, so verifiable. I should note this in feedback: 保真优先，不要按物理含义改原文，只在旁边标存疑. Let me merge and continue: launch 121-130 (one agent) since 91-100 still running. Also give feedback to future prompts: 保持印刷原样. Let me merge + launch 121-130.
调用：{"tool": "pwsh", "args": {"command": "$env:PYTHONIOENCODING='utf-8'; python D:\\from-laptop\\_merge_sub.py; $b=Get-CimInstance Win32_Battery; \"电量: $($b.EstimatedChargeRemaining)%\"", "description": "Merge p111-120 results and check battery"}}
【观察】新增页: [111, 112, 113, 114, 115, 116, 117, 118, 119, 120]
总页数: 50  公式总数: 147
页列表: [60, 61, 62, 63, 64, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 101, 102, 103, 104, 10
```

