## Engineering traps this repo documents and guards against

## The three traps most worth knowing about

The full list is [further down](#engineering-traps-this-repo-documents-and-guards-against),
but these three are the ones that would silently produce *wrong science* rather than a
crash. They are here early because they are the strongest evidence in this repository
that the harness was built by someone who got burned:

1. **The byte-table trap fabricates the conclusion.** Computing a token's byte length as
   `len(tokenizer.decode([tid]).encode("utf-8"))` inflates byte counts through U+FFFD
   replacement — and the error **grows as granularity gets finer**. That is not a rounding
   problem: it systematically penalises exactly the tokenizers under study and would
   manufacture the expected result. The correct length for byte-level BPE is
   `len(token_string)`.
2. **`NaN` is falsy, so an undefined statistic becomes a negative result.** With one seed
   per cell Welch's *t* is undefined; `significant = t >= 3.0` evaluates to `False`, and
   fifteen pairwise comparisons printed **"within noise"** when *t* did not exist.
   Reporting "undecidable" as "no difference" is worse than reporting nothing, because it
   looks like evidence.
3. **A control that cannot do what the prose claims.** The null probe was first documented
   as "directly adjudicating whether the byte-density correction should apply". It cannot:
   its pairs are matched, so the predicted artefact is 0 on both sides, and 0 = 0 settles
   nothing. What it *can* do is measure the zero point — which turned out to matter more
   (finding #3). An overstated docstring is a scientific error, not a documentation nit.

---

---

---

These are recorded because each one silently produces *wrong science* rather than a
crash:

- **The byte-table trap.** `len(tokenizer.decode([tid]).encode("utf-8"))` inflates byte
  counts via U+FFFD, and the error **grows as granularity gets finer** — i.e. it would
  systematically penalise exactly the tokenizers under study and fabricate the
  conclusion. The correct length for byte-level BPE is `len(token_string)`. Every
  tokenizer bundle asserts byte conservation at construction.
- **Silent CPU fallback.** A `torch==...+cpu` wheel turns a GPU-hour run into tens of
  thousands of CPU-hours. The runner refuses to fall back; it errors out instead.
- **Numbers copied into prose.** The cost figures lived in six places at once, and a
  stale copy in one doc led another reader to conclude the pilot needed 7.8 GPU-hours
  when it needed 140. Cost tables are now **generated** from the sweep configs
  (`python -m research.budget --write`) and a test fails if they drift.
- **The logits memory underestimate.** Activation-only memory models miss that
  `batch × seq × vocab` logits dominate at 32k vocabulary — the earlier estimate was
  6.6× too low. Memory is now reported by component.
- **Non-atomic result writes.** Text-mode append splits long JSON lines across multiple
  `write(2)` calls, and `O_APPEND` atomicity is not universal (Windows has none).
  Concurrent `--shard` processes would silently drop lines. Appends now take an
  exclusive lock; reads skip malformed lines but **report** them.
- **In-memory tokenization at scale.** Encoding the whole corpus at once peaked at ~14 GB
  per process (~56 GB across four shards) and was re-paid on every restart. Disk-cached
  per-shard `uint16` tokenization brought that to ~1.6 GB, paid once.
- **Editing UTF-8 files with PowerShell.** `Set-Content` / `Out-File` default to a legacy
  codepage, so a round-trip through them silently mangles non-ASCII content — it has
  corrupted a `.gitignore` and a YAML config in this repo. Use the file tools (or an
  explicit `-Encoding utf8`), and prefer `python - <<` for scripted edits.
- **Nondeterministic tokenizer construction.** `pre_tokenizers.ByteLevel.alphabet()`
  returns its 256 characters in a **random order on every call** (Rust `HashMap`
  iteration), so assigning ids via `enumerate(alphabet)` gave the `byte` tokenizer a
  different id mapping in every process — encoding, decoding and byte conservation all
  still worked, so nothing failed. Only rebuilding the tokenizer twice and comparing
  exposed it. Ids are now built from an explicit byte-ordered mapping.
- **`NaN` is falsy, so an undefined statistic silently becomes a negative result.**
  With one seed per cell, Welch's *t* is undefined and returns `NaN`. The verdict was
  written as `significant = t >= 3.0`, and `NaN >= 3.0` evaluates to `False` in Python —
  so fifteen pairwise comparisons printed **"within noise"** when *t* did not exist.
  Reporting "undecidable" as "no difference" is worse than reporting nothing: it looks
  like evidence. Pairwise verdicts are now **three-state** (`significant` is `None`, not
  `False`, when undecidable) and the report header states the real seed count instead of
  a hardcoded "3 seed". Watch for this shape anywhere a comparison is reduced to a bool.
- **A queued job that fails hours later because of the shell it does not have.**
  `paramiko`'s `exec_command` is **not a login shell**, so `/etc/profile` is never
  sourced and the interpreter on this image is only at `<HOME>/miniconda3/bin/python` —
  `/usr/bin` has no `python` and no `python3` at all. A pipeline script that waits on a
  sentinel and *then* calls `python` therefore runs for hours and dies with
  `command not found`. Queue scripts now `export PATH=<HOME>/miniconda3/bin:$PATH` and
  assert `command -v python` **before** waiting, not when they first need it.
- **A sentinel string left over from the previous failed attempt.** A chain script
  waited for `grep "全部结束"` in a log the previous run had already written that line
  into, so on relaunch it concluded instantly that the upstream stage was finished. Rotate
  or truncate sentinel logs on restart; do not let a success marker survive into the next
  attempt. The same class of bug makes `pgrep -f <script-name>` match the wrapper shell
  that contains the script text — build match patterns by string concatenation so the
  pattern does not appear literally in the script that uses it.
- **A quota that is only checked in aggregate.** `--target-tokens` overriding
  `--per-domain-chars` starved one domain of a "balanced" corpus, and the *total* still
  looked right. Assert the invariant you actually claim (per-domain counts), not a sum
  that can be satisfied while the claim is false.
- **Claiming a control does something it cannot.** The null probe was first documented as
  "directly adjudicating whether the byte-density correction should be applied". It cannot:
  its pairs are matched, so the predicted artefact is 0 on both sides, and 0 = 0 settles
  nothing. What it *can* do is measure the zero point — which turned out to matter more
  (see [finding 3](#3-the-zero-point-has-no-detectable-systematic-bias--and-its-size-is-the-wrong-thing-to-look-at)).
  A docstring that overstates what a control establishes is a scientific error, not a
  documentation nit; this one has a test asserting the report contains the words
  "cannot adjudicate".
- **A normaliser that ate indentation, and therefore moved a measurement conclusion.**
  `[ \t\u3000]+ → " "` does not distinguish inline spacing from leading indentation: a
  4-space-indented `for` body became 1 space. Bytes were conserved, tokenization ran,
  BPB was computable — nothing failed. Measured impact: pure prose **+0.00% (byte-identical)**,
  prose docs +0.26%, notes-with-code **+5.95%**, pure code **+6.72%**. The lesson is not
  "the prose numbers are safe, move on": it is that the one conclusion this bug *could*
  move (finding #10's 0.8% reversal) happens to live in the affected column, so the
  pipeline fix is also a **result-invalidation check**. See finding #9.
- **A wrong `--tokenized-name` produces two descending loss curves.** The CPT run was once
  pointed at `md-mix`'s own `char-pad32000` (a *different id space*): the first loss was
  **6.98** instead of **2.79** — correct shapes, loss going down, not one line of error.
  **Watching the curve cannot detect this.** The tokenized-name is now pinned explicitly,
  and the launcher compares the first logged loss against a 4.5 threshold and kills the
  process group if it is high. Note the threshold is 4.5 rather than ~3 because the first
  logged loss is a 50-step mean, which separates the two modes cleanly.
  > ⚠️ **The 4.5 threshold is calibrated to one corpus and does not generalise.**
  > **2.79 was `md-mix`'s number and is not a criterion.** The `classics-mix` CPT measured
  > **`first_loss` = 4.4669** — i.e. **0.7% below the 4.5 kill line**, on a run that was
  > perfectly healthy. `first_loss` (`research/posttrain.py:139`, mean of the first 10
  > logged losses) and the launcher's 50-step mean are also **different statistics**, so the
  > two are not even directly comparable. Re-derive the kill threshold **per corpus**; the
  > only thing this check reliably catches is **id-space misalignment at the ~6.98 order of
  > magnitude**. See [CURRENT STATE](#current-state) (c) 1.
- **A hardcoded `EOS_ID` is correct for `char` and silently catastrophic for BPE.** The
  tokenizer bundles here pad the model's vocabulary past the real one, and "the first free
  id" is where EOS belongs — but that id **moves with the tokenizer**. Measured:

  | | `char-pad32000` | `bpe-32000-pad32768` |
  |---|---:|---:|
  | real vocab | 23,316 | **32,000** |
  | padded model vocab | 32,000 | **32,768** |
  | correct EOS | **23,316** | **32,000** |
  | `decode([23316])` | `''` | **`'诗歌'`** |

  Under BPE, id 23316 is a **real token**. The symptom is not a crash — it is that the
  model learns to treat 诗歌 as a terminator and `EosBundle.decode` then deletes every
  legitimate occurrence from the output:
  `OLD decode(OLD encode('诗歌是好的。'))` returns **`'是好的。'`**, while the corrected
  version returns `'诗歌是好的。'`. It reads as "the model cannot write the word 诗歌".
  EOS id is now **derived** (`default_eos_id(bundle)` = first id past the real vocab, which
  raises with an actionable message if the padding left no free slot) and the derivation is
  deployed in **both** places that had it hardcoded — `research/sft_eos.py` **and the
  stand-alone eval driver `_eval_sft250m.py`, which had its own copy of the constant.**
  Fixing only the library left the ruler wrong. *The equivalence is testable and was tested:
  under `char` the derived id equals the old constant, and 3,000 corpus rows encode
  bit-identically.*
- **A resume checkpoint is not an init checkpoint, and the failure is silent.**
  `research/runner.py` writes two formats: `<rid>.best.pt` is
  `{model, config, meta}` (an *artifact*), while `<rid>.last.pt` is
  `{version, model, opt, step, rng, wall_s, losses, probe_curve, best_bpb, run_id, config}` —
  **no `meta`**. `PT.load_ckpt` is `dict(raw.get("meta") or {})`, so pointing `--init` at a
  `.last.pt` yields an **empty meta**, and `resolve_tokenizer({})` takes the
  `meta.get("tokenizer_name") or "byte"` branch: the run would tokenize a 32,000-entry BPE
  model's training data with the **256-entry `byte`** vocabulary. Nothing raises. Convert
  first. While there: the same `meta` field (`corpus_version`) is what lets
  `resolve_tokenizer` locate the tokenizer at all, and it is **absent from the XL
  checkpoints** — so `resolve_tokenizer` gained a fallback that searches
  `corpus/<name>/tokenized-*/` and accepts the result **only if exactly one candidate
  matches**, refusing with a candidate list otherwise. Guessing a tokenizer is worse than
  failing: a wrong id space produces fluent-looking garbage, which reads as "the model did
  not train well".
- **A waiter that treats "the process is gone" as "the work finished".** The chain that
  hands the GPU from pretraining to the next SFT round decided the upstream stage was done
  with `if ! pgrep -f "research[.]sweep"; then break`. On the day this was written the
  process had legitimately disappeared **four times** (each time the GPU was deliberately
  yielded to an SFT round), so the ambiguity was not hypothetical: a single crash would have
  been read as completion, starting the next round and leaving pretraining permanently half
  done. It now reads the **last recorded step out of the log** and only accepts
  `>= 205156` as completion; anything less triggers a restart of the upstream stage (capped
  at 12 attempts). Also worth recording: the *sibling* waiter was broken differently — it had
  no `cd`, ran with `cwd=<HOME>`, and invoked the next stage by **relative path**, so that hop
  would have silently done nothing. `bash -n` passed, the process was alive, and its log
  printed a heartbeat every ten minutes. **"The waiter is running" is not "the waiter can
  work"** — the check that finds this class of bug is
  `readlink /proc/<pid>/cwd` plus resolving the command it is *about to* run, with variables
  expanded, against that cwd.
- **A `.ps1` on Windows PowerShell 5.1 is ANSI, not UTF-8.** The launcher/fetcher scripts
  around this repo run under `powershell.exe`, **not** `pwsh` — `pwsh` is not installed, and
  `[System.Text.Encoding]::Default` is `gb2312` on this machine. A `.ps1` **without a UTF-8
  BOM** is therefore decoded as a legacy codepage, and a UTF-8 Chinese comment becomes byte
  pairs that the parser reads as `)`, `"` and other syntax. Both scripts failed to parse on
  first write (`Unexpected token ')'`, `The string is missing the terminator`), while the
  older ASCII-only scripts in the same directory had always worked — which is exactly the
  clue that was missed. **House rule: `.ps1` files here are pure ASCII.** (The `.sh` side is
  the mirror image: those must have **no** BOM, because `Set-Content -Encoding UTF8` adds one
  and bash then reads the first line as `$'\357\273\277echo'` and silently never executes it.)
  Run the parser over a new script before queueing it for a multi-hour wait — a background
  job that is syntactically dead does nothing while looking like it is watching something.
- **"The network is down" was wrong — the failure was per-domain.** On this machine
  `github.com` is blocked by **SNI-exact filtering** while **`api.github.com` works
  perfectly**. That distinction is what made the workaround possible: a local CONNECT proxy
  that rotates and retries multiple GitHub IPs (the IPs are *probabilistically* allowed —
  the same IP passes 0–3 times out of 3, so rotation is part of the mechanism, not a
  one-off search) and leaves all other traffic direct. When `git push` was unavailable
  altogether (`119` commits backed up), the commits were replayed **object by object**
  through the GitHub REST API (blob → tree → commit) and the ref updated last — **same
  SHAs, full history**, verified by `ls-remote` against local `HEAD`. A force-push would
  have "succeeded" too, and would have destroyed history to do it.

---

## The instantaneous loss spike landed on a save point (瞬时尖峰覆盖保存点)

The two long comment blocks that used to carry this in `research/runner.py` are moved here
verbatim: the comment ratchet (`tests/test_comment_policy.py`) caps a `#` block at 5 lines,
and prose is where this belongs. Nothing below is a summary — the dates, steps and BPB
values are the originals.

> **`best.pt`：防「尖峰正好落在保存点上」**
>
> 2026-10-11 实测发生过：XL 在 step 128000 出现损失尖峰（train_bpb 1.08 → 3.00，
> 下一个 eval 就回到 1.11 —— 是**瞬时**的），而 128000 正好是 `save_every` 的保存点
> ⇒ `last.pt` 被尖峰时刻的权重覆盖，**126000 那份健康权重再也拿不回来了**。
> `best_bpb` 一直记在 ckpt 里，但**没有对应的文件** —— 记了分数，却没留下那份权重。
>
> 设计取舍：**只存模型权重、不存优化器**（4.0 G → 约 1.4 G）。
> 「防尖峰」只需要能把权重回滚，不需要接着训；而且格式与收尾产物 `{rid}.pt` 一致
> （model + config + meta），所以它**可以直接当 `--init` 用**。

The point of the artifact, in one line: **a score in a checkpoint is not a weight file.**
The loss excursion was transient (1.08 → 3.00 → 1.11), the wall-clock cost of it was zero,
and it would still have cost the entire run — because the only copy of the healthy weights
happened to be exactly one `save_every` behind the save that overwrote it.

| | `<rid>.best.pt` | `<rid>.last.pt` |
|---|---|---|
| contents | `model + config + meta` | `model + opt + step + rng + losses + best_bpb` |
| size | **~1.4 G** | **4.0 G** |
| purpose | roll a spike back | continue bit-exactly |
| usable as `--init` | **yes** (same shape as the closing `{rid}.pt`) | no — **empty `meta`** |

The last row is a trap in its own right; see the resume-vs-init entry above.

Related, same trap: at resume time, if no `best.pt` exists yet, `runner.py` writes one
**immediately** — the best copy that actually exists on disk, labelled honestly with the step
and `val_bpb` it really measured and **not passed off as the historical best**. The
`best_bpb` read back out of `last.pt` (e.g. **1.0631**) belongs to weights that no longer
exist; they were overwritten by the spike. Waiting for the next record refresh instead would
mean passing through the exact window where a copy matters most with no copy at all — and a
spike is precisely the thing that can arrive at any moment.

## `losses[-1]` is the last evaluation, not the current step (losses[-1] 是上次验证)

> ⚠️ **`losses[-1]` 是「上一次验证」的记录，它的 step 通常小于 `start_step`。**
> 验证每 2000 步一次，存档每 `save_every` 步一次，两者不同频。
> 2026-10-11 实测踩到：step 130000 存档时，最近一次验证是 step **128000**，
> 而那一步正是一次**尖峰**（val_bpb 2.9905）。于是这份 step 130000 的
> **健康**权重被标成 `val_bpb 2.99` —— 权重没错、`best_bpb` 也没受影响
> （它单独从 `st["best_bpb"]` 读），但**「按 meta 挑最好的存档」这件事被污染了**。
> 所以把「测的是哪一步」一起写下来（`val_step`），不留一个会被误读的孤立分数。

This is the same spike, one layer further out. The weights were healthy, the run was
healthy, and **not one line of log contradicted the label** — the corruption was in the
*reading* of the artifact, and the artifact is what a later reader picks from. So
`meta.val_step` is now written next to `meta.val_bpb`, and an isolated score can no longer
be silently attributed to `step`.

## A binary file dropped into the repo reads as corrupted encoding (二进制文件被当成编码损坏)

**2026-10-12.** `BINARY_SUFFIXES` in `tests/test_text_encoding.py` gained its Office /
audio-video / database classes. Cause: a `陈深的故事.docx` sitting untracked in the
repository root — and **not covered by `.gitignore`** — was scanned as text, and the guard
reported **「不是合法 UTF-8：0x87」**. The verdict was *correct*; the file simply is not
text. `.docx` is a zip archive, so it can never be valid UTF-8: this was a **missing entry
in the list, not a content problem**.

The shape is worth recording because the failure does not look like itself. The guard's scan
scope is **「已跟踪 + 未跟踪且未忽略」**, so *anyone* who drops a binary file into the
repository turns this test red, and what it prints reads like encoding corruption — the
whole point of the guard, i.e. the one signal that must not cry wolf. The fix is to add the
suffix, not to go looking for whatever "corrupted" the file.

---

# 500M / 语料线新踩的坑（2026-10-16）

> 这一批全部来自同一条线：从零训 250M/336M/500M、按体裁补中文语料。
> 按**代价**排序。每一条当时看起来都正常 —— 数字有、图有、结论顺理成章。
>
> 一句总纲：**没有一条是"代码崩了"，全都是"静默产出了错误的科学"。**
> 配套的现场记录与逐条证据在 [`gpu-training/README.md`](gpu-training/README.md) §三。

1. **探针装置的发散路径没有 EOS 分支。** 早期那条探针走
   `research.sample.generate_text` → `decode_loop`（`research/sample.py:205`），
   那条路径**没有 EOS 分支** ⇒ 每个答案都跑到 token 上限，"答不完整"是装置的产物。
   更贵的是那张表**跨了两个装置**（一条臂在旧装置、另一条在新装置），所以对比整个无效。
   修法：`_probe_eos.py` 复刻**页面策略**，并对每条臂做**自检**；坏的探针现在自己拒绝运行。
2. **`--eval-batches 4`：验证集只抽了 0.2%。** 每路 4 个窗口 = **4,096 token**
   （验证集 200 万/路），而且每次**重新随机抽**。实测：相邻两次 `val_mean` 抖
   **±0.2 nat**（`code` 那一路在 1.664 和 2.437 之间跳），而同期 train loss 是平滑的。
   两个连带后果：两臂的 0.2 nat 差**落在噪声里**；**`best.pt` 是按这个指标挑的**，
   所以挑出来的多半不是真最优（实测全程最小值出现在 step 44000，前后两次是 3.2220 和 3.1227）。
   守卫：默认 `--eval-batches 0` = 跑满整份验证集，且抽样窗口**固定**（固定种子），
   并按 `--batch` 分块前向（200 万 token 一次性前向会 OOM）。
3. **从"文件头"抽样是系统性骗人。** `chinese-fineweb-edu-v2` 每个 parquet 的
   **头 55,991 行固定是同一个来源（CCI3）块**，625 个文件全部如此。
   用 `datasets-server /first-rows` 看，会得到"source 全是 CCI3"—— 而它实际只占 18.65%。
   守卫：抽样要**跨整个文件**（每文件都是全量的 ≈1/625 缩影，所以整文件连续取是无偏的）。
4. **静默失败长得和"这个源没数据"一模一样。** LCCC 的 jsonl 每行是**裸数组**
   `["你 去 那儿…", "道歉 ！ ！…"]`，不是 `{"dialog":[…]}`；旧代码
   `if not isinstance(o, dict): continue` 把整片全扔了 —— `seen=0`、无异常、
   产物是个 **9 字节的空 zst**、统计里写着"0 token"。
   守卫：`seen == 0` **单独报警**，与"读到了但全被过滤"分开报。
5. **判据先出问题（这条线 6 次以上）。** 算术题写成 `17 + 24 = ?` 带上 3-gram 禁重复 ⇒
   我们 0–2/7、对照组 6–7/7（改成 `26+37=?` 并关掉禁重复后 6–7/7）；
   计分器把 `百位` 读成 100（假 ✅）；60 道那套的 `instr` 0/20 是 64 token 上限卡的；
   自写体裁词表**第一版把"小说"判到 21% 的字数占比**（因为「引号」单独命中就抢走整篇、
   「第X章」被当成小说标志，而实际命中的是《初二物理》第五章）。
   **这个项目里"数据是坏的"出现过 0 次，"判据是坏的"出现过 6 次以上。**
6. **按步数比两条臂是错的。** 一条臂跑到 96,000 步时另一条才 46,580 步（token 差 2 倍），
   "谁的 val 更低"完全取决于看哪一步。对齐到**等 token** 之后，结论才从
   "后跑的那条后来居上"变成"现代架构一直领先 0.2"。**比之前先问：两边数据量一样吗？**
7. **行占比 ≠ token 占比。** `wanjuan` 行数排第 5，但每行平均只有 398 字符，
   字符份额只有**行占比的 1/4**；`IndustryCorpus2` 反过来（25.4% 行 → 36.0% 字符）。
   按行数配比会系统性跑偏 —— 而"按行数配比"看起来比"按字符"更客观。
8. **一个源卡住能拖死一整轮。** 一个 675MB 的单文件在 CDN 上卡死 39 分钟
   （`_hfdl` 里的 `.incomplete` **0 字节增长**），把后面 11 个源全堵着。
   而它另外两个小文件已经切完 ⇒ 我据此断言"判据太严" —— 其实是**缺了最大的那个文件**。
   **先量源，再改判据。** 守卫：单个大文件走 xethub 会卡，重试时设 `HF_HUB_DISABLE_XET=1`。
9. **幂等：追加脚本重跑会重复追加。** 尾部追加的脚本重跑同一个 profile 会把同一份数据
   再加一遍，**而且不报错**（只是计数变大）。守卫：驱动脚本加幂等闸（已在 manifest 里就跳过），
   重跑前必须先撤记录。
10. **两轮并行会互相覆盖 manifest。** 追加脚本是"读 manifest → 追加 → 写 manifest"，
    两个进程同时跑**后写的覆盖先写的**，表现只是"某一路 token 数对不上"，而训练照跑。
    守卫：整条链**串行**。
11. **`pkill -f` 会杀掉自己。** 远程命令是 `bash -c <脚本全文>`，而模式就写在脚本里 ⇒
    `pkill -f "_corpus_src.py --profile classic"` 把**自己所在的 bash** 也匹配上了，
    会话当场断、什么都没打出来。守卫：按 PID 杀，并排除 `$$`。
12. **一次改一个变量，改动要跑冒烟测试。** 给训练脚本加课程学习时，新方法被插进了
    `Shards.__init__` 中间，`self.val` / `self.total_tokens` 变成 `return` 之后的死代码 ——
    报错出现在 200 行之外。是**冒烟测试**（2 层小模型 + 8M 假语料，1 秒跑完）抓出来的。
13. **静默的捷径会挡住修复。** 补语料脚本有一条捷径："已有原料就跳过抓取"。
    于是修好读取器之后，那个源的**空原料**还躺在盘上 ⇒ 它永远走"跳过抓取"、
    洗出 0 篇、再被"产物为空不切分"的闸拦下 —— **修复被一条优化挡住了**。
14. **磁盘下限要跟着进程数改。** `--floor-gb 6` 是"三条训练进程同时写 checkpoint"时代定的；
    现在只有两条、各约 2GB，还给 6GB 就是把两轮补语料全部卡死（实测一整轮 12 个源全被拦）。
15. **两个小工具坑**：`est_tokens = bytes/1.4798` 那个系数是**英文**的字节/token 比，
    中文实测 **0.5775 token/char** ⇒ 对中文分片高估约 **3.5 倍**（它只是估计字段，
    没进下游，但**别用它估剩余数据量**）；`_stats.jsonl` 里的数字是"抓取后、清洗前"，
    和最终 token 数不是一回事。
16. **补进来的料可能一次都不被采样。** 课程表里只写了 `code` / `qa`，而链子把新料
    追加成了**新 profile** `code2` / `qa2` ⇒ 这份料被完整抓完、洗完、写进 manifest、
    占满磁盘，然后**一次都不训练**，而 loss 曲线看不出任何异常 ——
    "语料补了"这件事在任何统计数字上都是真的，只有采样没发生。
    **这条路是双向的**：原来的输出只报"课表里想要但盘上没有"（缺料），
    而"盘上有但课表里没写"（**多了但不训**）没人管。
    守卫：启动器新增一句"**在盘上但本次不参与训练**"的告警（只报不拦，
    因为有些源是**故意**留库存不训的）—— 加完这一句**当场就抓出了第二条**（`qa2` 212M）。
17. **静默降级成一个"能跑通的结果"。** `blk.partition("\n答：")` 在块里没有 `答：` 时
    返回的第三项是**空串而不是报错**（Python 的 `partition` 语义），于是：
    `prompt` = 整个块 + `\n答：`、`answer` = **空**。
    代价实测：`enum_qa_3.txt` 有 **362 块**是"只有问句 + 列举项、没有 `答：`"写的
    ⇒ **3,303 行样本变成"教模型输出空字符串"**，而**条数一条不少**、门槛闸照过、
    去重照跑、产物照出 —— 从任何统计数字上都看不出来。
    守卫：`load_qa` 默认**直接抛异常**，并打印是哪一份文件、前两条长什么样；
    `strict=False` 才放宽（且打警告）。**默认那一档必须炸。**
18. **同一件事"写在两处"就一定会分叉，哪怕是同一次会话。** 检查脚本原先自己抄了一份
    权重表来算，"检查通过"而启动器里是另一套权重；本轮又出现同型：
    人工给一个批次文件补前缀，而生成脚本还在产出**没补**的版本 ——
    两边都"对"，下一次 rebuild 就会把人工补丁悄悄冲掉。
    守卫：修数据要**修在生成脚本里**，并让"重跑 builder 的产物 md5 == 盘上那一份"
    作为判据（实测这一条把"我只加了前缀、没动别的"证明了）。
19. **一个列表被当成两件事用，清空它就等于悄悄关掉一道闸。** `_build_v8.py` 的
    `TEXT_TRANSFORMS` 语义是「**这一轮构建要施加**到语料上的变换」（改名、去排版垃圾）。
    v19 的 `BASE` 已经是改过名的 `sft-qa5-v18.json` ⇒ 把它清空是**对的**。
    可判据里那句 `qkey(_tx(it["q"])) in allq` **借用的正是同一个列表** ——
    于是清空的那一刻，「替尺子补偿历史规范化」变成了空操作：
    墙上写着「两边都得先规范化」，实际两边都没规范 ⇒ 报出假错。
    代价实测：v19 构建报 **3 条假的**「标了教过却没在语料里」，**整个构建被拦住**
    （`_build_v19.py` 停在 `✗ 有 3 项没过 —— 停下，不写文件`）。
    逐字 diff 出的真实差异（`_diag_v19_ruler2.py`，相似度 0.982 / 0.961 / 0.924）：
      · 语料里是 `月神`，尺子里是 `夜神月` —— **改名只做了一边**
      · 语料的公式里没有零宽空格 U+200B，尺子里有 **19 个** —— **去零宽也只做了一边**
    两条**各自都必要**（`_test_hist_norm.py`）：只去零宽剩 2 条、只改名剩 1 条、
    两条都补 **0 条**（251/251 全对上）。
    守卫：拆成两个列表 —— `TEXT_TRANSFORMS`（构建时施加，**可以**是空的）与
    `HISTORICAL_NORM`（比尺子时补偿，**永不清空**），并且**把「靠它才对上的条数」打出来**：
    不打印的话「改了 0 处」和「改了 3 处」看起来都叫成功（同第 110 行那条原则）。
    ⚠️ 放宽判据之后必须**反向验**：本次专门验了「规范化有没有把留出题误判成污染」——
    **新增 0 条**，所以判据没有被改松，只是把假的错去掉了。
20. **有阈值的闸，如果阈值没拿"已知坏例"标定过，就等于没有闸 —— 而且比没有更坏。**
    `_check_ckpt_selfconsistency.py` 的判据是「模型在自己训练语料上的 CE 不该比日志
    `final_loss` 大太多」，阈值写的是 `logd * 10 + 1`（vocab 32000 ⇒ **8.37 nat**）。
    本意是"两个数不是同一个估计量，留足余量" —— 余量留到把**坏臂判成通过**：
    `xlv16` 的 CE **5.3732** < 8.37 ⇒ 判"通过"，而它的输出里有 **751 处 U+FFFD 无效字节**
    （健康臂 `xlv11` 只有 2 处）。症状是**"扫过了、没问题"**，比不扫更危险。
    拿三个已知点一标定，判据就自己浮出来了：

        arm      CE（自己语料）   日志 final_loss   **CE/日志**   人眼判据
        xlv11    **0.0038**       0.1394           0.027×        通顺中文 ✓
        xlv16    **5.3732**       0.7369           **7.3×**      751 处 U+FFFD ✗
        xlv17    **7.7165**       0.1220           **63.2×**     整段无效字节 ✗

    改成 `CE ≤ max(2.0, 3 × 该臂自己的日志)`，并且**把比值打进判决栏**
    —— `0.03×` 和 `63×` 比"上限 2.21"好读得多，也逼着人去看数量级。
    收紧后全量 30 条臂复扫：**不通过 2 条（xlv16 / xlv17）**，
    其余 24 条可读臂的比值全在 **0.003×–0.045×**，最差健康臂与最好坏臂之间
    **空着 160 倍** ⇒ 阈值落在一片空档里，这才是标定过的样子。
    ⚠️ 附带一条：这条闸**只比"日志与权重是否自洽"**，它管不了"训练本身好不好"；
    而且它没标定之前，那份"24 条通过"的名单是**不可信**的 —— 一条松阈值会让
    整张名单都失去意义（这次收紧后 24 条仍然通过，但那是**现在才被证明的**）。


---

## 陷阱：评测脚本的 `strict=False` 会静默吞掉架构不匹配

**2026-11-04 · 连续坑了三次才查出来**

### 症状

对 `ckpt_arm_v7b.pt` 跑 `bench_logic`，输出是**中英混杂的词汤**：

```
炭炭公开炭公开公开公开公开公开…           （第一版：贪心解码的重复循环）
tok甲 quiet全面提高消失 interests重返一届… （第二版：加了重复惩罚后的随机拼接）
```

### 三个叠加的错误

| # | 错误 | 后果 |
|---|---|---|
| 1 | 解码只有 `argmax`，没有 `rep_penalty` / `no_repeat_ngram` / `temp` | 输出在「公开公开公开」里循环；服务端（webchat）用的是 `1.15 / 3 / 0.8`，**口径不一致** |
| 2 | 建模型时无脑 `modern=True`（RoPE+SwiGLU） | 但 ckpt 是 **legacy**（`wpe.weight` + `fc/proj` + `ln1.bias` + untied `head`）|
| 3 | `load_state_dict(sd, strict=False)` | **静默跳过所有不匹配的键** → 模型跑随机权重 |

### 怎么发现的

不是靠看输出（输出只是"很差"，看不出根因），而是靠**参数量对不上**：

```
脚本打印    0.619B
ckpt 实际   509,678,080  (0.510B)
```

差 21% —— 这个矛盾逼出了架构错误。修正后：

```
架构判定: legacy → modern=False · tie=False
✅ 权重键完全匹配
载入 · 0.510B 参数
```

### 教训

1. **`strict=False` 等于关掉安全检查**。要用它就必须同时**显式报告**缺键/多键/形状不符，
   并在缺键超过 5% 时直接抛错。现在 `_run_bench_logic_ckpt.py::load_strict_report()` 就是这么做的。
2. **参数量是校验加载正确性的第一道关**。把「脚本打印的参数量」和「ckpt 里存的参数量/键算出来的量」
   对比，比看输出质量灵敏得多。
3. **"新脚本"≠"新架构"**：`research/sft_modern.py` 里的 *modern* 指新一代**训练脚本**，
   它能加载 legacy 架构的 base。S16 这条线全程是 **legacy 架构**，很容易记混。
4. **评测必须用与线上一致的解码参数**。评测用贪心、线上用温度采样，测出来的不是同一个模型。

---

## 陷阱：`np.concatenate` 累积缓冲是 O(n²)

**2026-11-04 · 让两个语料转换跑了 100 分钟只处理 2 个文件**

### 症状

平行语料 ingest 跑了 100 分钟，只处理 2 个 parquet，产出 18.5M token。
按这个速度 11 个文件要 9 小时。

### 根因

```python
buf = np.concatenate((buf, arr, np.array([EOS])))   # 每处理一篇就重新分配并拷贝整个 buf
```

一个 50M token 的分片约有 20 万篇文档，第 k 篇要拷约 k×250 个数
→ 累计 **≈5×10¹² 次元素拷贝**。分词根本不是瓶颈。

### 修法

```python
chunks.append(arr)          # O(1)
buf_tokens += arr.size + 1  # 只记账
...
if buf_tokens >= shard_tokens:          # 到点了才合并一次
    np.concatenate(chunks, dtype=np.uint16).tofile(path)
    chunks.clear()
```

### 效果

**100 分钟 / 2 个文件 → 200 秒 / 11 个文件（约 30 倍）**

### 附带踩到的第二个坑

改成块累积时，把「每篇后面追加一个 EOS」误写成了「整个分片末尾追加一个 EOS」：

```python
# 错：整片只有 1 个 EOS，所有文档连成一篇
arr = np.concatenate(chunks + [_eos])

# 对：每篇都带 EOS
chunks.append(arr); chunks.append(_eos)
```

**验证方法**：数分片里的 EOS 数量。
正确时「平均每 N token 一篇」应与文档长度分布一致：

```
cot_bins:      50,000,276 token · EOS 205,546 个 · 平均每 243 token 一篇  ✓
parallel_bins: 50,000,004 token · EOS 1,062,346 个 · 平均每 47 token 一篇  ✓
```

### 教训

1. **任何在循环里 `np.concatenate((大数组, 小数组))` 的写法都要怀疑 O(n²)**。
   用 list 攒块 + 一次性合并。
2. **性能优化的同时改语义是危险的**。这次一个"等价重写"悄悄破坏了文档分隔符，
   而输出体积正常、日志正常，只有下游（训练）才会受害。
3. **改完分片格式要立刻验证不变量**（EOS 数量、总 token、分片数）。

---
