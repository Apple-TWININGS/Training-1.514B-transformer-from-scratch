# dsh-session-trim — DSH 会话日志裁剪器（保留最近 N 轮）

把 DeepSeek Harness（DSH）v4 的巨型 `session.v4.jsonl.zstd` 裁成可加载的小日志，解决
启动时 host 进程 `JavaScript heap out of memory`（约 4 GB JS 堆打爆）的问题。

> **为什么需要它**：DSH 的 `/compact` / 自动 compaction 只折叠“给模型看的上下文”，
> 按设计**不会删除磁盘日志**；而打开 session 时整份日志要载入内存。本工具保留
> 「系统提示 + 切点时刻的 compaction checkpoint」作为旧历史摘要，再完整保留**最近 N 轮**
> 的原始事件（turn/step、assistant、tool call/result…），因此会比新开一个空 session
> 更有连续性。默认 `--turns 20`，可设 15–30。

## 用法

需要 Node.js ≥ 24（本机 v25.2.1 可用）。

```powershell
cd C:\my_projects\Training-a-transformer-from-scratch\ops\tools\dsh_session_trim

# 1) 干跑：分析 + 校验，不改任何文件
.\run.cmd --session session-6945b043-c522-4988-b9b2-d78ff8c93ce6 --turns 20

# 2) 输出一份裁剪副本，原 session 完全不动
.\run.cmd --session session-6945b043-c522-4988-b9b2-d78ff8c93ce6 --turns 20 --out C:\my_projects\Training-a-transformer-from-scratch\.cache\trimmed-session.zstd

# 3) 真正应用：先完全退出 DSH（确认 DeepSeek Harness.exe 都没了），再跑
.\run.cmd --session session-6945b043-c522-4988-b9b2-d78ff8c93ce6 --turns 20 --apply

# 或者直接双击 apply-this-session.cmd（会先让你确认，并自动拒绝在 DSH 运行时执行）
```

说明：
- 不传 `--session` 时自动选 `%USERPROFILE%\.dsh\sessions` 下**最大**的 session。
- `--turns N`：保留最近 N 轮（默认 20）。15 = 更小、20 = 推荐、30 = 保留更多。
- `--apply` 检测到 `DeepSeek Harness.exe` 还在运行会拒绝（退出码 3）。`--force` 只用于在副本上测试。
- `--out` 和 `--apply` 二选一。
- 校验会做三层：
  1. DSH 的 `validateSessionLog`（header / envelope / surface / source refs）；
  2. 用 DSH 的 `JsonlSessionPersistence.open(id, 'read')` **实际加载整份裁剪日志**，
     从而覆盖 v4 生命周期校验（turn/step 顺序、tool call 生命周期、受保护 system head 等）；
  3. 重放 `agent/inbox/spliced` 的 durable inbox 投影队列（范围与重复 id 检查）。这两项
     DSH 自身校验不覆盖投影；2.0.0 正是漏了 inbox 投影而在打开时失败（见下）。
  校验不通过不会替换原文件，候选文件会保留供排查；`--no-dsh-validate` 可跳过（不推荐）。
- 校验用的 Electron 可执行文件/安装目录：优先 `DSH_NODE_EXECUTABLE` / `DSH_INSTALL_DIR`，
  否则尝试 `D:\DSH\DeepSeek Harness.exe` 和 `%LOCALAPPDATA%\Programs\DeepSeek Harness\`。

## 裁剪后保留什么

**前缀（旧历史，合成 turn 1）**
1. `permission/preset`、`sandbox/mode`、`approval/policy`、`team/mode`、`model/selection` 配置；
2. 最新标题（仅当是普通用户标题、`messageSeqs` 为空时；LLM 标题丢弃以便重建）；
3. `turn/start {turn:1}` + `step/start {turn:1,step:1}`；
4. 切点时刻 surface 的 **system prompt**；
5. 切点时刻 surface 上**最新的 compaction checkpoint**（转为 `surfaceOp:"append"`；含
   `<compacted-summary>` 与 `<recent-messages>` 的 154 KB 自包含摘要）；
6. `step/end` + `turn/end {reason:{kind:'completed'}}`。

**后缀（最近 N 轮原始事件）**
- 从切点 turn 的 `turn/start` 到快照末尾的全部原始事件，包括 `assistant/message`、
  `tool/call`、`tool/result`、`job/*`、`request/header`、`assistant/attempt` 等；
- 丢弃窗口内的 `compaction/start|summary|end|prune` 和 checkpoint（否则最近的历史又被摘要遮住）；
- 丢弃 `session-log-deepseek/delivery-accepted`、`session/title`、`session/title-llm-request`、
  `session/end-seed`；
- 引用被丢弃前缀节点的 replacement（tool/result 修剪等）自动丢弃；
- 轮次重新编号为 `turn 2..N+1`（step 编号不变），`seq` 从 0 连续重编；
- `surfaceOp`、`sourceEventSeqs`、`headerSeq`、`throughSeq`、`messageSeqs`、`data.turn`
  等引用全部重映射。

**已知取舍**
- 切点时刻 surface 上除 system + checkpoint 之外的节点（本会话 20 轮模式为 159 个节点，
  属于切点前那一轮、即最近 20 轮之外）不会带入模型上下文；它们只在原日志/备份里。
  checkpoint 是切点前某一时刻生成的，因此 checkpoint 之后到切点前那一小段旧内容可能
  既不在前缀摘要里、也不在保留的 N 轮里。
- 最近 N 轮是**完整原始事件**（不做摘要）；最终模型 surface 会明显变大（20 轮约 3.4k 个节点），
  下次请求时 DSH 自己的 compaction 会按上下文窗口重新折叠。这符合“保留最近工作”的目标。

## 安全

- 默认 dry-run；`--out` 不动原文件；`--apply` 才替换。
- `--apply` 先复制原文件到：
  `%USERPROFILE%\.dsh\session-backups\<session-id>-<YYYYMMDD-HHMMSS>\`
  并校验 sha256；同时备份并重置 `storages/session_projcache/sessions/<id>.json`；
  写入 `trim-report.json`（含前后大小、sha256、保留轮次、校验结果、备份路径）。
- 裁剪候选使用 checksummed Zstandard 帧（与 DSH 自身 JSONL backend 一致：header 独立一帧，
  events 按 ~256 KB 分帧），写临时文件后 `rename` 原子替换。
- 原日志不删除；旧 transcript 仍在备份目录里。

## 验证记录（2026-12-31，实时会话快照）

原日志：`session-6945b043-c522-4988-b9b2-d78ff8c93ce6`，约 164 MB（压缩）/ 520 MB（解压）/
约 17.99 万事件 / 2434 个 turn。原崩溃日志在
`C:\Users\夜神月GSK\AppData\Roaming\@deepseek-ai\dsh-desktop\logs\crash-2026-12-31T01-23-10-149Z-host.log`：
`FATAL ERROR: MarkCompactCollector: young object promotion failed Allocation failed - JavaScript heap out of memory`。

| `--turns` | 切点 turn | 新文件 | 占原大小 | 事件数 | 校验 |
|---:|---:|---:|---:|---:|---|
| 15 | 2420 | **5.10 MB** | 3.1% | 4,074 | `VALID … persistence=OK` |
| 20 | 2415 | **10.50 MB** | 6.4% | ~10,970 | `VALID … persistence=OK` |
| 30 | 2405 | **13.18 MB** | 8.0% | 14,365 | `VALID … persistence=OK` |

- 另在临时 DSH_HOME 的**会话副本**上完整跑过 `--apply --force`：原文件备份 164 MB、sha256 校验通过、
  裁剪文件 10.5 MB 替换成功、projcache 备份并重置、`trim-report.json` 生成。
- 结果数字随实时会话继续增长会略有变化。

## 修复记录（2.0.1，2026-12-31）

- **症状**：2.0.0 裁剪后 `validateSessionLog` 与 `JsonlSessionPersistence.open` 都通过，但 GUI 打开该 session 报
  `历史加载失败: failed to project session "session-6945b043-…": invalid persisted inbox splice at session seq 13 (gateway/internal)`。
- **原因**：切点之前已有 pending 的 inbox 消息（`agent/inbox/spliced` 的插入事件在 cut 之前），保留的最近
  N 轮里从 `turn/start` 之后的 claim/删除事件（如 `target: next-step, removedCount: 3`）引用这些队列内容；
  2.0.0 丢弃了前缀里的插入事件，导致投影回放时队列为空、删除越界。`validateSessionLog`/persistence
  open 不会运行 projection，所以当时没报错。
- **修复**：`collect()` 在扫描原日志时同步重放 `seq < cutSeq` 的 inbox splice 得到切点队列；`buildTrimmed()`
  在合成前缀末尾（`turn 1` 的 `turn/end` 与后缀之间）为每个非空队列注入一条 `agent/inbox/spliced` 插入事件
  （`start: 0, inserted: 原始消息对象`），使保留后缀里的 claim/删除 splice 的坐标与 id 保持一致；
  `verifyBuiltin()` 与 `validate_trimmed.mjs` 都加入 inbox 队列回放校验。
- **该 session 已恢复**：从 13:59:55 备份的原日志用 2.0.1 重新裁剪（20 轮，11037 事件，含 2 条合成插入），
  写入前经 DSH 校验 + inbox 回放（0 失败，末态队列与 claim 均空，与原日志一致）。
  原 172MB 备份仍在 `%USERPROFILE%\.dsh\session-backups\session-6945b043-…-20261231-135955\`；
  损坏的旧裁剪件与中间修复件也在相邻 `-repaired-*` 目录留档。

## 注意

- 基于当前 DSH 0.4.0-rc.1 的 v4 日志格式；DSH 升级后先 dry-run/`--out` 校验再用。
- 若 session 没有 compaction checkpoint（或没有任何 turn/start），工具会直接拒绝，不会破坏日志。
- 建议：`--apply` 后重启 DSH，确认 session 能正常打开、标题和最近 N 轮消息都在；原备份保留。
