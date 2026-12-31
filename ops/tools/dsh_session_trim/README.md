# dsh-session-trim — DSH session log trimmer (keep the latest N turns)

Trim a huge DeepSeek Harness (DSH) v4 `session.v4.jsonl(.zstd)` log down to a small, loadable log. This helps when opening a session makes the host run out of JavaScript heap memory.

**English quick start:** install this directory as a local DSH plugin (**Plugins → Add plugin**), then run `/trim-sessions` to list large logs and `/trim-session <session-id> [--turns 20]` to preview. Add `--apply` to back up, validate, and replace a session that is **not open** in DSH. The CLI below remains available when DSH cannot start at all. Change history and verification notes: [CHANGELOG.md](CHANGELOG.md).

**为什么需要它**：DSH 的 `/compact` / 自动 compaction 只折叠“给模型看的上下文”，按设计**不会删除磁盘日志**；而打开 session 时整份日志要载入内存。本工具保留「系统提示 + 切点时刻的 compaction checkpoint」作为旧历史摘要，再完整保留**最近 N 轮**的原始事件（turn/step、assistant、tool call/result…），因此会比新开一个空 session 更有连续性。默认 `--turns 20`，插件限制 1–50（推荐 15–30）。

## 作为 DSH 插件使用（推荐）

本目录同时是一个 Host-only DSH bundle（`package.json` + `cordis.patch.yml` + `index.js`）。安装方式：
**Plugins → Add plugin** 选择本目录（或由 `plugin_manager` 安装本地目录），然后在任意会话的输入框运行（无需重启即可生效，若页面未刷新可重开一次）：

- `/trim-sessions [count]`：列出最大的会话日志（大小、是否在 DSH 中打开、本地修改时间），最多显示 50 条。
- `/trim-session <session-id> [--turns N]`：**预览 + 校验**（不改文件），给出下一步命令。
- `/trim-session <session-id> [--turns N] --apply`：异步计算校验、备份原日志 → 校验（含 inbox 投影）→ 备份完成后再次确认会话未打开 → 原子替换 → 重置投影缓存并写报告。
- 插件**拒绝裁剪当前打开的会话**；`ctx.sessions` 不可用或查询失败时**拒绝执行**（fail-closed），不会把“查不到”当作“未打开”。正常流程：开一个能打开的小会话，裁剪那个过大的未打开会话，然后重新打开它。
- `--session-dir <dir>` 可指向显式会话目录（测试副本/恢复用）。指向 `DSH_HOME/sessions` 之外的副本时不保证 live 安全，也**不会**触碰真实会话的投影缓存；备份写到副本目录的 `session-trim-backups/`。
- 插件内部用 DSH 自带的 Electron/Node 运行 `trim_session.mjs`，不要求用户另装 Node；文件格式与校验逻辑与 CLI 完全共用。如果 DSH 校验器被跳过，插件按失败处理。`--turns` 接受 1–50（推荐 15–30）。
- 预览/结果的说明文字以英文为主；插件卡片标题和描述有中文与英文（`locale/zh.json`、`locale/en.json`）。

DSH 完全起不来时仍请用下面的命令行方式。

## 用法（CLI）

需要 Node.js ≥ 24。

```powershell
cd <本目录>

# 1) 干跑：分析 + 校验，不改任何文件
node trim_session.mjs --session <session-id> --turns 20

# 2) 输出一份裁剪副本，原 session 完全不动
node trim_session.mjs --session <session-id> --turns 20 --out <path>\trimmed-session.zstd

# 3) 真正应用：先完全退出 DSH（确认 DeepSeek Harness.exe 都没了），再跑
node trim_session.mjs --session <session-id> --turns 20 --apply
```

说明：
- 不传 `--session` 时自动选 `%USERPROFILE%\.dsh\sessions` 下**最大**的 session。
- `--turns N`：保留最近 N 轮（默认 20）。15 = 更小、20 = 推荐、30 = 保留更多。插件模式额外限制 1–50。
- `--apply` 检测到 `DeepSeek Harness.exe` 还在运行会拒绝（退出码 3）。`--force` 只用于在副本上测试。
- `--out` 和 `--apply` 二选一。
- 校验会做三层：
  1. DSH 的 `validateSessionLog`（header / envelope / surface / source refs）；
  2. 用 DSH 的 `JsonlSessionPersistence.open(id, 'read')` **实际加载整份裁剪日志**，覆盖 v4 生命周期校验（turn/step 顺序、tool call 生命周期、受保护 system head 等）；
  3. 重放 `agent/inbox/spliced` 的 durable inbox 投影队列（范围与重复 id 检查）。DSH 自身校验不覆盖投影。
  校验不通过不会替换原文件；`--no-dsh-validate` 可跳过校验（不推荐；插件模式下跳过视为失败）。
- 校验用的 Electron 可执行文件/安装目录：优先 `DSH_NODE_EXECUTABLE` / `DSH_INSTALL_DIR`，否则尝试常见安装路径。

## 裁剪后保留什么

**前缀（旧历史，合成 turn 1）**
1. `permission/preset`、`sandbox/mode`、`approval/policy`、`team/mode`、`model/selection` 配置；
2. 最新标题（仅当是普通用户标题、`messageSeqs` 为空时；LLM 标题丢弃以便重建）；
3. `turn/start {turn:1}` + `step/start {turn:1,step:1}`；
4. 切点时刻 surface 的 **system prompt**；
5. 切点时刻 surface 上**最新的 compaction checkpoint**（转为 `surfaceOp:"append"`）；
6. `step/end` + `turn/end {reason:{kind:'completed'}}`。

**后缀（最近 N 轮原始事件）**
- 从切点 turn 的 `turn/start` 到快照末尾的全部原始事件，包括 `assistant/message`、`tool/call`、`tool/result`、`job/*`、`request/header`、`assistant/attempt` 等；
- 丢弃窗口内的 `compaction/start|summary|end|prune` 和 checkpoint（否则最近的历史又被摘要遮住）；
- 丢弃 `session-log-deepseek/delivery-accepted`、`session/title`、`session/title-llm-request`、`session/end-seed`；
- 引用被丢弃前缀节点的 replacement（tool/result 修剪等）自动丢弃；
- 丢弃的 inbox 插入/领取 splice：切点前仍未消费的 inbox 队列会在合成前缀里用插入 splice 重建，保证后缀里的 claim/删除 splice 合法；
- 轮次重新编号为 `turn 2..N+1`（step 编号不变），`seq` 从 0 连续重编；
- `surfaceOp`、`sourceEventSeqs`、`headerSeq`、`throughSeq`、`messageSeqs`、`data.turn` 等引用全部重映射。

**已知取舍**
- 切点时刻 surface 上除 system + checkpoint 之外的旧节点不会带入模型上下文；它们只在原日志/备份里。checkpoint 是切点前某一时刻生成的，因此 checkpoint 之后到切点前那一小段旧内容可能既不在前缀摘要里、也不在保留的 N 轮里。
- 最近 N 轮是**完整原始事件**（不做摘要）；最终模型 surface 可能明显变大，下次请求时 DSH 自己的 compaction 会按上下文窗口重新折叠。
- 这只能减薄磁盘日志/加载压力，不会改变已经交给模型的上下文窗口大小。

## 安全与回滚

- 默认 dry-run；`--out` 不动原文件；`--apply` 才替换。
- **CLI `--apply`** 先复制原文件到 `%USERPROFILE%\.dsh\session-backups\<session-id>-<YYYYMMDD-HHMMSS>\` 并校验 sha256；同时备份并重置 `storages/session_projcache/sessions/<id>.json`，写入 `trim-report.json`。
- **插件 `--apply`** 备份到 `%USERPROFILE%\.dsh\session-backups\<session-id>-plugin-<YYYYMMDD-HHMMSS>\`（`--session-dir` 外部副本则在该副本目录的 `session-trim-backups/` 下），并写出 `trim-report.json`，结果里会给出备份和报告路径。仅当目标是 DSH 正常会话目录时才备份/重置投影缓存。
- 裁剪候选使用 checksummed Zstandard 帧（header 独立一帧，events 按 ~256 KB 分帧），写临时文件后 `rename` 原子替换。备份完成、rename 之前会再做一次 fail-closed 的 live 检查。
- **回滚**：完全退出 DSH → 将备份目录里的 `session.v4.jsonl.zstd` 复制回原会话目录覆盖当前日志（如备份里有 `projcache-*.json` 可覆盖回 `storages/session_projcache/sessions/<id>.json`，或直接删除该缓存文件让 DSH 重建）→ 重启 DSH 打开该会话。
- 原日志备份不会自动删除；确认新日志可用后由用户自行清理。

## 限制与注意

- 基于 DSH 0.4.0-rc.1 的 v4 日志格式；DSH 升级后先 dry-run/`--out` 校验再用。
- 切点 surface 上**必须有 compaction checkpoint**，否则工具直接拒绝（旧历史会丢，工具不会冒险）；没有 `turn/start`、切点 surface 为空或首节点不是 system 同样拒绝。
- 建议：`--apply` 后重新打开会话，确认标题和最近 N 轮消息都在、旧摘要可见；原备份保留。
- 测试/验证记录与修复历史见 [CHANGELOG.md](CHANGELOG.md)。
