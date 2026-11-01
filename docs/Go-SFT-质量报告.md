# 教师生成 Go SFT：质量报告

原始 **485** 条 → 入库 **244** 条（50.3%）

| 剔除原因 | 条数 |
|---|---:|
| 语法错（tree-sitter 报 ERROR） | 224 |
| 近似重复(汉明≤4) | 17 |

## 内容体检（65 条有提醒，未剔除）

- `管道模式：实现 3 级 pipeline（生成数字 → 平方 → 过滤偶数），全` → 含偷懒标记
- `扇入扇出：实现 fan-out/fan-in：一个输入 channel 分发给 ` → 含偷懒标记
- `select 多路：用 select 同时监听两个 channel 与 ctx.` → 含偷懒标记
- `对象池：用 sync.Pool 复用 []byte 缓冲，减少 GC 压力。要求` → 含偷懒标记
- `生产者消费者：用无缓冲 channel 实现严格交替打印（生产者一次、消费者一次` → 含偷懒标记
- `扇入扇出：实现 fan-out/fan-in：一个输入 channel 分发给 ` → 含偷懒标记
- `并发基础：起 3 个 goroutine 分别算子任务，用 WaitGroup ` → 含偷懒标记
- `互斥锁：用 sync.Mutex 保护一个 map 的并发读写，并提供 Get/` → 并发题写成串行
- `中间件：写一个 http.Handler 中间件：记录耗时并注入 request` → 含偷懒标记
- `并发基础：起 3 个 goroutine 分别算子任务，用 WaitGroup ` → 含偷懒标记
- `并发基础：起 3 个 goroutine 分别算子任务，用 WaitGroup ` → 含偷懒标记
- `原子操作：用 sync/atomic 实现一个无锁计数器，并在高并发下打印最终值` → 含偷懒标记
- `管道模式：实现 3 级 pipeline（生成数字 → 平方 → 过滤偶数），全` → 含偷懒标记
- `接口与多态：定义 Shape 接口，实现 Circle/Rectangle，并按` → 含偷懒标记
- `并发基础：起 3 个 goroutine 分别算子任务，用 WaitGroup ` → 含偷懒标记

## 已知局限

- 这是**语法级**验证（tree-sitter），不是编译级：没有 go 工具链，类型错误、未使用变量抓不到；
- 教师生成的分布在 30 个主题内，**只能当 SFT 补充**，不进预训练；
- 每条入库后应占代码 SFT ≤20%，且带 `src=teacher` 以便 ablation。
