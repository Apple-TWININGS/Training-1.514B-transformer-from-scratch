"""``research/jsonl.py`` —— 结果文件的原子追加与容错读取。

为什么需要单独一个模块
----------------------
``research.sweep`` 支持**多进程并行**（``--shard 0/4``、``--shard 1/4`` … 各写同一个
``--out``），也依赖**中断后续跑**（run_id 幂等跳过）。这两点对结果文件提出了要求，
而「用 ``open(path, "a")`` 写一行 JSON」默认满足不了。

并发追加到底安不安全
--------------------
常见说法是「小于 ``PIPE_BUF`` 的写入是原子的」—— **那个保证属于管道，与普通文件无关**。
普通文件的并发追加靠的是 ``O_APPEND``：内核把「定位到文件末尾」和「写入」合成
一次原子操作，因此两个进程的 ``write(2)`` 不会交错。

但前提是**一行对应恰好一次 ``write(2)``**。而 Python 文本模式的默认缓冲会打破它：
``f.write(长行)`` 先进缓冲区，落盘时若超过缓冲区大小（默认 8 KiB）就被拆成多次
``write(2)``。于是两个进程的两行可能**互相穿插**，产出两条都无法解析的坏行。

本项目的结果行恰好很容易超 8 KiB —— 一条 result 里含 ``curve``、``curve_train``、
``probe_bpb``（多个探针组）和完整 ``config``。

**但单次 write 仍然不够。** 实测（本机 Windows，4 线程 × 25 行 × 29 KiB）：

===========================  ========  ========  ==========================
机制                          落地行数  完整行    结论
===========================  ========  ========  ==========================
``open('ab', buffering=0)``          82       81  **丢 19 行**（互相覆盖）
``os.open(O_APPEND)+os.write``        —        —  字节交错，读到非法 UTF-8
===========================  ========  ========  ==========================

原因是 **Windows 不提供 POSIX 的 ``O_APPEND`` 原子性** —— 「定位到末尾 + 写入」
被内核合成一次原子操作这件事，在 Windows 上不成立。Linux（本项目的实际运行
平台）上它成立，但把正确性押在"反正 GPU 机是 Linux"上是危险的假设。

所以 :func:`append_jsonl` 用**两道**保障：**排他锁**（主保障，跨平台、跨进程）
+ **单次 write**（在有锁的前提下确保锁内只有一次写，并让 Linux 上的无锁情形
也安全）。见 :func:`_acquire_lock`。

另一种坏行来自**进程被杀**（抢占式实例回收）：最后一行可能只写了一半。
这无法靠写入侧解决，只能靠读取侧容错 —— 见 :func:`read_jsonl`。

⚠️ 读取侧绝不静默丢数据
-----------------------
:func:`read_jsonl` 跳过坏行，但**必须把坏行报出来**。这篇论文的每个数字都来自这些
行，静默跳过等于悄悄改变样本。:func:`describe_bad` 会把行号与原因打印到 stderr。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

__all__ = ["append_jsonl", "dumps_json", "read_jsonl", "describe_bad", "JsonlReport"]

#: U+FFFD 的 **JSON 转义**写法。为什么不让它原字符落盘，见 :func:`dumps_json`。
REPLACEMENT_ESCAPE = "\\ufffd"


def dumps_json(obj: Any, **kwargs: Any) -> str:
    """``json.dumps``，但 U+FFFD 一律写成 ``\\ufffd`` 转义。

    为什么这件事必须做（2026-10-05 实测踩到）
    ----------------------------------------
    ``byte`` 家族的 token 就是**字节**，解码到 token 边界处必然截断多字节字符 ——
    于是「模型输出」本身里就有 U+FFFD（``research/sample.py`` 用它判「本轮被截断」，
    ``research/gen_metrics.py`` 明说它是**分词方式的结构性代价**，
    ``pilot-l-generation.jsonl`` 实测 80 处 / ``.json`` 9 处，全在生成文本末尾）。

    而 ``tests/test_text_encoding.py`` 的全文编码守卫把已跟踪文件里的 U+FFFD 判为
    「有字节在某次非 UTF-8 写入中被替换掉了」—— **字节层无法把这两件事分开**。
    仓库既有的约定因此是：**不让 U+FFFD 以原字符进已跟踪文件**。``research/qualitative.py``
    的 ``_display`` 把它换成可读标记 ``⟨U+FFFD⟩``，``tests/test_qualitative.py`` 有一条
    「报告里不许出现裸 U+FFFD」钉住它；``generation_panel`` 的 ``.md`` 也照做。

    ``.md`` 用可读标记（给人看），``.json`` / ``.jsonl`` 用 **JSON 转义**（给机器读）：
    转义后 ``json.loads`` 拿到的**仍是同一个 U+FFFD**，值一位不差，
    文件里却只剩 ASCII —— 计数照旧，守卫也不再误报。
    """
    return json.dumps(obj, ensure_ascii=False, **kwargs).replace("\ufffd", REPLACEMENT_ESCAPE)


class JsonlReport:
    """一次读取的诊断结果：坏行的行号与原因。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.bad: list[tuple[int, str]] = []
        self.n_lines = 0
        self.n_rows = 0

    @property
    def clean(self) -> bool:
        return not self.bad

    def summary(self) -> str:
        if self.clean:
            return f"{self.path}: {self.n_rows} 条正常"
        return (
            f"{self.path}: {self.n_rows} 条正常，**{len(self.bad)} 条损坏**"
            f"（共 {self.n_lines} 行）"
        )


# 锁的实现已抽到 data/locking.py 共享（data/pipeline.py 更新 manifest 也要用同一把锁）。
# 这里以 `_acquire_lock` / `_release_lock` 的名字导入，是因为本模块内部按下述名字调用，
# 而 tests/test_jsonl.py 会 monkeypatch 这两个名字来验证「确实持锁了」。
from data.locking import acquire_lock as _acquire_lock  # noqa: E402
from data.locking import release_lock as _release_lock  # noqa: E402


def append_jsonl(path: str | Path, obj: Any) -> int:
    """把 ``obj`` 作为一行 JSON **原子地**追加到 ``path``。

    正确性靠**两道**保障，缺一不可：

    1. **排他锁**：跨进程串行化写入。这是主保障 —— 因为 ``O_APPEND`` 的原子性
       并非处处成立（Windows 上完全没有）。
    2. **单次 ``write``**：``buffering=0`` 使 ``open`` 返回裸 ``FileIO``，其 ``write``
       对应一次 ``write(2)``，不会被文本缓冲把长行拆开。在 Linux 上这一条本身就
       足以保证并发追加安全；在有锁的前提下它进一步确保「锁内只有一次写」。

    因此多个 ``--shard`` 进程并发追加同一文件是安全的。

    Args:
        path: 目标文件，不存在则创建。
        obj: 可 JSON 序列化的对象（通常是一个 run 的 result dict）。

    Returns:
        写入的字节数（含换行）。

    Raises:
        OSError: 写入字节数与预期不符（如磁盘满）。宁可显式失败，
            也不留一条半行去污染后续读取。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 尾随换行必须与内容在同一次 write 里，否则又会出现"半行"
    # 序列化走 dumps_json：U+FFFD 转义（理由见该函数），长度/原子性与原先一致。
    data = (dumps_json(obj) + "\n").encode("utf-8")

    target = open(path, "ab", buffering=0)
    try:
        _acquire_lock(target.fileno())
        try:
            # 加锁后 seek 到末尾：抢占式场景下别的进程可能已追加过内容
            target.seek(0, os.SEEK_END)
            written = target.write(data)
        finally:
            _release_lock(target.fileno())
    finally:
        target.close()

    if written != len(data):
        raise OSError(
            f"追加 {path} 时只写入 {written}/{len(data)} 字节 —— "
            f"文件里可能已留下半行，需手工清理该行后重跑。"
        )
    return written


def read_jsonl(
    path: str | Path,
    *,
    require: tuple[str, ...] = (),
) -> tuple[list[dict], JsonlReport]:
    """容错读取 JSONL。

    坏行（进程被杀留下的半行、并发交错、非对象）**跳过而不抛异常**，
    但会被记录在返回的 :class:`JsonlReport` 里，由调用方显式报出。

    为什么不是「直接抛异常」：坏行最可能出现于抢占式实例被回收之后，
    而那时正是最需要把已完成的结果汇总出来的时候。一次崩溃不该让整批结果作废。
    但也不能静默 —— 见模块 docstring。

    Args:
        path: 结果文件。
        require: 每行必须具备的键；缺任一键即视为坏行。

    Returns:
        ``(rows, report)``。
    """
    path = Path(path)
    report = JsonlReport(path)
    rows: list[dict] = []
    if not path.exists():
        return rows, report

    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            report.n_lines += 1
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                report.bad.append((lineno, f"JSON 解析失败：{e.msg}（位置 {e.colno}）"))
                continue
            if not isinstance(obj, dict):
                report.bad.append((lineno, f"顶层不是对象，而是 {type(obj).__name__}"))
                continue
            missing = [k for k in require if k not in obj]
            if missing:
                report.bad.append((lineno, f"缺少必需键：{', '.join(missing)}"))
                continue
            rows.append(obj)

    report.n_rows = len(rows)
    return rows, report


def describe_bad(report: JsonlReport, *, stream=None, max_show: int = 10) -> None:
    """把坏行情况报到 stderr。干净时静默。

    ``stream`` 默认在**调用时**取 ``sys.stderr``，而不是在函数定义时绑定。
    写成 ``stream=sys.stderr`` 会在**导入模块那一刻**就把原对象钉死，
    于是 ``contextlib.redirect_stderr(...)``（以及 pytest 的 capsys）
    对它完全无效 —— 消息会绕过去写到原来的 fd 2。
    这里默认 None、进函数再解析，redirect 才管得住。
    """
    if report.clean:
        return
    if stream is None:
        stream = sys.stderr
    print(f"⚠️  {report.summary()}", file=stream)
    for lineno, why in report.bad[:max_show]:
        print(f"      第 {lineno} 行：{why}", file=stream)
    if len(report.bad) > max_show:
        print(f"      …另有 {len(report.bad) - max_show} 条", file=stream)
    print(
        "    这些行已被跳过。若数量异常，多半是并发写入或进程被杀留下的残行；"
        "对应 run 可用同一命令重跑（run_id 幂等）。",
        file=stream,
    )
