"""CPT 起始 loss 的判据：**没有任何绝对阈值**。

为什么需要这个文件
------------------
判据原本是 ``wait_then_cpt.py`` 里的 ``LOSS_MAX = 4.5``，卡的是**前 50 步的窗口均值**。
它会误杀正常训练：同一统计量下 ``lr=3e-4`` 的首个窗口是 **5.3386** —— 先冲上基线
（**4.7588**）之上，再回落到 **4.4606**。``5.3386 > 4.5``，所以旧规则会在第 50 步
**SIGTERM 一个完全健康的 run**，而且它看起来像「检查生效了」。
证据：``research/results/lr-probe.json`` 的 ``arms[*].window50``。

⚠️ 射程：那条轨迹是 batch=16 / seq_len=512 / warmup=30 的 LR 探针，不是本 CPT 的
batch=48 / seq_len=1024 / warmup=40。所以这证明的是**该失效模式可发生**，
不是「CPT 上已经发生过」。见 ``docs/runbook-pilot.md`` §7.3。

判据本身（只有相对量，加「会不会回落」）
--------------------------------------
- **id 空间错位**：整条轨迹**从头到尾**没接近过基线 —— 错 id 空间的量级是 **6.98**，
  在基线上方 **2.221 nat**，且不会回落；
- **LR 暂态**：冲上基线之上再落回基线之下（实测超调 **0.675 nat**）——**不许杀**；
- **窗口太少**：一律 ``UNDECIDED``，**永远不杀**。

``MISALIGN_GAP_NAT = 1.5`` 不是调出来的：它是被两个实测数**夹住**的区间
（0.675 之下、2.221 之上，两侧各留 2 倍以上余量），有测试钉住这个不等式。
"""

from __future__ import annotations

#: 错 ``--tokenized-name`` 时的 loss 量级（实测，``research/results/lr-probe.json``）。
ID_MISMATCH_ORDER = 6.98

#: 与同语料基线的差值门槛：错位实测 2.221 nat 在它之上，最大超调 0.675 在它之下。
MISALIGN_GAP_NAT = 1.5

#: 少于这么多窗口不做任何判定 —— 「一个点看不出是暂态还是故障」是这里的核心洞见。
MIN_WINDOWS = 3

HEALTHY = "healthy"
LR_TRANSIENT = "lr_transient"
MISALIGNED = "id_space_misalignment"
UNDECIDED = "undecided"


def classify(window_means, *, baseline_mean, misalign_gap: float = MISALIGN_GAP_NAT,
             min_windows: int = MIN_WINDOWS) -> str:
    """给一串**窗口均值**定级：``HEALTHY`` / ``LR_TRANSIENT`` / ``MISALIGNED`` / ``UNDECIDED``。

    ``window_means`` 必须是与训练日志同口径的量（``research/posttrain.py`` 每
    ``log_every`` 步打印的那个「最近 log_every 步均值」），而不是逐 step 原值 ——
    两者的噪声差一个数量级，混用会让判定在噪声上抖动。
    """
    values = [float(v) for v in window_means]
    if len(values) < min_windows:
        return UNDECIDED
    gaps = [v - float(baseline_mean) for v in values]
    if min(gaps) >= misalign_gap:
        return MISALIGNED
    if max(gaps) > 0 and min(gaps) < 0:
        return LR_TRANSIENT
    return HEALTHY


def should_kill(window_means, **kwargs) -> bool:
    """只有 ``MISALIGNED`` 才允许杀掉训练进程。

    显式写成函数而不是让调用方比较字符串，是为了让「``UNDECIDED`` 不杀」这件事
    成为**默认行为**：调用方要杀就必须先拿到 ``MISALIGNED``，而不是忘掉某个分支。
    """
    return classify(window_means, **kwargs) == MISALIGNED


def describe(window_means, *, baseline_mean, **kwargs) -> dict:
    """给日志用的一小份可读结论（含实测数字，便于事后复算）。"""
    values = [float(v) for v in window_means]
    gaps = [v - float(baseline_mean) for v in values]
    return {
        "verdict": classify(values, baseline_mean=baseline_mean, **kwargs),
        "n_windows": len(values),
        "baseline_mean": round(float(baseline_mean), 4),
        "peak_gap": round(max(gaps), 4) if gaps else None,
        "trough_gap": round(min(gaps), 4) if gaps else None,
        "last_window": round(values[-1], 4) if values else None,
        "kill": should_kill(values, baseline_mean=baseline_mean, **kwargs),
    }
