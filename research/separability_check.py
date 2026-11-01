"""核查：两个语料上「BPB 能分开的 pair 数」与「成分探针能分开的 pair 数」。

图 2 暴露的一件事必须在写进论文之前核清楚：md-mix 上 BPB 只分开 11/15，
而探针（bound）分开 15/15 —— 也就是说「loss 比成分探针更锐利」在**多域语料上
是反的**。核心主张说的是 wiki；但如果不把这件事写清楚，审稿人看图就会发现。
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research.pilot_analysis import (  # noqa: E402
    combined_pairwise_test,
    load_groups,
    pairwise_significance,
)

# 这是个脚本式模块（没有 main()），所以那条「所有 CLI 都要接线」的元测试
# 管不到它 —— 但它照样在中文 Windows 的管道里打印 ⚠，也就是照样会崩。
# 元测试的覆盖面之外还有代码，这是那类漏网之一。
enable_utf8_output()

RESULTS = HERE / "results"
ARMS = {
    "wiki-330m": {"main": ["pilot-s", "pilot-s2", "pilot-s3", "pilot-s4"],
                  "winrep": "pilot-winrep"},
    "md-mix": {"main": ["pilot-s-md"], "winrep": "pilot-winrep-md"},
}
T = 3.0


def merged(names):
    out = {}
    for n in names:
        for v, rows in load_groups(RESULTS / f"{n}.jsonl").items():
            out.setdefault(v, []).extend(rows)
    return out


for corpus, spec in ARMS.items():
    main = merged(spec["main"])
    nper = len(main[list(main)[0]])
    bpb = {tuple(sorted((p["a"], p["b"]))): p for p in pairwise_significance(main)}
    ct = combined_pairwise_test(main, load_groups(RESULTS / f"{spec['winrep']}.jsonl"))
    probe_rows = {k: {tuple(sorted((r["a"], r["b"]))): r for r in d["rows"]}
                  for k, d in ct["probes"].items()}
    probe_sep = {k: (d["n_sep"], d["n"]) for k, d in ct["probes"].items()}

    print(f"===== {corpus}  (n={nper} 每变体) =====")
    nb = sum(1 for p in bpb.values() if p["significant"] is True)
    print(f"  BPB 分开: {nb}/{len(bpb)}")
    for k, (nsep, n) in probe_sep.items():
        print(f"  探针 {k}: 分开 {nsep}/{n}")

    # 探针能分、BPB 不能分的 pair —— 反方向的不对称，必须知道是哪些
    for pk, pr in probe_rows.items():
        worse = []
        for key, row in pr.items():
            b = bpb.get(key)
            if b is None:
                continue
            if row["t"] >= T and not (b["significant"] is True):
                worse.append((key, b["delta"], b["t"], b["se"], row["t"],
                              row["se_total"]))
        if worse:
            print(f"  ⚠ 探针分得开、BPB 分不开的 pair（{pk}）:")
            for key, d, t, se, pt, pse in sorted(worse, key=lambda x: -x[4]):
                print(f"     {key[0]} vs {key[1]}: BPB Δ={d:+.4f} "
                      f"SE={se:.4f} t={t:.2f} | 探针 t={pt:.2f} (SE={pse:.4f})")
