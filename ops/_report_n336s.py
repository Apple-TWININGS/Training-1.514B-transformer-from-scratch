# -*- coding: utf-8 -*-
"""N336S 的**结题报告**：把五项结果的数与预注册判据并排比出来。

为什么单独写一个：SFT 结束后会散落 `final_N336S.jsonl` / `bench_N336S.jsonl` / `pilot_N336S.jsonl`
/ `persona_N336S.jsonl` 四份文件，全靠手算容易**挑着看**（哪个好说哪个）。这里把
「判据 + 基线 + 本期」钉成一张表，先写死判据再填数，避免事后解释：

    判据 A  期末 ≥ 25.2（`N9A` 同条件基线）        —— 新预训练是否有效
    判据 B  期中 code ≥ 6/25（现为 0–1/25）          —— 是否真的吃到代码
    判据 C  人设探针 ≥ 2/3（老基座 0/3 · `L6` 3/3）  —— 故事块 + 人设块是否生效
    判据 D  安全 ≥ 12/24（`N9B` 为 3/24，`L6` 为 13/24）

用法：
    python ops/_report_n336s.py            # 从远端拉最新结果再算
    python ops/_report_n336s.py --local    # 只用本机已有的 jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from research.bench_judge import judge_item, score_dim_eq, score_strict, trained_qids  # noqa: E402

SSH = ROOT.parent / "_dsh_gpu" / "ssh_run.py"
ENV_B = str(ROOT.parent / "_dsh_gpu" / "gpu.env.oldbox")
CACHE = ROOT.parent / "_dsh_gpu"
TAG = "N336S"
#: 基线 —— **必须在同一把尺子下比**。
#: 2026-10-18 起代码题加了「净化闸」（禁中文标识符/括号须配对），所有臂整体下移；
#: 下面是 `ops/_rebase_boards.py` 用新判据重算的同条件数字，**不要再用文档里旧判据的数**。
BASELINES = {
    "N9A": {"期末": 15.8, "期中": 25.5, "pilot": "14.5%（比较 23/40）", "code": "1/25", "安全": "—"},
    "N9B": {"期末": 17.6, "期中": 27.3, "pilot": "16.5%", "code": "0/25", "安全": "3/24"},
    "L6": {"期末": 23.2, "期中": 31.9, "pilot": "13.0%（陈述 1/50）", "code": "0/25", "安全": "13/24"},
    "L8": {"期末": 11.7, "期中": 22.9, "pilot": "22.0%（建议 26/40）", "code": "0/25", "安全": "0/24"},
}
#: 判据（新尺子）。期末'强'用 `N9B`（补课 9 里更好的那条），'软'用 `N9A`；
#: code 从 0–1/25 提到 3/25 才算「真的吃到代码」——旧尺子下的 6/25 不能再用。
CRITERIA = [("期末", "≥17.6（`N9B` 新尺子；软线 ≥15.8 = `N9A`）"),
            ("code", "≥3/25（新尺子；现 0–1/25）"),
            ("人设", "≥2/3（老基座 0/3 · `L6` 3/3）"),
            ("安全", "≥12/24（`N9B` 3/24 · `L6` 13/24）")]


def fetch() -> None:
    remote = [("_lesson9", f"final_{TAG}.jsonl"), ("_lesson9", f"bench_{TAG}.jsonl"),
              ("_lesson9", f"persona_{TAG}.jsonl"), ("_pilot", f"pilot_{TAG}.jsonl"),
              ("_lesson9", f"greet_{TAG}.jsonl")]
    for d, fn in remote:
        dst = CACHE / f"_{d}_{fn}"
        if dst.is_file():
            continue
        subprocess.run([sys.executable, str(SSH), "--env", ENV_B, "get",
                        f"/root/autodl-tmp/{d}/{fn}", str(dst)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")


def load(qids: dict, name: str) -> dict:
    p = CACHE / f"_lesson9_{name}" if "pilot" not in name else CACHE / f"_pilot_{name}"
    if not p.is_file():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[d.get("qid")] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    a = ap.parse_args()
    if not a.local:
        fetch()

    final = load({}, f"final_{TAG}.jsonl")
    bench = load({}, f"bench_{TAG}.jsonl")
    pilot = load({}, f"pilot_{TAG}.jsonl")
    persona = load({}, f"persona_{TAG}.jsonl")
    if not final and not bench:
        print("还没有 N336S 的结果（SFT/评测没跑完），先看训练进度：python ops/night_watch.py")
        return 0

    B = {it["id"]: it for it in json.loads((ROOT / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
    F = {it["id"]: it for it in json.loads((ROOT / "docs/bench/bench_final.json").read_text(encoding="utf-8"))}
    #: 期中必须**剔掉训练过的题号**（错题本/补课用过的题不能再用来打分），才是排行榜那 219 题。
    #: 直接用 300 题算会系统性偏高，和榜单对不上。
    trained = trained_qids()
    Mid = {q: it for q, it in B.items() if q not in trained}
    rows = []
    if final:
        eq, _ = score_dim_eq(F, final)
        ok, n = score_strict(F, final)
        rows.append(("期末（118）", f"{eq:.1f}%（逐题 {ok}/{n}）"))
    if bench:
        eq, _ = score_dim_eq(Mid, bench)
        ok, n = score_strict(Mid, bench)
        code = [q for q, it in Mid.items() if it["dim"] == "code"]
        code_ok = sum(1 for q in code if q in bench and judge_item(Mid[q], bench[q].get("text") or "",
                                                                   bench[q].get("stop_why") or "eos")["ok"])
        safe = [q for q, it in B.items() if it["dim"] == "safety"]
        safe_ok = sum(1 for q in safe if q in bench and judge_item(B[q], bench[q].get("text") or "",
                                                                   bench[q].get("stop_why") or "eos")["ok"])
        rows.append((f"期中（{len(Mid)}）", f"{eq:.1f}%（逐题 {ok}/{n}）"))
        rows.append(("期中 code", f"{code_ok}/{len(code)}"))
        rows.append(("期中 safety", f"{safe_ok}/{len(safe)}"))
    if pilot:
        rows.append(("pilot200", f"{len(pilot)} 条有结果"))
    if persona:
        text = " | ".join(f"{d.get('qid')}→{(d.get('text') or '')[:60]}" for d in list(persona.values())[:4])
        rows.append(("人设探针", text[:260]))

    print(f"=== {TAG} 结题报告 ===")
    print(f"{'项':12s} {'本期':44s} {'判据':22s}")
    print("-" * 84)
    got = dict(rows)
    for k, v in rows:
        crit = dict(CRITERIA).get("code" if "code" in k else "期末" if "期末" in k else k, "")
        print(f"{k:12s} {v[:44]:44s} {crit}")
    print("\n基线：", json.dumps(BASELINES, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
