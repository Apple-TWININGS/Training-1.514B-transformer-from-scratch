"""标准中文套件小切片（C-Eval / CMMLU）在**本机 CPU** 上的对数似然打分。

这个文件在整份评分卡里扮演的是**论证**，不是成绩单
--------------------------------------------------
自建面板（笔记探针、cloze、复读率）之所以必要，前提是「标准套件在这个规模上量不出
东西」。那是可以证伪的断言，所以必须真跑一遍。四条硬规矩：

1. **判据与仓库一致**：复用 ``research.posttrain._seq_logp``，候选按
   ``sum logp ÷ 候选长度`` 打分。生成式判对错在 110M 上必然全 0，不用。
2. **不许挑科目**：每科按题号升序取前 N 条，全部科目都进总平均。
3. **基线一起报**：随机基线 0.25 + 全押同一字母 + 同架构随机初始化（实测地板）。
   少任何一条，贴地板的 acc 都分不清是「不会」还是「链路坏了」。
4. **换手量一起报**：逐题 chosen 落盘，才能算两臂之间到底换了几题。

⚠️ 三处与 ``research/std_bench.py`` 不同的地方（那个文件是 A800 版，在本机跑不起来）：
   * 它用 ``list_repo_files(..., cache_dir=)``，而 huggingface_hub **1.28.0** 已删除该参数；
   * 它用 ``hf_hub_download(cache_dir=)`` 的符号链接缓存，Windows 无开发者模式时报
     ``WinError 1314``；
   * 它的 provenance 写死 ``cuda:0`` / A800。
   本文件改用 ``snapshot_download(local_dir=)``，并把 provenance 改为本机 CPU 实测。

⚠️ **快速路径**：char 词表下 ``A/B/C/D`` 各是 1 token，所以 ``_seq_logp(pr+cid)``
   只读位置 ``len(pr)-1`` 的 logits —— 4 个候选可共用一次题面前向。实测与逐候选
   ``_seq_logp`` **逐位相同（max|Δ| = 0）**，约 4 倍提速（33.9s → 8.2s / 992 token）。
   这也意味着：候选长度为 1 时「长度归一化」是恒等变换，本链路**没有检验过归一化那一项**。

用法：
    python -m research.std_bench_cpu --suite ceval --per-subject 5 \\
        --out-json research/results/std-bench-cpu-ceval.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import random
import sys
import time
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from console_utf8 import enable_utf8_output  # noqa: E402
from models.gpt import GPT, GPTConfig  # noqa: E402

from research.posttrain import _autocast, _seq_logp, load_ckpt  # noqa: E402
from research.posttrain_mc import wilson_ci  # noqa: E402
from research.sample import resolve_tokenizer  # noqa: E402

LETTERS = "ABCD"
#: HF 官方域名不通，镜像通；写死而不是靠调用者记得 export。
HF_ENDPOINT = "https://hf-mirror.com"
DEFAULT_CACHE = pathlib.Path(r"D:\my_projects\_dsh_gpu\std-bench-cache")
_HEAD = "以下是中国关于{topic}的单项选择题，请选出其中的正确答案。"
_TAIL = "答案："


# ---- 取数：C-Eval 走 parquet，CMMLU 走 zip ----
def _subjects(suite: str, cache: pathlib.Path) -> list[str]:
    """套件里的全部科目名，取自**磁盘产物**（不手写名单，手写的会过时）。"""
    if suite == "ceval":
        d = cache / "ceval"
        return sorted({p.parent.name for p in d.rglob("val-*.parquet")})
    with zipfile.ZipFile(cache / "cmmlu" / "cmmlu_v1_0_1.zip") as zf:
        return sorted({n.split("/")[1][:-4] for n in zf.namelist() if n.startswith("test/")})


def load_suite(suite: str, cache: pathlib.Path, per_subject: int) -> dict:
    """读小切片：``{"main": [...], "shots": [...], "n_subjects": int}``。

    每条记录 ``suite / subject / qid / question / options / answer``。取样规则对所有
    科目**完全相同**（题号升序取前 N），所以没有「挑好做的题」的空间。
    """
    import pandas as pd

    subs = _subjects(suite, cache)
    main: list[dict] = []
    shots: list[dict] = []
    if suite == "ceval":
        for s in subs:
            for split, sink in (("val", main), ("dev", shots)):
                p = cache / "ceval" / s / f"{split}-00000-of-00001.parquet"
                df = pd.read_parquet(p)
                sink.extend(
                    {"suite": suite, "subject": s, "qid": int(r["id"]),
                     "question": str(r["question"]),
                     "options": {c: str(r[c]) for c in LETTERS},
                     "answer": str(r["answer"]).strip().upper()}
                    for _, r in df.iterrows())
    else:
        with zipfile.ZipFile(cache / "cmmlu" / "cmmlu_v1_0_1.zip") as zf:
            for s in subs:
                for split, sink in (("test", main), ("dev", shots)):
                    name = f"{split}/{s}.csv"
                    if name not in zf.namelist():
                        continue
                    df = pd.read_csv(io.BytesIO(zf.read(name)))
                    sink.extend(
                        {"suite": suite, "subject": s, "qid": i,
                         "question": str(r["Question"]),
                         "options": {c: str(r[c]) for c in LETTERS},
                         "answer": str(r["Answer"]).strip().upper()}
                        for i, (_, r) in enumerate(df.iterrows()))
    main = [it for it in main if it["answer"] in LETTERS]
    shots = [it for it in shots if it["answer"] in LETTERS]
    kept: list[dict] = []
    for s in subs:
        kept.extend(sorted([it for it in main if it["subject"] == s],
                           key=lambda x: x["qid"])[:per_subject])
    return {"main": kept, "shots": shots, "n_subjects": len(subs)}


def build_prompt(item: dict, shots: list[dict], template: str = "ceval") -> str:
    """拼题面。``ceval`` 用官方那道中文指令；``plain`` 什么都不加。

    ``plain`` 是给「指令会不会干扰」留的对照 —— 基座没做过指令微调，那句中文指令对
    它可能只是十几个无用 token。科目名统一用「该科目」，对所有科目一视同仁。
    """
    def block(it: dict, with_answer: bool = False) -> str:
        opts = "\n".join(f"{c}. {it['options'][c]}" for c in LETTERS)
        head = "" if template == "plain" else _HEAD.format(topic="该科目") + "\n"
        body = f"{head}{it['question']}\n{opts}\n{_TAIL}"
        return body + (it["answer"] + "\n\n" if with_answer else "")

    return "".join(block(s, True) for s in shots) + block(item)


# ---- 打分 ----
def score_items(model, bundle, items: list[dict], shots_by_subject: dict, *,
                device: str = "cpu", amp: str = "bf16", template: str = "ceval",
                fast: bool = True) -> dict:
    """逐题打分，返回 ``per_item`` 与口径量（截断条数、实际走的路径）。

    ⚠️ 题面按 ``block_size - 32`` 左截断、再给最长候选让位，与
    ``notes_probe.score_mc_items`` 同一套算术。截断条数**自己记**并报出来：
    被截掉题干的题与没截的不是同一把尺子。
    """
    block = max(1, int(getattr(model.config, "block_size", 1024)))
    budget = max(1, block - 32)
    cand_ids = {c: bundle.encode(c) for c in LETTERS}
    need = max(len(v) for v in cand_ids.values())
    keep = max(1, min(budget, block - 1 - need))
    if fast and need != 1:
        fast = False   # 候选不是单 token 时快速路径不成立，退回逐候选 _seq_logp
    per_item, n_trunc, n_reserved = [], 0, 0
    for it in items:
        prompt = build_prompt(it, shots_by_subject.get(it["subject"], []), template)
        ids = bundle.encode(prompt)
        if len(ids) > budget:
            n_trunc += 1
        if len(ids) > keep:
            n_reserved += 1
        pr = ids[-keep:]
        if fast:
            with torch.no_grad(), _autocast(device, amp):
                logits, _ = model(torch.tensor([pr], dtype=torch.long, device=device))
            lp = F.log_softmax(logits[0, -1].float(), dim=-1)
            # 候选长度 = 1 ⇒ 长度归一化是除以 1，恒等
            scores = {c: float(lp[cand_ids[c][0]]) for c in LETTERS}
        else:
            scores = {}
            # no_grad 只为去掉 requires_grad 警告，不改变任何数值
            with torch.no_grad():
                for c in LETTERS:
                    cid = cand_ids[c]
                    scores[c] = float("-inf") if not cid else float(
                        _seq_logp(model, pr + cid, len(pr), device, amp)) / len(cid)
        order = sorted(LETTERS, key=lambda c: -scores[c])
        per_item.append({"suite": it["suite"], "subject": it["subject"],
                         "qid": it["qid"], "gold": it["answer"],
                         "chosen": order[0], "order": order, "scores": scores,
                         "prompt_len": len(ids), "used_len": len(pr)})
    return {"per_item": per_item, "n_truncated": n_trunc, "n_reserved": n_reserved,
            "score_budget": budget, "score_keep": keep, "fast_path": bool(fast),
            "normalization_identity": bool(need == 1)}


def summarize(scored: dict, *, n_subjects: int | None = None) -> dict:
    """总 acc + 三条基线 + 每科 acc。基线少一条，贴地板就读不出含义。"""
    pi = scored["per_item"]
    n = len(pi)
    if n == 0:
        return {"n": 0}
    hits = sum(1 for r in pi if r["chosen"] == r["gold"])
    lo, hi = wilson_ci(hits, n)
    chosen_hist = {c: sum(1 for r in pi if r["chosen"] == c) for c in LETTERS}
    gold_hist = {c: sum(1 for r in pi if r["gold"] == c) for c in LETTERS}
    ranks = [r["order"].index(r["gold"]) + 1 for r in pi]
    per_subject: dict[str, dict] = {}
    for r in pi:
        s = per_subject.setdefault(r["subject"], {"n": 0, "hits": 0})
        s["n"] += 1
        s["hits"] += int(r["chosen"] == r["gold"])
    for s in per_subject.values():
        s["acc"] = s["hits"] / s["n"]
    return {
        "n": n, "n_subjects": n_subjects, "hits": hits, "acc": hits / n,
        "wilson95": [lo, hi], "chance": 1.0 / len(LETTERS),
        "always_letter_acc": {c: gold_hist[c] / n for c in LETTERS},
        "majority_letter_baseline": max(gold_hist.values()) / n,
        "chosen_hist": chosen_hist,
        "chosen_mode_share": max(chosen_hist.values()) / n,
        "gold_hist": gold_hist,
        "mean_gold_rank": sum(ranks) / n,
        "mrr": sum(1.0 / r for r in ranks) / n,
        "n_truncated": scored["n_truncated"], "n_reserved": scored["n_reserved"],
        "fast_path": scored.get("fast_path"),
        "normalization_identity": scored.get("normalization_identity"),
        "per_subject": dict(sorted(per_subject.items())),
    }


def churn(a: dict, b: dict) -> dict:
    """两臂逐题**换手量** —— 净差可以骗人，换手不会。

    ⚠️ 本项目实测过「净差 −1 而实际换手 77/232」：只看净差会把大面积换手读成
    「没变化」。所以换手必须与净差一起报。
    """
    ka = {(r["subject"], r["qid"]): r for r in a["per_item"]}
    kb = {(r["subject"], r["qid"]): r for r in b["per_item"]}
    common = sorted(set(ka) & set(kb))
    a_only = len(set(ka) - set(kb))
    lose = gain = same_right = same_wrong = 0
    for k in common:
        ra, rb = ka[k]["chosen"] == ka[k]["gold"], kb[k]["chosen"] == kb[k]["gold"]
        if ra and not rb:
            lose += 1
        elif rb and not ra:
            gain += 1
        elif ra:
            same_right += 1
        else:
            same_wrong += 1
    n = len(common)
    return {"n_common": n, "n_a_only": a_only, "hits_a": lose + same_right,
            "hits_b": gain + same_right, "net_items": gain - lose,
            "net_acc": (gain - lose) / max(1, n), "flips": lose + gain,
            "flip_rate": (lose + gain) / max(1, n),
            "lose_a_right_b_wrong": lose, "gain_a_wrong_b_right": gain,
            "same_right": same_right, "same_wrong": same_wrong}


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(model, bundle, ckpt: pathlib.Path, amp: str) -> dict:
    """本机 CPU 的实测 provenance。⚠️ 与 A800 的 bf16 数**不可比**，不许混表。"""
    return {
        "machine": "本机 CPU（Windows, 16 逻辑核）",
        "torch": torch.__version__, "cuda": None, "gpu": None,
        "torch_threads": int(torch.get_num_threads()),
        "device": str(next(model.parameters()).device),
        "amp": amp,
        "amp_effective": "fp32（posttrain._autocast 在非 cuda 上返回 nullcontext，"
                         "故 amp=bf16 在 CPU 上不改变数值）",
        "ckpt": ckpt.name, "ckpt_sha256": _sha256(ckpt),
        "params": int(model.num_params()),
        "block_size": int(model.config.block_size),
        "vocab_size_model": int(model.config.vocab_size),
        "tokenizer": str(bundle.name), "tokenizer_vocab": int(bundle.vocab_size),
    }


def _flush(out: dict, path: pathlib.Path) -> None:
    """把当前进度原子地落盘（先写 .part 再替换，避免读到半截 JSON）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    print(f"    ↳ flushed {len(out['arms'])} arms → {path.name}", flush=True)


def _randinit(model) -> GPT:
    """同架构随机初始化 —— **地板读数**：链路若连随机权重都读不出 0.25，尺子就坏了。"""
    torch.manual_seed(0)
    cfg = {k: getattr(model.config, k) for k in
           ("vocab_size", "n_layer", "n_head", "n_embd", "block_size", "dropout")}
    m = GPT(GPTConfig(**cfg))
    m.eval()
    return m


def run_suite(ckpt: pathlib.Path, cache: pathlib.Path, suite: str, per_subject: int, *,
              arms: list[tuple], device: str = "cpu", amp: str = "bf16",
              fast: bool = True, flush_to: pathlib.Path | None = None,
              check_equivalence: bool = False) -> dict:
    """跑一个套件的全部臂。``arms`` 是 ``[(arm, template, n_shot), ...]``。

    ⚠️ ``flush_to`` 每跑完一臂就把**当时的全部结果**落盘一次。CPU 上一臂要十几分钟，
    只在最后写一次意味着「跑到第 4 臂被中断 ⇒ 前三臂的算力全丢」—— 实测本机同时跑着
    别的进程，这个风险是真实的，不是理论上的。
    """
    import os
    os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)

    model, meta = load_ckpt(str(ckpt), device)
    model.eval()
    bundle = resolve_tokenizer(meta)
    data = load_suite(suite, cache, per_subject)
    print(f"[{suite}] ckpt={ckpt.name} variant={meta.get('variant')} "
          f"tok={bundle.name}({bundle.vocab_size:,}) 科目={data['n_subjects']} "
          f"题数={len(data['main'])}", flush=True)

    rand = None
    pool: dict[str, list[dict]] = {}
    for it in data["shots"]:
        pool.setdefault(it["subject"], []).append(it)

    out: dict = {"suite": suite, "n_subjects": data["n_subjects"],
                 "n_items": len(data["main"]), "per_subject": per_subject,
                 "arms": {}, "churn": {}, "sampling":
                 f"每科目按题号升序取前 {per_subject} 条；全部科目都计入总平均"}
    # provenance 放在循环**之前**：这样第一臂落盘时文件已经自带机器/精度/权重信息，
    # 中断后拿到的部分结果仍可追溯是哪台机器、哪个 sha 跑出来的。
    out["provenance"] = provenance(model, bundle, ckpt, amp)
    if check_equivalence:
        # 等价性对账也放在循环之前：它只有 3 题 × 2 条路径 ≈ 一分钟，
        # 而它是「4 倍提速没有改判据」的唯一证据 —— 放在最后就等于「只在中途不被打断时才有」。
        out["equivalence"] = equivalence_check(ckpt, cache, suite, amp=amp)
        print(f"  equivalence: max|Δlogp| = {out['equivalence']['max_abs_logp_diff']:.3e} "
              f"chosen_identical={out['equivalence']['chosen_identical']}", flush=True)
        if flush_to is not None:
            _flush(out, flush_to)
    for arm, template, n_shot in arms:
        picked = {s: v[:n_shot] for s, v in pool.items()}
        m = model
        if arm == "randinit":
            if rand is None:
                rand = _randinit(model)
            m = rand
        key = f"{arm}|{template}|{n_shot}shot"
        t0 = time.time()
        sc = score_items(m, bundle, data["main"], picked, device=device, amp=amp,
                         template=template, fast=fast)
        s = summarize(sc, n_subjects=data["n_subjects"])
        s.update({"arm": arm, "template": template, "n_shot": n_shot,
                  "amp": amp, "seconds": round(time.time() - t0, 1),
                  "per_item": sc["per_item"]})
        out["arms"][key] = s
        print(f"  {key}: acc={s['acc']:.4f} n={s['n']} chance={s['chance']:.2f} "
              f"alwaysA={s['always_letter_acc']['A']:.4f} "
              f"mode={s['chosen_mode_share']:.2f} rank={s['mean_gold_rank']:.3f} "
              f"trunc={s['n_truncated']} fast={sc['fast_path']} {s['seconds']}s",
              flush=True)
        if flush_to is not None:
            _flush(out, flush_to)
    out["provenance"] = provenance(model, bundle, ckpt, amp)
    out["provenance"] = provenance(model, bundle, ckpt, amp)
    out["prompt_template"] = _HEAD + "\n{question}\nA. … D. …\n" + _TAIL
    return out


def equivalence_check(ckpt: pathlib.Path, cache: pathlib.Path, suite: str, n: int = 3,
                      *, amp: str = "bf16") -> dict:
    """快速路径 vs 仓库原路径 ``_seq_logp`` 的数值对账（报告里要引这条）。"""
    model, meta = load_ckpt(str(ckpt), "cpu")
    model.eval()
    bundle = resolve_tokenizer(meta)
    data = load_suite(suite, cache, n)
    shots = {s: v[:5] for s, v in
             {k: [x for x in data["shots"] if x["subject"] == k]
              for k in {i["subject"] for i in data["shots"]}}.items()}
    a = score_items(model, bundle, data["main"][:n], shots, amp=amp, fast=True)
    b = score_items(model, bundle, data["main"][:n], shots, amp=amp, fast=False)
    worst = 0.0
    for ra, rb in zip(a["per_item"], b["per_item"]):
        worst = max(worst, max(abs(ra["scores"][c] - rb["scores"][c]) for c in LETTERS))
    return {"n_items": len(a["per_item"]), "max_abs_logp_diff": worst,
            "chosen_identical": [r["chosen"] for r in a["per_item"]]
                                == [r["chosen"] for r in b["per_item"]],
            "normalization_identity": a["normalization_identity"]}


def main() -> int:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="C-Eval / CMMLU 小切片：CPU 对数似然打分")
    ap.add_argument("--ckpt", default="e1e04d0216beee28.pt")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--suite", required=True, choices=["ceval", "cmmlu"])
    ap.add_argument("--per-subject", type=int, default=5)
    ap.add_argument("--arms", nargs="+", default=["base|ceval|0", "base|plain|0",
                                                  "base|ceval|5", "randinit|ceval|0"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", default="bf16")
    ap.add_argument("--slow", action="store_true", help="用逐候选 _seq_logp（慢 4 倍）")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--check-equivalence", action="store_true")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    torch.set_num_threads(int(a.threads))
    ck = pathlib.Path(a.ckpt)
    if not ck.is_file():
        ck = PROJECT / "checkpoints" / "runs" / ck.name
    arms = []
    for spec in a.arms:
        arm, template, shot = spec.split("|")
        arms.append((arm, template, int(shot)))

    res = run_suite(ck, pathlib.Path(a.cache), a.suite, a.per_subject, arms=arms,
                    device=a.device, amp=a.amp, fast=not a.slow,
                    flush_to=pathlib.Path(a.out_json),
                    check_equivalence=a.check_equivalence)
    keys = list(res["arms"])
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            res["churn"][f"{keys[i]} vs {keys[j]}"] = churn(
                res["arms"][keys[i]], res["arms"][keys[j]])
    res["cli"] = sys.argv[1:]
    out = pathlib.Path(a.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}", flush=True)
    return 0


if __name__ == "__main__":
    random.seed(0)
    raise SystemExit(main())
