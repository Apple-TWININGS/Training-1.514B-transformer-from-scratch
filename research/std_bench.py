"""标准中文套件小切片（C-Eval / CMMLU）：长度归一化对数似然打分。

这个文件在整份评分卡里扮演的是**论证**，不是成绩单
--------------------------------------------------
自建面板（笔记探针、cloze、复读率）之所以必要，前提是「标准套件在这个规模上
量不出东西」。那是个可以证伪的断言，所以必须真跑一遍才能写进报告 —— 本模块就是
那次跑。三条硬规矩：

1. **判据与仓库一致**：直接复用 ``research.posttrain._seq_logp``，候选按
   ``sum logp ÷ 候选长度`` 打分。生成式判对错在这个规模上必然全 0（实测 cloze
   逐字命中在四档模型上都是 0.00 —— 尺子自己在地板上）。
2. **不许挑科目**：每个科目取同样条数（``--per-subject``），按题号升序取前 N 条，
   不是随机抽也不是挑好做的。全部科目都进总平均。
3. **基线一起报**：随机基线 4 选 1 = 0.25；另外两条地板 —— 全押同一个字母
   （`always_letter`）与随机初始化同架构模型的实测读数。少任何一条，贴地板的
   acc 都分不清是「不会」还是「链路坏了」。

⚠️ 候选是单个字母时**长度归一化是恒等变换**（4 个候选都长 1 token）。也就是说
这条链路复用了仓库的判据，却**没有检验过归一化那一项** —— 报告里要照实说。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import sys
import time
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402

from research.posttrain import _seq_logp, load_ckpt  # noqa: E402
from research.posttrain_mc import wilson_ci  # noqa: E402
from research.sample import resolve_tokenizer  # noqa: E402

LETTERS = "ABCD"
#: HF 官方域名在大陆机器上不通，镜像通。写死在这里而不是靠调用者记得 export。
HF_ENDPOINT = "https://hf-mirror.com"
DEFAULT_CACHE = pathlib.Path("/root/autodl-tmp/std-bench-cache")
SUITES = {
    "ceval": {"repo": "ceval/ceval-exam", "main": "val", "shots": "dev", "kind": "parquet"},
    "cmmlu": {"repo": "haonan-li/cmmlu", "main": "test", "shots": "dev", "kind": "zip"},
}


def _hf():
    """按镜像端点导入 huggingface_hub（不改全局环境，只在本进程生效）。"""
    os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)
    from huggingface_hub import hf_hub_download, list_repo_files  # noqa: PLC0415

    return hf_hub_download, list_repo_files


def _subjects(suite: str, cache: pathlib.Path) -> list[str]:
    """套件里的全部科目名，取自仓库文件列表（不手写名单，手写的会过时）。"""
    _, list_repo_files = _hf()
    spec = SUITES[suite]
    files = list_repo_files(spec["repo"], repo_type="dataset", cache_dir=str(cache / "hf"))
    if spec["kind"] == "parquet":
        suffix = f"/{spec['main']}-00000-of-00001.parquet"
        out = [f[: -len(suffix)] for f in files if f.endswith(suffix)]
    else:
        out = [f.split("/")[1][:-4] for f in files if f.startswith(f"{spec['main']}/")]
    return sorted(out)


def load_suite(suite: str, cache: pathlib.Path, per_subject: int) -> dict:
    """读整套小切片：``{"main": [...], "shots": [...]}``，每条是普通 dict。

    每条记录：``suite / subject / qid / question / options / answer``。
    ``qid`` 是套件内的题号，用来让「抽了哪几题」可复核。
    """
    hf_hub_download, _ = _hf()
    spec = SUITES[suite]
    subs = _subjects(suite, cache)
    main, shots = [], []
    for s in subs:
        if spec["kind"] == "parquet":
            for split, sink in ((spec["main"], main), (spec["shots"], shots)):
                p = hf_hub_download(spec["repo"], f"{s}/{split}-00000-of-00001.parquet",
                                    repo_type="dataset", cache_dir=str(cache / "hf"))
                main if split == spec["main"] else shots  # noqa: B018
                sink.extend(_parquet_rows(p, suite, s))
        else:
            main.extend(_zip_rows(suite, s, spec["main"], cache, hf_hub_download))
            shots.extend(_zip_rows(suite, s, spec["shots"], cache, hf_hub_download))
    main = [it for it in main if it["answer"] in LETTERS]
    shots = [it for it in shots if it["answer"] in LETTERS]
    kept = []
    for s in subs:
        # 按题号升序取前 N —— 规则对所有科目相同，所以没有「挑好做的」的空间。
        kept.extend(sorted([it for it in main if it["subject"] == s], key=lambda x: x["qid"])
                    [:per_subject])
    return {"main": kept, "shots": shots, "n_subjects": len(subs)}


def _parquet_rows(path: str, suite: str, subject: str) -> list[dict]:
    import pandas as pd  # noqa: PLC0415

    df = pd.read_parquet(path)
    return [{"suite": suite, "subject": subject, "qid": int(r["id"]),
             "question": str(r["question"]), "options": {c: str(r[c]) for c in LETTERS},
             "answer": str(r["answer"]).strip().upper()}
            for _, r in df.iterrows()]


def _zip_rows(suite: str, subject: str, split: str, cache: pathlib.Path, dl) -> list[dict]:
    import io  # noqa: PLC0415

    import pandas as pd  # noqa: PLC0415

    z = dl(SUITES[suite]["repo"], "cmmlu_v1_0_1.zip", repo_type="dataset",
           cache_dir=str(cache / "hf"))
    with zipfile.ZipFile(z) as zf:
        name = f"{split}/{subject}.csv"
        if name not in zf.namelist():
            return []
        df = pd.read_csv(io.BytesIO(zf.read(name)))
    return [{"suite": suite, "subject": subject, "qid": i,
             "question": str(r["Question"]), "options": {c: str(r[c]) for c in LETTERS},
             "answer": str(r["Answer"]).strip().upper()}
            for i, (_, r) in enumerate(df.iterrows())]


_HEAD = "以下是中国关于{topic}的单项选择题，请选出其中的正确答案。"
_TAIL = "答案："


def build_prompt(item: dict, shots: list[dict], template: str = "ceval") -> str:
    """拼题面。``template="ceval"`` 用官方那道中文指令；``"plain"`` 什么都不加。

    ``plain`` 是给「指令会不会干扰」留的对照 —— 基座没做过指令微调，中文指令对
    它可能只是 12 个无用 token。
    """
    def block(it: dict, with_answer: bool = False) -> str:
        opts = "\n".join(f"{c}. {it['options'][c]}" for c in LETTERS)
        head = "" if template == "plain" else _HEAD.format(topic="该科目") + "\n"
        body = f"{head}{it['question']}\n{opts}\n{_TAIL}"
        return body + (it["answer"] + "\n\n" if with_answer else "")

    return "".join(block(s, True) for s in shots) + block(item)


def score_items(model, bundle, items: list[dict], shots_by_subject: dict,
                *, device: str, amp: str, template: str) -> dict:
    """逐题打分。返回 ``per_item`` 与口径量（截断条数等）。

    ⚠️ 题面按 ``block_size - 32`` 左截断、再给最长候选让位，与
    ``notes_probe.score_mc_items`` 同一套算术。截断条数必须**自己记**并报出来：
    被截掉题干的题与没截的不是同一把尺子。
    """
    block = max(1, int(getattr(model.config, "block_size", 1024)))
    budget = max(1, block - 32)
    cand_ids = {c: bundle.encode(c) for c in LETTERS}
    need = max(len(v) for v in cand_ids.values())
    keep = max(1, min(budget, block - 1 - need))
    per_item, n_trunc, n_reserved = [], 0, 0
    for it in items:
        prompt = build_prompt(it, shots_by_subject.get(it["subject"], []), template)
        ids = bundle.encode(prompt)
        if len(ids) > budget:
            n_trunc += 1
        if len(ids) > keep:
            n_reserved += 1
        pr = ids[-keep:]
        scores = {}
        for c in LETTERS:
            cid = cand_ids[c]
            scores[c] = float("-inf") if not cid else float(
                _seq_logp(model, pr + cid, len(pr), device, amp)) / len(cid)
        order = sorted(LETTERS, key=lambda c: -scores[c])
        per_item.append({"subject": it["subject"], "qid": it["qid"], "gold": it["answer"],
                         "chosen": order[0], "order": order, "scores": scores,
                         "prompt_len": len(ids), "used_len": len(pr)})
    return {"per_item": per_item, "n_truncated": n_trunc, "n_reserved": n_reserved,
            "score_budget": budget, "score_keep": keep}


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
        "wilson95": [lo, hi],
        "chance": 1.0 / len(LETTERS),
        "always_letter_acc": {c: gold_hist[c] / n for c in LETTERS},
        "majority_letter_baseline": max(gold_hist.values()) / n,
        "chosen_hist": chosen_hist,
        "chosen_mode_share": max(chosen_hist.values()) / n,
        "gold_hist": gold_hist,
        "mean_gold_rank": sum(ranks) / n,
        "mrr": sum(1.0 / r for r in ranks) / n,
        "n_truncated": scored["n_truncated"], "n_reserved": scored["n_reserved"],
        "per_subject": dict(sorted(per_subject.items())),
    }


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _provenance(model, bundle, ckpt_path: pathlib.Path, amp: str) -> dict:
    import torch  # noqa: PLC0415

    return {
        "machine": "A800 80GB PCIe (sm_80)",
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "amp": amp,
        "amp_note": "bf16 autocast；5090(sm_120) 已关机，其 bf16 与 A800 不可比，未使用",
        "ckpt": ckpt_path.name, "ckpt_sha256": _sha256(ckpt_path),
        "params": int(model.num_params()),
        "block_size": int(model.config.block_size),
        "vocab_size": int(model.config.vocab_size),
        "tokenizer": str(bundle.name), "tokenizer_vocab": int(bundle.vocab_size),
        "device": str(next(model.parameters()).device),
    }


def run_arms(ckpt: pathlib.Path, cache: pathlib.Path, per_subject: int, *, device: str,
             suites: list[str], templates: list[str], shots: list[int]) -> dict:
    """跑全部臂：``base`` 真权重 + ``randinit`` 同架构随机初始化（实测地板）。"""
    import torch  # noqa: PLC0415

    from models.gpt import GPT, GPTConfig  # noqa: PLC0415

    os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)
    model, meta = load_ckpt(str(ckpt), device)
    model.eval()
    bundle = resolve_tokenizer(meta)
    data = {s: load_suite(s, cache, per_subject) for s in suites}
    print(f"ckpt={ckpt.name} variant={meta.get('variant')} tok={bundle.name}"
          f"({bundle.vocab_size:,}) 科目/套件="
          + ", ".join(f"{s}:{data[s]['n_subjects']}" for s in suites)
          + f" 题数=" + ", ".join(f"{s}:{len(data[s]['main'])}" for s in suites))

    torch.manual_seed(0)
    rand = GPT(GPTConfig(**meta.get("config", {})) if meta.get("config")
               else GPTConfig(**{k: getattr(model.config, k) for k in
                                 ("vocab_size", "n_layer", "n_head", "n_embd", "block_size",
                                  "dropout")}))
    rand.eval().to(device)

    out: dict = {"arms": {}}
    for suite in suites:
        pool_by_subject: dict[str, list[dict]] = {}
        for it in data[suite]["shots"]:
            pool_by_subject.setdefault(it["subject"], []).append(it)
        for n_shot in shots:
            picked = {s: v[:n_shot] for s, v in pool_by_subject.items()}
            for template in templates:
                for arm, m in (("base", model), ("randinit", rand)):
                    for amp in ("bf16", "off") if arm == "base" else ("bf16",):
                        key = f"{suite}|{arm}|{template}|{n_shot}shot|amp={amp}"
                        t0 = time.time()
                        sc = score_items(m, bundle, data[suite]["main"], picked,
                                         device=device, amp=amp, template=template)
                        s = summarize(sc, n_subjects=data[suite]["n_subjects"])
                        s["template"] = template
                        s["n_shot"] = n_shot
                        s["seconds"] = round(time.time() - t0, 1)
                        s["arm"] = arm
                        s["amp"] = amp
                        out["arms"][key] = s
                        print(f"  {key}: acc={s['acc']:.4f} n={s['n']} "
                              f"chance={s['chance']:.2f} "
                              f"alwaysA={s['always_letter_acc']['A']:.4f} "
                              f"mode={s['chosen_mode_share']:.2f} "
                              f"trunc={s['n_truncated']} {s['seconds']}s")
                        out["arms"][key]["per_item"] = sc["per_item"]
    out["provenance"] = _provenance(model, bundle, ckpt, "bf16 (per-arm 字段里逐臂标注)")
    out["prompt_ceval"] = _HEAD + "\n{question}\nA. … D. …\n" + _TAIL
    out["sampling"] = (f"每科目按题号升序取前 {per_subject} 条；全部科目都计入总平均")
    return out


def main() -> int:
    enable_utf8_output()
    from research.qualitative import resolve_checkpoint  # noqa: PLC0415

    ap = argparse.ArgumentParser(description="C-Eval / CMMLU 小切片：对数似然打分")
    ap.add_argument("--ckpt", default="e1e04d0216beee28.pt")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--per-subject", type=int, default=10)
    ap.add_argument("--suites", nargs="+", default=["ceval", "cmmlu"])
    ap.add_argument("--templates", nargs="+", default=["ceval", "plain"])
    ap.add_argument("--shots", nargs="+", type=int, default=[0, 5])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    ck = resolve_checkpoint(a.ckpt)
    if ck is None:
        raise SystemExit(f"找不到 checkpoint：{a.ckpt}")
    res = run_arms(pathlib.Path(ck), pathlib.Path(a.cache), a.per_subject,
                   device=a.device, suites=a.suites, templates=a.templates, shots=a.shots)
    res["cli"] = sys.argv[1:]
    out = pathlib.Path(a.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    random.seed(0)
    raise SystemExit(main())
