"""语域续写数据：**前缀 → 自然续写**，而不是问答复述。

为什么换目标（这是本模块存在的唯一理由）
----------------------------------------
前两批 SFT 的答案**100% 是来源文档的逐字连续片段**（``verify_answers`` 那道闸强制如此）。
于是模型学到的是「**去上文里找一段抄下来**」这个动作 —— 而推理时题面里根本没有答案
可抄，**只能吐词沙拉**。这恰好解释了一个原本很怪的组合：

* 用词漂移 **32.2×**（6-gram 落进训练语料的比例 0.0014 → 0.0451）⇒ **学到了词**；
* 笔记多选 mc_acc **+0.0000** ⇒ **学不到事**。

**学的是「复制」这个动作本身。** 所以本模块把题面改成**不含答案的前缀**，
让「抄上文」这条路在训练时**不可行**（``answer in prompt`` 逐条核，必须为 0）。

素材只用**现代汉语的连续文本**（作者自撰叙事 + 作者笔记正文）。⚠️ **不用古籍** ——
目标是「正常说话」，文言会把语域往反方向推。

与两把干净尺子的隔离沿用前两批：整篇留出 + 删原句 + 删整行 + 成品逐条丢，
``n=12`` 字 shingle 对账，重叠必须为 0。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research import notes_probe as NP  # noqa: E402
from research import sft_bulk_data as SB  # noqa: E402
from research import sft_notes_data as SN  # noqa: E402

#: 续写模板。第一条是**主口径**：没有任何指令词，就是把上文递过去让它接。
CONT_TEMPLATES = (
    "{prefix}\n续写：",
    "请接着往下写。\n{prefix}\n",
    "{prefix}\n接下来：",
)
#: 答案（一句）的判据 —— **与评测侧的成句率判据必须是同一个函数**，
#: 否则「训练时教什么」和「评测时量什么」会各说各话。
SENT_MIN_CJK = 12
SENT_MAX_CHARS = 48
SENT_END = "。！？…"
_LEN_CAP = 460


def has_repeat_3(text: str, n: int = 3) -> bool:
    """有没有出现两次以上的 ``n`` 字子串（复读的最短形态）。"""
    grams = [text[i:i + n] for i in range(max(0, len(text) - n + 1))]
    return len(set(grams)) < len(grams)


def is_complete_sentence(s: str, *, min_cjk: int = SENT_MIN_CJK,
                         max_chars: int = SENT_MAX_CHARS) -> bool:
    """**成句**的机械判据 —— 训练与评测共用这一份，不许各写一套。

    定义（写死）：``≥ min_cjk 个汉字`` **且** 以句末标点收尾 **且** 无 ``≥3`` 字重复子串。
    """
    t = s.strip()
    if not t or len(t) > max_chars or t[-1] not in SENT_END:
        return False
    if has_repeat_3(t):
        return False
    return len(re.findall(r"[\u4e00-\u9fff]", t)) >= min_cjk


def docs_from(notes_dir, stories_dir) -> dict[str, str]:
    """现代汉语连续文本：作者自撰叙事 + 作者笔记正文。**不含古籍。**"""
    out: dict[str, str] = {}
    for p in sorted(pathlib.Path(stories_dir).glob("story-*/*.txt")):
        out[f"story:{p.parent.name}/{p.name}"] = p.read_text(encoding="utf-8", errors="ignore")
    for p in sorted(pathlib.Path(notes_dir).glob("*.txt")):
        out[f"note:{p.name}"] = p.read_text(encoding="utf-8", errors="ignore")
    return out


def cuts_from_text(text: str, source: str, rng: random.Random, *, min_prefix: int = 60,
                   max_prefix: int = 260, max_per_doc: int = 400) -> list[dict]:
    """一篇连续文本 → 若干「前 N 句 → 下一句」的样本。

    ⚠️ 两个机械闸：① 答案**不许出现在题面里**（``answer in prompt``），
    这是这次换目标的要害 —— 让「抄上文」在训练时就不可行；
    ② 只留**成句**的答案（与评测同一个判据），宁缺勿滥。
    """
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    sents: list[str] = []
    for ln in lines:
        if ln.startswith(("#", "|", "```", "【")) or ln.count("|") >= 2:
            continue
        sents += [s.strip() for s in SN.split_sentences(ln) if s.strip()]
    out: list[dict] = []
    for i in range(2, len(sents)):
        if len(out) >= max_per_doc:
            break
        ans = sents[i]
        if not is_complete_sentence(ans):
            continue
        prefix, j = "", i - 1
        while j >= 0 and len(sents[j]) + len(prefix) <= max_prefix:
            prefix = sents[j] + prefix
            j -= 1
        if len(prefix) < min_prefix:
            continue
        if ans in prefix:
            continue
        prompt = rng.choice(CONT_TEMPLATES).format(prefix=prefix)
        if len(prompt) + len(ans) > _LEN_CAP:
            continue
        out.append({"prompt": prompt, "answer": ans, "kind": "continuation",
                    "source": source, "subject": source.split(":")[0]})
    rng.shuffle(out)
    return out


def build_cont(notes_dir, stories_dir, probe_path, val_path, *, seed: int = 20261007,
               per_doc_cap: int = 400, total_cap: int = 8000) -> dict:
    """造语域续写数据：留出整篇 → 删探针原句/整行 → 逐条丢重叠 → 去重 → 抽样。"""
    docs = docs_from(notes_dir, stories_dir)
    spans = SN.load_probe_sentences(probe_path)
    narrow = SN.probe_shingle_set(probe_path)
    rulers = [SN.probe_shingle_set(probe_path, full=True), SB.ruler_shingles(val_path)]
    rng = random.Random(seed)
    raw: list[dict] = []
    per_doc: dict[str, int] = {}
    for source, text in docs.items():
        name = source.split(":", 1)[1]
        if name in SN.HELDOUT_NOTES:
            per_doc[source] = 0
            continue
        clean, _missed = SN.strip_probe_sentences(text, spans.get(name, []))
        clean, _nl, _cl = SN.drop_leaky_lines(clean, narrow)
        rows = cuts_from_text(clean, source, rng, max_per_doc=per_doc_cap)
        raw += rows
        per_doc[source] = len(rows)
    kept, dropped_kind = [], collections.Counter()
    seen: set[tuple[str, str]] = set()
    mh: set[tuple] = set()
    for x in raw:
        key = (SN.normalise(x["prompt"]), SN.normalise(x["answer"]))
        k = SB.minhash_key(x["prompt"])
        if key in seen or (k is not None and k in mh):
            dropped_kind["dup"] += 1
            continue
        seen.add(key)
        if k is not None:
            mh.add(k)
        sh = SN.shingles(SN.normalise(x["prompt"]) + SN.normalise(x["answer"]))
        if any(sh & r for r in rulers):
            dropped_kind["leak"] += 1
            continue
        if x["answer"] in x["prompt"]:
            dropped_kind["answer_in_prompt"] += 1
            continue
        # ⚠️ 成品闸：答案与题面**不许共享 12 字片段**。续写天然会复用专名与套话
        #    （实测未过滤时 13/3,215 = 0.40%），所以这一刀要在成品上再切一次，
        #    切完「可复述」的四个量才**全为 0**，而不是「很小」。
        if SN.shingles(SN.normalise(x["answer"])) & SN.shingles(SN.normalise(x["prompt"])):
            dropped_kind["answer_shares_shingle_with_prompt"] += 1
            continue
        kept.append(x)
    rng.shuffle(kept)
    kept = kept[:total_cap]
    return {"sft": kept, "sources": docs, "per_doc": per_doc,
            "raw_n": len(raw), "dropped": dict(dropped_kind), "seed": seed,
            "heldout_notes": list(SN.HELDOUT_NOTES)}


def copyability(rows: list[dict], *, n: int = 12) -> dict:
    """「答案能不能被题面复述」的机械审计 —— 这次换目标的**要害判据**。

    四个量，逐条算，不抽样：

    ==========================  ====================================================
    量                           含义
    ==========================  ====================================================
    ``prompt_has_hole``         题面里有没有 ``____`` 挖空标记 —— 有标记时模型学的是
                                「**填那个被标出来的洞**」，而推理时没有洞可填
    ``answer_in_prompt``        答案整个出现在题面里（字面子串）
    ``shingle_overlap``         答案与题面共享 ``n`` 字片段 ⇒ 答案的措辞**能从题面
                                直接拼出来**（比字面子串强：拆开也算）
    ``answer_prefix_in_prompt`` 答案的前 ``n`` 个字出现在题面里（起步就能抄）
    ==========================  ====================================================
    """
    m = {"n": len(rows), "prompt_has_hole": 0, "answer_in_prompt": 0,
         "shingle_overlap": 0, "answer_prefix_in_prompt": 0, "kinds": {}}
    kinds: dict[str, int] = collections.Counter()
    for x in rows:
        p, a = SN.normalise(x["prompt"]), SN.normalise(x["answer"])
        kinds[x.get("kind", "?")] += 1
        if "____" in x["prompt"] or SB.BLANK in x["prompt"]:
            m["prompt_has_hole"] += 1
        if a and a in p:
            m["answer_in_prompt"] += 1
        if SN.shingles(a, n) & SN.shingles(p, n):
            m["shingle_overlap"] += 1
        if len(a) >= n and a[:n] in p:
            m["answer_prefix_in_prompt"] += 1
    for k in ("prompt_has_hole", "answer_in_prompt", "shingle_overlap",
              "answer_prefix_in_prompt"):
        m[f"frac_{k}"] = round(m[k] / max(1, m["n"]), 6)
    m["kinds"] = dict(kinds.most_common())
    m["shingle_n"] = n
    return m


def _cmd_copyability(args) -> int:
    """对任意一份 SFT 数据算「答案可否被题面复述」——旧数据也要能算，才有对照。"""
    payload = json.loads(pathlib.Path(args.data).read_text(encoding="utf-8"))
    rows = payload["sft"]
    res = copyability(rows, n=args.ngram)
    res["data"] = str(args.data)
    out = pathlib.Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8",
                   newline="\n")
    print(f"  [{'/'.join(str(v) for v in res['kinds'].values())} 条] {out}")
    for k in ("prompt_has_hole", "answer_in_prompt", "shingle_overlap",
              "answer_prefix_in_prompt"):
        print(f"    {k:<26} {res[k]:>7,} / {res['n']:,} = {res['frac_' + k]:.6f}")
    return 0


def summarise(data: dict, probe_path, val_path, *, n: int = 12) -> dict:
    """自查 + 两条审计 + 分布；``verify_answers`` 不合直接抛。"""
    from research import sft_bulk_data as _SB

    sft = data["sft"]
    docmap = dict(data["sources"])
    return {
        "n_sft": len(sft),
        "sourced": SN.verify_answers(sft, docmap),
        "fraction_answer_not_in_prompt": round(
            sum(1 for x in sft if x["answer"] not in x["prompt"]) / max(1, len(sft)), 6),
        "fraction_complete_sentence": round(
            sum(1 for x in sft if is_complete_sentence(x["answer"])) / max(1, len(sft)), 6),
        "avg_prompt_chars": round(sum(len(x["prompt"]) for x in sft) / max(1, len(sft)), 1),
        "avg_answer_chars": round(sum(len(x["answer"]) for x in sft) / max(1, len(sft)), 1),
        "by_subject": dict(collections.Counter(x["subject"] for x in sft).most_common()),
        "raw_n": data["raw_n"], "dropped": data["dropped"],
        "audit_probe": SB.audit_ruler(sft, probe_path),
        "audit_cloze_val": SB.audit_ruler(sft, val_path),
        "copyability": copyability(sft, n=n),
        "samples_10": SB.sample_rows(sft, docmap, k=10, seed=data["seed"]),
    }


def _cmd_build(args) -> int:
    if not (args.notes and args.stories and args.out):
        raise SystemExit("build 需要 --notes --stories --out")
    out = pathlib.Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} 已存在；加 --force 或换 --out")
    data = build_cont(args.notes, args.stories, args.probe, args.val, seed=args.seed,
                      per_doc_cap=args.per_doc_cap, total_cap=args.total_cap)
    rep = summarise(data, args.probe, args.val)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"sft": data["sft"], "report": rep, "seed": args.seed,
                               "per_doc": data["per_doc"]}, ensure_ascii=False),
                   encoding="utf-8", newline="\n")
    if args.report_out:
        pathlib.Path(args.report_out).write_text(
            json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"  续写数据 {rep['n_sft']:,} 条（原始 {rep['raw_n']:,}，丢 {rep['dropped']}）")
    print(f"  答案不在题面里 {rep['fraction_answer_not_in_prompt']:.6f}；"
          f"成句 {rep['fraction_complete_sentence']:.6f}")
    print(f"  问长 {rep['avg_prompt_chars']} / 答长 {rep['avg_answer_chars']} 字；"
          f"来源分布 {rep['by_subject']}")
    print(f"  探针重叠 {rep['audit_probe']['overlap']}；"
          f"cloze-val 重叠 {rep['audit_cloze_val']['overlap']}")
    print(f"  → {out}")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="语域续写数据（前缀→续写，不是问答）")
    p.add_argument("build", nargs="?", choices=["build", "copyability"], default="build")
    # ⚠️ 这三个**不能** required=True：``copyability`` 只需要 ``--data``/``--out-json``，
    #    标成必填会让审计子命令直接 argparse 报错退出（第一次跑就是这么错的）。
    p.add_argument("--notes", default=None)
    p.add_argument("--stories", default=None)
    p.add_argument("--probe", default=str(HERE / "results" / "notes-probe.json"))
    p.add_argument("--val", default=str(HERE / "results" / "pilot-l-cloze-val.json"))
    p.add_argument("--out", default=None)
    p.add_argument("--report-out", default=None)
    p.add_argument("--per-doc-cap", type=int, default=400)
    p.add_argument("--total-cap", type=int, default=8000)
    p.add_argument("--seed", type=int, default=20261007)
    p.add_argument("--force", action="store_true")
    p.add_argument("--data", default=None, help="copyability 子命令：要审的 SFT 数据 JSON")
    p.add_argument("--out-json", default=None, help="copyability 子命令：产物路径")
    p.add_argument("--ngram", type=int, default=12)
    args = p.parse_args()
    if args.build == "copyability":
        return _cmd_copyability(args)
    return _cmd_build(args)


if __name__ == "__main__":
    raise SystemExit(main())
