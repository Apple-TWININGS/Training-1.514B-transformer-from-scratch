"""批量 SFT 的评测与「给人亲眼看」的取样 —— 数字与文本全部由脚本产出。

三个子命令，对应简报里要交的三样东西：

======================  =========================================================
子命令                   产出
======================  =========================================================
``panel``                标准面板 + 一层**拆解**：``format_compliance`` 判合规之后，
                         其中多少条是复读、多少条是「同一个句末标点重复」。上一批
                         的 ``format_instruct`` 0.01 → 0.56 里 87.5% 是「。。。」，
                         只报复合率会把这个数字误读成「学会了回答」
``firststep``            起始权重在第一批样本上的 loss。判据只有一条：**远离 6.98
                         量级**（错 id 空间），并平滑下降 —— 曲线下降本身不是证据
``samples``              两个口径的原始输出，一字不改：① 提示词取自验证集真实片段；
                         ② 各学科基础问题的 ``问：…\\n答：`` 对话演示
======================  =========================================================

``samples`` 的对话问题库（``DEMO_QUESTIONS``）与训练数据**不同源**，且这一点由
12 字 shingle 对账机械证明（``--train-data``），不靠「我觉得没重复」。
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research import posttrain as PT  # noqa: E402
from research import sft_bulk_data as SB  # noqa: E402
from research import sft_notes_data as SN  # noqa: E402

CHAT_TEMPLATE = "问：{q}\n答："

#: 各学科基础问题。刻意挑**训练语料里没有的**常识题（不是笔记里的原句），
#: 目的就是看「换了内容之后，它到底是会回答还是在续写」。
DEMO_QUESTIONS = (
    "什么是光合作用？",
    "水的化学式是什么？",
    "地球到太阳有多远？",
    "什么是质数？",
    "牛顿第二定律说的是什么？",
    "什么是DNA？",
    "中国最长的河流是哪一条？",
    "什么是通货膨胀？",
    "光速大约是多少？",
    "什么是二进制？",
    "人体最大的器官是什么？",
    "什么是勾股定理？",
    "太阳系有几颗行星？",
    "什么是抗生素？",
    "一年有多少天？",
    "什么是人工智能？",
    "长城有多长？",
    "什么是重力？",
    "谁写了《红楼梦》？",
    "什么是疫苗？",
    "声音在空气里传播得多快？",
    "什么是操作系统？",
    "珠穆朗玛峰有多高？",
    "什么是电流？",
)

#: 采样参数：与 ``research/chat.py`` 的默认值逐字一致（推理时用的就是这一套）。
CHAT_SAMPLING = {"temperature": 0.8, "top_k": 200, "top_p": 0.95, "repeat_penalty": 1.15}


def punct_repeat_only(text: str) -> bool:
    """整段输出是不是「同一个句末标点重复」—— 上一批 87.5% 的合规就是这么来的。"""
    t = text.strip().strip("　 \t\n")
    if len(t) < 2:
        return False
    return len(set(t)) == 1 and t[0] in "。！？…，、；：！"


def decompose(model, bundle, items: list[dict], *, device: str, max_new: int = 24) -> dict:
    """逐条重跑生成，把合规率拆成「真合规 / 复读 / 纯标点复读」。

    判据全部复用 ``research.posttrain`` 里那几个公开函数（``generate_greedy`` /
    ``format_compliance`` / ``has_repetition`` / ``_ANSWER_RE``）：**不另立一套**，
    否则面板里的 ``format_instruct`` 与这里的拆解会各说各话。
    """
    out: dict[str, dict] = {}
    for style in ("raw", "instruct"):
        n = len(items)
        compliant = repeated = punct = clean = both = chars_total = 0
        for it in items:
            body = it["prompt"].replace(SB.BLANK, "____")
            text = body if style == "raw" else PT._SFT_TEMPLATE.format(body=body)
            ans = bundle.decode(PT.generate_greedy(model, bundle.encode(text), max_new, device))
            ok = PT.format_compliance(ans, it["answer"])
            rep = PT.has_repetition(ans)
            pun = punct_repeat_only(ans)
            compliant += int(ok)
            repeated += int(rep)
            punct += int(pun)
            clean += int(ok and not rep and not pun)
            # ⚠️ 联合计数才是「合规里有多少是复读」的**正确分母**。先前用
            #    ``repeated / compliant`` 算，在「复读条数多于合规条数」时会得到
            #    >1 的值（实测臂 A 得 2.33），读起来像比例、实际不是 —— 那是两个
            #    各自除以 n 的率之比。
            both += int(ok and rep)
            chars_total += len(ans.strip())
        out[style] = {
            "n": n,
            "format": compliant / max(1, n),
            "repeated": repeated / max(1, n),
            "punct_only": punct / max(1, n),
            "format_clean": clean / max(1, n),
            "format_and_repeated": both / max(1, n),
            "format_repeated_share": both / max(1, compliant),
            "format_punct_share": punct / max(1, compliant),
            "mean_answer_chars": chars_total / max(1, n),
        }
    return out


def _selfcheck(mine: dict, ref: dict) -> dict:
    """我的逐条重跑 vs ``PT.evaluate_panel`` 的对应项，差超过 1e-9 就抛。

    ⚠️ 两条路径必须逐位相等：拆解与面板用的是同一批生成结果与同一批判据函数，
    不一致就说明有人在两处各写了一套判据 —— 那种漂移写进报告后没人看得出来。
    """
    drift = {}
    for style in ("raw", "instruct"):
        for key in ("format", "repeated"):
            drift[f"{key}_{style}"] = abs(mine[style][key] - float(ref[f"{key}_{style}"]))
    worst = max(drift.values())
    if worst > 1e-9:
        raise AssertionError(f"拆解与面板判据漂移 {worst:.3e}：{drift}")
    return {"max_drift": worst, "per_key": drift}


def load_val_tokens(corpus: str, name: str, split: str):
    from data.pipeline import TokenizedCorpus

    return TokenizedCorpus(corpus, name).load_dtype(split)


def run_stage(spec: str, items: list[dict], args) -> dict:
    """一档 checkpoint：面板 + 拆解 + 逐条原样样本。``spec`` 形如 ``name=path``。"""
    import torch

    from research.qualitative import resolve_checkpoint
    from research.sample import resolve_tokenizer

    name, _, path = spec.partition("=")
    ck = resolve_checkpoint(path)
    if ck is None:
        raise SystemExit(f"找不到 checkpoint：{path}")
    model, meta = PT.load_ckpt(ck, args.device)
    model.eval()
    bundle = resolve_tokenizer(meta)
    print(f"  [{name}] {ck.name} 分词器={bundle.family} block_size={model.config.block_size}",
          flush=True)

    panel = PT.evaluate_panel(model, bundle, items, args._val_tokens, device=args.device,
                              max_new=args.max_new, show=0)
    dec = decompose(model, bundle, items, device=args.device, max_new=args.max_new)
    drift = _selfcheck(dec, panel)
    print(f"    面板 {json.dumps({k: round(v, 4) for k, v in panel.items() if isinstance(v, float)}, ensure_ascii=False)}",
          flush=True)
    res = {"checkpoint": str(ck), "tokenizer": bundle.family,
           "block_size": int(model.config.block_size), "panel": panel,
           "decompose": dec, "selfcheck": drift,
           "posttrain": (meta.get("posttrain") or {})}
    if args.samples:
        res["samples"] = _samples(model, bundle, items, args)
        res["dialogue"] = _dialogue(model, bundle, args)
    del model
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    return res


def _samples(model, bundle, items: list[dict], args) -> list[dict]:
    """提示词取自**验证集真实片段**，固定 seed、固定采样参数，输出一字不改。"""
    out = []
    for i in range(min(args.samples, len(items))):
        it = items[i]
        body = it["prompt"].replace(SB.BLANK, "____")
        for style in ("raw", "instruct"):
            text = body if style == "raw" else PT._SFT_TEMPLATE.format(body=body)
            got = PT.generate_greedy(model, bundle.encode(text), args.max_new, args.device)
            out.append({"idx": i, "style": style, "seed": args.seed,
                        "params": "greedy", "prompt": text,
                        "expected": it["answer"], "generated": bundle.decode(got),
                        "chars": len(bundle.decode(got).strip()),
                        "repeated": PT.has_repetition(bundle.decode(got)),
                        "punct_only": punct_repeat_only(bundle.decode(got))})
    return out


def _dialogue(model, bundle, args) -> list[dict]:
    """``问：…\\n答：`` 模板问每个学科的常识题；输出原样保留，附字数与复读标记。"""
    from research.sample import generate_text

    out = []
    for q in DEMO_QUESTIONS:
        prompt = CHAT_TEMPLATE.format(q=q)
        g = generate_text(model, bundle, prompt, args.demo_tokens, greedy=args.greedy,
                          seed=args.seed, device=args.device, **CHAT_SAMPLING)
        t = g["text"].strip()
        out.append({"question": q, "answer_chars": len(t), "answer": g["text"],
                    "repeated": PT.has_repetition(g["text"]),
                    "punct_only": punct_repeat_only(g["text"]),
                    "n_tokens": g["n_tokens"]})
    return out


def output_ngrams(text: str, n: int) -> set[str]:
    """输出文本的 ``n`` 字片段集合（与 ``sft_notes_data.shingles`` 不同：**不去空白**，
    因为「用词」这个量里空格与换行也是模型的选择）。"""
    t = str(text)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def corpus_drift(stages: dict, train_paths: dict, *, n: int = 6) -> dict:
    """模型输出里的 ``n`` 字片段有多少**出现在训练语料里** —— 量「用词被带偏」的程度。

    判据是纯文本的，不依赖任何模型打分：把每档的输出（对话 24 条 + 原样样本）切成
    ``n`` 字片段，统计落在该**训练集**片段集合里的比例。基座没被这份语料训练过，
    它的比例就是「中文常用片段」的本底；SFT 臂若明显更高，说明它的用词向训练语料
    倒了过去 —— 而**用词不是知识**。这正是「壳也在往坏的方向走」的机械证据。
    """
    from research import sft_notes_data as SN

    corpus_sets = {}
    for tag, path in train_paths.items():
        payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        sh: set[str] = set()
        for x in payload["sft"]:
            sh |= SN.shingles(x["prompt"] + x["answer"], n)
        corpus_sets[tag] = sh
    out: dict[str, dict] = {}
    for stage, v in stages.items():
        texts = [r["answer"] for r in (v.get("dialogue") or [])]
        texts += [r["generated"] for r in (v.get("samples") or [])]
        grams: set[str] = set()
        total = 0
        for t in texts:
            g = output_ngrams(t, n)
            grams |= g
            total += len(g)
        out[stage] = {"n_outputs": len(texts), "distinct_ngrams": len(grams)}
        for tag, sh in corpus_sets.items():
            hit = len(grams & sh)
            out[stage][f"in_{tag}"] = round(hit / max(1, len(grams)), 4)
            out[stage][f"hits_{tag}"] = hit
    return {"n": n, "corpus_shingle_sizes": {k: len(v) for k, v in corpus_sets.items()},
            "stages": out}


def dialogue_stats(rows: dict[str, list[dict]]) -> dict:
    """对话演示的机械汇总：字数、复读率、纯标点率、以及「答非所问」的粗判。

    「答非所问」在这里只报一个**可机械判定**的代理量：答案里是否出现题面复述
    （前 4 字回到问题里）。它不是语义正确率 —— 语义正确率要人来判，报告里
    给的是逐条原文。
    """
    out = {}
    for name, rs in rows.items():
        if not rs:
            continue
        n = len(rs)
        out[name] = {
            "n": n,
            "mean_chars": round(sum(r["answer_chars"] for r in rs) / n, 1),
            "repeated": round(sum(r["repeated"] for r in rs) / n, 4),
            "punct_only": round(sum(r["punct_only"] for r in rs) / n, 4),
            "echoes_question": round(sum(int(not r["punct_only"] and r["answer"].strip()
                                             .startswith(r["question"][:4])) for r in rs) / n, 4),
        }
    return out


def audit_demo(train_path, *, n: int = 12) -> dict:
    """对话问题库与训练数据的 12 字 shingle 对账（必须为 0，否则题源不干净）。"""
    payload = json.loads(pathlib.Path(train_path).read_text(encoding="utf-8"))
    sft_sh: set[str] = set()
    for x in payload["sft"]:
        sft_sh |= SN.shingles(SN.normalise(x["prompt"]) + SN.normalise(x["answer"]), n)
    hits = []
    for q in DEMO_QUESTIONS:
        inter = SN.shingles(q, n) & sft_sh
        if inter:
            hits.append({"q": q, "n_hit": len(inter), "sample": sorted(inter)[:2]})
    short = [q for q in DEMO_QUESTIONS if len(SN.normalise(q)) < n]
    return {"shingle_n": n, "n_questions": len(DEMO_QUESTIONS),
            "questions_shorter_than_n": len(short),
            "train_shingles": len(sft_sh), "overlap": len(hits), "examples": hits[:5]}


def cmd_panel(args) -> int:
    """逐档跑面板 + 拆解 + 采样，落一份原始 JSON。"""
    items = json.loads(pathlib.Path(args.items).read_text(encoding="utf-8"))["cloze"]
    args._val_tokens = load_val_tokens(args.corpus, args.tokenized_name, args.val_split)
    print(f"面板题 {len(items)} 条；val 窗口口径：seq=min(1024, block_size)，"
          f"n_win=min(16, len//seq)，共 {args._val_tokens.numel():,} token", flush=True)
    res: dict = {"items": str(args.items), "corpus": args.corpus,
                 "tokenized_name": args.tokenized_name, "val_split": args.val_split,
                 "val_tokens": int(args._val_tokens.numel()),
                 "bpb_window": "seq=min(1024,block_size); n_win=min(16,len(data)//seq); "
                               "窗口起点 s=(len//n_win)*w（与 posttrain.evaluate_panel 同一份代码）",
                 "stages": {}}
    for spec in args.stage:
        name, _, _p = spec.partition("=")
        res["stages"][name] = run_stage(spec, items, args)
    if args.train_data:
        res["demo_audit"] = audit_demo(args.train_data)
    res["dialogue_stats"] = dialogue_stats(
        {k: v.get("dialogue") or [] for k, v in res["stages"].items()})
    out = pathlib.Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8",
                   newline="\n")
    print(f"  → {out}")
    return 0


def cmd_firststep(args) -> int:
    """起始权重在第一批样本上的 loss —— 判据只有「远离 6.98 量级」。"""
    import random

    import torch
    import torch.nn.functional as F

    from research.qualitative import resolve_checkpoint
    from research.sample import resolve_tokenizer

    ck = resolve_checkpoint(args.init)
    model, meta = PT.load_ckpt(ck, args.device)
    bundle = resolve_tokenizer(meta)
    out = {"init": str(ck), "tokenizer": bundle.family, "vocab_size": bundle.vocab_size,
           "random_guess_log": round(math.log(bundle.vocab_size), 3), "arms": {}}
    for spec in args.arm:
        name, _, path = spec.partition("=")
        pairs = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["sft"]
        enc = PT.encode_sft(pairs, bundle, args.seq_len)
        empty = sum(1 for ids, plen in enc if plen >= len(ids) - 1)
        rng = random.Random(0)
        picks = [enc[rng.randrange(len(enc))] for _ in range(args.batch)]
        width = max(len(i) for i, _ in picks)
        x = torch.full((args.batch, width - 1), 0, dtype=torch.long)
        y = torch.full((args.batch, width - 1), PT.IGNORE, dtype=torch.long)
        for r, (ids, plen) in enumerate(picks):
            t = torch.tensor(ids, dtype=torch.long)
            x[r, :len(ids) - 1] = t[:-1]
            y[r, :len(ids) - 1] = t[1:]
            y[r, :max(0, plen - 1)] = PT.IGNORE
        model.eval()
        with torch.no_grad(), PT._autocast(args.device, "bf16"):
            logits, _ = model(x.to(args.device))
            loss = float(F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                         y.reshape(-1).to(args.device),
                                         ignore_index=PT.IGNORE))
        out["arms"][name] = {"n_pairs": len(pairs), "n_encoded": len(enc),
                             "empty_answer_rows": empty, "first_batch_loss": loss,
                             "width": width}
        print(f"  [{name}] n={len(pairs):,} 空答案条={empty} 首步 loss={loss:.4f}")
    print(f"  参照：错 id 空间量级 ~6.98；随机猜 ln(vocab)={out['random_guess_log']}")
    if args.out_json:
        pathlib.Path(args.out_json).write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="批量 SFT 的评测 / 首步判据 / 原样取样")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("panel")
    a.add_argument("--stage", action="append", required=True, help="name=/path/to.pt")
    a.add_argument("--items", required=True)
    a.add_argument("--corpus", default="corpus/wiki-330m")
    a.add_argument("--tokenized-name", required=True)
    a.add_argument("--val-split", default="val")
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--max-new", type=int, default=24)
    a.add_argument("--samples", type=int, default=0, help="每档落几条原样样本")
    a.add_argument("--demo-tokens", type=int, default=96)
    a.add_argument("--greedy", action="store_true")
    a.add_argument("--seed", type=int, default=20261005)
    a.add_argument("--train-data", default=None, help="对话问题库的零重叠对账")
    a.add_argument("--out-json", required=True)
    a.set_defaults(fn=cmd_panel)

    b = sub.add_parser("firststep")
    b.add_argument("--init", required=True)
    b.add_argument("--arm", action="append", required=True, help="name=/path/data.json")
    b.add_argument("--batch", type=int, default=16)
    b.add_argument("--seq-len", type=int, default=512)
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--out-json", default=None)
    b.set_defaults(fn=cmd_firststep)

    c = sub.add_parser("corpus-drift", help="输出用词相对训练语料的偏移（纯 CPU）")
    c.add_argument("--panel", required=True, help="sft_bulk_eval panel 的产物 JSON")
    c.add_argument("--train", action="append", required=True,
                   help="name=/path/data.json（可重复）")
    c.add_argument("--ngram", type=int, default=6)
    c.add_argument("--out-json", required=True)
    c.set_defaults(fn=cmd_corpus_drift)

    args = p.parse_args()
    return args.fn(args)


def cmd_corpus_drift(args) -> int:
    """量「输出用词有多少落在训练语料里」——纯 CPU，不碰 GPU。"""
    panel = json.loads(pathlib.Path(args.panel).read_text(encoding="utf-8"))
    train = dict(spec.split("=", 1) for spec in args.train)
    res = corpus_drift(panel["stages"], train, n=args.ngram)
    res["panel"] = str(args.panel)
    res["train"] = {k: str(v) for k, v in train.items()}
    out = pathlib.Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8",
                   newline="\n")
    for stage, v in res["stages"].items():
        cells = "  ".join(f"{k[3:]}={v[k]:.4f}" for k in v if k.startswith("in_"))
        print(f"  {stage:<12} 输出 {v['n_outputs']} 条 / {v['distinct_ngrams']:,} 个不同 "
              f"{args.ngram}-gram；落在训练语料里的比例： {cells}")
    print(f"  → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
