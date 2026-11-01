"""给模型一个 EOS：只在**后训练层**做，预训练侧一个字节都不动。

为什么这样切
------------
`char` 词表 23,316，`vocab_pad` 32,000 ⇒ **id 23316~31999 从未被任何 tokenize 产物用过**
（已核：wiki val 最大 id 23,247、train 前 2000 万 token 里 id ≥ 23316 的个数 **0**）。
所以「给一个 EOS」不需要重切语料、不需要改分词器、不需要改 `vocab_size`
—— **模型架构零改动**，已归档的 run 与全部 BPB 数字**保持有效**。

做法是一个**包装器**，不是改分词器：:class:`EosBundle` 包住真 bundle，只做三件事：

1. ``encode``：把正文里的**哨兵字符** ``\\ue000`` 换成 ``EOS_ID``（其余照走真分词器）；
2. ``decode``：丢掉 ``EOS_ID``（它不是一个可读字符）；
3. ``byte_lengths``：``EOS_ID`` 那格**本来就是 0**（它落在补齐区），无需改。

于是 ``research.posttrain.run_sft`` / ``evaluate_panel`` **一行都不用改**就能带上 EOS。

⚠️ **那个会悄悄毁掉可比性的坑（本模块存在的第二个理由）**
BPB = 比特 ÷ **字节数**，而 **EOS 有 loss（进分子）、零字节（不进分母）** ⇒
BPB 会**凭空变差**。所以 :func:`sft_bpb` 同时报**两个口径**：
``bpb_with_eos``（含 EOS 的 loss 与 0 字节）与 ``bpb_without_eos``（**成对排除** EOS 位置）。
**一个都不许藏** —— 否则将来有人拿新老 BPB 直接比，会得出一堆假结论。

⚠️ 另有一个致命失败模式：**EOS 在第 1 个 token 就触发**（模型学会「立刻闭嘴」，
``bare_cal`` 好看而实际什么都没说）。识别它只能靠 :func:`stop_position_stats`
—— 所以那个分布**必须报**。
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

#: EOS 用的空 id。取空区间的**第一个**（23316 = char 词表的真实大小）。
#: ⚠️ 这**只是 char-pad32000 的取值**，不是普适常量。换分词器（例如 bpe-32000）后
#: 真实词表就是 32000、补齐区可能一个空位都不剩 —— 那时必须用 :func:`default_eos_id`
#: 从分词器推导，否则整条 SFT 链会在「EOS 与真实 token 撞号」上静默出错。
EOS_ID = 23316
#: 数据里的哨兵字符。用一个**私用区**字符：它在语料里不出现，也不会被切成别的。
SENTINEL = "\ue000"


def default_eos_id(bundle) -> int:
    """按分词器推导 EOS id：**真实词表之后的第一个 id**。

    为什么不能写死 23316：那是 char-pad32000 的真实词表大小。bpe-32000 的真实词表
    恰好 32000，若仍按补齐目标 32000 建模型就**一个空位都没有** —— 那时 EOS 会与
    真实 token 撞号，而症状是「模型学不会停」而不是报错，属于最难查的一类。
    所以这里显式检查并给出可操作的报错（调大 vocab_pad）。
    """
    n = int(getattr(bundle, "vocab_size", 0) or 0)
    model_vocab = int(getattr(bundle, "model_vocab_size", 0) or 0)
    if n <= 0:
        raise ValueError("分词器没有 vocab_size，无法推导 EOS id")
    if model_vocab and n >= model_vocab:
        raise ValueError(
            f"分词器真实词表 {n} 已占满模型词表 {model_vocab}，没有空闲 id 留给 EOS。\n"
            f"  ⇒ 把 vocab_pad 调大（例如 {n} + 64），让补齐区留出至少一个 id。\n"
            f"  参考 data/tokenizers.pad_vocab：它只扩大模型侧嵌入，不动真实词表。"
        )
    return n


class EosBundle:
    """包住真 :class:`TokenizerBundle`，只把哨兵映射成 ``EOS_ID``。

    ⚠️ **不改真分词器、不改盘上产物**：所有映射都发生在这个对象里，
    出了这个对象，``char-pad32000`` 还是原来那个。所以已归档的 run 与 BPB 数字不受影响。
    """

    def __init__(self, inner, eos_id: int = EOS_ID, sentinel: str = SENTINEL):
        self.inner, self.eos_id, self.sentinel = inner, eos_id, sentinel
        self.family, self.name, self.meta = inner.family, inner.name, inner.meta
        self.vocab_size = inner.vocab_size
        self.model_vocab_size = inner.model_vocab_size

    def encode(self, text: str) -> list[int]:
        if self.sentinel not in text:
            return self.inner.encode(text)
        out: list[int] = []
        for i, part in enumerate(text.split(self.sentinel)):
            if i:
                out.append(self.eos_id)
            out.extend(self.inner.encode(part))
        return out

    def encode_batch(self, texts) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    def decode(self, ids) -> str:
        return self.inner.decode([i for i in ids if i != self.eos_id])

    def byte_lengths(self, force: bool = False):
        """真表原样返回 —— ``EOS_ID`` 落在补齐区，那格**本来就是 0**。"""
        return self.inner.byte_lengths(force)

    def __len__(self) -> int:
        return self.inner.vocab_size


def wrap(bundle, eos_id: int | None = None) -> EosBundle:
    """包一层。``eos_id=None`` 时按该分词器推导（见 :func:`default_eos_id`）。"""
    return EosBundle(bundle, default_eos_id(bundle) if eos_id is None else eos_id)


def add_eos(pairs: list[dict], *, sentinel: str = SENTINEL) -> list[dict]:
    """把哨兵追加到每条样本的**答案末尾** —— 题面一个字符都不动。"""
    out = []
    for p in pairs:
        q = dict(p)
        q["answer"] = p["answer"] + sentinel
        out.append(q)
    return out


def stop_position_stats(rows: list[dict]) -> dict:
    """EOS 在第几个生成 token 触发 —— **识别「立刻闭嘴」的唯一手段**。

    ``stop_pos`` 为 ``-1`` 表示整段没触发（写满预算）。分布里 ``1`` 的占比高，
    就说明模型学的是「一开口就停」，而不是「说完了再停」。
    """
    pos = [int(r.get("stop_pos", -1)) for r in rows]
    hit = [p for p in pos if p >= 0]
    dist = collections.Counter(hit)
    return {
        "n": len(pos), "n_stopped": len(hit),
        "stop_rate": round(len(hit) / max(1, len(pos)), 4),
        "stop_pos_hist": dict(sorted(dist.items())),
        "stop_pos_not_1": sum(1 for p in hit if p > 1),
        "stop_pos_1": dist.get(1, 0),
        "stop_pos_1_share_of_stops": round(dist.get(1, 0) / max(1, len(hit)), 4),
        "mean_stop_pos": round(sum(hit) / max(1, len(hit)), 2) if hit else None,
        "note": "stop_pos 从 1 起算；-1 = 写满预算没触发。**stop_pos_1 占比高 = 学会立刻闭嘴**",
    }


def sft_bpb(model, bundle, pairs: list[dict], *, seq_len: int, device: str,
            amp: str = "bf16") -> dict:
    """留出 SFT 数据上的 BPB，**两个口径并报**（EOS 成对排除 / 不排除）。

    只算**答案段**（含 EOS）的损失 —— 那正是训练目标，也是 EOS 唯一出现的地方。
    ⚠️ EOS 的 loss 进分子、字节进分母为 0 ⇒ 不排除它时 BPB 必然偏高；这就是那个坑。
    """
    import torch
    import torch.nn.functional as F

    eos_id = int(getattr(bundle, "eos_id", EOS_ID))
    bt = bundle.byte_lengths().to(device)
    nll_all = bytes_all = nll_no = bytes_no = 0.0
    n_eos = 0
    model.eval()
    with torch.no_grad():
        for p in pairs:
            a = bundle.encode(p["prompt"])
            b = bundle.encode(p["answer"])
            ids = (a + b)[:seq_len + 1]
            plen = len(a)
            if len(ids) < 3 or plen >= len(ids):
                continue
            t = torch.tensor([ids], dtype=torch.long, device=device)
            with PT._autocast(device, amp):
                logits, _ = model(t[:, :-1])
            logp = F.log_softmax(logits[0].float(), dim=-1)
            tgt = t[0, 1:]
            keep = torch.arange(tgt.numel(), device=device) >= max(0, plen - 1)
            tgt, rows = tgt[keep], logp[keep]
            tok_nll = -rows[torch.arange(tgt.numel()), tgt]
            nbytes = bt[tgt].float()
            is_eos = (tgt == eos_id)
            n_eos += int(is_eos.sum())
            nll_all += float(tok_nll.sum())
            bytes_all += float(nbytes.sum())
            nll_no += float(tok_nll[~is_eos].sum())
            bytes_no += float(nbytes[~is_eos].sum())
    conv = math.log(2)
    return {
        "n_pairs": len(pairs), "n_eos_tokens": n_eos, "seq_len": seq_len,
        "bpb_with_eos": round((nll_all / conv) / max(1e-9, bytes_all), 6),
        "bpb_without_eos": round((nll_no / conv) / max(1e-9, bytes_no), 6),
        "bytes_with_eos": bytes_all, "bytes_without_eos": bytes_no,
        "note": "BPB = 比特 ÷ **字节数**。EOS 有 loss 但零字节 ⇒ 不排除它时必然偏高；"
                "**两个口径都必须报**，否则拿新老 BPB 直接比会得出一堆假结论。",
    }


def load_pairs(path) -> list[dict]:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["sft"]


def _cmd_build(args) -> int:
    src = load_pairs(args.data)
    out = pathlib.Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} 已存在；加 --force 或换 --out")
    out.parent.mkdir(parents=True, exist_ok=True)
    aug = add_eos(src)
    out.write_text(json.dumps({"sft": aug}, ensure_ascii=False), encoding="utf-8",
                   newline="\n")
    print(f"  {len(src):,} 条 → 答案末尾追加哨兵 → {out}")
    print(f"  哨兵 {SENTINEL!r} ⇒ 训练时映射成该分词器真实词表之后的第一个 id"
          f"（char-pad32000 下即 {EOS_ID}）；具体取值由 train 按分词器推导")
    print(f"  样例答案: {aug[0]['answer'][-24:]!r}（末尾 {SENTINEL!r} = 哨兵）")
    return 0


def heldout_pairs(notes_dir, *, n: int = 200, seed: int = 20261007,
                  sentinel: str = SENTINEL) -> list[dict]:
    """留出的（题面, 答案）对 —— **只取整篇留出的笔记**，算 BPB 用。

    ⚠️ 它们与训练数据不重叠（`HELDOUT_NOTES` 在 `sft_cont_data` 里就被整篇排除了），
    所以这里的 BPB 不是「背下来的 BPB」。
    """
    import random

    from research import notes_probe as NP
    from research import sft_cont_data as SC
    from research import sft_notes_data as SN

    rng = random.Random(seed)
    out: list[dict] = []
    for note in NP.load_notes(notes_dir):
        if note.name not in SN.HELDOUT_NOTES:
            continue
        out += SC.cuts_from_text(note.prose, note.name, rng, max_per_doc=120)
    rng.shuffle(out)
    out = out[:n]
    return add_eos(out, sentinel=sentinel)


def _cmd_train(args) -> int:
    """用**同一份** `posttrain.run_sft` 训练，只把 bundle 换成带 EOS 的包装器。"""
    import torch

    from research.qualitative import resolve_checkpoint
    from research.sample import resolve_tokenizer

    ck_path = resolve_checkpoint(args.init)
    if ck_path is None:
        raise SystemExit(f"找不到起始 checkpoint：{args.init}")
    model, meta = PT.load_ckpt(ck_path, args.device)
    inner = resolve_tokenizer(meta)
    # eos_id 未指定时**按该分词器推导**（= 真实词表之后的第一个 id）。
    # 不能写死 23316：那是 char-pad32000 的值，换 bpe-32000 就撞号了。
    eos_id = default_eos_id(inner) if args.eos_id is None else int(args.eos_id)
    bundle = wrap(inner, eos_id)
    pairs = load_pairs(args.data)
    print(f"  起始 {ck_path.name}；EOS_ID={eos_id}（由分词器推导）；"
          f"{len(pairs):,} 条（答案末尾带哨兵）")
    print(f"  分词器仍是 {inner.family}/{inner.name}，vocab_size={inner.vocab_size} "
          f"（**未改**）；模型 vocab_size={model.config.vocab_size}（**未改**）")
    rep = PT.run_sft(model, pairs, bundle, steps=args.steps, batch=args.batch,
                     seq_len=args.seq_len, lr=args.lr, warmup=args.warmup,
                     device=args.device, amp=args.amp, log_every=args.log_every)
    rep |= {"eos_id": eos_id, "sentinel": repr(SENTINEL),
            "init": ck_path.name, "n_pairs": len(pairs),
            "note": "EOS 只在后训练层：分词器/语料/vocab_size 全部未改"}
    PT.save_ckpt(model, {**meta, "posttrain": rep}, pathlib.Path(args.out))
    print(f"  末步 loss {rep['final_loss']:.4f}；用时 {rep['wall_s']}s → {args.out}")
    if args.bpb_pairs:
        hp = heldout_pairs(args.notes, n=args.bpb_n, seed=args.seed)
        print("  " + json.dumps(sft_bpb(model, bundle, hp, seq_len=args.seq_len,
                                        device=args.device), ensure_ascii=False))
    return 0


def _cmd_bpb(args) -> int:
    """对若干 checkpoint 在**同一批留出样本**上算两个口径的 BPB。"""
    from research.qualitative import resolve_checkpoint
    from research.sample import resolve_tokenizer

    hp = heldout_pairs(args.notes, n=args.n, seed=args.seed)
    res = {"n_pairs": len(hp), "eos_id": args.eos_id, "stages": {}}
    base = None
    for spec in args.stage:
        name, _, path = spec.partition("=")
        ck = resolve_checkpoint(path)
        if ck is None:
            raise SystemExit(f"找不到 checkpoint：{path}")
        model, meta = PT.load_ckpt(ck, args.device)
        bundle = wrap(resolve_tokenizer(meta), args.eos_id)
        r = sft_bpb(model, bundle, hp, seq_len=args.seq_len, device=args.device,
                    amp=args.amp)
        res["stages"][name] = {"checkpoint": str(ck), "eos_id": bundle.eos_id, **r}
        if base is None:
            base = r
        print(f"  [{name}] with_eos {r['bpb_with_eos']:.6f}  "
              f"without_eos {r['bpb_without_eos']:.6f}  "
              f"（差 {r['bpb_with_eos'] - r['bpb_without_eos']:+.6f}，EOS 数 {r['n_eos_tokens']}）",
              flush=True)
        del model
    out = pathlib.Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8",
                   newline="\n")
    print(f"  → {out}")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="后训练层加 EOS（预训练侧零改动）")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--force", action="store_true")
    b.set_defaults(fn=_cmd_build)

    t = sub.add_parser("train")
    t.add_argument("--init", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=1801)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--seq-len", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--amp", default="bf16")
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--eos-id", type=int, default=None,
                   help="默认 None = 按分词器推导（真实词表之后的第一个 id）")
    t.add_argument("--device", default="cuda:0")
    t.add_argument("--notes", default="/root/autodl-tmp/notes-task/notes-corpus")
    t.add_argument("--bpb-pairs", action="store_true")
    t.add_argument("--bpb-n", type=int, default=200)
    t.add_argument("--seed", type=int, default=20261007)
    t.set_defaults(fn=_cmd_train)

    q = sub.add_parser("bpb", help="留出样本上的两个 BPB 口径（EOS 成对排除 / 不排除）")
    q.add_argument("--stage", action="append", required=True, help="name=/path/to.pt")
    q.add_argument("--notes", default="/root/autodl-tmp/notes-task/notes-corpus")
    q.add_argument("--n", type=int, default=200)
    q.add_argument("--seq-len", type=int, default=512)
    q.add_argument("--eos-id", type=int, default=None,
                   help="默认 None = 按分词器推导")
    q.add_argument("--amp", default="bf16")
    q.add_argument("--seed", type=int, default=20261007)
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--out-json", required=True)
    q.set_defaults(fn=_cmd_bpb)
    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
