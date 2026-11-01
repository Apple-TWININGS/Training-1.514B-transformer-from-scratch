"""从 checkpoint 采样 —— 让训好的模型开口（research 侧的入口）。

为什么不复用根目录的 ``generate.py``：那个读的是 ``training_data.txt`` 时期的
``vocab_char.json``，而研究用的 checkpoint 配的是 Rust 后端的分词器
（``byte`` / ``char`` / ``bpe-*`` / ``subchar`` / ``entropybpe``），词表随**产物**走。
两者的加载路径完全不同，混在一起会让「用哪个词表解码」变成猜的 —— 而猜错的表现是
输出全是乱码，看起来像模型没训好。

⚠️ **只有 ``byte`` 臂不需要语料就能开口。** 它的词表是固定的 256 个字节
（GPT-2 的 bytes→unicode 映射，按字节序），随时可重建；``char`` / ``bpe`` / ``subchar``
``entropybpe`` 的词表或 merge 是从语料上学的，必须找到 ``stage_tokenize`` 的磁盘产物，
否则无法解码（编码也是）。

⚠️ 另外一条与论文 §5.5 直接相关：``byte`` 臂一个 token 就是一个字节，而一个汉字是
   3 个字节。所以「生成 N 个 token」= 「写 N 个字节」，**结尾常常切在字符中间**，
   解码会得到 U+FFFD。这不是 bug，是那个臂的结构性代价；本脚本会把它标出来，
   而不是悄悄丢掉最后一个不完整字符。

用法：
    python -m research.sample --checkpoint checkpoints/runs/1bd80d0fcddfc8ba.pt \\
        --prompt "中国的首都是" --n 300 --greedy
    python -m research.sample --checkpoint <run_id> --prompt "爱因斯坦" --temperature 0.7
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from data.tokenizers import build, load_bundle, parse_spec  # noqa: E402
from models.gpt import GPT, GPTConfig  # noqa: E402

REPLACEMENT = "\ufffd"


def load_checkpoint(path: pathlib.Path, device: str = "cpu") -> tuple[GPT, dict]:
    """加载 ``{"model", "config", "meta"}`` 形式的 checkpoint。

    ``strict=True`` 是刻意的：权重键少一个、多一个都要当场炸。静默允许不匹配的话，
    随机初始化的那一层会让输出「看起来像没训好」，而不是报一个配置不匹配。
    """
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not (isinstance(raw, dict) and "model" in raw and "config" in raw):
        raise ValueError(f"{path.name} 不是本仓库的 checkpoint 格式（需要 model + config）")
    model = GPT(GPTConfig(**raw["config"]))
    model.load_state_dict(raw["model"], strict=True)
    model.eval().to(device)
    return model, dict(raw.get("meta") or {})


def resolve_tokenizer(meta: dict, corpus_root: pathlib.Path | None = None):
    """找出与该 checkpoint **逐位相同**的分词器。

    查找顺序（每一步失败都给出下一步该做什么，而不是一句 KeyError）：

    1. ``stage_tokenize`` 的磁盘产物：``corpus/<语料名>/tokenized-<版本>/<分词器名>/tokenizer``
       （checkpoint 的 meta 里记了语料名与 ``corpus_version``）；
    2. 产物不在，但该家族**不需要语料**（只有 ``byte``）→ 现场重建；
    3. 否则报错，并说清缺的是哪一份产物、它在哪台机器上。
    """
    name = meta.get("tokenizer_name") or "byte"
    root = corpus_root if corpus_root is not None else PROJECT / "corpus"
    corpus_name = pathlib.Path(str(meta.get("corpus") or "")).name
    version = meta.get("corpus_version")
    pad = int(meta.get("vocab_pad") or 0)
    if corpus_name and version:
        base = root / corpus_name / f"tokenized-{version}"
        # ⚠️ 名字未必等于目录名：`bpe-32000` 的自然词表恰好等于补齐目标，旧代码下
        #    meta.name 没带 `-pad32000` 后缀，而目录是按**探针**命名（恒带后缀）。
        #    根因已在 `data.tokenizers.pad_vocab` 修掉，但磁盘上已有的产物不会自己改名，
        #    所以这里两个都试 —— 只信实有目录，不信记录里的字符串。
        for cand in ([name, f"{name}-pad{pad}"] if pad else [name]):
            d = base / cand / "tokenizer"
            if (d / "meta.json").is_file():
                return load_bundle(d)

    #: ⚠️ 有些 checkpoint 的 meta **没记 `corpus_version`**（XL 那条预训练 run 就是），
    #:    于是上面按版本号拼路径一定落空 —— 但产物其实就在盘上。
    #:    这时去 `corpus/<语料名>/tokenized-*/` 里找，**必须唯一命中**才用；
    #:    多于一个就报错并把候选列出来，**绝不猜**：猜错 = 词表不匹配 = 输出全是乱码，
    #:    而乱码看起来像「模型没训好」，属于最难查的一类。
    if corpus_name and not version:
        hits: list[pathlib.Path] = []
        for base in sorted(p for p in (root / corpus_name).glob("tokenized-*")
                           if p.is_dir()):
            for cand in ([name, f"{name}-pad{pad}"] if pad else [name]):
                d = base / cand / "tokenizer"
                if (d / "meta.json").is_file():
                    hits.append(d)
        if len(hits) == 1:
            print(f"[resolve_tokenizer] meta 里没有 corpus_version，"
                  f"按**唯一**实有产物定位到 {hits[0].relative_to(root.parent)}",
                  file=sys.stderr)
            return load_bundle(hits[0])
        if len(hits) > 1:
            raise FileNotFoundError(
                f"meta 里没有 corpus_version，而 {root / corpus_name} 下有 "
                f"{len(hits)} 份产物匹配 {name!r}，无法确定用哪一份：\n"
                + "\n".join(f"  · {h}" for h in hits)
                + "\n  ⇒ 在那个 checkpoint 的 meta 里补上 corpus_version，"
                  "或删掉用不上的那几份产物。")

    family = name.split("-")[0]
    if family == "byte":
        # 固定词表：不依赖语料，这是唯一能离线开口的臂
        return build("byte")
    need = (f"{root / corpus_name / f'tokenized-{version}' / name / 'tokenizer'}"
            if corpus_name and version else "分词产物")
    raise FileNotFoundError(
        f"找不到 {name!r} 的分词产物（试过 {need} 及其 -pad{pad} 变体）。\n"
        f"  {'char' if family == 'char' else family} 家族的词表/merge 是从语料上学的，"
        f"不能重建 —— 需要把那份产物拷到本地，或在那台机器上跑。\n"
        f"  （``byte`` 家族是唯一例外：256 个字节固定，随时可重建。）"
    )


def generate_text(model: GPT, bundle, prompt: str, n_tokens: int, *,
                  temperature: float = 0.8, top_k: int | None = 200,
                  top_p: float | None = 0.95, repeat_penalty: float = 1.15,
                  greedy: bool = False, seed: int | None = None,
                  stop_at_sentence: bool = False, device: str = "cpu") -> dict:
    """提示词 → 续写。返回文本、结尾状态、以及（可选）句末截断后的版本。

    ``byte`` 家族把 token 直接当字节解（1 token = 1 字节）；其它家族走分词器自己的
    ``decode``。两者都必须报告结尾状态：等 token 预算下最细的臂写不完最后一个字符，
    那是要在论文里说的现象，不是要抹掉的瑕疵。
    """
    if seed is not None:
        torch.manual_seed(seed)
    ids = bundle.encode(prompt)
    with torch.no_grad():
        new = decode_loop(model, ids, int(n_tokens), temperature=float(temperature),
                           top_k=top_k, top_p=top_p, repeat_penalty=repeat_penalty,
                           greedy=greedy, device=device)

    truncated = False
    if getattr(bundle, "family", "") == "byte":
        payload = bytes((t - 1) for t in new)         # byte 家族的约定：字节 b ↔ id b+1
        text = payload.decode("utf-8", errors="replace")
        # 判定用「出现替换字符」而不是「结尾是替换字符」：真实的生成里它一定在结尾
        # （写到一半停了），但出现在别处同样说明模型吐出了不合法的 UTF-8 序列 ——
        # 那也是要报的事实，不该因为位置不同就漏掉。
        truncated = REPLACEMENT in text
    else:
        text = bundle.decode(new)
    out = {"text": text, "n_tokens": len(new), "truncated": truncated}
    if stop_at_sentence:
        out = _trim_to_last_sentence(out, prompt, bundle)
    return out


def _trim_to_last_sentence(out: dict, prompt: str, bundle) -> dict:
    """砍掉最后一个**不完整**的句子。

    为什么要有这一步：等 token 预算下 ``byte`` 臂必然从句子中间截断（§5.5），
    而「…1991年成立吉林⟨乱码⟩」这种尾巴会让人以为模型在说乱码。砍到最后一个句末标点
    之后，看到的就是**模型真的说完的那部分** —— 这既不是美化，也不是筛选：
    ``n_tokens`` 与 ``truncated`` 都照原样报，砍掉的量也一并给出。

    ⚠️ 它只影响**观感**，不改变任何一个 BPB 数字；论文里 §5.5 那张定性表用的是
    原始输出（含截断），不是这里砍过的。
    """
    enders = "。！？…\n"
    text = out["text"]
    cut = max(text.rfind(ch) for ch in enders)
    if cut < 0:
        out["trimmed_tokens"] = 0
        return out
    kept = text[: cut + 1]
    # 用解码器反推「砍掉多少 token」，好让报告里两个数一致（byte 臂 1 token = 1 字节）
    kept_ids = bundle.encode(prompt + kept)[len(bundle.encode(prompt)):]
    out["text"] = kept
    out["trimmed_tokens"] = out["n_tokens"] - len(kept_ids)
    out["truncated"] = False
    return out


def decode_loop(model, prompt_ids: list[int], n_tokens: int, *, temperature: float,
                 top_k: int | None, top_p: float | None, repeat_penalty: float,
                 greedy: bool, device: str) -> list[int]:
    """自己写解码循环，而不是调 ``model.generate``。

    为什么：``models/gpt.py`` 是**研究模型**（训练用的那条路径），它的 ``generate``
    只做 temperature + top-k。而「让它别复读」需要三样它没有的东西 ——
    重复惩罚、nucleus（top-p）、以及按句末停。把这些塞进模型里会让训练路径多背
    一份与实验无关的解码策略；放在采样器里则边界清楚：**模型管概率，采样器管政策。**

    ⚠️ 重复惩罚治的是**退化循环**，不是「事实错误」。它能让「华东地区，华东地区，
    华东地区」停下来，不能让「首都是大学」变对 —— 那两件事的成因完全不同。
    """
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out: list[int] = []
    past = None
    with torch.no_grad():
        for _ in range(n_tokens):
            step = x[:, -1:] if past is not None else x
            if past is None:
                logits, past = model(x, None)
            else:
                logits, past = model(step, past)
            logits = logits[:, -1, :].float()

            if repeat_penalty and repeat_penalty > 1.0 and out:
                # CTRL 式惩罚：已经出现过的 token 按正负号分别缩放
                t = torch.tensor(sorted(set(out)), device=logits.device)
                vals = logits[0, t]
                logits[0, t] = torch.where(vals > 0, vals / repeat_penalty,
                                           vals * repeat_penalty)

            logits = logits / max(1e-6, temperature)
            if greedy:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                if top_k is not None and top_k > 0:
                    k = min(int(top_k), logits.size(-1))
                    v, _ = torch.topk(logits, k)
                    logits[logits < v[:, [-1]]] = float("-inf")
                if top_p is not None and 0.0 < top_p < 1.0:
                    srt, idx = torch.sort(logits, descending=True, dim=-1)
                    cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
                    drop = cum > top_p
                    drop[..., 1:] = drop[..., :-1].clone()
                    drop[..., 0] = False
                    logits = logits.masked_fill(
                        torch.zeros_like(logits, dtype=torch.bool).scatter(
                            1, idx, drop), float("-inf"))
                nxt = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)

            tok = int(nxt.item())
            out.append(tok)
            x = torch.cat([x, nxt], dim=1)
            if x.size(1) > model.config.block_size:
                x = x[:, -model.config.block_size:]
                past = None
    return out


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="从 checkpoint 采样（语料不在手边也能跑 byte）")
    p.add_argument("--checkpoint", required=True, help=".pt 路径，或 checkpoints/runs 下的文件名")
    p.add_argument("--prompt", default="清华大学计算机系")
    p.add_argument("--n", type=int, default=300, help="生成多少 token")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=200)
    p.add_argument("--top-p", type=float, default=0.95, help="nucleus 采样；1.0 = 关")
    p.add_argument("--repeat-penalty", type=float, default=1.15,
                   help="CTRL 式重复惩罚；1.0 = 关。治的是退化循环，不是事实错误")
    p.add_argument("--greedy", action="store_true", help="贪心解码（会复读，用于对照）")
    p.add_argument("--stop-at-sentence", action="store_true",
                   help="砍掉最后一个不完整句子（只影响观感，n_tokens/truncated 照原样报）")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", action="store_true", help="输出 JSON（供脚本消费）")
    args = p.parse_args()

    ckpt = pathlib.Path(args.checkpoint)
    if not ckpt.is_file():
        ckpt = PROJECT / "checkpoints" / "runs" / ckpt.name
    model, meta = load_checkpoint(ckpt)
    bundle = resolve_tokenizer(meta)

    if not args.json:
        print(f"checkpoint {ckpt.name}")
        print(f"  变体={meta.get('variant')} seed={meta.get('seed')} "
              f"分词器={meta.get('tokenizer_name')} vocab_pad={meta.get('vocab_pad')}")
        print(f"  模型 {model.config.n_layer} 层 / d={model.config.n_embd} / "
              f"ctx={model.config.block_size} / 参数量 {model.num_params():,}")
        print(f"  分词器 {bundle.family}（{bundle.vocab_size:,} token）"
              f"{'，1 token = 1 字节' if bundle.family == 'byte' else ''}")
        print(f"  提示词 {args.prompt!r}\n")

    rows = []
    for i in range(int(args.runs)):
        r = generate_text(model, bundle, args.prompt, args.n,
                          temperature=args.temperature, top_k=args.top_k,
                          top_p=args.top_p, repeat_penalty=args.repeat_penalty,
                          greedy=args.greedy, seed=None if args.greedy else i,
                          stop_at_sentence=args.stop_at_sentence,
                          device=args.device)
        rows.append(r)
        if not args.json:
            note = []
            if r["truncated"]:
                note.append("结尾切在字符中间（§5.5）")
            if r.get("trimmed_tokens"):
                note.append(f"已砍掉末尾 {r['trimmed_tokens']} 个不完整的 token")
            mark = f"  ← {'；'.join(note)}" if note else ""
            print(f"--- 第 {i + 1} 段（{r['n_tokens']} token）---")
            print(args.prompt + r["text"] + mark)
            print()
    if args.json:
        print(json.dumps({"checkpoint": ckpt.name, "prompt": args.prompt, "samples": rows},
                         ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
