"""定性对照：让六个分词器训出来的模型，在**同一批文本**上各写一段。

为什么需要它
------------
早先 `research/runner.py` 什么都不存 —— 研究用的 run 训完就把模型丢了，只留数字。
后果是没法回答「char 模型和 bpe-32000 模型写出来的东西有什么不同」，
而分词论文几乎都会给定性例子。更麻烦的是：我们的中心主张是关于
**字符组合能力**的，一段真实的生成文本是它最直接的证据，
比构造探针上的 BPB 差值直观得多。

⚠️ 提示词**直接取自探针组**，不是另挑的
----------------------------------------
这样定性证据与定量主张绑在**同一批文本**上：
如果 char 在 `rare_bound` 组的组间差上更好，它在该组的提示词上
也该写得更像话。两者一致 → §6 的主张就不只是数字；
两者不一致 → 那是一条必须解释的矛盾，而不是可以略过的附录。

⚠️ 等 token 数生成，不是等字数
-------------------------------
每个分词器生成**相同数量的 token**，这是等算力协议在生成侧的对应物。
后果是各模型的输出**字数不同**（byte 一个 token 一字节，bpe-32000 一个 token
约四字节），报告里把字数一并列出 —— 那个差异本身就是粒度差异的直观体现。

用法::

    python -m research.qualitative --results research/results/pilot-l.jsonl \\
        --corpus corpus/wiki-330m --out research/results/pilot-l-qualitative.md
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import torch  # noqa: E402

from console_utf8 import enable_utf8_output
from models.gpt import GPT, GPTConfig  # noqa: E402
from research.jsonl import describe_bad, read_jsonl  # noqa: E402

# 定性对照用哪几个探针组。挑这四组是因为它们就是判决依据（交叉组），
# 加上三组单轴用作对照 —— 单轴组正是被可预测性混淆的那几组。
PROMPT_GROUPS = (
    "rare_bound", "common_bound", "rare_free", "common_free",
    "rare", "common",
)

# 每个组取几段提示词。段数越多表格越长，2 段足够看出趋势。
N_PROMPTS_PER_GROUP = 2
# 提示词长度（字符）。太短则模型没有上下文，太长则各分词器的 prompt token 数差太多。
PROMPT_CHARS = 96


def _checkpoint_meta(rows: list[dict]) -> dict[str, dict]:
    """``{变体名: 结果行}``，只保留真的存了 checkpoint 的行。"""
    out: dict[str, dict] = {}
    for r in rows:
        if r.get("checkpoint"):
            # 同一变体多个 seed 时取 val_bpb 最好的那个
            v = str(r.get("variant"))
            if v not in out or float(r["val_bpb"]) < float(out[v]["val_bpb"]):
                out[v] = r
    return out


# 提示词缓存落盘位置。
#
# ⚠️ 这个值**必须真的被传下去**。`_prompts_from_probe_suite` 的 `cache_dir`
#    默认是 None（=不缓存），而 `generate_table` 早先就是不带参数调它的 ——
#    于是 docstring 里那句「结果落盘缓存」是**假的**：每跑一次都重付 6 分钟
#    的 bigram PMI。实测过：2026-10-03 夜里为调试这个模块连烧了四轮。
#    声明了缓存却没接线，比不写缓存更坏 —— 它让人以为下一次是免费的。
PROMPT_CACHE_DIR = PROJECT / ".cache" / "prompts"


def _prompts_from_probe_suite(corpus: pathlib.Path, groups=PROMPT_GROUPS,
                              window: int = 512, n_per_group: int = 32,
                              cache_dir: pathlib.Path | None = None):
    """从探针套件里取提示词 —— 与定量分析用的是**同一批构造**。

    ⚠️ **必须传完整的 train_text，不能截断。**
    本函数早先写成 ``train_text[:60_000_000]``，理由是「省时间」——
    但 ``build_probe_sets`` 的字符频率与 bigram PMI 都取自 train_text，
    截断会得到**另一套候选窗口、另一套组文本**。那样拿到的提示词
    与 ``pilot-l`` 实际评分的探针组**不是同一批**，而 docstring 里却写着
    「与 §6 的判决依据同源」—— 那句话当时是假的，且没有任何测试会发现。

    代价是一次完整 bigram PMI（330M 字上约 6 分钟）。

    **结果落盘缓存**：键里含 ``corpus_version``、``window``、``n_per_group``，
    所以换语料或换探针参数会自动失效 —— 与 `data/tokenizers.py` 的分词缓存
    同一套纪律。为什么值得缓存：2026-10-03 夜里为了调试这个模块，
    每修一个 bug 就要重付一次 6 分钟，连烧四轮。
    """
    cache_file = None
    if cache_dir is not None:
        from research.runner import corpus_version_of
        key = f"{corpus.name}-{corpus_version_of(corpus)}-w{window}-n{n_per_group}"
        # ⚠️ 是 ``pathlib.Path`` 不是 ``Path``：本模块只 import 了 pathlib。
        #    这一行在接线之前**从来没被执行过**（cache_dir 默认 None），
        #    所以写错了也没人发现 —— 一旦真的启用缓存，第一件事就是 NameError。
        cache_file = pathlib.Path(cache_dir) / f"prompts-{key}.json"
        if cache_file.is_file():
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass      # 缓存坏了就当没有，重新构造

    from research.runner import _read_split_text  # 延迟导入，避免循环依赖

    val_text = _read_split_text(corpus, "val")
    train_text = _read_split_text(corpus, "train")
    suite = __import__("research.compositional", fromlist=["x"]).build_probe_sets(
        val_text, train_text, window=window, n_per_group=n_per_group,
    )
    prompts = {}
    for g in groups:
        s = suite.sets.get(g)
        if s is None:
            continue
        text = s.text
        picked = []
        for k in range(N_PROMPTS_PER_GROUP):
            start = (k * len(text)) // max(1, N_PROMPTS_PER_GROUP)
            chunk = text[start:start + PROMPT_CHARS]
            if len(chunk) >= PROMPT_CHARS // 2:
                picked.append(chunk)
        if picked:
            prompts[g] = picked
    if cache_file is not None and prompts:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(prompts, ensure_ascii=False),
                                  encoding="utf-8")
        except OSError:
            pass      # 写不进缓存不该让整个流程失败
    return prompts


def resolve_checkpoint(recorded, extra_dir: pathlib.Path | None = None) -> pathlib.Path | None:
    """结果行里记的 checkpoint 路径 → **本机上真实存在**的那一个。

    为什么需要它：结果行里存的是**训练时那台机器**的绝对路径
    （``/root/autodl-tmp/.../checkpoints/runs/<id>.pt``）。分析常常在另一台机器上做
    （云上训练、本地分析是最常见的组合），于是那个路径在本地会解析成
    ``\\root\\autodl-tmp\\...`` —— 不是报错，而是 `is_file()` 为假，
    整套分析安静地输出「checkpoint 缺失」，六个变体一个都不出结果。
    实测踩过：本地跑 qualitative，六个臂全被判「缺失」。

    找法（按优先级）：
      1. 原路径真的存在 → 用它（同机分析时行为不变）；
      2. ``<项目>/checkpoints/<原路径的父目录名>/<文件名>`` —— 正是本仓库的布局
         （``checkpoints/runs/<id>.pt``），所以云上训练、本地拉回来就直接命中；
      3. ``<项目>/checkpoints/runs/<文件名>`` —— 调用方只给了**裸文件名**
         （``--init e1e04d...pt``）时的落点；``Path("x.pt").parent.name`` 是空串，
         所以第 2 条在裸文件名上会退化成 ``checkpoints/x.pt`` 而找不到；
      4. ``<项目>/checkpoints/<文件名>``（旧布局：平铺在 checkpoints/ 下）；
      5. ``extra_dir/<文件名>``（调用方显式给的目录，最后兜底）。

    Returns:
        存在的路径，或 ``None``（调用方负责把它变成一条**写进产物**的说明，
        而不是静默跳过）。
    """
    p = pathlib.Path(str(recorded))
    try:
        if p.is_file():
            return p
    except OSError:
        pass
    cands = [
        PROJECT / "checkpoints" / p.parent.name / p.name,
        PROJECT / "checkpoints" / "runs" / p.name,
        PROJECT / "checkpoints" / p.name,
    ]
    if extra_dir is not None:
        cands.append(pathlib.Path(extra_dir) / p.name)
    for c in cands:
        if c.is_file():
            return c
    return None


def resolve_tokenizer_spec(meta: dict) -> tuple[str, int]:
    """从 checkpoint 的 meta 解出 ``(规格, vocab_pad)``。

    ⚠️ 两个字段长得都能"描述分词器"，但下游只收其中一种：
      - ``tokenizer_spec`` = ``"char"`` / ``"bpe-16000"`` → ``build_from_spec`` 收这个；
      - ``tokenizer_name`` = ``"char-pad32000"``（补齐后的**产物名**）→ 只用于显示。

    实测踩过：早先 runner 只存了 name，于是这里拿 ``"char-pad32000"`` 去
    ``build_from_spec``，``parse_spec`` 直接抛「无法解析 tokenizer 描述」。
    错误发生在**生成阶段**，而 checkpoint 早就存好了 —— 要是没提前试跑，
    这个错会在 18 个 run 全部跑完之后才暴露。

    这里对**旧格式**做兼容：若只有 name，就按 ``<spec>-pad<N>`` 反解出两者，
    免得已经存下来的 checkpoint 作废。
    """
    spec = meta.get("tokenizer_spec")
    pad = int(meta.get("vocab_pad") or 0)
    if spec:
        return str(spec), pad
    name = str(meta.get("tokenizer_name") or "")
    m = re.match(r"^(?P<spec>.+)-pad(?P<n>\d+)$", name)
    if m:
        return m.group("spec"), int(m.group("n"))
    if name:
        return name, pad
    raise ValueError(f"checkpoint meta 里既没有 tokenizer_spec 也没有 tokenizer_name：{meta!r}")


def _load_model(ckpt: pathlib.Path, dev):
    raw = torch.load(ckpt, map_location=dev)
    cfg = GPTConfig(**raw["config"])
    model = GPT(cfg)
    model.load_state_dict(raw["model"])
    model.to(dev).eval()
    return model, raw["meta"]


def _display(text: str) -> str:
    """报告里显示用的文本：把 U+FFFD 换成可读标记。

    为什么不能直接写 U+FFFD：仓库的编码守卫（``tests/test_text_encoding.py``）
    会把**跟踪文件**里的 U+FFFD 判为「某次非 UTF-8 写入留下的残骸」。
    那个判据是对的 —— 它抓到过真实的写入事故。但这里我们**故意**要展示一个
    被截断的字符（byte 分词器用完预算时必然出现），直接写就与守卫冲突：
    要么守卫误报，要么报告不能入库。

    所以计数用原始文本，展示用本函数。``⟨U+FFFD⟩`` 在纸面上也比一个黑菱形
    更说明问题。
    """
    return text.replace("\ufffd", "⟨U+FFFD⟩")


def load_tokenizer(corpus: pathlib.Path, meta: dict):
    """取回**训练时真正用的那个**分词器。返回 ``(bundle, 来源说明)``。

    ⚠️ 这里踩过一个把「错」伪装成「模型不行」的坑，值得写下来。

    早先这里是::

        bundle = build_from_spec(spec, train_text="占位", vocab_pad=pad)

    对 ``char`` 来说词表**就是文本的字符集合**，所以用两个字（"占位"）去建，
    得到的是一个只有 3 个 token 的分词器。它照样 encode 得动任何输入
    （全部落到 ``<unk>``=0）、照样不报错，而 ``decode`` 对任何真实 id 都返回
    空串 —— 于是报告里每一行都写着「生成 0 字」。**那看起来像模型不会写字。**
    更糟的是有一条测试也在用同样的写法，还断言 ``isinstance(text, str)``，
    所以整个链路上没有任何东西会发现这件事。

    正确做法只有两条，都**不重新发明**分词器：

    * 目录语料 —— 读 ``stage_tokenize`` 落盘的那一份产物（训练读的就是它）；
    * 单文件语料 —— 用**语料文件本身的文本**重建，与 ``runner`` 的做法一致。

    拿不到就抛错。**绝不退回占位重建**：那正是上面那个 bug。
    """
    from data.tokenizers import TokenizerBundle, build_from_spec

    spec, pad = resolve_tokenizer_spec(meta)

    if corpus.is_dir():
        from data.pipeline import MANIFEST_NAME, TokenizedCorpus

        name = str(meta.get("tokenizer_name") or "")
        if not name:
            # ⚠️ 这里用占位文本**只为了拿名字**（`char-pad32000` 这种产物名），
            #    与 pipeline.py / runner.py 的做法一致。**拿到的 bundle 必须丢掉**，
            #    绝不能拿它去 encode/decode —— 那正是上面那个 bug 的成因。
            name = build_from_spec(spec, train_text="占位", vocab_pad=pad or None,
                                   check=False).name
        if not (corpus / MANIFEST_NAME).exists():
            raise FileNotFoundError(
                f"{corpus} 是目录语料但没有 {MANIFEST_NAME} —— 无法定位训练时用的"
                f"分词器产物。拒绝用占位文本重建（那会得到一个词表为 3 的分词器，"
                f"并把「生成 0 字」伪装成模型的问题）。"
            )
        try:
            tc = TokenizedCorpus(corpus, name)
        except KeyError:
            # ⚠️ meta 里记的名字未必等于 manifest 里的键。`bpe-32000` 的自然词表恰好
            #    等于补齐目标 32000，旧代码下 `pad_vocab` 提前返回、名字没加 `-pad32000`
            #    后缀，而登记键是按**探针**命名的（恒加后缀）。不去校正的话，
            #    `qualitative` / `eval_windows` 会**安静地**把六个变体全判成
            #    「checkpoint 缺失」，退出码还是 0。根因已修，但已有产物不会自己改名。
            alt = f"{name}-pad{pad}" if pad else None
            if alt:
                try:
                    tc = TokenizedCorpus(corpus, alt)
                    name = alt
                except KeyError as e:
                    raise FileNotFoundError(
                        f"{corpus} 的 manifest 里没有 {name!r} 也没有 {alt!r} 的登记：{e}"
                    ) from e
            else:
                raise FileNotFoundError(
                    f"{corpus} 的 manifest 里没有 {name!r} 的登记"
                ) from None
        tdir = tc.dir / "tokenizer"
        if not (tdir / "tokenizer.json").is_file():
            raise FileNotFoundError(
                f"分词器产物缺失：{tdir / 'tokenizer.json'}。重建：\n"
                f"  python -m data.pipeline tokenize --corpus {corpus} "
                f"--tokenizer {spec}"
            )
        return TokenizerBundle.load(tdir), f"落盘产物 {tdir}"

    # 单文件语料：与 runner 一样，用文件本身的文本建（char 的词表就是它的字符集）
    text = corpus.read_text(encoding="utf-8")
    bundle = build_from_spec(spec, train_text=text, vocab_pad=pad or None, check=False)
    return bundle, f"按 {corpus.name} 文本重建"


def generate_table(results: pathlib.Path, corpus: pathlib.Path, *,
                   max_new_tokens: int = 96, temperature: float = 0.8,
                   top_k: int = 40, seed: int = 0, device: str | None = None) -> str:
    rows, report = read_jsonl(results, require=("variant", "val_bpb"))
    if report.bad:
        describe_bad(report)
    ckpts = _checkpoint_meta(rows)
    if not ckpts:
        return ("## Qualitative generation\n\n"
                "**没有 checkpoint 可用。** 在 sweep 配置里设 "
                "`data.save_checkpoint_seeds: [0]` 后重跑（见 "
                "`research/runner.py` 的 `save_checkpoint_seeds`）。\n\n"
                "⚠️ 这不是「没问题」，是**这个问题回答不了**："
                "模型训完就丢了，没法看它写出什么。\n")

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    # ⚠️ `cache_dir` 必须在这里显式传。默认值是 None（=不缓存），而早先的调用
    #    正是 `_prompts_from_probe_suite(corpus)` —— 于是 docstring 里那句
    #    「结果落盘缓存」是**假的**，每跑一次都重付 6 分钟的 bigram PMI。
    #    声明了缓存却没接线，比不写缓存更坏：它让人以为下一次是免费的。
    prompts = _prompts_from_probe_suite(corpus, cache_dir=PROMPT_CACHE_DIR)

    L = ["## Qualitative generation", "",
         f"提示词取自探针组（{', '.join(PROMPT_GROUPS)}），与 §6 的判决依据同源。",
         f"每个模型生成 **{max_new_tokens} token**（等算力协议在生成侧的对应物），",
         f"temperature={temperature}，top-k={top_k}，固定 seed={seed}。",
         "", "⚠️ 各模型的输出**字数不同** —— 那正是粒度差异，已一并列出。", ""]

    # 每个变体的汇总：等 token 预算下**实际写出多少字**，以及有多少条输出
    # 以一个被截断的多字节字符收尾。两者都是「等 token ≠ 等文本」的直接读数，
    # 而且都是**定量的** —— 定性一节不该只有几个例子。
    summary: dict[str, dict] = {}

    for variant in sorted(ckpts):
        row = ckpts[variant]
        ckpt = resolve_checkpoint(row["checkpoint"])
        if ckpt is None:
            L += [f"### `{variant}` — checkpoint 缺失（记录的是 {row['checkpoint']}）", ""]
            continue
        model, meta = _load_model(ckpt, dev)
        spec, _pad = resolve_tokenizer_spec(meta)
        # ⚠️ 必须用**训练时那一份**分词器 —— 见 load_tokenizer 的说明：
        #    用占位文本重建会得到一个词表为 3 的分词器，decode 全是空串。
        bundle, tok_src = load_tokenizer(corpus, meta)
        L += [f"### `{variant}`", "",
              f"val_bpb = {row['val_bpb']:.4f}（seed={row['seed']}），"
              f"粒度（探针文本上）= {_granularity(row):.2f} bytes/token，"
              f"词表 {row['vocab_size']:,}（分词器：{spec}，{tok_src}）", ""]
        for g in PROMPT_GROUPS:
            for i, p in enumerate(prompts.get(g, [])):
                ids = bundle.encode(p)
                x = torch.tensor([ids], dtype=torch.long, device=dev)
                # ⚠️ 属性名是 ``model.config``，不是 ``model.cfg``。
                #    实测踩过：写成 .cfg 会在**生成阶段**抛 AttributeError，
                #    而它要等探针套件重建完（约 6 分钟）才出现 —— 试跑很贵。
                #    这里显式检查并报出可用的属性名，免得再犯时又是一次 6 分钟往返。
                blk = getattr(getattr(model, "config", None), "block_size", None)
                if blk is None:
                    raise AttributeError(
                        f"模型没有 config.block_size，无法限制生成长度。"
                        f"{type(model).__name__} 的公开属性："
                        f"{[a for a in dir(model) if not a.startswith('_')][:12]}"
                    )
                cap = min(max_new_tokens, max(1, blk - len(ids)))
                torch.manual_seed(seed)
                with torch.no_grad():
                    out = model.generate(x, max_new_tokens=cap, use_kv_cache=True,
                                         sample=True, temperature=temperature,
                                         top_k=top_k)
                # ⚠️ ``model.generate`` 返回的**只有新生成的 token，不含输入**
                #    （generate.py 就是这么用的：``prompt + decode(out[0])``）。
                #    实测踩过：这里写了 ``out[0].tolist()[len(ids):]``，
                #    把 280 个 prompt token 从一个 64 长的输出上切掉 ——
                #    于是永远得到空串，报告里每行都是「生成 0 token / 0 字」，
                #    而 rc=0、流程全绿。最坏的一类 bug：**产出空结果而非错误**。
                gen_ids = out[0].tolist()
                text = bundle.decode(gen_ids)
                if not gen_ids or not text:
                    raise RuntimeError(
                        f"生成结果为空（cap={cap}，prompt {len(ids)} token，"
                        f"模型 block_size={blk}）—— 空输出必须当错误处理，"
                        f"不能静默写进报告"
                    )
                s = summary.setdefault(variant, {"n": 0, "tokens": 0, "chars": 0,
                                                 "truncated": 0})
                s["n"] += 1
                s["tokens"] += len(gen_ids)
                s["chars"] += len(text)
                # U+FFFD = 一个 UTF-8 字符在 token 边界上被切断了。
                # byte 家族（1 token = 1 字节）在预算用完时几乎必然出现这一幕：
                # 这不是模型的问题，是**分词方式**的结果，而且只有它会出现。
                if text.endswith("\ufffd"):
                    s["truncated"] += 1
                L += [f"**{g}** #{i + 1} — prompt ({len(p)} 字) → "
                      f"prompt {len(ids)} token，生成 {len(gen_ids)} token / "
                      f"**{len(text)} 字**", "",
                      f"> {_display(p)}", "",
                      f"`{_display(text)}`", ""]

    if summary:
        L += ["### 汇总：等 token 预算下各变体写出多少字", "",
              "| Variant | 样本数 | token 总数 | 字总数 | 字/token | 以截断字符收尾的条数 |",
              "|---|---:|---:|---:|---:|---:|"]
        for v in sorted(summary):
            s = summary[v]
            L.append(f"| `{v}` | {s['n']} | {s['tokens']} | {s['chars']} | "
                     f"{s['chars'] / s['tokens']:.2f} | {s['truncated']}/{s['n']} |")
        L += ["", "> 每个变体的生成 token 数**相同**（等算力协议），写出的**字数**不同 ——",
              "> 这就是粒度差异本身。最后一行「以截断字符收尾」只可能出现在 byte 家族：",
              "> 1 token = 1 字节，预算用完时正好切在一个 UTF-8 字符中间。", ""]
    return "\n".join(L)


def _granularity(row: dict) -> float:
    pb = row.get("probe_bpb") or {}
    vals = [g["n_bytes"] / g["n_tokens"] for g in pb.values() if g.get("n_tokens")]
    return sum(vals) / len(vals) if vals else float("nan")


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="定性对照：同一批文本上的生成")
    p.add_argument("--results", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    text = generate_table(pathlib.Path(args.results), pathlib.Path(args.corpus),
                          max_new_tokens=args.max_new_tokens,
                          temperature=args.temperature, top_k=args.top_k,
                          seed=args.seed, device=args.device)
    print(text)
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"\n已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
