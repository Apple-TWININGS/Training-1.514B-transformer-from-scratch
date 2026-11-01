#!/bin/bash
# ============================================================================
#  无人值守：等语料补完 → 自动起重跑的那一对（B1 modern/Muon · B2 legacy/AdamW）
# ============================================================================
#  为什么必须**等语料补完**才起：两个臂必须看**同一份语料**。
#  `Shards` 在启动时读 manifest 并把每个 bin memmap 住，所以：
#    · 先起的臂看到当时的长度，后起的臂看到更长的 —— 两臂数据不同，对比就废了；
#    · "冻结语料"做不到：bin 是**尾部追加**的，硬链接/软链接都跟着一起长，
#      真复制一份要 24GB，而盘上只有 21GB。
#  ⇒ 唯一干净的做法就是等，然后两个一起起。
#
#  与 A1/A2 相比**只改四项**（其余原样，这样"改配方有没有用"才说得清）：
#    1. --seq 1024 → 2048，并在 80% 处拉到 4096
#       ⚠️ `--max-seq` 只能是 4096：legacy 腿的位置编码是 `nn.Embedding(max_seq, d)`，
#          给 32768 会让它凭空多 42M 参数，两臂就不是同参数档了
#    2. --curriculum 三段（底座 → 加对话 → 加代码与题解）
#    3. --tokens 5e9 → 10e9
#    4. --eval-batches 4 → 0（跑满验证集；旧默认只抽 0.2%，val_mean 抖 ±0.2 nat）
#
#  课程表**启动时按 manifest 现算**，不写死：`set_mix` 遇到不存在的 profile 会直接
#  SystemExit（那是防拼写错的闸），而无人值守时"某个源没补上"会让整夜白跑。
# ============================================================================
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python
R=$T/Training-a-transformer-from-scratch

say() { echo "[$(date +%H:%M:%S)] $*"; }

#: `--dry-run`：只把课程表和"每路看几遍"打出来，**不起训练、也不等语料**。
#: 为什么要这个开关：检查脚本原先**自己抄了一份权重表**来算，于是"检查通过"而启动器里
#: 是另一套权重 —— 同一个规则写在两处，改一处等于没改（今晚已经在 `min_chars` 上
#: 栽过一模一样的跟头）。现在检查直接跑这个开关，读的就是启动器里那一份。
DRY="${1:-}"
if [ "$DRY" = "--dry-run" ]; then
  say "dry-run：只看课表与投影，不起训练"
else
  say "等补语料跑完（第四轮 + classic 重跑）"
  while pgrep -f "_wave_jobs_4|_wave_jobs_classic|_supplement_wave[.]sh" >/dev/null; do sleep 60; done
  sleep 20
  say "补语料结束 · 磁盘 $(df -h $T | tail -1 | awk '{print $4}') 可用"
fi

#: ---- 按 manifest 现算课程表：只有存量 >50M 的源才进课表 ----
#:
#: ⚠️⚠️ 2026-10-16 修掉一个**会毁掉整夜**的 bug：第一版写的是
#:     `dict(zh=4, en=2, **have("wiki-zh", "wiki2", ...))`，
#:     而 `have()` 返回的是 `{名字: token 数}` —— 于是配比变成了
#:     `wiki-zh:151559633, wiki2:126177209, ...`（**几亿对 4**）。
#:     `set_mix` 只做归一化，不会拦这种"权重写成了别的量纲"的值 ⇒
#:     采样会被 token 数最大的那个 profile 吃掉（novel 7 亿 vs zh 4 ⇒ 几乎全采 novel），
#:     而 loss 曲线**看起来只是"学得慢"**，一晚上就这么过去了。
#:     是 `_preflight_b12.sh` 把生成的课表打出来、人眼一看单位不对才发现的。
#:     ⇒ 现在权重**手写**（每路想要多少份额），`pick()` 只负责"这个源在不在、够不够大"。
#:     ⚠️ 另外注意这里的 `CUR=$( ... )` —— 上一版我把开头这半句连同旧代码一起替换掉了，
#:        只剩结尾的 `)`，于是 `bash -n` 报 `syntax error near unexpected token ')'`。
#:        命令替换的开头和结尾必须成对改。
CUR=$($PY - <<'PY'
import json, pathlib
tok = {k: v["train_tokens"] for k, v in
       json.loads(pathlib.Path("/root/autodl-tmp/corpus-65k/manifest.json").read_text(encoding="utf-8"))["profiles"].items()}

#: 三段的意图：先把"干净的底座"喂进去，再教"会说话"，最后加"代码与推理"。
#: 权重是**份额**（不是 token 数），数值本身只表示相对比例。
STAGES = [
    (0.0,  {"zh": 34, "en": 20, "news": 6, "novel": 5, "wiki-zh": 3, "wiki2": 3,
            "med": 1, "code": 2}),
    (0.4,  {"zh": 30, "en": 20, "novel": 7, "news": 4, "qa": 4, "dialogue": 4,
            "forum": 2, "med": 1, "med2": 2, "classic": 1, "code": 4, "wiki2": 2}),
    (0.75, {"zh": 28, "en": 24, "novel": 7, "qa": 3, "dialogue": 3, "forum": 1.5,
            "math2": 2, "ic2_lit": 3, "ic2_tech": 2, "code": 10, "med": 1}),
]

#: ---- code2 / qa2 必须真的进课表（2026-10-16 差点漏掉的一环）----
#: ⚠️ 同族"老二"的漏，本轮出现了**两次**，都是同一个形状：
#:    `_chain_redo_then_rerun.sh` 把补进来的料**追加成新 profile**（code2 / qa2），
#:    而上面这张课表里只写了老大（code / qa）。后果一模一样：
#:    这份料被**完整地做完、完整地写进 manifest、占满磁盘，然后一次都不被采样**——
#:    语料"补了"，loss 曲线看不出任何异常，正是本轮反复栽的「静默产出了错误的科学」。
#:    （qa2 是第二轮才发现的：加完 code2 的检查后，那句"在盘上但不参与训练"直接把
#:      qa2(212M) 打了出来 —— 所以那条检查不是装饰，它当场抓到了一条。）
#:    改法：**对半分**，把老大的权重分一半给老二，总份额不变。
#:    这样 A1/A2 → B1/B2 的差别仍然只是"配方"，不会偷偷变成"配比也改了"。
#:    老二不在盘上（构建失败/被跳过）就原样保留老大的权重，不会把这一路砍半。
SIBLINGS = [
    ("code2", "code", 0.75),
    ("qa2", "qa", 0.40),
    ("qa2", "qa", 0.75),
]
for _new, _old, _at in SIBLINGS:
    if tok.get(_new, 0) > 50_000_000:
        for _f, _w in STAGES:
            if _f == _at and _old in _w:
                _w[_new] = _w.get(_new, 0.0) + _w[_old] / 2
                _w[_old] = _w[_old] / 2

#: ---- 在盘上却没进任何一段的源，**必须打出来** ----
#: 为什么要有这条：上面 code2/qa2 那个漏，本质是"manifest 里有的东西课表里没有"，
#: 而原来的输出只报"课表里想要但盘上没有"（pick 的 dropped）——**方向反的那一半没人管**。
#: 只报不拦：有些源是**故意**留着不训的（库存，等下一轮），打印出来让人一眼能核对。
_USED = {k for _f, _w in STAGES for k in _w}
_unused = {k: v for k, v in tok.items() if k not in _USED and v > 50_000_000}
if _unused:
    import sys as _s
    print("[course] 在盘上但**本次不参与训练**的源："
          + ", ".join(f"{k}({v/1e6:.0f}M)" for k, v in
                      sorted(_unused.items(), key=lambda kv: -kv[1])), file=_s.stderr)


def pick(w: dict) -> dict:
    """只保留**确实在盘上而且够大**的源；zh/en 一定在，直接留。

    为什么要有这一步：`set_mix` 遇到不存在的 profile 会 SystemExit（那是防拼写错的闸），
    而无人值守时"某个源没补上"就会让整夜白跑。这里先筛掉，并把筛掉的打出来。
    """
    out, dropped = {}, []
    for k, v in w.items():
        if k in ("zh", "en") or tok.get(k, 0) > 50_000_000:
            out[k] = v
        else:
            dropped.append(f"{k}({tok.get(k,0)/1e6:.0f}M)")
    if dropped:
        import sys as _s
        print(f"[course] 丢开没到位的源：{', '.join(dropped)}", file=_s.stderr)
    return out


print(";".join(f"{f}|{','.join(f'{k}:{v}' for k, v in pick(d).items())}" for f, d in STAGES))
PY
)
say "课程表（按 manifest 现算）："
echo "$CUR" | tr ';' '\n' | sed 's/^/    /'

#: ---- 投影：每路会被看几遍 ----
$PY - "$CUR" <<'PY'
import json, pathlib, sys
tok = {k: v["train_tokens"] for k, v in
       json.loads(pathlib.Path("/root/autodl-tmp/corpus-65k/manifest.json").read_text(encoding="utf-8"))["profiles"].items()}
TOTAL = 10e9
stages = []
for part in sys.argv[1].split(";"):
    f, _, spec = part.partition("|")
    w = {}
    for kv in spec.split(","):
        k, v = kv.split(":")
        w[k.strip()] = float(v)
    stages.append((float(f), w))
print(f"  语料合计 {sum(tok.values())/1e9:.3f}B · 训练预算 {TOTAL/1e9:.1f}B")
ep = dict.fromkeys(tok, 0.0)
for i, (f, w) in enumerate(stages):
    end = stages[i + 1][0] if i + 1 < len(stages) else 1.0
    budget, s = (end - f) * TOTAL, sum(w.values())
    for k, v in w.items():
        ep[k] += v / s * budget / max(tok.get(k, 1), 1)
#: ⚠️ 这里原来写的是 `print("  …就是"背下来"而不是"学会"：")` ——
#:    双引号里嵌双引号 ⇒ Python SyntaxError ⇒ **整段投影从来没跑过**，
#:    而它恰恰是"每路被看几遍必须 ≤2~3 遍"这条规矩的唯一执行者。
#:    所以 DryRun 那次只看见课表、看不见遍数 —— 不是"没问题"，是"没检查"。
print("  每路被看几遍（投影）—— 超过 3 遍就是「背下来」而不是「学会」：")
for k, v in sorted(ep.items(), key=lambda kv: -kv[1]):
    if v <= 0:
        continue
    print(f"    {k:10s} {v:5.2f} 遍  (存量 {tok.get(k,0)/1e6:7.1f}M){'  ⚠️ 超 3 遍' if v > 3 else ''}")
PY

if [ "$DRY" = "--dry-run" ]; then
  say "dry-run 结束：以上课表与投影就是**真正要跑的那一份**（检查脚本不再自己抄一份）"
  exit 0
fi

#: ---- 没有 GPU 就不起训练（无卡开机）----
#: 为什么必须挡：用户会用**无卡开机**先把语料补完（便宜），那时 `torch.cuda`
#: 不可用，脚本一头撞进去只会留一堆 Traceback —— 而真正想表达的信息是
#: "语料已经就绪，等开卡"。所以这里显式退化成"只报状态"。
#: ⚠️ 判据是 **`nvidia-smi -L` 的输出里有没有 "GPU"**，不是它的退出码：
#:    无卡开机时这个命令可能**输出为空但退出码 0**，只看退出码会误判成"有卡"，
#:    然后一头撞进 CUDA 报错。这是今晚第五次"判据跑在错的信号上"，
#:    所以宁可多写一个 grep。
if ! nvidia-smi -L 2>/dev/null | grep -q "GPU"; then
  say "⚠️ 这台机器现在没有 GPU（无卡开机）⇒ 不起训练。"
  say "   语料与 code2 已经就绪；等开卡之后跑这一条即可："
  say "     cd $T && setsid nohup bash _launch_rerun.sh >> _rerun.log 2>&1 < /dev/null &"
  exit 0
fi

#: ---- 起两个臂 ----
cd "$R" || exit 1
{
  echo "# 重跑（B1/B2）· $(date -Iseconds)"
  echo "# 与 A1/A2 的差别：seq 1024→2048(80% 处→4096) · 三段课程 · 5e9→10e9 · eval 跑满验证集"
  echo "# 课程表：$CUR"
} > "$T/_rerun_cmd.txt"
for spec in "B1 modern muon 0" "B2 legacy adamw 1"; do
  set -- $spec
  tag=$1; arch=$2; opt=$3; gpu=$4
  cat >> "$T/_rerun_cmd.txt" <<EOF
CUDA_VISIBLE_DEVICES=$gpu $PY -u -m research.pretrain500 --arch $arch --opt $opt --tag $tag \\
  --curriculum '$CUR' --data $T/corpus-65k --out-dir $T/pretrain500 --tokens 10e9 \\
  --batch 8 --grad-accum 4 --seq 2048 --max-seq 4096 --seq-schedule '0.0:2048;0.8:4096' \\
  --eval-batches 0 --eval-every 1000 --log-every 20 --ckpt-every 500
EOF
  say "起 $tag（$arch/$opt）在 GPU$gpu"
  CUDA_VISIBLE_DEVICES=$gpu setsid nohup $PY -u -m research.pretrain500 \
    --arch "$arch" --opt "$opt" --tag "$tag" --curriculum "$CUR" \
    --data "$T/corpus-65k" --out-dir "$T/pretrain500" --tokens 10e9 \
    --batch 8 --grad-accum 4 --seq 2048 --max-seq 4096 \
    --seq-schedule "0.0:2048;0.8:4096" --eval-batches 0 \
    --eval-every 1000 --log-every 20 --ckpt-every 500 \
    > "$T/_rerun_$tag.log" 2>&1 < /dev/null &
  sleep 40
done
say "两个臂都起了："
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for t in B1 B2; do
  echo "  --- $t 日志头 ---"
  head -c 500 "$T/_rerun_$t.log" 2>/dev/null
  echo
done
