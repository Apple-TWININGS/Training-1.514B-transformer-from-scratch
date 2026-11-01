#!/bin/bash
# ============================================================================
#  起任务前的统一预检闸（用户 2026-10-17：「下次跑任务前面多检查一下」）
# ============================================================================
#  ## 为什么要有这个：今天那 6 次翻车是**同一类错**
#    ① 相对路径 vs 绝对路径：`_xl_arm_share.sh` 在 /root/autodl-tmp 而不在 repo ⇒ 秒退
#    ② 判据写错：把"没有 ab336 进程"当成"ab336 跑完了" ⇒ 在它还没起时就去起下一棒
#    ③ 漏 `cd $R` ⇒ `-m research.pretrain500` ModuleNotFoundError ⇒ 秒退
#    ④ 读错日志：tail 的是**上一轮同名的日志** ⇒ 看到 2026-10-16 的内容还以为跑了
#    ⑤ 测试配置踩坑：`--eval-batches 0` 是"跑满验证集"，CPU 上 2000 秒 ⇒ 冒烟测被掐死
#    ⑥ `pgrep/pkill -f` 自匹配：脚本正文里的名字进了自己的 cmdline ⇒ 自己杀自己/自己满足条件
#  这六条**全部可以机器检查**，所以不靠"下次小心"，靠这道闸。
#
#  ## 用法
#      bash _preflight.sh generic   [--gpu 0] [--need-gb 45]
#      bash _preflight.sh pretrain  --tag A1c --data /root/autodl-tmp/corpus-65k \
#                                   --gpu 0 --need-gb 45 [--init <pt>] [--offset N] [--tokens X]
#      bash _preflight.sh script    --path /root/autodl-tmp/_ab336_launch.sh
#  任何一条 ✗ ⇒ 退出码非 0 ⇒ 调用方**不许起**。
set -u
T=/root/autodl-tmp
R=$T/Training-a-transformer-from-scratch
PY=/root/miniconda3-py311/bin/python
MODE=${1:-generic}; shift || true
FAIL=0
ok()   { echo "  ✓ $*"; }
bad()  { echo "  ✗ $*"; FAIL=$((FAIL + 1)); }
warn() { echo "  ⚠ $*"; }

GPU=0; NEED_GB=45; TAG=""; DATA=""; INIT=""; OFFSET=0; TOKENS=""; SCRIPT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU=$2; shift 2;;
    --need-gb) NEED_GB=$2; shift 2;;
    --tag) TAG=$2; shift 2;;
    --data) DATA=$2; shift 2;;
    --init) INIT=$2; shift 2;;
    --offset) OFFSET=$2; shift 2;;
    --tokens) TOKENS=$2; shift 2;;
    --path) SCRIPT=$2; shift 2;;
    *) shift;;
  esac
done

echo "=================================================================="
echo " 预检 mode=$MODE  $(date '+%m-%d %H:%M:%S')"
echo "=================================================================="

echo "[1] 工作目录必须是 repo 根（python -m research.* 靠它）"
if [ "$(pwd)" = "$R" ]; then ok "pwd = $R"; else bad "pwd = $(pwd)（不是 $R）⇒ 起训练会 ModuleNotFoundError"; fi
[ -f "$R/research/pretrain500.py" ] && ok "research/pretrain500.py 在" || bad "research/pretrain500.py 不在"

echo
echo "[2] 脚本路径（今天栽过：脚本不在那个目录）"
if [ "$MODE" = script ]; then
  if [ -f "$SCRIPT" ]; then ok "存在 $SCRIPT ($(stat -c %s "$SCRIPT") B)"; else bad "**不存在** $SCRIPT"; fi
  case "$SCRIPT" in /*) ok "是绝对路径";; *) bad "是相对路径 ⇒ 换个 cwd 就找不到";; esac
else
  for f in "$R/research/pretrain500.py"; do
    [ -f "$f" ] && ok "存在 $f" || bad "不存在 $f"
  done
fi

echo
echo "[3] 目标 GPU 必须真的空（今天栽过：挤卡 ⇒ 两条臂一起 OOM）"
if command -v nvidia-smi >/dev/null; then
  used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | awk -F, -v g="$GPU" '$1+0==g{print $2+0}')
  free_mib=$(( 80 * 1024 - ${used:-999999} ))
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null | wc -l)
  echo "    GPU$GPU 已用 ${used:-?} MiB · 全卡计算进程 $apps 个 · 需要 ≥ $((NEED_GB * 1024)) MiB"
  if [ "${used:-999999}" -lt 2048 ] && [ "$apps" = 0 ]; then
    ok "GPU$GPU 基本空着"
  else
    bad "GPU$GPU 已被占用（${used} MiB、$apps 个进程）⇒ 现在起会抢显存"
  fi
  [ "${free_mib}" -ge $((NEED_GB * 1024)) ] && ok "余量够（${free_mib} MiB ≥ $((NEED_GB * 1024))）" \
                                          || bad "余量不够（${free_mib} MiB < $((NEED_GB * 1024))）"
else
  bad "没有 nvidia-smi（无卡开机？）"
fi

if [ -n "$TAG" ]; then
  echo
  echo "[4] 同名任务不能已经在跑（防双起：两份写同一个 out-dir 会互相覆盖）"
  n=$(pgrep -f "pretrain500 .*--tag $TAG\b" | wc -l)
  [ "$n" = 0 ] && ok "没有 tag=$TAG 的进程" || bad "已经有 $n 个 tag=$TAG 的进程在跑"
  if [ -f "$T/pretrain500/$TAG.done.json" ]; then
    warn "已存在 $TAG.done.json（$(stat -c %y "$T/pretrain500/$TAG.done.json" | cut -c1-19)）—— 同名产物会被覆盖"
  fi
fi

if [ -n "$DATA" ]; then
  echo
  echo "[5] 数据根：存在 + Shards 能加载 + 训练量够"
  if [ -d "$DATA" ]; then ok "目录在 $DATA"; else bad "目录不在 $DATA"; fi
  DATA="$DATA" TOK="$TOKENS" "$PY" - <<'PY'
import os, pathlib, sys
sys.path.insert(0, "/root/autodl-tmp/Training-a-transformer-from-scratch")
from research.pretrain500 import Shards
d = os.environ["DATA"]
try:
    s = Shards(pathlib.Path(d))
    tr = {k: sum(len(a) for a in v) for k, v in s.profiles.items()}
    va = {k: len(v) for k, v in s.val.items()}
    print(f"    vocab={s.vocab} · 路={list(s.profiles)}")
    print(f"    train={ {k: f'{v/1e6:.0f}M' for k, v in tr.items()} }")
    print(f"    val  ={ {k: f'{v/1e6:.1f}M' for k, v in va.items()} }")
    tot = sum(tr.values())
    need = float(os.environ.get("TOK") or 0)
    print(f"    {'✓' if tot > need else '✗'} 存量 {tot/1e9:.2f}B "
          f"{'≥' if tot > need else '<'} 本次预算 {need/1e9:.2f}B")
    print(f"    {'✓' if va else '✗'} 有 val（没有 val 就没法比 val_mean）")
except Exception as e:
    print(f"    ✗ Shards 加载失败：{type(e).__name__}: {str(e)[:90]}")
    raise SystemExit(3)
PY
  rc=$?
  [ "$rc" = 0 ] && ok "数据检查通过" || bad "数据检查未通过（rc=$rc）"
fi

if [ -n "$INIT" ]; then
  echo
  echo "[6] --init 的血统（从哪份权重、第几步接）"
  if [ -f "$INIT" ]; then
    ok "init 文件在 $INIT ($(stat -c %s "$INIT") B)"
    INIT="$INIT" OFFSET="$OFFSET" "$PY" - <<'PY'
import os, pathlib, torch
p = pathlib.Path(os.environ["INIT"])
try:
    d = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    step = d.get("step")
    off = int(os.environ.get("OFFSET") or 0)
    print(f"    .pt: step={step} done={d.get('done')} val_mean={d.get('val_mean')}")
    print(f"    {'✓' if step is not None and abs(int(step) - off) <= 1000 else '✗'} "
          f"offset={off} 与 .pt 的 step={step} 对得上（差 {None if step is None else abs(int(step)-off)}）")
except Exception as e:
    print(f"    ✗ 读不出：{type(e).__name__}: {str(e)[:80]}")
PY
  else
    bad "**init 文件不存在** $INIT"
  fi
fi

echo
echo "[7] 盘：够不够写 checkpoint（按 2 份 × 1.3GB 估）"
free_gb=$(df -BG "$T" | tail -1 | awk '{print $4}' | tr -d 'G')
[ "$free_gb" -ge 4 ] && ok "剩余 ${free_gb}G ≥ 4G" || bad "剩余 ${free_gb}G < 4G（写 checkpoint 会中途失败）"

echo
echo "[8] 危险模式自查（今天栽过两次：pgrep/pkill 匹配到自己）"
if [ -n "$SCRIPT" ] && [ -f "$SCRIPT" ]; then
  dang=$(grep -nE '(pgrep|pkill) +-f +["'\'']?[^"'\'' ]*[A-Za-z_]\.(sh|py)' "$SCRIPT" 2>/dev/null | grep -v '\[' | head -5)
  if [ -z "$dang" ]; then
    ok "没发现「未加括号/未锚定」的 pgrep/pkill 模式"
  else
    warn "这几行可能自匹配（正文里出现真名字 ⇒ 把自己也匹配上）："
    echo "$dang" | sed 's/^/      /'
  fi
  if grep -qE '^\s*[^#]*\bcd\b' "$SCRIPT"; then ok "脚本里有 cd（起 python 前需要）"; else warn "脚本里没看到 cd —— 若它跑 python -m …，要确认 cwd"; fi
fi

echo
echo "=================================================================="
if [ "$FAIL" = 0 ]; then
  echo " ✅ 预检通过（0 个 ✗）⇒ 可以起"
  exit 0
fi
echo " ❌ 预检不通过：$FAIL 条 ✗ ⇒ **不许起**"
exit 1
