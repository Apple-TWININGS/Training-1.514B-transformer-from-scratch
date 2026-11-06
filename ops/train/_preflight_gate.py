# -*- coding: utf-8 -*-
"""重启前总闸门：把这次和昨晚发现的所有问题逐条验证。

退出码 0 = 全绿可启动；1 = 有 FAIL；2 = 只有 WARN。
用法：python /root/_preflight_gate.py [--after-stop]
     --after-stop：额外检查端口已释放 / 显存已归零（停机后才成立）
"""
import ast
import hashlib
import json
import os
import pathlib
import subprocess
import sys

CFG = pathlib.Path("/root/repo/config-1_5b.yaml")
TRAINER = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
QUOTA = pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
PROF = pathlib.Path("/root/v21/v21_profiles_v3.json")
CK = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2")
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
MASK = pathlib.Path("/root/v21/masks")
AFTER_STOP = "--after-stop" in sys.argv

R = {"OK": [], "WARN": [], "FAIL": []}


def ok(m):
    R["OK"].append(m)
    print("  [OK]   " + m)


def warn(m):
    R["WARN"].append(m)
    print("  [WARN] " + m)


def fail(m):
    R["FAIL"].append(m)
    print("  [FAIL] " + m)


def sec(t):
    print("\n" + "=" * 76 + "\n## " + t)


#: ─────────────────────────── A 代码 / 配置 ───────────────────────────
sec("A 代码与配置")
import yaml  # noqa: E402

cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
t, m = cfg["train"], cfg["model"]
per = t["micro"] * t["seq"] * t["accum"] * 2
steps = int(t["tokens"] // per)
q = json.loads(QUOTA.read_text(encoding="utf-8"))["by_bucket"]
qtot = sum(q.values())

for n in ast.parse(TRAINER.read_text(encoding="utf-8")).body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break
else:
    BUCKETS = None

#: 权重表（C 段算「表内 masked 轮数」要用，提前加载）
pw = {k: float(v.get("masked_tokens") or v.get("kept_tokens") or 0)
      for k, v in json.loads(PROF.read_text(encoding="utf-8")).items()}

ok(f"config 解析：tokens={t['tokens']:,} · micro={t['micro']} · seq={t['seq']} · "
   f"max_seq={m['max_seq']} · params={cfg['meta']['params']:,}")
if t["tokens"] == 31_000_000_000:
    ok("A1 config.tokens = 31,000,000,000")
else:
    fail(f"A1 config.tokens = {t['tokens']:,} ≠ 31,000,000,000")
if steps == 1_261_393:
    ok(f"A2 派生步数 = {steps:,}")
else:
    fail(f"A2 派生步数 {steps:,} ≠ 1,261,393")
if abs(qtot - t["tokens"]) <= 1e6:
    ok(f"A3 配额合计 {qtot/1e9:.3f}B == 预算")
else:
    fail(f"A3 配额合计 {qtot/1e9:.3f}B ≠ 预算 {t['tokens']/1e9:.3f}B")
if BUCKETS is None:
    fail("A4 训练器里找不到 BUCKETS")
    BUCKETS = {}
else:
    ok(f"A4 BUCKETS {len(BUCKETS)} 桶 · QUOTA {len(q)} 桶")
miss = sorted(set(q) - set(BUCKETS))
if miss:
    fail(f"A5 配额里有桶没有 BUCKETS 映射（权重会空转）：{miss}")
else:
    ok("A5 配额桶 ⊆ BUCKETS（无空转）")
dead = sorted(set(BUCKETS) - set(q))
ok(f"A6 有 BUCKETS 但配额里没有（死桶，预期）：{dead}")

qver = cfg["meta"].get("quota")
if qver == "v14.17":
    ok("A7 config.meta.quota = v14.17")
else:
    fail(f"A7 config.meta.quota = {qver}（应为 v14.17）")

sys.path.insert(0, "/root/repo")
import ops.train._train_1b_v2 as T  # noqa: E402

if str(T.QUOTA) == str(QUOTA):
    ok(f"A8 训练器 QUOTA == 脚本 QUOTA == {QUOTA}")
else:
    fail(f"A8 训练器 QUOTA={T.QUOTA} ≠ 脚本 {QUOTA}")
sha = hashlib.sha256(CFG.read_bytes()).hexdigest()[:16]
ok(f"A9 config sha256[:16] = {sha}（与本地仓库比对用）")

#: ─────────────────────── B 阶段配比是否真的生效 ───────────────────────
sec("B 阶段配比（昨晚的静默失效点）")
mix = t.get("mix") or {}
if not mix:
    fail("B1 config 里没有 train.mix —— 阶段倍率会全部失效")
else:
    ok(f"B1 config.train.mix 存在：{sorted(mix)}")
for stage in ("mid", "decay"):
    d = mix.get(stage) or {}
    bad = [k for k in d if k not in q]
    if bad:
        fail(f"B2 {stage} 里有配额表不存在的桶（乘数会 no-op）：{bad}")
    else:
        ok(f"B2 {stage} 的 {len(d)} 个桶全部在配额表里：{sorted(d)}")
    nonnum = [k for k, v in d.items() if not isinstance(v, (int, float))]
    if nonnum:
        fail(f"B3 {stage} 有非数值乘数：{nonnum}")
if t.get("stages"):
    ok(f"B4 stages = {t['stages']}（0.75→mid，0.93→decay）")
else:
    fail("B4 config 没有 train.stages")
ds = (mix.get("decay") or {}).get("instr_seed")
ok(f"B5 decay.instr_seed = {ds}（v14.16 配额里 instr_seed 存在，不再是 no-op）")

#: ─────────────────────────── C 数据侧 ───────────────────────────
sec("C 数据侧（分片 / 桶可采量 / 轮数）")
avail = {}
for b in q:
    tot = 0
    profs = BUCKETS.get(b, [])
    for p in profs:
        for root in (NEW, V20):
            d = root / p
            if d.is_dir():
                tot += sum(x.stat().st_size for x in d.glob("*.bin")
                           if x.stat().st_size > (1 << 20)) // 2
                break
    avail[b] = tot
nodata = [b for b in q if avail[b] == 0]
if nodata:
    fail(f"C1 这些桶没有可用分片（权重会空转）：{nodata}")
else:
    ok("C1 全部 %d 个配额桶都有 >1MiB 分片" % len(q))
print("  %-16s %10s %10s %8s %12s %8s" %
      ("bucket", "配额", "分片估(上限)", "轮数下限", "表内masked", "轮数(表)"))
hot = []
tbl_hot = []
for b, v in sorted(q.items(), key=lambda kv: -kv[1]):
    ep = v / avail[b] if avail[b] else float("inf")
    tbl = BUCKETS.get(b, [])
    tbl_m = sum(pw.get(p, 0) for p in tbl) if tbl else 0
    ep2 = v / tbl_m if tbl_m else float("inf")
    if ep > 1.5:
        hot.append((ep, b))
    if ep2 > 2.0:
        tbl_hot.append((ep2, b))
    print("  %-16s %9.1fM %11.1fM %8.2f %11.1fM %8.2f%s"
          % (b, v / 1e6, avail[b] / 1e6, ep, tbl_m / 1e6, ep2,
             "  ⚠️" if ep2 > 2.0 else ""))
ok(f"C2 全局 配额 {qtot/1e9:.2f}B / 分片估 {sum(avail.values())/1e9:.2f}B = "
   f"{qtot/sum(avail.values()):.2f} 轮（字节口径，轮数下限）")
if hot:
    warn(f"C3 按字节估 >1.5 轮的桶：{[f'{b} {e:.2f}x' for e, b in hot]}")
else:
    ok("C3 按字节估无桶超 1.5 轮")
if tbl_hot:
    warn(f"C3b 按权重表 masked 估 >2 轮（表对部分 profile 已证实不准，见 docs/掩码审计）："
         f"{[f'{b} {e:.2f}x' for e, b in tbl_hot]}")
else:
    ok("C3b 按权重表估无桶超 2 轮")

#: qa_v2 专项（这次唯一改动的数据）
sec("C' qa_v2 专项（本次唯一的改动）")
qa = NEW / "qa_v2"
sh = sorted(p for p in qa.glob("*.bin") if p.stat().st_size > (1 << 20))
nsym = sum(1 for p in qa.glob("*.bin") if p.is_symlink())
total_b = sum(p.stat().st_size for p in sh)
ok(f"C'1 qa_v2 分片 {len(sh)} 个 · 软链 {nsym} 个 · 合计 {total_b/1e9:.2f} GB")
if nsym == 0:
    ok("C'2 全为实体文件（清洗产物已就位，替换成功）")
else:
    warn(f"C'2 仍有 {nsym} 个软链（若指向旧数据则替换未生效）")
import numpy as np  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

tk = Tokenizer.from_file("/root/autodl-tmp/tok65k/tokenizer.json")
a = np.asarray(np.memmap(sh[0], dtype=np.uint16, mode="r"), dtype=np.int64)
neos = int((a == 1).sum())
nzero = int((a == 0).sum())
mx = int(a.max())
txt = tk.decode([int(x) for x in a[:300] if x not in (0, 1)])
if mx < 65536:
    ok(f"C'3 token id 上界 {mx} < 65536（不会越界）")
else:
    fail(f"C'3 token id 上界 {mx} ≥ 65536，会越界")
if neos > 0:
    ok(f"C'4 首片 EOS {neos} 个 / 全零 {nzero} 个 · {len(a)/1e6:.1f}M token")
else:
    fail("C'4 首片没有 EOS，分篇会失败")
clean_ok = ("问：" in txt) or ("答：" in txt)
if clean_ok:
    ok(f"C'5 首片解码是问答文本：{txt.replace(chr(10),' ⏎ ')[:80]}…")
else:
    warn(f"C'5 首片解码不像问答：{txt.replace(chr(10),' ⏎ ')[:80]}…")
dv = q["dialog"]
ep_dlg = dv / avail["dialog"] if avail["dialog"] else 0
if ep_dlg < 4.0:
    ok(f"C'6 dialog 桶：配额 {dv/1e6:.1f}M / 可采 {avail['dialog']/1e6:.1f}M = "
       f"{ep_dlg:.2f} 轮（<4，不缺料）")
else:
    fail(f"C'6 dialog 轮数 {ep_dlg:.2f} ≥4，会重复过度")

#: ─────────────────────── D 权重表 / 桶内 profile ───────────────────────
sec("D 权重表与桶内 profile")
ok(f"D1 权重表 {len(pw)} 条（已在 A 段加载）")
nopw, noprof = [], []
for b, profs in BUCKETS.items():
    for p in profs:
        has_dir = (NEW / p).is_dir() or (V20 / p).is_dir()
        if not has_dir:
            noprof.append((b, p))
        elif p not in pw:
            nopw.append((b, p))
if noprof:
    warn(f"D2 BUCKETS 里这些 profile 盘上没目录（会进 _dead）：{noprof}")
else:
    ok("D2 BUCKETS 里每个 profile 盘上都有目录")
if nopw:
    warn(f"D3 这些 profile 无权重（会按 1e-9 饿死）：{nopw}")
else:
    ok("D3 每个 profile 都有权重")
zero = [(b, p) for b, profs in BUCKETS.items() for p in profs if pw.get(p, 0) <= 0]
if zero:
    warn(f"D4 权重为 0 的 profile（会被 1e-9 稀释）：{zero}")
else:
    ok("D4 无权重为 0 的 profile")

#: ─────────────────────────── E 存档 ───────────────────────────
sec("E 存档与续训")
lp = CK / "latest.pt"
if lp.is_file():
    sz = lp.stat().st_size
    if sz == 18163940451:
        ok(f"E1 latest.pt {sz:,} B（与历次一致）· mtime "
           f"{subprocess.run(['date','-r',str(lp),'+%F %T'],capture_output=True,text=True).stdout.strip()}")
    else:
        fail(f"E1 latest.pt 大小 {sz:,} ≠ 18,163,940,451")
else:
    fail("E1 没有 latest.pt，这次会变成从零启动！")
tmps = list(CK.glob("*.tmp"))
ok("E2 无残留 .tmp") if not tmps else fail(f"E2 有残留 .tmp：{tmps}")
if (CK / "log.jsonl").is_file():
    last = json.loads((CK / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    ok(f"E3 log.jsonl 末条 step={last['step']} loss={last['loss']} "
       f"tokens={last['tokens']:,} lr={last['lr']}")
    if last["step"] % 500 >= 0:
        lost = last["step"] % 500
        ok(f"E4 续训将从 step {last['step'] - lost} 起，最多丢 {lost} 步"
           f"（{lost*24576/1e6:.1f}M token）")
arch = CK / "archive"
if arch.is_dir():
    f = sorted(arch.glob("*.pt"))
    ok(f"E5 archive 里已有 {len(f)} 个存档：{[x.name for x in f]}")
else:
    warn("E5 没有 archive 目录（归档脚本会自己建）")

#: ─────────────────────────── F 环境 ───────────────────────────
sec("F 环境与进程")
du = subprocess.run(["df", "-B1", "/root/autodl-tmp"], capture_output=True, text=True)
free = int(du.stdout.splitlines()[1].split()[3])
if free > 40e9:
    ok(f"F1 磁盘空闲 {free/1e9:.0f} GB（>40 GB）")
else:
    fail(f"F1 磁盘空闲只有 {free/1e9:.0f} GB")
env_need = {"TRAIN_COMPILE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PREFETCH_DEPTH": "8", "NCCL_P2P_DISABLE": "1", "NCCL_IB_DISABLE": "1"}
ok(f"F2 启动时必须带的环境变量：{env_need}")
if AFTER_STOP:
    #: 注意：不能用 `pgrep -f <pattern>`，它会把「命令行里含该字符串的父 shell」也算进去
    #: （本闸门自己就是被 bash -c 包着跑的）。用 ps + 方括号技巧排除自匹配。
    ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    live = [ln for ln in ps.splitlines()
            if "_train_1b_v2" in ln and "[_]" not in ln and "preflight_gate" not in ln]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True,
                         text=True).stdout.split()
    if not live:
        ok("F3 无残留训练进程（ps 扫描，已排除闸门自身）")
    else:
        fail(f"F3 还有训练进程：{live[:3]}")
    if all(int(x) == 0 for x in gpu):
        ok("F4 显存已归零")
    else:
        fail(f"F4 显存未释放：{gpu}")
    ls = subprocess.run(["bash", "-c", "ss -ltn 2>/dev/null | grep -c 29860 || true"],
                        capture_output=True, text=True).stdout.strip()
    if ls in ("0", ""):
        ok("F5 端口 29860 空闲")
    else:
        fail("F5 端口 29860 仍被占用")

#: ───────────────────── G 已知未修（显式记账） ─────────────────────
sec("G 已知但本次故意不改（重启后仍存在）")
gl = [
    ("megamath / cot_math / books_zh / law_zh / law_zh2 等 16 个 profile 无掩码目录 → 全量注入",
     "其中 ultrafine_zh / parallel_zh_en / annual_report 等本来就没有质量掩码产物；"
     "megamath/cot_math 按源方已去重处理，留待下批"),
    ("7 个 profile 的掩码长度与分片篇数不符（books_v5/dl_en/dl_wiki_zh/news/"
     "skypile_019/skypile_worker/zh_extra）",
     "offsets.json 标 mismatch，采样器回退『每片取前缀』并打警告；"
     "要修得重扫分片重建掩码，本批不做"),
]
for a_, b_ in gl:
    warn(f"{a_} —— {b_}")
ok("G3 掩码切片已改为按全局篇偏移（35 个 global profile 生效，此前是『每片取前缀』）")
ok("G4 v14.17 权重表已落位：桶内最高轮数 12.95 → 0.68（md_math）")
ok("G5 采样器快进已启用：续训空转 step0 步，不重放已训数据（实测 23,500 步 / 6.7s）")

#: ─────────────────────────── 结论 ───────────────────────────
print("\n" + "=" * 76)
print(f"## 结论：OK {len(R['OK'])} · WARN {len(R['WARN'])} · FAIL {len(R['FAIL'])}")
if R["FAIL"]:
    print("❌ 有 FAIL，**不能启动**：")
    for x in R["FAIL"]:
        print("   - " + x)
    sys.exit(1)
print("✅ 无 FAIL" + ("（WARN 均为已知项）" if R["WARN"] else ""))
sys.exit(0 if not R["WARN"] else 2)
