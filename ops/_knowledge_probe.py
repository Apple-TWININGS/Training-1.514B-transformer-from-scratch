# 实测两件事：① novel 那 0.70B 到底是什么题材 ② 各 profile 的知识探针密度
import json, pathlib, sys, time
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
T = pathlib.Path("/root/autodl-tmp")
C = T / "corpus-65k"
man = json.loads((C / "manifest.json").read_text(encoding="utf-8"))

from tokenizers import Tokenizer
tk = Tokenizer.from_file(man["tokenizer"])
EOS = int(man.get("eos", 1))

N = 5_000_000  #: 每路取多少 token

def sample_text(prof, n=N):
    d = C / prof
    files = sorted(d.glob("train-*.bin"))
    if not files:
        return None
    parts = []
    got = 0
    for f in files:
        arr = np.memmap(f, dtype=np.uint16, mode="r")
        take = min(n - got, len(arr))
        if take <= 0:
            break
        start = min(max(0, len(arr) // 2), max(0, len(arr) - take))
        parts.append(np.asarray(arr[start:start + take]))
        got += take
    ids = np.concatenate(parts) if parts else np.array([], dtype=np.uint16)
    return tk.decode(ids.astype(np.int64).tolist())

# ---------------- ① novel 题材 ----------------
GENRE = {
    "玄幻/仙侠": ["修仙", "元婴", "筑基", "灵根", "境界", "大道", "仙尊", "宗门", "丹方", "神通"],
    "都市/现实": ["公司", "总裁", "都市", "集团", "股票", "婚", "总裁办", "小区", "写字楼", "外卖"],
    "言情/婚恋": ["她", "心动", "告白", "结婚", "离婚", "男友", "女友", "恋爱", "婚姻", "未婚妻"],
    "科幻/未来": ["飞船", "星际", "银河", "机器人", "宇宙", "光年", "基因", "曲率", "舰队", "殖民地"],
    "历史/架空": ["皇帝", "陛下", "将军", "朝代", "朝堂", "谋反", "圣旨", "贵妃", "太子", "大明"],
    "悬疑/推理": ["凶手", "尸体", "线索", "谋杀", "警官", "嫌疑", "解剖", "真相", "侦探", "现场"],
    "武侠/江湖": ["江湖", "剑法", "内力", "掌门", "刀法", "武功", "门派", "轻功", "镖局", "义气"],
    "游戏/竞技": ["副本", "玩家", "游戏", "技能", "公会", "boss", "装备", "等级", "升级", "打怪"],
    "军事/战争": ["部队", "战争", "士兵", "战术", "军官", "敌人", "阵地", "枪", "炮火", "前线"],
}
print("===== ① novel 这 0.70B 是什么题材（5M token 抽样，按段落 EOS 切开）=====")
txt = sample_text("novel")
if txt:
    docs = [d for d in txt.split("\u0001") if len(d) > 60]
    #: 65k 分词器的 EOS=1 解码出来是 \x01；分词器可能用 <|endoftext|> 形态，两种都试
    if len(docs) < 50:
        docs = [d for d in txt.split("\n") if len(d) > 200]
    print(f"  抽样字符 {len(txt)/1e6:.2f}M · 成篇段落 {len(docs)}")
    tally = {k: 0 for k in GENRE}
    tally["未归类"] = 0
    for d in docs:
        best, hit = None, 0
        for g, kws in GENRE.items():
            c = sum(d.count(k) for k in kws)
            if c > hit:
                hit, best = c, g
        if best and hit >= 3:
            tally[best] += 1
        else:
            tally["未归类"] += 1
    tot = len(docs) or 1
    for g, c in sorted(tally.items(), key=lambda kv: -kv[1]):
        print(f"    {g:10} {c:6} 段  {c/tot*100:5.1f}%")
else:
    print("  novel 分片读不到")

# ---------------- ② 知识探针密度 ----------------
PROBE = {
    "化学": ["元素周期表", "化学反应", "分子式", "电解质", "氧化物"],
    "物理": ["牛顿第二定律", "欧姆定律", "加速度", "电磁感应", "热力学"],
    "生物": ["光合作用", "细胞", "DNA", "遗传", "免疫"],
    "数学": ["勾股定理", "微积分", "导数", "概率论", "三角函数", "方程"],
    "天文地理": ["板块构造", "季风", "光年", "太阳系", "时区", "经度"],
    "文史典故": ["破釜沉舟", "卧薪尝胆", "胸有成竹", "画蛇添足", "一鸣惊人", "四大名著"],
    "法律": ["民法典", "刑法", "劳动合同", "诉讼", "知识产权"],
    "医学": ["高血压", "抗生素", "疫苗", "糖尿病", "手术"],
    "计算机": ["数据库", "编译器", "神经网络", "操作系统", "算法"],
    "现代常识": ["新能源汽车", "5G", "人工智能", "碳中和", "供应链"],
}
PROFS = ["zh", "novel", "news", "qa", "wiki2", "classic", "math2", "dialogue"]
print("\n===== ② 知识探针：每百万 token 命中次数（每路 5M token 抽样）=====")
texts = {}
for p in PROFS:
    t0 = time.time()
    t = sample_text(p)
    if t:
        texts[p] = t
        print(f"  [{p}] 取到 {len(t)/1e6:.2f}M 字 · {time.time()-t0:.0f}s", flush=True)

hdr = "  {:10}".format("维度") + "".join(f"{p:>9}" for p in texts)
print(hdr)
for dim, kws in PROBE.items():
    row = "  {:10}".format(dim)
    for p, t in texts.items():
        c = sum(t.count(k) for k in kws)
        row += f"{c/(len(t)/1e6):9.1f}"
    print(row)
print("  （数字 = 该维度所有关键词合计 / 百万字符；中文字符≈0.5775 token，粗算 ×1.73 得每 M token）")
