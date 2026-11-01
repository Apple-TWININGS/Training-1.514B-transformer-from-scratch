# novel 题材普查 v2：关键词表扩到每个题材 15-25 个，阈值降到 3，并打印未归类原文核对
import json, pathlib, sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
T = pathlib.Path("/root/autodl-tmp")
C = T / "corpus-65k"
man = json.loads((C / "manifest.json").read_text(encoding="utf-8"))
from tokenizers import Tokenizer
tk = Tokenizer.from_file(man["tokenizer"])
EOS = int(man.get("eos", 1))

GENRE = {
    "玄幻/仙侠": ["修士", "修仙", "修炼", "灵根", "元婴", "金丹", "筑基", "渡劫", "仙尊", "宗门",
                  "丹药", "灵力", "法宝", "阵法", "神婴", "飞剑", "道侣", "魔宗", "掌门", "剑气",
                  "秘境", "天材地宝", "境界", "灵气", "老者"],
    "都市/现实": ["公司", "总裁", "集团", "写字楼", "外卖", "老板", "面试", "房租", "微信", "手机",
                  "医院", "警察", "记者", "明星", "直播", "网红", "股票", "加班", "同学", "出租屋"],
    "言情/婚恋": ["心动", "告白", "结婚", "离婚", "男友", "女友", "恋爱", "婚姻", "未婚妻", "初恋",
                  "求婚", "怀孕", "前男友", "前妻", "相亲", "吻", "眼泪", "心跳"],
    "科幻/未来": ["飞船", "星际", "银河", "机器人", "宇宙", "光年", "基因", "舰队", "殖民地", "舱门",
                  "星舰", "人工智能", "曲率", "虫洞", "联邦", "机甲", "空间站"],
    "历史/架空": ["皇帝", "陛下", "将军", "朝堂", "谋反", "圣旨", "贵妃", "太子", "藩王", "御史",
                  "宰相", "科举", "战马", "王朝", "娘娘", "殿下", "兵马"],
    "悬疑/推理": ["凶手", "尸体", "线索", "谋杀", "警官", "嫌疑", "解剖", "侦探", "血迹", "案发",
                  "指纹", "刑警", "审讯", "死亡时间", "现场", "犯罪"],
    "武侠/江湖": ["江湖", "剑法", "内力", "刀法", "武功", "门派", "轻功", "镖局", "侠客", "剑客",
                  "真气", "暗器", "客栈", "仇家", "武林"],
    "游戏/竞技": ["副本", "玩家", "公会", "装备", "打怪", "战队", "排位", "掉落", "服务器", "boss",
                  "技能", "等级", "属性面板", "游戏"],
    "军事/战争": ["部队", "战争", "士兵", "战术", "军官", "阵地", "炮火", "前线", "指挥部", "弹药",
                  "敌军", "冲锋", "战友", "战斗"],
}
MIN_HIT = 3


def read_ids(prof, n=8_000_000):
    d = C / prof
    out, got = [], 0
    for f in sorted(d.glob("train-*.bin")):
        arr = np.memmap(f, dtype=np.uint16, mode="r")
        take = min(n - got, len(arr))
        if take <= 0:
            break
        start = min(max(0, len(arr) - take), len(arr) // 2)
        out.append(np.asarray(arr[start:start + take]))
        got += take
    return np.concatenate(out) if out else np.array([], dtype=np.uint16)


ids = read_ids("novel")
bounds = np.flatnonzero(ids == EOS)
docs, prev = [], 0
for b in bounds:
    if b - prev >= 120:
        docs.append(ids[prev:b])
    prev = b + 1
    if len(docs) >= 3000:
        break

tally = {k: 0 for k in GENRE}
tally["未归类"] = 0
unknown_samples = []
for seg in docs:
    d = tk.decode(seg.astype(np.int64).tolist())
    scores = {g: sum(d.count(k) for k in kws) for g, kws in GENRE.items()}
    g = max(scores, key=lambda k: scores[k])
    if scores[g] >= MIN_HIT:
        tally[g] += 1
    else:
        tally["未归类"] += 1
        if len(unknown_samples) < 4:
            unknown_samples.append(d[:100].replace("\n", " "))

tot = len(docs) or 1
print(f"成篇段落 {len(docs)} 段（每段 ≥120 token，阈值 命中≥{MIN_HIT}）\n")
print(f"  {'题材':12}{'段数':>7}{'占比':>8}")
for g, c in sorted(tally.items(), key=lambda kv: -kv[1]):
    print(f"  {g:12}{c:7}{c/tot*100:7.1f}%")
print("\n未归类样例（确认分类器不是在瞎判）：")
for s in unknown_samples:
    print("  " + s)
