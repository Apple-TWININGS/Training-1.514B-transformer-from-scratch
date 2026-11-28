import pathlib, re, collections
t=pathlib.Path(".cache/play/陈深的家.html").read_text(encoding="utf-8",errors="ignore")
pairs=re.findall(r"name:'([^']{1,20})'[^{}]{0,200}?desc:'([^']{1,160})'", t)
seen=set(); rows=[]
for n,d in pairs:
    if n in seen: continue
    seen.add(n); rows.append((n,d))
print("unique items:", len(rows))
# 主题筛选
themes={"金融/基金":["基金","股票","K线","净值","策略","交易","奖杯","金牛","模拟盘","钱"],
 "CTO/职场":["工牌","会议","架构","万卡","集群","办公室","团队","代码","白板"],
 "生活/普通人":["吉他","木工","竹篮","书法","火锅","猫","茶","菜市场","烧烤","海边"],
 "旅行":["明信片","电话亭","极光","机票","护照","沙滩","雪","冰岛","京都","摩洛哥"],
 "结婚":["婚纱","戒指","捧花","婚礼","请柬","喜糖","照片","抱枕"]}
import sys
for th,kws in themes.items():
    print("\n##",th)
    n=0
    for name,desc in rows:
        if any(k in name+desc for k in kws):
            print("  -",name,"|",desc[:90]); n+=1
            if n>=8: break
