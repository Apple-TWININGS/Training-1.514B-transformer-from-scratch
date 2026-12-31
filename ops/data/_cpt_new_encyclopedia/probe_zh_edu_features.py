# -*- coding: utf-8 -*-
"""Sample 1500 docs from a chinese-fineweb-edu-v2 shard and compute candidate quality features."""
import sys, json, re, random, statistics, collections, time
import pyarrow.parquet as pq

p = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/new_src/zh_edu_v2/00000.parquet"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
rng = random.Random(20261221)
pf = pq.ParquetFile(p)
nrg = pf.metadata.num_row_groups
# sample row groups evenly then read them
idxs = sorted(rng.sample(range(nrg), min(nrg, max(20, N // 400))))
rows = []
for i in idxs:
    t = pf.read_row_group(i)
    recs = t.to_pylist()
    take = rng.sample(recs, min(len(recs), 60))
    rows.extend(take)
    if len(rows) >= N:
        break
rows = rows[:N]
print("sampled", len(rows), "from", len(idxs), "row groups")

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LAT_RE = re.compile(r"[A-Za-z]")
DIG_RE = re.compile(r"[0-9]")
KW_AD = re.compile(r"优惠|折扣|特价|低至|仅需|立即购买|抢购|秒杀|限时|免费领取|领取优惠|咨询热线|订购热线|客服热线|招商|加盟|代理|诚招|微商|加微信|加我微信|微信号|QQ号|二维码|扫一扫|扫码|长按识别|点击领取|点击查看|点击下载|下载APP|下载App|APP下载|应用下载|旗舰店|正品保证|假一赔十|包邮|欢迎来电|欢迎咨询|联系我们|竭诚欢迎|光临洽谈|我司|本公司|厂家直销|厂家供应|价格优惠|品质保证|赚钱|兼职|刷单|日赚|月入过万|导师带|回血|彩票|博彩|赌场|棋牌|娱乐城|澳门|六合彩|时时彩|百家乐|下注|投注|色情|约炮|成人视频|裸聊|淫秽|招嫖|办证|代考|代写|论文代写|刷量|粉丝|点赞|QQ群|微信群|免费下载|破解版|网盘|百度云|资源下载|在线观看|免费观看|全集在线")
KW_NAV = re.compile(r"首页|返回首页|当前位置|您的位置|您现在的位置|网站地图|关于我们|联系我们|版权声明|免责声明|广告服务|意见反馈|友情链接|上一篇|下一篇|相关阅读|相关推荐|热门推荐|猜你喜欢|延伸阅读|往期回顾|点击排行|推荐文章|更多精彩|阅读原文|查看原文|责任编辑|编辑：|原标题|本文来自|本文转自|转载自|转载于|文章来源|文章来源：|版权归|侵删|如有侵权|联系删除|发布者|浏览：|阅读量|分享到|字体：|打印|关闭窗口|登录|注册|退出登录|用户中心|会员中心|版权所有|All Rights Reserved|Copyright|ICP备|公网安备|未经授权|禁止转载|转载请注明|来源：|作者：|浏览次数|人气：|发布时间|更新时间|阅读：|点赞|收藏|评论区")
KW_SEO = re.compile(r"相关文章|相关推荐|热门文章|热门标签|关键词|标签：|为你推荐|推荐阅读|精彩推荐|最新发布|最新更新|排行榜|十大品牌|哪家好|哪个好|多少钱|价格是多少|报价|价格表|收费标准|官网价格|厂家批发|上门服务|正规机构|专业鉴定|快速办理|怎么办|如何治疗|好不好|有哪些品牌|图片大全|高清图片|视频大全|下载地址|手机版|官方版|免费下载安装|正版下载|软件下载|游戏下载|是什么|有什么区别|有哪些|方法有哪些|怎么治|如何治疗|在哪里|哪家")
MOJI = re.compile(r"\ufffd|锟斤拷|烫烫烫|屯屯屯|Ã[\x80-\xbfA-Za-z]|â€|ï»¿|锛|鐨|鈥|銆|璁|闂|瀹|寮|鍚|鎴|涓|銆傚|鐨勬|锛屾")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
BOILER = re.compile(r"（责任编辑|\(责任编辑|责任编辑：|来源：|来源:|作者：|作者:|原标题：|原标题:|本文来自|本文转自|本文来源|转载自|侵权|删除|联系我|投稿|邮箱：|QQ：|微信：|电话：|地址：|邮编：|传真：|Copyright|©|版权所有|免责声明|网站地图|关于我们|联系我们")
URL_RE = re.compile(r"https?://|www\.")
TEMPLATE = re.compile(r"满意请采纳|赶快收藏|关注我|干货|小编|小编提醒|小编推荐|小编为您|本文由|本站|本网|下面是小编为大家|一起来看看吧|希望对大家有所帮助|欢迎转发|转发收藏|点赞+关注|一键三连|如果有用请|码字不易")

def feats(t):
    L = len(t)
    cjk = len(CJK_RE.findall(t)); lat = len(LAT_RE.findall(t)); dig = len(DIG_RE.findall(t))
    nonspace = sum(1 for c in t if not c.isspace())
    f = {"len": L, "cjk": cjk, "lat": lat, "dig": dig,
         "cjk_ratio": cjk / max(cjk + lat, 1), "cjk_nonws": cjk / max(nonspace, 1),
         "digit_ratio": dig / max(nonspace, 1),
         "fffd": t.count("\ufffd"), "ctrl": len(CTRL.findall(t)), "moji": len(MOJI.findall(t)),
         "urls": len(URL_RE.findall(t)),
         "ad": len(KW_AD.findall(t)), "nav": len(KW_NAV.findall(t)), "seo": len(KW_SEO.findall(t)),
         "boiler": len(BOILER.findall(t)), "tmpl": len(TEMPLATE.findall(t)),
         "lines": 0, "nonempty": 0, "dup_line_ratio": 0.0, "short_line_ratio": 0.0,
         "sentence_end": 0.0, "char8_uniq": 0.0, "max_line": 0, "digits_only_lines": 0,
         }
    lines = [x.strip() for x in t.split("\n")]
    ne = [x for x in lines if x]
    f["lines"] = len(lines); f["nonempty"] = len(ne)
    f["max_line"] = max((len(x) for x in ne), default=0)
    if ne:
        f["short_line_ratio"] = sum(1 for x in ne if len(x) < 12) / len(ne)
        f["digits_only_lines"] = sum(1 for x in ne if re.fullmatch(r"[\d\.\-、（）()\s]+", x)) / len(ne)
    ll = [x for x in ne if len(x) >= 12]
    if len(ll) >= 4:
        f["dup_line_ratio"] = (len(ll) - len(set(ll))) / len(ll)
    if L:
        f["sentence_end"] = sum(1 for c in t if c in "。！？!?") / max(1, L / 100)
    s = re.sub(r"\s+", "", t)
    if len(s) >= 100:
        g = [s[i:i + 8] for i in range(0, len(s) - 7, 3)]
        f["char8_uniq"] = len(set(g)) / max(len(g), 1)
    return f

fs = [feats(r["text"] or "") for r in rows]
def q(a, p):
    a = sorted(a); return a[min(len(a) - 1, int(p * (len(a) - 1)))]
for k in ["len", "cjk", "cjk_ratio", "cjk_nonws", "digit_ratio", "ad", "nav", "seo", "boiler", "tmpl", "urls", "moji", "fffd", "ctrl", "dup_line_ratio", "short_line_ratio", "sentence_end", "char8_uniq", "digits_only_lines", "nonempty"]:
    a = [f[k] for f in fs]
    print(f"{k:16s} min={min(a):.3f} p10={q(a,.1):.3f} p50={q(a,.5):.3f} p90={q(a,.9):.3f} p99={q(a,.99):.3f} mean={sum(a)/len(a):.3f} max={max(a):.3f}")
for k in ["ad", "nav", "seo", "boiler", "tmpl", "moji", "urls"]:
    a = [f[k] for f in fs]
    print(f"{k}: >0 {(sum(1 for x in a if x>0))}/{len(a)}, >=2 {sum(1 for x in a if x>=2)}, >=3 {sum(1 for x in a if x>=3)}, >=5 {sum(1 for x in a if x>=5)}")
print("cjk_ratio<0.5:", sum(1 for f in fs if f["cjk_ratio"] < .5), "<0.3:", sum(1 for f in fs if f["cjk_ratio"] < .3))
print("len<300:", sum(1 for f in fs if f["len"] < 300), "len<500:", sum(1 for f in fs if f["len"] < 500))
print("char8_uniq<0.5:", sum(1 for f in fs if f["char8_uniq"] < .5), "<0.35:", sum(1 for f in fs if f["char8_uniq"] < .35))
print("dup_line_ratio>.2:", sum(1 for f in fs if f["dup_line_ratio"] > .2), ">.35:", sum(1 for f in fs if f["dup_line_ratio"] > .35))
print("digits_only_lines>.2:", sum(1 for f in fs if f["digits_only_lines"] > .2))
# source-level
bysrc = collections.defaultdict(list)
for r, f in zip(rows, fs):
    bysrc[r["source"]].append(f)
for s, ff in sorted(bysrc.items(), key=lambda kv: -len(kv[1])):
    print(f"{s:16s} n={len(ff):4d} len_mean={statistics.mean(x['len'] for x in ff):.0f} cjk_mean={statistics.mean(x['cjk_ratio'] for x in ff):.2f} ad>0={sum(1 for x in ff if x['ad']>0)} nav>0={sum(1 for x in ff if x['nav']>0)} seo>0={sum(1 for x in ff if x['seo']>0)} tmpl>0={sum(1 for x in ff if x['tmpl']>0)}")

# dump worst examples
print("\n=== high ad/nav/seo examples")
rows_sorted = sorted(zip(rows, fs), key=lambda rf: -(rf[1]["ad"] * 3 + rf[1]["nav"] + rf[1]["seo"] * 2 + rf[1]["boiler"] * 2 + rf[1]["tmpl"] * 3))
for r, f in rows_sorted[:12]:
    print(f"[score={r['score']:.3f} src={r['source']} len={f['len']} ad={f['ad']} nav={f['nav']} seo={f['seo']} boiler={f['boiler']} tmpl={f['tmpl']}] {r['text'][:260]!r}")
print("\n=== random 25 sample heads")
for r in rng.sample(rows, 25):
    print(f"[{r['source']} s={r['score']:.3f} n={len(r['text'])}] {r['text'][:170]!r}")
json.dump({"rows": [{"source": r["source"], "score": r["score"], "len": f["len"], "ad": f["ad"], "nav": f["nav"], "seo": f["seo"], "boiler": f["boiler"], "tmpl": f["tmpl"], "cjk_ratio": f["cjk_ratio"], "char8_uniq": f["char8_uniq"]} for r, f in zip(rows, fs)]}, open("/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/zhedu_sample_feats.json", "w"), ensure_ascii=False)
