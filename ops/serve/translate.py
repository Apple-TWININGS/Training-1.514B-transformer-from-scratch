# -*- coding: utf-8 -*-
"""中→英/印尼 翻译（2026-11-18）

演示页需要「苹果的英语」「危险用印尼语怎么说」这类即时翻译。
策略：
  ① 先查内置小词典（常用词/厂区用语，直接命中，最快最准）
  ② 查不到再交给兜底模型（Qwen）翻译，提示词要求「只输出译文」
"""
from __future__ import annotations

import re

#: 中文 → (英语, 印尼语)
DICT: dict[str, tuple[str, str]] = {
    # 水果食物
    "苹果": ("apple", "apel"), "香蕉": ("banana", "pisang"), "橙子": ("orange", "jeruk"),
    "西瓜": ("watermelon", "semangka"), "米饭": ("rice", "nasi"), "面条": ("noodles", "mi"),
    "水": ("water", "air"), "茶": ("tea", "teh"), "咖啡": ("coffee", "kopi"),
    "鸡肉": ("chicken", "ayam"), "鱼": ("fish", "ikan"), "鸡蛋": ("egg", "telur"),
    # 寒暄
    "你好": ("hello", "halo"), "谢谢": ("thank you", "terima kasih"),
    "早上好": ("good morning", "selamat pagi"), "中午好": ("good noon", "selamat siang"),
    "晚上好": ("good evening", "selamat malam"), "再见": ("goodbye", "sampai jumpa"),
    "对不起": ("sorry", "maaf"), "不客气": ("you're welcome", "sama-sama"),
    "请": ("please", "tolong"), "好的": ("okay", "baik"),
    # 人/角色
    "工人": ("worker", "pekerja"), "员工": ("employee", "karyawan"),
    "经理": ("manager", "manajer"), "老板": ("boss", "atasan"),
    "工程师": ("engineer", "insinyur"), "安全员": ("safety officer", "petugas keselamatan"),
    "我": ("I", "saya"), "你": ("you", "kamu"), "我们": ("we", "kami"),
    # 场所设施
    "工厂": ("factory", "pabrik"), "办公室": ("office", "kantor"),
    "车间": ("workshop", "bengkel"), "仓库": ("warehouse", "gudang"),
    "食堂": ("canteen", "kantin"), "厕所": ("toilet", "toilet"),
    "医院": ("hospital", "rumah sakit"), "宿舍": ("dormitory", "asrama"),
    # 生产/工艺
    "镍": ("nickel", "nikel"), "镍铁": ("ferronickel", "feronikel"),
    "不锈钢": ("stainless steel", "baja tahan karat"), "红土镍矿": ("laterite nickel ore", "bijih nikel laterit"),
    "电炉": ("electric furnace", "tungku listrik"), "回转窑": ("rotary kiln", "tanur putar"),
    "熔炼": ("smelting", "peleburan"), "精炼": ("refining", "pemurnian"),
    "烧结": ("sintering", "sintering"), "干燥": ("drying", "pengeringan"),
    "生产": ("production", "produksi"), "产量": ("output", "hasil produksi"),
    "设备": ("equipment", "peralatan"), "检修": ("maintenance", "perawatan"),
    "故障": ("fault", "kerusakan"), "备件": ("spare parts", "suku cadang"),
    "温度": ("temperature", "suhu"), "压力": ("pressure", "tekanan"),
    "电流": ("current", "arus"), "电压": ("voltage", "tegangan"),
    # 安全环保
    "安全": ("safety", "keselamatan"), "危险": ("dangerous", "bahaya"),
    "事故": ("accident", "kecelakaan"), "受伤": ("injured", "cedera"),
    "头盔": ("helmet", "helm"), "手套": ("gloves", "sarung tangan"),
    "口罩": ("mask", "masker"), "护目镜": ("goggles", "kacamata pelindung"),
    "禁止入内": ("no entry", "dilarang masuk"), "小心": ("be careful", "hati-hati"),
    "消防": ("firefighting", "pemadam kebakaran"), "应急": ("emergency", "darurat"),
    "环保": ("environmental protection", "perlindungan lingkungan"),
    "污染": ("pollution", "pencemaran"), "排放": ("emission", "emisi"),
    # 管理/制度
    "合同": ("contract", "kontrak"), "制度": ("system / regulation", "sistem / peraturan"),
    "规定": ("rule", "peraturan"), "流程": ("process", "proses"),
    "审批": ("approval", "persetujuan"), "采购": ("procurement", "pengadaan"),
    "招标": ("tender", "tender"), "报价": ("quotation", "penawaran harga"),
    "付款": ("payment", "pembayaran"), "发票": ("invoice", "faktur"),
    "风险": ("risk", "risiko"), "合规": ("compliance", "kepatuhan"),
    "审计": ("audit", "audit"), "培训": ("training", "pelatihan"),
    "会议": ("meeting", "rapat"), "计划": ("plan", "rencana"),
    "报告": ("report", "laporan"), "数据": ("data", "data"),
    # 时间数量
    "今天": ("today", "hari ini"), "明天": ("tomorrow", "besok"),
    "昨天": ("yesterday", "kemarin"), "现在": ("now", "sekarang"),
    "小时": ("hour", "jam"), "分钟": ("minute", "menit"),
    "一": ("one", "satu"), "二": ("two", "dua"), "三": ("three", "tiga"),
    "四": ("four", "empat"), "五": ("five", "lima"), "十": ("ten", "sepuluh"),
}

CN_RE = re.compile(r"[\u4e00-\u9fff]")

#: 意图：X 的英语 / X 用印尼语怎么说 / 翻译成英语：X
#: 明确在“要清单/要说法”的，不当作翻译
LIST_HINTS = ("常用", "几句", "说法", "短语", "词汇表", "有哪些",
              "简单", "基础", "入门", "日常", "一些")

PATTERNS = [
    #: 苹果的英语 / 谢谢的印尼语
    re.compile(r"^(.{1,40}?)\s*的\s*(?:英语|英文|印尼语|印尼话|印尼文)[？?]?$"),
    #: 危险用印尼语怎么说 / 用英语怎么写
    re.compile(r"^(.{1,60}?)\s*(?:用|成)\s*(?:英语|英文|印尼语|印尼话)\s*(?:怎么说|怎么讲|怎么写|怎么拼|咋说)[？?]?$"),
    #: 翻译成英语：请戴好安全帽（动词必须完整出现，否则「翻译成」会被拆成「翻」+「译成」）
    re.compile(r"^(?:请|帮我)?\s*(?:把)?\s*(.{1,60}?)\s*(?:翻译成|翻译为)\s*(?:英语|英文|印尼语|印尼话)[：:，,]?\s*(.*)$"),
    #: 印尼语谢谢怎么说 / 英语苹果怎么说（语言在前）
    re.compile(r"^(?:印尼语|印尼话|英语|英文)\s*(.{1,40}?)\s*(?:怎么说|怎么讲|怎么写|怎么拼)[？?]?$"),
    #: 英语怎么说：请戴好安全帽
    re.compile(r"^(?:英语|英文|印尼语|印尼话)\s*(?:怎么说|怎样说|怎么写)[：:]\s*(.{1,60})$"),
]


def parse(q: str) -> tuple[str, str] | None:
    """返回 (待翻译文本, 目标语言 zh|en|id) 或 None。"""
    q = q.strip()
    #: 「简单的印尼语」「基础英语」是在要清单，不是在问某个词怎么翻
    if any(w in q for w in LIST_HINTS) and not any(
            v in q for v in ("怎么说", "怎么讲", "怎么写", "翻译成", "翻译为")):
        return None
    for pat in PATTERNS:
        m = pat.match(q)
        if not m:
            continue
        src = (m.group(1) or "").strip(" ：:，,。")
        target = "id" if ("印尼" in q) else "en"
        #: 「把这句话翻译成印尼语：注意安全」——冒号后面才是要翻的内容
        if len(m.groups()) >= 2:
            tail = (m.group(2) or "").strip(" ：:，,。")
            if tail and CN_RE.search(tail):
                src = tail
        src = clean_src(src)
        if src and CN_RE.search(src):
            return src, target
    return None


TAIL_NOISE = ("用", "怎么说", "怎么讲", "怎么拼", "怎么说呢", "呢", "吗", "呀", "啊", "的话")


def clean_src(s: str) -> str:
    """去掉「…用印尼语怎么说」里残留的尾巴。"""
    s = s.strip(" ：:，,。！!？?")
    changed = True
    while changed:
        changed = False
        for tail in TAIL_NOISE:
            if s.endswith(tail) and len(s) > len(tail):
                s = s[: -len(tail)].strip()
                changed = True
    return s


def lookup(word: str, lang: str) -> str:
    """查词典：**只做整词匹配**（避免「请」这种单字把整句抢走）。"""
    w = clean_src(word).strip(" 的了")
    item = DICT.get(w)
    if item:
        return item[0] if lang == "en" else item[1]
    return ""
