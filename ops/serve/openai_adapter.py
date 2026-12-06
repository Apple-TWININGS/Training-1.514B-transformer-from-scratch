# -*- coding: utf-8 -*-
"""OpenAI 兼容适配器：把 deepseek-web（或任何 OpenAI 客户端）接到本机模型页

背景：`C:\\鲸鱼\\deepseek-web` 是自带 server 的聊天前端，用 `DEEPSEEK_BASE_URL`
      指向 OpenAI 兼容接口（`/chat/completions`、`/models`）。我们的
      `ops/chat/webchat.py` 用的是自己的 NDJSON 流（`/chat/stream`）。
      与其改前端，不如加一层薄适配：OpenAI 进 → NDJSON 出。

映射：
  POST /v1/chat/completions  → 取最后一条 user 消息当题面，history 作为多轮
  GET  /v1/models            → 列出 webchat 里的臂
  GET  /health               → 适配器自检

用法：
  python ops/serve/openai_adapter.py --port 8768 --upstream http://127.0.0.1:8766
"""
from __future__ import annotations

import argparse
import http.client
import urllib.request
import json
import pathlib
import re
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "http://127.0.0.1:8766"
MAX_TOKENS = 360
REQ_TEMP = None          #: 请求级温度覆盖（None=用 DECODE_TEMP）
REQ_REP = None           #: 请求级重复惩罚覆盖
REQ_NR = None            #: 请求级 3-gram 硬禁覆盖
CONTRACT_API = ""        #: --contract-api http://127.0.0.1:8770/v1（021 上的 Qwen2-7B）
CONTRACT_HINTS = ("合同", "条款", "违约", "管辖", "甲方", "乙方", "协议", "法务", "审一下")
EXACT_MOOD = {
    "累": "累了就歇会儿。印尼这边天气热、节奏快，别硬撑；\n"
          "连着几天缓不过来就别当“累”看了——跟班长或主管说一声，能调就调。\n"
          "要不要我帮你把明天的事列个清单？",
    "好累": "累了就歇会儿，别硬撑。\n真要是连着几天都缓不过来，那可能不是累，是缺觉或压力堆太多了，跟主管说一声不丢人。",
    "困": "困就先眯十分钟，比硬扛效率高。\n长期困的话，看看是不是睡不够或者作息乱了。",
    "烦": "烦的时候先别做决定。\n想说就说，我听着；不想说就先把手里最急的一件处理掉，其他的放一放。",
    "烦死了": "烦就骂两句，不用憋着。\n骂完还想解决的话，说说卡在哪，我陪你捋。",
    "无聊": "无聊的话，可以问我点没用的——比如“为什么天是蓝的”“印尼有哪些城市”；\n或者让我给你讲个工艺上的冷知识。",
    "郁闷": "郁闷的时候不用硬装没事。\n要不先说说今天最让你堵的那件事？我听着。",
}

_CALC_NUM = r"\d[\d,]*(?:\.\d+)?"
_CALC_RE = re.compile(rf"({_CALC_NUM}(?:\s*[×xX*÷/+\-]\s*{_CALC_NUM}){{1,6}})")


def _calc_from_question(q: str):
    """从问题里抽一个算式并用 Python 算出来（安全：只允许数字与四则运算）。

    返回 '30 × 4000 ÷ 8 = 15000' 这样的字符串；抽不到或不安全则返回 None。
    """
    if not q or not re.search(r"多少|等于|计算|求|算一下|算算", q):
        return None
    s = (q.replace("×", "*").replace("x", "*").replace("X", "*")
          .replace("÷", "/").replace("，", ",").replace(" ", ""))
    s = s.replace("除以", "/").replace("乘以", "*").replace("加上", "+").replace("减去", "-")
    m = _CALC_RE.search(s)
    if not m:
        return None
    expr = m.group(1).replace(",", "")
    if not re.fullmatch(rf"[0-9.+\-*/()\s]{{3,80}}", expr):
        return None
    try:
        val = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 —— 已限定字符集
    except Exception:
        return None
    if not isinstance(val, (int, float)) or val != val or abs(val) > 1e15:
        return None
    pretty = expr.replace("*", " × ").replace("/", " ÷ ").replace("+", " + ").replace("-", " - ")
    shown = f"{val:.6g}"
    return f"{pretty} = {shown}"


NOVEL_STYLE = (
    "风格：冷幽默、荒诞、口语化，笑点靠事实落差，不解释、不说教、不列要点。两种体裁任选：\n"
    "A. 独白体——第一人称（如“我叫王大锤”），每段“我预期 A。结果 B。”，A 正经 B 荒诞，章回小标题，结尾自指反转；\n"
    "B. 对话体——双人短句对轰（每句≤20 字），靠荒诞升级链推进（显卡→打游戏→挖矿→AI→交税），\n"
    "   无语用“……”当台词；结尾可突然真诚，或用 #标签 收尾。\n"
    "共同要求：数字要具体到荒谬（一万亿、三十亿、年租1000、两包华子）；结尾必须反转或自我打脸。"
)
NOVEL_HINTS = ("王大锤", "万万没想到", "写个故事", "写一个故事", "写小说", "写段子", "编个故事", "荒诞")

EMOJI_ONLY_TEXT = ("ヽ(•‿•)ノ 收到你的颜文字了～\n\n"
                   "如果刚才是想跟我打招呼，那我也打个招呼：我在。有事说事，没事也可以聊两句。\n"
                   "（顺便一提：太复杂的颜文字我可能会认成乱码，直接打字我理解得更准。）")


def _emoji_only(q: str) -> bool:
    """几乎没有文字（汉字/字母/数字），基本是颜文字或表情。"""
    s = (q or "").strip()
    if not s:
        return False
    text_chars = sum(1 for ch in s if ("\u4e00" <= ch <= "\u9fff") or ch.isalnum())
    return text_chars / len(s) < 0.25


SELF_TEXT = ("是，我是 AI——具体说是 **Laniakea-1.5B**（1.51B，从零预训练）。"
             "我的知识一部分在参数里，一部分来自本地资料库，回答可以带出处。")
SELF_HINTS = ("你是ai", "你是 ai", "你是人工智能", "你是机器人", "你是模型", "你是程序",
              "你是不是ai", "你是什么模型", "你是哪家的", "谁开发的你", "你是真人")
DECODE_TEMP = 0.0       #: --temp：0 = 贪心（事实题稳定）；0.3-0.7 更活但易飘
DECODE_REP = 1.05       #: --rep：重复惩罚，1.0 关闭
DECODE_NO_REPEAT = 0    #: --no-repeat：3 = 硬禁 3-gram 复读（会截断清单，默认关）
EXPERIMENT_ARMS = ("M500L", "s16arm", "ms5", "armB")   #: 实验臂：直通模型，不套检索层
MODEL_FIRST = True      #: 先让自研模型答，答崩了才用 Qwen 兜底
FALLBACK_MODEL = ""      #: --fallback-model q2515 打开：知识库没命中时转本地 Qwen
FALLBACK_TOKENS = 140
SINGLE_TURN = True     #: 只用最后一条用户消息，不带上文（演示要"单句问话"）
BUFFER = False         #: 默认真流式；--buffer 才攒完再发
WIKI_ENTRIES: list[dict] = []   #: --wiki 打开：词条库（介绍一下 X → 结构化词条）
WIKI_HINTS = ("介绍一下", "介绍下", "什么是", "是什么", "是啥", "讲一讲", "说说")
GK_ENTRIES: list[dict] = []     #: --gk 打开：通用常识小词条（英伟达/Google/GPU/大模型…）
ROUTE = ""                 #: 本次请求命中的层（写进 _qa_log 便于统计）
MOCK_ANSWERS: list[dict] = []   #: 演示兜底（--mock 打开）：命中关键词直接回标准答案
RAG_INDEX = ""                  #: --rag 打开：制度库检索，把命中的条款拼进提示词
RAG_TOP = 3
LC_INDEX = ""            #: --lc 打开：LeetCode 题解索引（一个问题一块）
UPLOAD_INDEX = ""         #: 上传文件库索引（ops/rag/kb_upload_index.json.gz）
KB_INDEX = ""            #: --kb 打开：个人资料库（C:\my_projects\HTML）
KB_TOP = 3
CODE_HINT = ("题", "算法", "怎么写", "实现", "函数", "leetcode", "力扣", "复杂度", "解法")
CODE_MARK = ("class Solution", "```python", "```cpp", "def ", "#include")
RAG_EXTRACTIVE = False
#: 只有「像在问制度/规定」的问题才走引用式；寒暄、闲聊、能力边界一律交给模型或兜底
DOC_HINTS = ("制度", "规定", "流程", "审批", "条", "条款", "比例", "几个工作日", "多久",
             "标准", "要求是什么", "怎么规定", "办法", "职责", "权限")
NON_FACT = ("你好", "您好", "在吗", "谢谢", "再见", "你是谁", "你会", "能不能", "可以吗",
            "介绍一下你", "什么天气")


def _looks_factual(q: str) -> bool:
    if any(w in q for w in NON_FACT):
        return False
    return any(w in q for w in DOC_HINTS) or any(c.isdigit() for c in q)   #: 引用式：命中条款直接回原文（小模型改写容易改错）
DEFAULT_MODEL = "sft_v4_1p5b"
MODELS: list[str] = [DEFAULT_MODEL]


def _split(host_url: str) -> tuple[str, int]:
    u = urllib.parse.urlparse(host_url)
    return u.hostname or "127.0.0.1", u.port or 80


#: 这些是 HF 原生 chat 格式的对照臂：必须让模型页套它自己的 chat 模板，
#: 否则裸题面会被当成对话续写（实测 Qwen 会自己往下编当然，我很乐意帮助你…）
NATIVE_ARMS = {"q2515", "q1518", "q1505", "q2505i", "qwen08-acc", "qwen08-toolb",
               "qwen08-ali", "olmo1b", "hy05", "r1d15", "minicpm1b", "minicpm2b",
               "sft_soft_v5", "sft_v4_1p5b"}


def _ask_endpoint(prompt: str, model: str, n: int, no_repeat: int = -1, rep: float = -1.0) -> str:
    """走模型页的 /ask（与「单对话页」同一条推理路径，模板/解码一致）。"""
    host, port = _split(UPSTREAM)
    body = json.dumps({"prompt": prompt, "model": model, "n": n,
                       "temp": DECODE_TEMP,
                       "rep": (DECODE_REP if rep < 0 else rep),
                       "no_repeat": (DECODE_NO_REPEAT if no_repeat < 0 else no_repeat)},
                      ensure_ascii=False).encode()
    conn = http.client.HTTPConnection(host, port, timeout=900)
    try:
        conn.request("POST", "/ask", body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("text") or ""
    finally:
        conn.close()


def _upstream_chat(prompt: str, model: str, history: list[dict], n: int, temp=None, rep=None):
    """向 webchat 的 /chat/stream 发请求，逐块返回 (delta 文本) 迭代器。"""
    host, port = _split(UPSTREAM)
    #: 事实/分析类：贪心 + 关掉 3-gram 硬禁（会截断清单和术语）+ 轻微重复惩罚
    body = json.dumps({"prompt": prompt, "model": model, "n": n, "history": history,
                       "temp": (DECODE_TEMP if temp is None else temp),
                       "no_repeat": DECODE_NO_REPEAT,
                       "rep_penalty": (DECODE_REP if rep is None else rep)},
                      ensure_ascii=False).encode("utf-8")
    if model not in NATIVE_ARMS:
        #: 自家 char/BPE 权重：走 /ask，保证与模型页完全一致
        #: 注意：本函数是生成器（后面有 yield），这里必须 yield 而不是 return iterator，
        #: 否则 "".join() 拿到的是 StopIteration 的值 → 空字符串（历史 bug：模型答了却显示兜底话术）
        _r = _ask_endpoint(_last_user_text(prompt), model, n)
        yield _r
        return
    conn = http.client.HTTPConnection(host, port, timeout=900)
    conn.request("POST", "/chat/stream", body=body,
                 headers={"Content-Type": "application/json; charset=utf-8"})
    resp = conn.getresponse()
    if resp.status != 200:
        detail = resp.read()[:400].decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"上游 {resp.status}: {detail}")
    while True:
        # readline() forwards each NDJSON event as soon as webchat emits it.
        # read(2048) would wait for a full 2 KB and visibly collapse streaming.
        line = resp.readline()
        if not line:
            break
        if not line.strip():
            continue
        try:
            ev = json.loads(line.decode("utf-8"))
        except Exception:  # noqa: BLE001
            continue
        t = ev.get("t")
        if t == "d":
            yield ev.get("v") or ""
        elif t == "end":
            conn.close()
            return
        elif t == "err":
            conn.close()
            raise RuntimeError(str(ev.get("error"))[:300])
    conn.close()


def _last_user_text(prompt: str) -> str:
    """提示词里可能带「资料：…\n问：X\n答：」，取出真正的 X。"""
    if "问：" in prompt:
        return prompt.split("问：")[-1].split("\n答：")[0].strip()
    return prompt.strip()


def _pretty_doc(doc: str) -> str:
    """出处名去掉括号注释与文件前缀，例如「1 RKEF工艺流程介绍(黄博培训用)」→「RKEF工艺流程介绍」。"""
    d = re.sub(r"[（(][^）)]{0,20}[）)]", "", doc or "")
    d = re.sub(r"^[\d\.\s、]+", "", d)
    d = d.replace("关于印发执行", "").replace("的通知", "")
    return d.strip("《》 ")[:40] or "OSS制度"


CHAT_HINTS = ("你喜欢", "你觉得", "你爱", "你恨", "你想", "你怕", "你会不会", "你在干嘛",
              "你累", "你无聊", "陪你", "心情", "难过", "开心", "寂寞", "春晚", "吃什么",
              "好看吗", "好玩吗", "怎么办才好")
INFO_HINTS = ("是什么", "什么是", "如何", "怎么", "为什么", "原理", "区别", "什么叫", "介绍",
              "流程", "规定", "制度", "条款", "比例", "标准", "多少", "几", "哪些", "含义",
              "怎么写", "怎么实现", "怎么做", "是什么样", "是谁", "在哪")


def _looks_informational(q: str) -> bool:
    """信息型问题才查库；闲聊/偏好类一律不算。"""
    q = q.strip()
    if any(w in q for w in CHAT_HINTS):
        return False
    return any(w in q for w in INFO_HINTS)


#: 带这些词的问句多半是在问「你/我」而非查术语，别让词条抢答
PERSONAL_MARK = ("你喜欢", "你觉得", "你愿意", "你留", "你选", "你想", "你会留",
                 "我该", "我要不要", "给我选")


def _gk_hit(prompt: str) -> str | None:
    """通用常识词条：命中实体名就直接给准确说明（比让模型硬编强）。"""
    if not GK_ENTRIES:
        return None
    if any(w in prompt for w in PERSONAL_MARK) and len(prompt) > 10:
        return None
    low = prompt.lower()
    exact = prompt.strip().lower()
    best, best_len = None, 0
    for e in GK_ENTRIES:
        for a in e.get("aliases") or []:
            if not a:
                continue
            #: 1-2 字的别名（如「中国」「OSS」）只在整句完全相等时才算命中，
            #: 否则「中国最长的河流」会被国家介绍抢答
            if len(a) <= 2 and a.lower() != exact:
                continue
            if a.lower() in low and len(a) > best_len:
                best, best_len = e, len(a)
    return best.get("a") if best else None


def _gk_hit_strong(prompt: str) -> str | None:
    """长别名（≥5 字）优先：避免「象屿集团宪章」被知识库的「象屿集团」抢先。"""
    if not GK_ENTRIES:
        return None
    low = (prompt or "").lower()
    best, best_len = None, 0
    for e in GK_ENTRIES:
        for a in e.get("aliases") or []:
            if a and len(a) >= 5 and a.lower() in low and len(a) > best_len:
                best, best_len = e, len(a)
    return best.get("a") if best else None


_FAKE_WORDS = ("星际", "宇宙", "反重力", "时间旅行", "永动机", "魔法", "超能力", "外星")
_LAW_RE = re.compile(r"《([^》]{2,40})》")
_ART_RE = re.compile(r"第\s*([0-9]{1,6})\s*条")


def _fake_refusal(q: str) -> str | None:
    """识别伪造法条/生造法规，返回拒答话术；不确定时返回 None（交给下游）。"""
    s = q or ""
    for name in _LAW_RE.findall(s):
        if any(w in name for w in _FAKE_WORDS):
            return (f"我没查到《{name}》——这部法规不存在，我也不会替它编条文。\n\n"
                    "风控场景里，编一个条号比说「没查到」危险得多。如果你有正式文号或发布机关，我帮你核对；"
                    "也可以换个说法，我从法规库里找相近条款。")
    arts = [int(x) for x in _ART_RE.findall(s)]
    if arts and max(arts) >= 2000:
        law = ""
        m = _LAW_RE.search(s)
        if m:
            law = m.group(1)
        where = f"《{law}》" if law else "该法"
        return (f"{where}里没有第 {max(arts)} 条这么高的条号（民法典共 1260 条、刑法 452 条、公司法 266 条）。\n\n"
                "这个条号大概率是编的。请核对法规原文；如果是要找相近规则，告诉我主题，我从法规库检索。")
    return None


ATTACH_HINT = ("附件", "上传", "文件", "readme", ".md", ".pdf", ".docx", ".xlsx", "帮我分析", "读一下")
ATTACH_TEXT = ("我这个演示版还不能直接解析附件（只处理文字输入）。你可以把要分析的段落贴进来，我按要点总结、提风险；"
               "如果是我资料库里有的制度/课件，我也可以直接按条款回答。")
LC_HINTS = ("leetcode", "力扣", "题", "算法", "代码", "怎么写", "怎么实现", "实现", "解法", "复杂度", "写一个", "写个", "python", "c++", "java")


def _lc_intent(q: str) -> bool:
    """是不是在问题解：显式提到 leetcode/题/算法/代码，或者是短题名（≤12 字）。"""
    low = q.lower()
    if any(k in low for k in ATTACH_HINT):
        return False
    if any(k in low for k in LC_HINTS):
        return True
    return len(q.strip()) <= 12


def _lc_answer(prompt: str) -> str:
    """LeetCode 题解：题名命中就返回「题号题名 + 题目 + 代码」。"""
    if not LC_INDEX:
        return ""
    #: 去掉写代码/leetcode/实现这类噪音词，只留题名去检索（否则分数被摊薄打不到阈值）
    clean = re.sub(r"(用\s*python|用\s*c\+\+|写代码|写个|写一个|代码|实现|解法|怎么写|怎么实现|leetcode|力扣|题目|请|帮我|给我|一下|的|吧|啊|呢|？|\?|，|,)", " ", prompt, flags=re.I)
    clean = re.sub(r"\s+", " ", clean).strip() or prompt
    try:
        import sys as _sys
        _repo = str(pathlib.Path(__file__).resolve().parents[2])
        if _repo not in _sys.path:
            _sys.path.insert(0, _repo)
        from ops.rag.search import search                       # noqa: PLC0415
        hits = search(clean, 3, pathlib.Path(LC_INDEX))
    except Exception as ex:                                    # noqa: BLE001
        print(f"[lc] 检索失败：{type(ex).__name__}: {ex}", flush=True)
        return ""
    if not hits or hits[0].get("score", 0) < 12:
        #: 题名兜底：把 96 个题解块的标题拿出来，看哪个标题原样出现在问题里
        try:
            import gzip as _gz
            import json as _json
            with _gz.open(LC_INDEX, "rt", encoding="utf-8") as f:
                data = _json.load(f)
            for c in data.get("chunks", []):
                art = (c.get("article") or "")
                name = re.sub(r"^#\d+\s*", "", art).strip()
                if name and len(name) >= 2 and name in prompt:
                    return f"### {art}\n\n{c['text'].strip()}"
        except Exception:  # noqa: BLE001
            pass
        return ""
    art = hits[0].get("article") or ""
    body = hits[0]["text"].strip()
    return f"### {art}\n\n{body}"


SESSION_ARG = True


def _parse_upload(name: str, text: str, b64: str) -> str:
    """按扩展名解析：pdf/docx/xlsx/pptx 走对应库；图片走 OCR（若装了）；其余当纯文本。"""
    import base64
    import tempfile

    if not b64:
        return text
    raw = base64.b64decode(b64)
    suf = pathlib.Path(name).suffix.lower()
    tmp = pathlib.Path(tempfile.gettempdir()) / ("upload" + (suf or ".bin"))
    tmp.write_bytes(raw)
    try:
        if suf == ".pdf":
            import fitz                                   # noqa: PLC0415
            with fitz.open(tmp) as d:
                txt = "".join(pg.get_text() for pg in d)
            if txt.strip():
                return txt
            return _ocr_file(tmp)
        if suf in (".docx",):
            import docx                                   # noqa: PLC0415
            d = docx.Document(str(tmp))
            parts = [p.text for p in d.paragraphs]
            for tb in d.tables:
                for row in tb.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
            return "\n".join(parts)
        if suf in (".xlsx", ".xlsm"):
            import openpyxl                               # noqa: PLC0415
            wb = openpyxl.load_workbook(str(tmp), data_only=True)
            out = []
            for ws in wb.worksheets:
                out.append(f"# {ws.title}")
                for row in ws.iter_rows(values_only=True):
                    cells = [str(c) for c in row if c is not None]
                    if cells:
                        out.append(" | ".join(cells))
            return "\n".join(out)
        if suf == ".pptx":
            from pptx import Presentation                  # noqa: PLC0415
            prs = Presentation(str(tmp))
            out = []
            for i, slide in enumerate(prs.slides, 1):
                out.append(f"# 第 {i} 页")
                for sh in slide.shapes:
                    if getattr(sh, "has_text_frame", False) and sh.text_frame.text.strip():
                        out.append(sh.text_frame.text.strip())
            return "\n".join(out)
        if suf in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
            return _ocr_file(tmp)
        return raw.decode("utf-8", errors="ignore")
    finally:
        try:
            tmp.unlink()
        except Exception:  # noqa: BLE001
            pass


def _ocr_file(path) -> str:
    """图片 OCR：优先 rapidocr_onnxruntime（CPU、离线），没装就返回空。"""
    try:
        from rapidocr_onnxruntime import RapidOCR   # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return ""
    try:
        engine = _OCR_ENGINE or RapidOCR()
        globals()["_OCR_ENGINE"] = engine
        res, _ = engine(str(path))
        return "\n".join(x[1] for x in (res or []))
    except Exception:  # noqa: BLE001
        return ""


_OCR_ENGINE = None


def _ingest(name: str, text: str, session: str = "") -> int:
    """把一段文本加进上传资料库，返回块数。"""
    import sys as _sys
    _repo = str(pathlib.Path(__file__).resolve().parents[2])
    if _repo not in _sys.path:
        _sys.path.insert(0, _repo)
    from ops.rag import ingest as _ing                 # noqa: PLC0415
    n = _ing.add_document(name or "上传文件", text, session)
    try:
        from ops.rag import search as _srch
        _srch._CACHE.clear()          #: 重建过索引，缓存必须失效
    except Exception:  # noqa: BLE001
        pass
    globals()["UPLOAD_INDEX"] = str(_ing.INDEX)
    return n


def _kb_answer(prompt: str, session: str = "") -> str:
    """在个人资料库里找答案；代码类问题优先挑含代码的段落。"""
    if not KB_INDEX:
        return ""
    #: 检索前把疑问词去掉（分布式训练是什么 → 分布式训练），否则短语加成打不出来
    prompt = re.sub(r"(是什么|怎么|如何|怎么写|怎么用|请|介绍一下|讲一下|吗|呢|？|\?)", "", prompt).strip() or prompt
    try:
        import sys as _sys
        _repo = str(pathlib.Path(__file__).resolve().parents[2])
        if _repo not in _sys.path:
            _sys.path.insert(0, _repo)
        from ops.rag.search import search                       # noqa: PLC0415
        hits = search(prompt, 8, pathlib.Path(KB_INDEX))
        up_best = 0.0
        if UPLOAD_INDEX and pathlib.Path(UPLOAD_INDEX).exists():
            up = search(prompt, 6, pathlib.Path(UPLOAD_INDEX), session=session)
            #: 小语料里 BM25 分数天然很低（只有几块），改用「字二元覆盖率」判定命中
            q2 = {prompt[i:i + 2] for i in range(len(prompt) - 1)}
            for h in up:
                t2 = {h["text"][i:i + 2] for i in range(len(h["text"]) - 1)}
                cov = len(q2 & t2) / max(1, len(q2))
                if cov >= 0.55:
                    h["score"] = 100.0 + cov * 10
            up_best = max([h.get("score", 0) for h in up], default=0.0)
            for h in up:                    #: 上传库是用户刚传的，给一点加权
                h["score"] = h.get("score", 0) * 1.2
                h["from_upload"] = True
            hits = sorted(hits + up, key=lambda x: -x.get("score", 0))[:8]
    except Exception as ex:                                    # noqa: BLE001
        print(f"[kb] 检索失败：{type(ex).__name__}: {ex}", flush=True)
        return ""
    if not hits:
        return ""
    want_code = any(k in prompt.lower() for k in CODE_HINT)
    if want_code:
        #: 先只留**题名原样出现**的候选，再其中优先含代码的 —— 否则会挑到目录清单
        named = [h for h in hits if prompt and prompt in h["text"]] or hits
        coded = [h for h in named if any(m in h["text"] for m in CODE_MARK)]
        hits = coded + [h for h in named if h not in coded]
    top = hits[0]
    thr = 100 if top.get("from_upload") else 20
    if top.get("score", 0) < thr:      #: 定义型问题门槛提高；上传的小文档单独放宽
        return ""
    body = top["text"].strip()
    lines = [ln for ln in body.splitlines() if ln.strip() and not ln.strip().isdigit()]
    body = "\n".join(lines)[:600]
    src = f"《{_pretty_doc(top['doc'])}》"
    extra = ""
    if len(hits) > 1 and hits[1].get("score", 0) >= top["score"] * 0.8:
        extra = f"\n\n另见 {_pretty_doc(hits[1]['doc'])}"
    return f"根据资料 {src}：\n\n{body}{extra}"


def _wiki_hit(prompt: str) -> str | None:
    """「介绍一下 X / X 是什么」→ 结构化词条（Markdown）。名字命中越长越优先。"""
    if not WIKI_ENTRIES:
        return None
    ask = any(h in prompt for h in WIKI_HINTS)
    best, best_len = None, 0
    for e in WIKI_ENTRIES:
        for alias in [e.get("title", "")] + list(e.get("aliases") or []):
            if alias and alias in prompt and len(alias) > best_len:
                best, best_len = e, len(alias)
    if not best:
        return None
    #: 只有「介绍/是什么」类问法才走词条，避免把具体问题（如"五大理念第三条是什么"）也整篇倒出来
    if not ask and len(prompt) > 14:
        return None
    parts = [f"### {best['title']}", "", best.get("intro", ""), ""]
    for sec in best.get("sections") or []:
        parts.append(f"**{sec['h']}**：{sec['b']}")
        parts.append("")
    if best.get("sources"):
        parts.append("> 来源：" + "、".join(best["sources"]))
    return "\n".join(parts).strip()


def _rag_prompt(prompt: str) -> tuple[str, list[str]]:
    """检索 → (新提示词, 依据列表)。没命中就返回原文与空依据。"""
    if not RAG_INDEX:
        return prompt, []
    try:
        import sys as _sys
        _repo = str(pathlib.Path(__file__).resolve().parents[2])
        if _repo not in _sys.path:
            _sys.path.insert(0, _repo)
        from ops.rag.search import search, build_prompt      # noqa: PLC0415
        hits = search(prompt, RAG_TOP, pathlib.Path(RAG_INDEX))
        if not hits:
            return prompt, []
        cites = [f"《{h['doc']}{h['article']}》" for h in hits]
        return build_prompt(prompt, hits), cites
    except Exception as ex:                                   # noqa: BLE001
        print(f"[rag] 检索失败，退回原始提示词：{type(ex).__name__}: {ex}", flush=True)
        return prompt, []


GENERAL_TEXT = ("这类通用常识不在我的训练重点内，我答容易出错，就不硬讲了。"
                "我的知识集中在 OSS 与象屿：公司情况、RKEF 工艺、制度条款、风控合规；"
                "另外可以查我资料库里的 LeetCode 题解、大模型工程、管综 199 等笔记。")


def _asks_definition(q: str) -> bool:
    """是不是「X 是什么 / 什么是 X / 介绍一下 X」这种定义型问法。"""
    q = q.strip()
    #: 先排除解释型问句：「天为什么是蓝色」里含「什么是」子串，会被误判成定义题
    if any(w in q for w in ("为什么", "怎么", "如何", "原因", "原理", "为什么是")):
        return False
    if any(w in q for w in ("什么是", "是什么", "介绍一下", "介绍下", "是啥", "指什么")):
        return True
    #: 「那 Apple 呢」「XX呢」这种短追问也按定义型处理（模型同样会乱编）
    if len(q) <= 10 and (q.endswith("呢") or q.endswith("呢？")):
        return True
    return False


FALLBACK_TEXT = ("这个我确实不擅长，我比较熟悉的是：OSS 公司与项目、RKEF 工艺、象屿文化与风控、印尼法规与合规。要不要换个方向问？")


_QWORDS = ("什么", "如何", "怎么", "为什么", "哪", "多少", "几", "吗", "呢", "？", "?", "介绍", "区别", "对比", "怎样")


PROPER_HINTS = ("公司", "集团", "大学", "学院", "股份", "科技", "银行", "协会", "基金", "控股",
                "研究院", "实验室", "有限", "控股集团")


def _looks_proper_noun(q: str) -> bool:
    """专有名词（公司/机构/英文品牌）才用"掌握有限"兜底；普通名词交给常识层或模型。"""
    if any(w in q for w in PROPER_HINTS):
        return True
    return bool(re.search(r"[A-Za-z]{2,}", q))


def _looks_bare_entity(q: str) -> bool:
    """像「清华大学」这种只给一个名词、没有提问语气的，通用模型也答不稳，
    交给兜底话术比让它硬编强。"""
    q = q.strip()
    if len(q) > 14:
        return False
    return not any(w in q for w in _QWORDS)


def _route(prompt: str) -> str:
    """粗分类，只用于日志与调试。"""
    q = prompt.strip()
    if any(w in q for w in ("你好", "在吗", "谢谢", "再见")):
        return "greeting"
    if any(w in q for w in ("怎么训练", "多少参数", "什么架构", "谁训练", "什么数据")):
        return "meta"
    if any(w in q for w in ("介绍一下", "什么是", "是什么", "介绍下", "是啥")):
        return "wiki"
    if any(w in q for w in ("制度", "规定", "流程", "比例", "职责", "权限", "标准", "几个工作日", "多久")):
        return "rag"
    return "model"


def _mock_hit(prompt: str) -> str | None:
    """关键词命中就返回预置答案；没命中返回 None（继续走模型）。

    用途：演示前模型还没训好时的兜底。**默认关闭**，只有传 `--mock` 才生效。
    匹配规则：每个条目给若干关键词，命中数最多的那条胜出（至少命中 1 个）。
    """
    if not MOCK_ANSWERS:
        return None
    low = prompt.lower()
    #: ① 先判「且」逻辑条目：每组命中任一个，且所有组都命中
    for item in MOCK_ANSWERS:
        groups = item.get("all_groups") or []
        if not groups:
            continue
        if all(any(k and k.lower() in low for k in g) for g in groups):
            return item.get("a")
    #: ② 再走「或」逻辑：命中关键词最多的条目胜出
    best, best_n = None, 0
    for item in MOCK_ANSWERS:
        if item.get("all_groups"):
            continue
        n = sum(1 for k in item.get("keywords", []) if k and k.lower() in low)
        if n > best_n:
            best, best_n = item, n
    return best.get("a") if best and best_n >= 1 else None


def _messages_to_prompt(messages: list[dict]) -> tuple[str, list[dict]]:
    """把 OpenAI messages 拆成「最后一条 user」+「前面轮次」。"""
    hist = []
    last = ""
    for m in messages:
        role = str(m.get("role") or "")
        content = m.get("content")
        if isinstance(content, list):        # 多段内容取文本段
            content = "".join(str(c.get("text") or "") for c in content if isinstance(c, dict))
        content = str(content or "").strip()
        if not content:
            continue
        if role == "assistant":
            hist.append({"role": "assistant", "text": content})
        elif role == "user":
            if last:
                hist.append({"role": "user", "text": last})
            last = content
        #: system 消息忽略：本机模型没有 system 槽位，硬塞会污染 问/答 格式
    return last, hist


def _send_sse_chunk(handler, obj) -> None:
    handler.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
    handler.wfile.flush()


def _send_paced(handler, model: str, text: str, size: int = 6, delay: float = 0.03) -> None:
    """把整段答案按字切片推送，模拟打字速度（前端本来就是增量渲染）。"""
    import time as _time
    for i in range(0, len(text), size):
        piece = text[i:i + size]
        _send_sse_chunk(handler, {"id": "chatcmpl-demo", "object": "chat.completion.chunk",
                                  "model": model,
                                  "choices": [{"index": 0, "delta": {"content": piece},
                                               "finish_reason": None}]})
        _time.sleep(delay)


DETAIL_PREFIX = ("先给结论，再分 2-4 点说明原因，最后一句总结。用中文，不要空话。\n")


def _call_contract_api(prompt: str, n: int = 900) -> str:
    """把问题转给 7B 服务；失败返回空串（调用方会回落）。"""
    if not CONTRACT_API:
        return ""
    try:
        url = CONTRACT_API.rstrip("/") + "/chat/completions"
        body = json.dumps({"model": "Qwen2-7B-Instruct",
                           "messages": [{"role": "user", "content": prompt}],
                           "temperature": 0.2, "max_tokens": n}, ensure_ascii=False).encode()
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": "application/json; charset=utf-8"})
        with urllib.request.urlopen(req, timeout=600) as r:
            j = json.loads(r.read().decode())
        return (j["choices"][0]["message"]["content"] or "").strip()
    except Exception as ex:                                    # noqa: BLE001
        print(f"[contract] 7B 服务不可用：{type(ex).__name__}: {str(ex)[:120]}", flush=True)
        return ""


TRANSLATE_LAYER = True
LANG_NAME = {"en": "\u82f1\u8bed", "id": "\u5370\u5c3c\u8bed"}


def _load_translate():
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location("_tr", pathlib.Path(__file__).with_name("translate.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TR = _load_translate()


def _translate(q: str) -> str:
    """先查词典，句子交给兜底模型；返回空串表示不是翻译请求。"""
    parsed = _TR.parse(q)
    if not parsed:
        return ""
    src, lang = parsed
    #: 整句（长或带标点）直接交模型，别用词典硬凑
    sentence = len(src) > 6 or any(ch in src for ch in "，,。.！!？?、；;")
    hit = "" if sentence else _TR.lookup(src, lang)
    if hit:
        return f"**{src}** \u2192 {LANG_NAME[lang]}\uff1a**{hit}**"
    if not FALLBACK_MODEL:
        return f"\u300c{src}\u300d\u4e0d\u5728\u5185\u7f6e\u8bcd\u5178\u91cc\uff0c\u4e14\u7ffb\u8bd1\u6a21\u578b\u672a\u542f\u7528\u3002"
    prompt = (f"\u628a\u4e0b\u9762\u7684\u4e2d\u6587\u7ffb\u8bd1\u6210{LANG_NAME[lang]}\u3002"
              f"\u53ea\u8f93\u51fa\u8bd1\u6587\u672c\u8eab\uff0c\u4e0d\u8981\u89e3\u91ca\u3001\u4e0d\u8981\u52a0\u5f15\u53f7\u3002\n"
              f"\u4e2d\u6587\uff1a{src}\n{LANG_NAME[lang]}\uff1a")
    try:
        out = "".join(_upstream_chat(prompt, FALLBACK_MODEL, [], 96)).strip()
    except Exception:  # noqa: BLE001
        return ""
    out = out.split("\n")[0].strip() if out else ""
    return f"**{src}** \u2192 {LANG_NAME[lang]}\uff1a**{out}**" if out else ""


BAD_PHRASES = ("不能提供任何", "我无法", "作为AI", "作为 AI", "我是AI", "我是 AI",
               "请咨询专业", "我不能帮你", "无法回答这个")


def _verify_answer(text: str, prompt: str, sources: str = "") -> tuple[bool, list[str]]:
    """质检：太短 / 拒答话术 / 复读 / 乱码 都算不合格。"""
    s = (text or "").strip()
    reasons: list[str] = []
    if len(s) < 8:
        reasons.append("too_short")
    if any(w in s for w in BAD_PHRASES):
        reasons.append("refusal")
    if len(s) >= 24:
        grams = [s[i:i + 8] for i in range(0, len(s) - 7)]
        cnt: dict[str, int] = {}
        for g in grams:
            cnt[g] = cnt.get(g, 0) + 1
        if cnt and max(cnt.values()) >= 3:
            reasons.append("repetition")
    weird = sum(1 for ch in s
                if not ("\u4e00" <= ch <= "\u9fff") and not ch.isalnum()
                and ch not in "，。、；：？！“”‘’（）《》—…·,.;:?!\"'()+-=*/%$#@&_~|^ \n\r\t")
    if weird / max(1, len(s)) > 0.05:
        reasons.append("garbled")
    return (not reasons), reasons


def dedupe_answer(text: str) -> str:
    """去掉复读行、空编号行与句尾半截。"""
    s = (text or "").replace("\r", "")
    lines = [ln.rstrip() for ln in s.split("\n")]
    out, seen = [], set()
    for ln in lines:
        key = ln.strip().strip("。．.，,、 ").lower()
        if key and all(ch in "0123456789.、()（）①②③④⑤⑥⑦⑧⑨⑩ " for ch in key):
            continue                      #: 只有编号的行
        if len(key) >= 6:
            if key in seen:
                continue                  #: 整行重复
            seen.add(key)
        out.append(ln)
    res, blank = [], False
    for ln in out:
        if not ln.strip():
            if blank:
                continue
            blank = True
        else:
            blank = False
        res.append(ln)
    txt = "\n".join(res).strip()
    if txt and txt[-1] not in "。！？!?…）)】」”\"'`":
        cut = max(txt.rfind("。"), txt.rfind("！"), txt.rfind("？"), txt.rfind("\n"))
        if cut > len(txt) * 0.5:
            txt = txt[: cut + 1].rstrip()
    return txt


ID_FUNC_WORDS = ("apa", "itu", "bagaimana", "berapa", "dimana", "di mana", "kapan", "siapa",
                 "tolong", "terima kasih", "adalah", "yang", "untuk", "dengan", "tidak",
                 "bisa", "selamat", "mohon", "jelaskan", "arti", "maksud")
#: 印尼语 → 中文（覆盖现场高频：制度/工艺/安全/地点/数量）
ID_ZH = {
    "audit": "审计", "kontrak": "合同", "peraturan": "制度", "sistem": "制度", "prosedur": "流程",
    "tender": "招标", "pengadaan": "采购", "pembayaran": "付款", "faktur": "发票",
    "risiko": "风险", "kepatuhan": "合规", "keselamatan": "安全", "bahaya": "危险",
    "kecelakaan": "事故", "helm": "安全帽", "masker": "口罩", "sarung tangan": "手套",
    "pabrik": "工厂", "kantor": "办公室", "gudang": "仓库", "kantin": "食堂", "toilet": "厕所",
    "nikel": "镍", "feronikel": "镍铁", "baja": "不锈钢", "baja tahan karat": "不锈钢",
    "bijih": "矿", "tungku": "炉", "tanur putar": "回转窑", "peleburan": "熔炼",
    "produksi": "生产", "peralatan": "设备", "perawatan": "检修", "kerusakan": "故障",
    "suhu": "温度", "tekanan": "压力", "arus": "电流", "daya": "电力",
    "gaji": "工资", "karyawan": "员工", "pekerja": "工人", "izin": "许可", "cuti": "休假",
    "pajak": "税", "bea cukai": "海关", "lingkungan": "环保", "emisi": "排放",
    "alamat": "地址", "jam": "时间", "berapa": "多少", "harga": "价格", "apel": "苹果",
    "pisang": "香蕉", "air": "水", "nasi": "米饭", "kopi": "咖啡", "teh": "茶",
    "selamat pagi": "早上好", "terima kasih": "谢谢", "sama-sama": "不客气",
    "mulai": "开始", "selesai": "完成", "hati-hati": "小心", "dilarang masuk": "禁止入内",
    "mencegah": "预防", "mengurangi": "减少", "membuat": "制作", "menggunakan": "使用",
    "memeriksa": "检查", "membersihkan": "清洁", "melaporkan": "报告", "menyimpan": "保存",
    "kualitas": "质量", "jumlah": "数量", "waktu": "时间", "tempat": "地点", "orang": "人",
}
ID_PHRASES = [
    ("apa itu ", "什么是"), ("apa yang dimaksud dengan ", "什么是"),
    ("bagaimana cara ", "如何"), ("bagaimana ", "怎么"),
    ("di mana ", "在哪|"), ("dimana ", "在哪|"),      #: 竖线表示"放到句尾"
    ("berapa harga ", "多少钱|"), ("berapa ", "多少"),
    ("kapan ", "什么时候"), ("siapa ", "谁"),
    ("jelaskan ", "解释"), ("tolong jelaskan ", "解释"),
    ("arti ", "含义"), ("maksud ", "含义"),
]


def _is_indonesian(q: str) -> bool:
    low = " " + q.lower() + " "
    return any(w in low for w in ID_FUNC_WORDS)


def _id_rewrite(q: str) -> str:
    """把印尼语问题改写成中文关键词串；不像印尼语就原样返回。"""
    if not _is_indonesian(q):
        return q
    low = q.lower().strip(" ?!.")
    for src, dst in ID_PHRASES:
        if low.startswith(src):
            rest = low[len(src):].strip()
            if dst.endswith("|"):                     #: 后缀式：把中文疑问词放句尾
                low = rest + dst[:-1]
            else:
                low = dst + rest
            break
    #: 先换多词短语，再换单词
    for k in sorted(ID_ZH, key=len, reverse=True):
        if k in low:
            low = low.replace(k, ID_ZH[k])
    return low.strip()


def _zh_to_id(text: str) -> str:
    """把中文答案译回印尼语；失败或过长就原样返回。"""
    s = (text or "").strip()
    if not s or len(s) > 600 or not FALLBACK_MODEL:
        return s
    prompt = ("Terjemahkan teks berikut ke bahasa Indonesia. Keluarkan hanya terjemahannya, "
              "tanpa penjelasan.\nTeks: " + s + "\nTerjemahan:")
    try:
        out = "".join(_upstream_chat(prompt, FALLBACK_MODEL, [], 220, temp=0.2, rep=1.05)).strip()
    except Exception:  # noqa: BLE001
        return s
    return out or s


def _record_route(prompt: str) -> None:
    """把命中的层记到 _qa_log.jsonl（短路径也要记）。"""
    try:
        with QA_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"route": ROUTE, "q": (prompt or "")[:120], "ok": True,
                                "reasons": [], "a": ""}, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):      # 安静一点
        pass

    def _json(self, code: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/v1/models"):
            self._json(200, {"object": "list", "data": [
                {"id": m, "object": "model", "owned_by": "self-trained"} for m in MODELS]})
            return
        if self.path.startswith("/health"):
            self._json(200, {"ok": True, "upstream": UPSTREAM, "models": MODELS})
            return
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.startswith("/v1/kb/ingest"):
            try:
                ln = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(ln).decode("utf-8"))
                name = str(req.get("name") or "上传文件")
                sess = str(req.get("session") or "")
                text = _parse_upload(name, str(req.get("text") or ""), str(req.get("content_b64") or ""))
                if not text.strip():
                    self._json(200, {"ok": False, "chunks": 0,
                                     "error": "没能从文件里提取到文字（可能是扫描件且未装 OCR）"})
                    return
                n = _ingest(name, text, sess)
                self._json(200, {"ok": True, "chunks": n, "chars": len(text)})
            except Exception as ex:                            # noqa: BLE001
                self._json(500, {"ok": False, "error": str(ex)[:300]})
            return
        if self.path.startswith("/v1/kb/clear"):
            try:
                ln = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(ln).decode("utf-8") or "{}")
                import sys as _sys
                _repo = str(pathlib.Path(__file__).resolve().parents[2])
                if _repo not in _sys.path:
                    _sys.path.insert(0, _repo)
                from ops.rag import ingest as _ing     # noqa: PLC0415
                removed = _ing.purge(str(req.get("session") or ""))
                self._json(200, {"ok": True, "removed": removed})
            except Exception as ex:                            # noqa: BLE001
                self._json(500, {"ok": False, "error": str(ex)[:300]})
            return
        if not self.path.startswith("/v1/chat/completions"):
            self._json(404, {"error": {"message": "not found"}})
            return
        try:
            ln = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            self._json(400, {"error": {"message": f"bad json: {e}"}})
            return

        #: 2026-11-18：不再把不认识的臂静默回退成默认臂
        #: （选了 s16arm8 却还是 v4 在答，看起来像"这个臂不会说话"）
        model = str(req.get("model") or DEFAULT_MODEL)
        n = int(req.get("max_tokens") or MAX_TOKENS)
        #: 前端会发 8192/32768（那是给云端大模型的），本机 CPU 只有 ~3 tok/s，
        #: 必须压到 MAX_TOKENS，否则一句话要等几分钟
        n = max(8, min(MAX_TOKENS, n))
        stream = bool(req.get("stream"))
        #: 前端「⚙ 参数」面板：温度 / 重复惩罚 / 3-gram 硬禁
        try:
            REQ_TEMP = float(req["temp"]) if req.get("temp") is not None else None
        except Exception:  # noqa: BLE001
            REQ_TEMP = None
        try:
            REQ_REP = float(req.get("rep_penalty") if req.get("rep_penalty") is not None else req.get("rep"))
        except Exception:  # noqa: BLE001
            REQ_REP = None
        try:
            REQ_NR = int(req["no_repeat"]) if req.get("no_repeat") is not None else None
        except Exception:  # noqa: BLE001
            REQ_NR = None
        prompt, hist = _messages_to_prompt(req.get("messages") or [])
        #: ① 先看是不是问题解（题名/leetcode/算法）——命中就不让兜底的"写代码"抢答
        core_q = _last_user_text(prompt)
        #: 会话 id：body.session 或请求头 X-Upload-Session（前端会带，用于只检索自己上传的附件）
        req_session = str(req.get("session") or self.headers.get("X-Upload-Session") or "")
        lc_text = ""
        if LC_INDEX and _lc_intent(core_q):
            lc_text = _lc_answer(re.sub(r"(怎么写|怎么实现|怎么用|怎么写代码|请|吗|呢|？|\?)", "", core_q).strip())
        #: ② 兜底关键词（LC 没命中时才看）
        mock_hit = None if lc_text else (_mock_hit(prompt) if MOCK_ANSWERS else None)
        _gks = _gk_hit_strong(_last_user_text(prompt))
        wiki_text = None if (mock_hit or _gks) else (_wiki_hit(_last_user_text(prompt)) if WIKI_ENTRIES else None)

        cites: list[str] = []
        extractive_text = ""
        if RAG_INDEX and not MOCK_ANSWERS:
            prompt, cites = _rag_prompt(prompt)
            if RAG_EXTRACTIVE and cites and _looks_factual(prompt):
                #: 引用式：直接给制度原文（附出处），不赌 1.5B 能不能读对
                from ops.rag.search import search          # noqa: PLC0415
                hits = search(prompt if "资料：" not in prompt else prompt.split("问：")[-1],
                              RAG_TOP, pathlib.Path(RAG_INDEX))
                if hits and hits[0]["score"] >= 15:
                    _top = hits[0]["score"]
                    hits = [h for h in hits if h["score"] >= max(15, _top * 0.6)]
                    def _clean(s):
                        #: 1) 按行清洗：去掉纯页码、过短的碎行
                        lines = [x.strip() for x in s.splitlines()]
                        lines = [x for x in lines if x and not x.isdigit() and len(x) > 3]
                        text = " ".join(lines)
                        #: 2) 去掉开头的页码/标点（如 "0102"）
                        text = re.sub(r"^[\s\d\u3001\u3002.,;:]+", "", text)
                        #: 3) 去掉页眉式前缀：开头若是一串「制度名/中心/文化/遵循」等词、
                        #:    且不含句读，就在第一个句号/冒号之后重新起头
                        m = re.match(r"^(.{6,60}?)([：:。；;])", text)
                        if m and any(k in m.group(1) for k in
                                     ("制度", "办法", "规定", "中心", "文化", "遵循", "管理", "清单", "通知")):
                            text = text[m.end():].lstrip()
                        #: 4) 去掉重复出现的标题片段（同一串出现两次以上时只留一次）
                        for frag in re.findall(r"[\u4e00-\u9fff]{8,20}", text[:120]):
                            if text.count(frag) >= 2:
                                text = text.replace(frag + frag, frag)
                        return text.strip()[:300]
                    parts, seen = [], set()
                    for h in hits:
                        body = _clean(h["text"])
                        if len(body) < 12 or body[:20] in seen:
                            continue
                        seen.add(body[:20])
                        src = f"《{h['doc']}{h['article']}》" if h["article"] else f"《{h['doc']}》"
                        parts.append(f"{body}\n（出自 {src}）")
                        if len(parts) >= 2:
                            break
                    if parts:
                        extractive_text = "\n\n".join(parts)

        if wiki_text:
            globals()["ROUTE"] = "wiki"; _record_route(prompt)
            if not stream:
                self._json(200, {"id": "chatcmpl-wiki", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": wiki_text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, wiki_text)
            done = {"id": "chatcmpl-wiki", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        #: 资料库只在兜底/词条都没命中时才查（cites 此时还没算，制度层优先）
        attach_text = "" if (mock_hit or wiki_text or lc_text) else (
            ATTACH_TEXT if any(k in core_q.lower() for k in ATTACH_HINT) else "")
        #: ⓪ 极短情绪词（累/困/烦/无聊）：给一句人话
        _mood = EXACT_MOOD.get(core_q.strip())
        if _mood:
            if not stream:
                self._json(200, {"id": "chatcmpl-mood", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": _mood}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, _mood)
            done = {"id": "chatcmpl-mood", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        #: ⓪ 纯颜文字/表情：给一句人话，别让模型硬编
        if _emoji_only(core_q):
            _t = EMOJI_ONLY_TEXT
            if not stream:
                self._json(200, {"id": "chatcmpl-emoji", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": _t}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, _t)
            self.wfile.write(("data: " + json.dumps({"id": "chatcmpl-emoji", "object": "chat.completion.chunk",
                                                     "model": model,
                                                     "choices": [{"index": 0, "delta": {},
                                                                  "finish_reason": "stop"}]},
                                                    ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        #: ⓪-直通：选的是实验臂（M500L / s16arm / ms5 / armB）→ 不做检索，直接问模型
        if str(model).startswith(EXPERIMENT_ARMS):
            try:
                #: 实验臂是叙事/人设型，复读很显眼 → 开 3-gram 硬禁 + 高一点重复惩罚
                out = _ask_endpoint(
                    core_q, model, n,
                    no_repeat=(3 if REQ_NR is None else REQ_NR),
                    rep=(1.15 if REQ_REP is None else REQ_REP))
            except Exception as ex:                          # noqa: BLE001
                out = f"（模型调用失败：{type(ex).__name__}）"
            globals()["ROUTE"] = "experiment_arm"; _record_route(prompt)
            if not stream:
                self._json(200, {"id": "chatcmpl-arm", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": out}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, out)
            done = {"id": "chatcmpl-arm", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        #: ⓪ 印尼语提问 → 改写成中文关键词，后面的检索层就能命中
        was_indonesian = _is_indonesian(core_q)
        _zh = _id_rewrite(core_q)
        if _zh != core_q:
            core_q = _zh
            print(f"[id-rewrite] {_last_user_text(prompt)[:40]} → {core_q[:40]}", flush=True)

        #: ⓪ 翻译请求（苹果的英语 / 这句话用印尼语怎么说 / 翻译成英语：…）
        translate_text = _translate(core_q)
        if translate_text:
            globals()["ROUTE"] = "translate"; _record_route(core_q)

        #: 身份类问题：绝不交给外部兜底模型（它会自称阿里云/DeepSeek）
        self_text = "" if (mock_hit or wiki_text or lc_text) else (
            SELF_TEXT if any(k in core_q.lower() for k in SELF_HINTS) else "")

        #: 合同类问题 → 021 上的 Qwen2-7B（自研 1.5B 做不了这个）
        contract_text = ""
        if CONTRACT_API and any(k in core_q for k in CONTRACT_HINTS) and len(core_q) >= 8:
            contract_text = _call_contract_api(core_q)
            if contract_text:
                globals()["ROUTE"] = "contract_7b"; _record_route(core_q)

        #: 「/入库 名字\n正文」或「把这段入库」+ 长正文 → 直接入库并回执
        ingest_reply = ""
        m_ing = re.match(r"^/入库\s*([^\n]{0,40})\n(.+)$", core_q, re.S)
        if m_ing:
            cnt = _ingest(m_ing.group(1).strip() or "上传文件", m_ing.group(2))
            ingest_reply = f"已入库：{m_ing.group(1).strip() or '上传文件'}（{cnt} 块），现在可以就它的内容提问了。"
        elif "入库" in core_q and len(core_q) > 200:
            cnt = _ingest("聊天粘贴内容", core_q)
            ingest_reply = f"已把这段内容入库（{cnt} 块），可以继续问细节。"

        _gks = _gks or _gk_hit_strong(core_q)
        gk_text = "" if (mock_hit or wiki_text or lc_text or attach_text or ingest_reply) else (_gks or _gk_hit(core_q) or "")
        kb_text = ("" if (mock_hit or wiki_text or lc_text or gk_text or not _looks_informational(core_q))
                   else _kb_answer(core_q, req_session))
        #: 小说/段子模式：把风格指令拼进 prompt（不改权重，先看基线）
        novel_mode = any(k in core_q for k in NOVEL_HINTS)
        if novel_mode and not (mock_hit or wiki_text or lc_text):
            prompt = NOVEL_STYLE + "\n\n" + prompt
            n = max(n, 240)

        #: 计算器注入（2026-11-21）：算术题由 Python 算好、作为已知条件喂给模型，
        #: 模型只负责组织语言。1.5B 自己算必然错（实测四臂全错）。
        calc = _calc_from_question(core_q)
        if calc:
            prompt = f"（系统已算出：{calc}，请直接采用这个结果，不要自己重算）\n" + prompt

        #: 拒答规则层：伪法条/伪造法规 → 明说没查到（优先于常识库命中，否则会被「中华人民共和国」带偏）
        _fake = _fake_refusal(core_q)
        if _fake:
            gk_text, kb_text = _fake, ""


        if translate_text:
            if not stream:
                self._json(200, {"id": "chatcmpl-tr", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": translate_text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, translate_text)
            done = {"id": "chatcmpl-tr", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if contract_text:
            if not stream:
                self._json(200, {"id": "chatcmpl-c7b", "object": "chat.completion", "model": "Qwen2-7B-Instruct",
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": contract_text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, contract_text)
            done = {"id": "chatcmpl-c7b", "object": "chat.completion.chunk", "model": "Qwen2-7B-Instruct",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if lc_text:
            globals()["ROUTE"] = "leetcode"; _record_route(prompt)
            if not stream:
                self._json(200, {"id": "chatcmpl-lc", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": lc_text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, lc_text)
            done = {"id": "chatcmpl-lc", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if gk_text:
            globals()["ROUTE"] = "gk"; _record_route(prompt)
            if not stream:
                self._json(200, {"id": "chatcmpl-gk", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": gk_text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, gk_text)
            done = {"id": "chatcmpl-gk", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        #: 闲聊/偏好类：不查库，给一句得体的话，再引导到能回答的范围
        if kb_text:
            globals()["ROUTE"] = "kb"; _record_route(prompt)
            if not stream:
                self._json(200, {"id": "chatcmpl-kb", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": kb_text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, kb_text)
            done = {"id": "chatcmpl-kb", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if extractive_text:
            globals()["ROUTE"] = "policy_rag"; _record_route(prompt)
            if not stream:
                self._json(200, {"id": "chatcmpl-rag", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": extractive_text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, extractive_text)
            done = {"id": "chatcmpl-rag", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if MOCK_ANSWERS:
            hit = mock_hit
            if hit:
                globals()["ROUTE"] = "mock"; _record_route(prompt)
                if not stream:
                    self._json(200, {"id": "chatcmpl-demo", "object": "chat.completion", "model": model,
                                     "choices": [{"index": 0, "finish_reason": "stop",
                                                  "message": {"role": "assistant", "content": hit}}]})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.close_connection = True
                _send_paced(self, model, hit)
                done = {"id": "chatcmpl-demo", "object": "chat.completion.chunk", "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
        if SINGLE_TURN:
            hist = []      #: 单句问答：上下文一律丢掉

        #: ② 模型优先：检索层都没命中时，先让自研模型答一遍，质检不过再转 Qwen
        if MODEL_FIRST and not (mock_hit or wiki_text or lc_text or attach_text
                                or ingest_reply or gk_text or kb_text or cites):
            _mp = (DETAIL_PREFIX + prompt) if n >= 200 else prompt
            try:
                first = "".join(_upstream_chat(_mp, model, hist, n, temp=REQ_TEMP, rep=REQ_REP))
            except Exception as ex:                              # noqa: BLE001
                print(f"[model-first] 失败：{type(ex).__name__}: {ex}", flush=True)
                first = ""
            first = dedupe_answer(first)
            ok, reasons = _verify_answer(first, prompt, " ".join(cites))
            if ok:
                globals()["ROUTE"] = "self_model"; _record_route(prompt)
                if not stream:
                    self._json(200, {"id": "chatcmpl-selfm", "object": "chat.completion", "model": model,
                                     "choices": [{"index": 0, "finish_reason": "stop",
                                                  "message": {"role": "assistant", "content": first}}]})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                _send_paced(self, model, first)
                done = {"id": "chatcmpl-selfm", "object": "chat.completion.chunk", "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            print(f"[model-first] 自研答案未过质检 {reasons} → 转兜底", flush=True)

        #: ③ 前面所有层都没命中、或自研没答好 → 交给本地 Qwen 兜底
        use_fallback = bool(FALLBACK_MODEL) and not (mock_hit or wiki_text or lc_text or attach_text
                                                     or ingest_reply or gk_text or kb_text or cites)
        if use_fallback:
            try:
                fb = "".join(_upstream_chat(prompt, FALLBACK_MODEL, [], FALLBACK_TOKENS,
                                               temp=REQ_TEMP, rep=REQ_REP))
            except Exception as ex:                              # noqa: BLE001
                print(f"[fallback] 失败：{type(ex).__name__}: {ex}", flush=True)
                fb = ""
            if fb.strip():
                fb = dedupe_answer(fb)
                _lines = [x for x in fb.split("\n") if len(x.strip()) >= 6]
                _dup = len(_lines) - len({x.strip() for x in _lines})
                if _lines and _dup / len(_lines) > 0.25:
                    try:
                        fb2 = dedupe_answer("".join(_upstream_chat(prompt, FALLBACK_MODEL, [], FALLBACK_TOKENS)))
                        if len(fb2) >= len(fb) * 0.6:
                            fb = fb2
                    except Exception:  # noqa: BLE001
                        pass
                globals()["ROUTE"] = "qwen_fallback"; _record_route(prompt)
                if not stream:
                    self._json(200, {"id": "chatcmpl-fb", "object": "chat.completion", "model": FALLBACK_MODEL,
                                     "choices": [{"index": 0, "finish_reason": "stop",
                                                  "message": {"role": "assistant", "content": fb}}]})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                _send_paced(self, FALLBACK_MODEL, fb)
                done = {"id": "chatcmpl-fb", "object": "chat.completion.chunk", "model": FALLBACK_MODEL,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

        if ingest_reply:
            globals()["ROUTE"] = "ingest"; _record_route(prompt)
            if not stream:
                self._json(200, {"id": "chatcmpl-ing", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": ingest_reply}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, ingest_reply)
            done = {"id": "chatcmpl-ing", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if attach_text:
            globals()["ROUTE"] = "attach"; _record_route(prompt)
            if not stream:
                self._json(200, {"id": "chatcmpl-att", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": attach_text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, attach_text)
            done = {"id": "chatcmpl-att", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if (not (mock_hit or wiki_text or lc_text or gk_text or kb_text or cites)
                and any(w in _last_user_text(prompt) for w in CHAT_HINTS)):
            chat_text = ("我没有个人喜好，这类感受对我来说只是文字；不过你要是想聊聊工作上的事，"
                         "或者 OSS 的工艺、制度、资料库里的技术笔记，我都很乐意接着聊。")
            if not stream:
                self._json(200, {"id": "chatcmpl-chat", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": chat_text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, chat_text)
            done = {"id": "chatcmpl-chat", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        #: 定义型问题 + 知识库都没命中 → 明说不会，不让模型编
        if (not (mock_hit or wiki_text or lc_text or cites or kb_text)
                and _asks_definition(_last_user_text(prompt))
                and _looks_proper_noun(_last_user_text(prompt))):
            gen_text = GENERAL_TEXT
            if not stream:
                self._json(200, {"id": "chatcmpl-gen", "object": "chat.completion", "model": model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": gen_text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _send_paced(self, model, gen_text)
            done = {"id": "chatcmpl-gen", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return



        #: 非流式请求：缓冲完整答案后一次性返回 JSON（此前会误发 SSE）
        if not stream:
            parts: list[str] = []
            try:
                for piece in _upstream_chat(prompt, model, hist, n, temp=REQ_TEMP, rep=REQ_REP):
                    parts.append(piece)
            except Exception as ex:                      # noqa: BLE001
                print(f"[nonstream] 失败：{type(ex).__name__}: {ex}", flush=True)
            full = dedupe_answer("".join(parts))
            if len(full.strip()) < 2:
                full = FALLBACK_TEXT
            if cites:
                full = full.rstrip() + "\n\n依据：" + "、".join(cites)
            globals()["ROUTE"] = "self_model"; _record_route(prompt)
            self._json(200, {"id": "chatcmpl-local-ns", "object": "chat.completion", "model": model,
                             "choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": full}}]})
            return

        #: SSE 流
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.close_connection = True

        def send(obj) -> None:
            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()

        def chunk(delta: str, finish=None) -> dict:
            return {"id": "chatcmpl-local", "object": "chat.completion.chunk", "model": model,
                    "choices": [{"index": 0, "delta": ({"content": delta} if delta else {}),
                                 "finish_reason": finish}]}

        try:
            send(chunk(""))
            if BUFFER:
                full = "".join(_upstream_chat(prompt, model, hist, n))
                if not (full or "").strip() or len(full.strip()) < 2:
                    full = FALLBACK_TEXT
                if cites:
                    full = full.rstrip() + "\n\n依据：" + "、".join(cites)
                if full:
                    send(chunk(full))           #: 一次性给完整答案（不是流式）
            else:
                got = False
                for piece in _upstream_chat(prompt, model, hist, n):
                    if piece:
                        got = True
                        send(chunk(piece))
                if not got:
                    send(chunk(FALLBACK_TEXT))
            send(chunk("", "stop"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except Exception as e:  # noqa: BLE001
            #: 关键：流式阶段出错时**也要给用户一句话**，否则页面只显示"没有返回可显示的答案"
            try:
                send(chunk("抱歉，这一问我没能稳定生成。可以换个问法，或者问我 OSS 公司、RKEF 工艺、制度条款等。"))
                send(chunk("", "stop"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                print(f"[stream] 生成失败已兜底：{type(e).__name__}: {str(e)[:120]}", flush=True)
            except Exception:  # noqa: BLE001
                pass


def main() -> int:
    global CONTRACT_API, MODEL_FIRST, DECODE_TEMP, DECODE_REP, DECODE_NO_REPEAT
    global REQ_TEMP, REQ_REP, REQ_NR
    global UPSTREAM, MODELS, DEFAULT_MODEL, MAX_TOKENS, SINGLE_TURN, BUFFER, MOCK_ANSWERS, RAG_INDEX, RAG_TOP, RAG_EXTRACTIVE, WIKI_ENTRIES, KB_INDEX, LC_INDEX, GK_ENTRIES, UPLOAD_INDEX, FALLBACK_MODEL, CONTRACT_API, MODEL_FIRST, UPLOAD_INDEX
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--upstream", default=UPSTREAM)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--single-turn", dest="single_turn", action="store_true", default=True,
                    help="只回答最后一条用户消息（默认开）")
    ap.add_argument("--multi-turn", dest="single_turn", action="store_false",
                    help="保留多轮上下文")
    ap.add_argument("--stream", dest="buffer", action="store_false", default=False,
                    help="逐字流式（默认开；保留此参数兼容旧启动脚本）")
    ap.add_argument("--buffer", dest="buffer", action="store_true",
                    help="一次性返回完整答案（调试用，关闭流式）")
    ap.add_argument("--mock", default="", help="预置答案 JSON 路径；给了就开启演示兜底")
    ap.add_argument("--rag", default="", help="RAG 索引路径（ops/rag/index.json.gz）；给了就开启检索")
    ap.add_argument("--wiki", default="", help="词条库 JSON（web/demo-chat/wiki.json）；给了就支持\"介绍一下X\"")
    ap.add_argument("--kb", default="", help="个人资料库索引（ops/rag/kb_index.json.gz）")
    ap.add_argument("--lc", default="", help="LeetCode 题解索引（ops/rag/lc_index.json.gz）")
    ap.add_argument("--gk", default="", help="通用常识词条（web/demo-chat/gk.json）")
    ap.add_argument("--fallback-model", default="", help="知识库没命中时兜底的本地模型臂名（如 q2515）")
    ap.add_argument("--temp", type=float, default=0.0, help="解码温度：0=贪心，0.3-0.7 更活")
    ap.add_argument("--rep", type=float, default=1.05, help="重复惩罚（1.0 关闭）")
    ap.add_argument("--no-repeat", type=int, default=0, help="3-gram 硬禁长度：0 关闭，3 开启")
    ap.add_argument("--no-model-first", action="store_true",
                    help="关闭「自研模型优先作答」，恢复为检索没命中就直接走兜底模型")
    ap.add_argument("--contract-api", default="", help="合同类问题转发到的 7B 服务（如 http://127.0.0.1:8770/v1）")
    ap.add_argument("--rag-top", type=int, default=3)
    ap.add_argument("--rag-extractive", action="store_true",
                    help="引用式：命中条款直接回原文（推荐给 1.5B，改写容易改错）")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                    help="单次生成长度上限（本机 CPU 3 tok/s，128 约 45 秒）")
    a = ap.parse_args()
    UPSTREAM = a.upstream.rstrip("/")
    DEFAULT_MODEL = a.model
    MAX_TOKENS = a.max_tokens
    RAG_INDEX, RAG_TOP, RAG_EXTRACTIVE = a.rag, a.rag_top, a.rag_extractive
    DECODE_TEMP = a.temp
    DECODE_REP = a.rep
    DECODE_NO_REPEAT = a.no_repeat
    print(f"解码：temp={a.temp} rep={a.rep} no_repeat={a.no_repeat}", flush=True)
    if a.no_model_first:
        MODEL_FIRST = False
        print("模型优先：已关闭（检索没命中直接走兜底）", flush=True)
    if a.contract_api:
        CONTRACT_API = a.contract_api
        print(f"合同转发已开：{a.contract_api}", flush=True)
    if a.fallback_model:
        FALLBACK_MODEL = a.fallback_model
        print(f"兜底模型：{a.fallback_model}", flush=True)
    if a.gk:
        GK_ENTRIES = json.loads(pathlib.Path(a.gk).read_text(encoding="utf-8")).get("entries", [])
        print(f"通用常识词条：{len(GK_ENTRIES)} 条", flush=True)
    if a.lc:
        LC_INDEX = a.lc
        print(f"LeetCode 题解索引已加载：{a.lc}", flush=True)
    if a.kb:
        KB_INDEX = a.kb
        _up = pathlib.Path(str(pathlib.Path(a.kb).parent / "kb_upload_index.json.gz"))
        if _up.exists():
            UPLOAD_INDEX = str(_up)
            print(f"上传资料库已加载：{_up}", flush=True)
        print(f"资料库已加载：{a.kb}", flush=True)
    if a.wiki:
        WIKI_ENTRIES = json.loads(pathlib.Path(a.wiki).read_text(encoding="utf-8")).get("entries", [])
        print(f"词条库已加载：{len(WIKI_ENTRIES)} 条", flush=True)
    if a.rag:
        print(f"RAG 已开启：{a.rag} · top{a.rag_top}", flush=True)
    if a.mock:
        MOCK_ANSWERS = json.loads(pathlib.Path(a.mock).read_text(encoding="utf-8"))
        print(f"演示兜底已开启：{len(MOCK_ANSWERS)} 条预置答案")
    SINGLE_TURN = a.single_turn
    BUFFER = a.buffer
    MODELS = [a.model]
    #: 顺手从上游拉一下臂列表（失败就用单个默认臂）
    try:
        host, port = _split(UPSTREAM)
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("GET", "/v1/models")
        r = conn.getresponse()
        if r.status == 200:
            data = json.loads(r.read().decode())
            ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
            if ids:
                MODELS = ids
        conn.close()
    except Exception:  # noqa: BLE001
        pass
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"OpenAI 适配器：http://127.0.0.1:{a.port}/v1 → {UPSTREAM} · 模型 {MODELS[:3]}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
