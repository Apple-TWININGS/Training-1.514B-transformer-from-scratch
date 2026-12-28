#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Synthetic English + translation training data for V28 (english+translation = 80%).

Skills mirror the English probe subjects: vocab (synonym/antonym/morphology MCQ),
grammar (fill-in-the-blank MCQ), qa (short factual QA) and translation (zh->en / en->zh).
Rows are written gated-style: prompt / answer / tag=english_syn.
Prompts that exactly match a local eval item are skipped.
"""
from __future__ import annotations

import json
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / ".cache/new_expert_work/english_syn_v28.jsonl"
R = random.Random(20261228)
LET = "ABCD"


def norm(s: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", (s or "").lower())


def _load_eval_prompts() -> set[str]:
    out: set[str] = set()
    paths = list((ROOT / "docs/bench").glob("expert_probes_v*/*.jsonl"))
    paths += [ROOT / "docs/bench/expert_suite_v23.jsonl", ROOT / "docs/bench/general140_v24.jsonl"]
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                q = r.get("q") or r.get("prompt") or ""
                if q:
                    out.add(norm(q))
    return out


EVAL = _load_eval_prompts()
ROWS: list[dict] = []
SEEN: set[str] = set()


def emit(prompt: str, answer: str, skill: str) -> bool:
    n = norm(prompt)
    if n in EVAL or n in SEEN:
        return False
    SEEN.add(n)
    ROWS.append({"prompt": prompt, "answer": answer, "tag": "english_syn", "skill": skill})
    return True


def mcq_prompt(question: str, options: list[str], correct: str) -> tuple[str, str]:
    """Shuffle options, return (prompt, letter)."""
    opts = options[:]
    R.shuffle(opts)
    letter = LET[opts.index(correct)]
    text = " ".join(f"{LET[i]}. {o}" for i, o in enumerate(opts))
    return f"{question} {text}. Answer with the letter only.", letter


# ---------------------------------------------------------------------------
# vocab: synonym / antonym MCQ + morphology MCQ
# ---------------------------------------------------------------------------
# (word, synonym, antonym, group)
VOCAB = [
    ("abundant", "plentiful", "scarce", 1), ("brave", "courageous", "cowardly", 2),
    ("calm", "peaceful", "nervous", 3), ("clever", "intelligent", "foolish", 4),
    ("difficult", "hard", "easy", 5), ("famous", "well-known", "unknown", 6),
    ("fast", "rapid", "slow", 7), ("happy", "glad", "sad", 8),
    ("honest", "truthful", "dishonest", 9), ("huge", "enormous", "tiny", 10),
    ("important", "significant", "trivial", 11), ("kind", "considerate", "cruel", 12),
    ("loud", "noisy", "quiet", 13), ("modern", "contemporary", "old-fashioned", 14),
    ("near", "close", "far", 15), ("polite", "courteous", "rude", 16),
    ("rich", "wealthy", "poor", 17), ("safe", "secure", "dangerous", 18),
    ("strong", "powerful", "weak", 19), ("tired", "exhausted", "energetic", 20),
    ("useful", "helpful", "useless", 21), ("wise", "sensible", "foolish", 22),
    ("angry", "furious", "pleased", 23), ("beautiful", "pretty", "ugly", 24),
    ("bright", "brilliant", "dim", 25), ("busy", "occupied", "free", 26),
    ("careful", "cautious", "careless", 27), ("cheap", "inexpensive", "expensive", 28),
    ("clean", "tidy", "dirty", 29), ("cold", "chilly", "hot", 30),
    ("correct", "right", "wrong", 31), ("deep", "profound", "shallow", 32),
    ("early", "punctual", "late", 33), ("empty", "vacant", "full", 34),
    ("friendly", "kind", "hostile", 35), ("gentle", "mild", "harsh", 36),
    ("good", "excellent", "bad", 37), ("heavy", "weighty", "light", 38),
    ("high", "tall", "low", 39), ("hot", "warm", "cold", 40),
    ("interesting", "fascinating", "boring", 41), ("large", "big", "small", 42),
    ("long", "lengthy", "short", 43), ("love", "adore", "hate", 44),
    ("lucky", "fortunate", "unlucky", 45), ("many", "numerous", "few", 46),
    ("narrow", "tight", "wide", 47), ("new", "fresh", "old", 48),
    ("old", "aged", "young", 49), ("open", "unlock", "close", 50),
    ("patient", "tolerant", "impatient", 51), ("quiet", "silent", "loud", 52),
    ("remember", "recall", "forget", 53), ("repair", "fix", "break", 54),
    ("rough", "coarse", "smooth", 55), ("sad", "unhappy", "happy", 56),
    ("serious", "grave", "trivial", 57), ("short", "brief", "long", 58),
    ("smart", "clever", "dull", 59), ("soft", "gentle", "hard", 60),
    ("special", "unique", "ordinary", 61), ("strange", "odd", "normal", 62),
    ("strong", "sturdy", "fragile", 63), ("successful", "prosperous", "failed", 64),
    ("sweet", "sugary", "bitter", 65), ("thick", "dense", "thin", 66),
    ("tiny", "minuscule", "huge", 67), ("true", "accurate", "false", 68),
    ("ugly", "hideous", "beautiful", 69), ("unusual", "rare", "common", 70),
    ("valuable", "precious", "worthless", 71), ("warm", "cozy", "cool", 72),
    ("weak", "frail", "strong", 73), ("wet", "damp", "dry", 74),
    ("wide", "broad", "narrow", 75), ("young", "youthful", "old", 76),
]
_ALL_WORDS = sorted({w for e in VOCAB for w in (e[0], e[1], e[2])})
_WORD_GROUP = {}
for _w, _s, _a, _g in VOCAB:
    for _x in (_w, _s, _a):
        _WORD_GROUP.setdefault(_x, set()).add(_g)

SYN_TMPL = [
    "The word '{w}' is closest in meaning to:",
    "Which word is closest in meaning to '{w}'?",
    "Choose the synonym of '{w}':",
]
ANT_TMPL = [
    "The word '{w}' is opposite in meaning to:",
    "Which word is opposite in meaning to '{w}'?",
    "Choose the antonym of '{w}':",
]


def _distractors(target: str, banned: set[str], k: int = 3) -> list[str]:
    gs = _WORD_GROUP.get(target, set())
    pool = [w for w in _ALL_WORDS if w not in banned and w != target
            and not (_WORD_GROUP.get(w, set()) & gs)]
    R.shuffle(pool)
    return pool[:k]


def gen_vocab(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 3000000:
            raise RuntimeError(f"vocab exhausted at {got}")
        kind = R.choice(["syn", "syn", "ant", "morph"])
        if kind in ("syn", "ant"):
            word, syn, ant, _ = R.choice(VOCAB)
            if kind == "syn":
                tmpl = R.choice(SYN_TMPL)
                correct = syn
                banned = {word, syn, ant}
                wrong = _distractors(word, banned)
            else:
                tmpl = R.choice(ANT_TMPL)
                correct = ant
                banned = {word, syn, ant}
                wrong = _distractors(word, banned)
            if len(wrong) < 3:
                continue
            q, letter = mcq_prompt(tmpl.format(w=word), [correct] + wrong[:3], correct)
            if emit(q, letter, "vocab"):
                got += 1
        else:
            got_m = gen_morph_one()
            if got_m:
                got += 1


MORPH = {
    "plural": [
        ("goose", "geese"), ("mouse", "mice"), ("child", "children"), ("man", "men"), ("woman", "women"),
        ("tooth", "teeth"), ("foot", "feet"), ("sheep", "sheep"), ("fish", "fish"), ("deer", "deer"),
        ("box", "boxes"), ("watch", "watches"), ("bus", "buses"), ("class", "classes"), ("dish", "dishes"),
        ("baby", "babies"), ("city", "cities"), ("story", "stories"), ("country", "countries"), ("family", "families"),
        ("leaf", "leaves"), ("knife", "knives"), ("wife", "wives"), ("life", "lives"), ("shelf", "shelves"),
        ("cat", "cats"), ("dog", "dogs"), ("book", "books"), ("pen", "pens"), ("apple", "apples"),
        ("car", "cars"), ("tree", "trees"), ("bird", "birds"), ("student", "students"), ("teacher", "teachers"),
        ("person", "people"), ("tomato", "tomatoes"), ("potato", "potatoes"), ("hero", "heroes"), ("photo", "photos"),
    ],
    "past": [
        ("go", "went"), ("see", "saw"), ("eat", "ate"), ("write", "wrote"), ("take", "took"), ("buy", "bought"),
        ("teach", "taught"), ("catch", "caught"), ("bring", "brought"), ("think", "thought"), ("sing", "sang"),
        ("drink", "drank"), ("swim", "swam"), ("begin", "began"), ("run", "ran"), ("come", "came"), ("give", "gave"),
        ("know", "knew"), ("grow", "grew"), ("fly", "flew"), ("draw", "drew"), ("drive", "drove"), ("choose", "chose"),
        ("speak", "spoke"), ("break", "broke"), ("wear", "wore"), ("forget", "forgot"), ("fall", "fell"),
        ("feel", "felt"), ("keep", "kept"), ("sleep", "slept"), ("leave", "left"), ("meet", "met"), ("send", "sent"),
        ("spend", "spent"), ("build", "built"), ("lose", "lost"), ("find", "found"), ("tell", "told"),
        ("sell", "sold"), ("hold", "held"), ("stand", "stood"), ("win", "won"), ("sit", "sat"), ("make", "made"),
        ("have", "had"), ("do", "did"),
        ("walk", "walked"), ("play", "played"), ("study", "studied"), ("stop", "stopped"), ("live", "lived"),
        ("watch", "watched"), ("clean", "cleaned"), ("visit", "visited"), ("help", "helped"), ("cook", "cooked"),
        ("open", "opened"), ("close", "closed"), ("listen", "listened"), ("dance", "danced"), ("try", "tried"),
        ("carry", "carried"), ("plan", "planned"), ("travel", "travelled"), ("enjoy", "enjoyed"), ("talk", "talked"),
    ],
    "participle": [
        ("go", "gone"), ("see", "seen"), ("eat", "eaten"), ("write", "written"), ("take", "taken"), ("do", "done"),
        ("be", "been"), ("speak", "spoken"), ("break", "broken"), ("choose", "chosen"), ("drive", "driven"),
        ("give", "given"), ("know", "known"), ("fly", "flown"), ("grow", "grown"), ("wear", "worn"),
        ("forget", "forgotten"), ("hide", "hidden"), ("fall", "fallen"), ("begin", "begun"), ("drink", "drunk"),
        ("sing", "sung"), ("swim", "swum"), ("run", "run"), ("come", "come"), ("become", "become"),
        ("buy", "bought"), ("teach", "taught"), ("think", "thought"), ("bring", "brought"), ("catch", "caught"),
        ("build", "built"), ("send", "sent"), ("keep", "kept"), ("sleep", "slept"), ("leave", "left"),
        ("meet", "met"), ("find", "found"), ("tell", "told"), ("sell", "sold"), ("make", "made"), ("have", "had"),
        ("sit", "sat"), ("stand", "stood"), ("win", "won"), ("lose", "lost"), ("feel", "felt"), ("spend", "spent"),
    ],
    "comparative": [
        ("big", "bigger"), ("small", "smaller"), ("happy", "happier"), ("easy", "easier"), ("busy", "busier"),
        ("tall", "taller"), ("short", "shorter"), ("strong", "stronger"), ("cold", "colder"), ("warm", "warmer"),
        ("good", "better"), ("bad", "worse"), ("far", "farther"), ("many", "more"), ("little", "less"),
        ("important", "more important"), ("beautiful", "more beautiful"), ("difficult", "more difficult"),
        ("interesting", "more interesting"), ("expensive", "more expensive"), ("famous", "more famous"),
        ("useful", "more useful"), ("careful", "more careful"), ("serious", "more serious"), ("comfortable", "more comfortable"),
    ],
}
MORPH_ASK = {
    "plural": ("What is the plural of '{w}'?", "The plural of '{w}' is"),
    "past": ("What is the past tense of '{w}'?", "The past tense of '{w}' is"),
    "participle": ("What is the past participle of '{w}'?", "The past participle of '{w}' is"),
    "comparative": ("What is the comparative form of '{w}'?", "The comparative form of '{w}' is"),
}
_MORPH_MAP = {}
for _k, _lst in MORPH.items():
    for _a, _b in _lst:
        _MORPH_MAP.setdefault(_k, {})[_a] = _b


def gen_morph_one() -> bool:
    kind = R.choice(list(MORPH))
    word, form = R.choice(MORPH[kind])
    # word-specific plausible wrong forms
    wrong_pool = {
        "plural": [word + "s", word + "es", word + "ies", word],
        "past": [word + "ed", word + "d", word + "ied", word + "ing", word],
        "participle": [word + "ed", word + "en", word + "ing", word + "d", word],
        "comparative": [word + "er", "more " + word, word + "est", "most " + word, word],
    }[kind]
    pool = list(dict.fromkeys(w for w in wrong_pool if w != form))
    R.shuffle(pool)
    pool = pool[:3]
    q, letter = mcq_prompt(MORPH_ASK[kind][0].format(w=word), [form] + pool[:3], form)
    return emit(q, letter, "vocab")


# ---------------------------------------------------------------------------
# grammar: fill-in-the-blank MCQ
# ---------------------------------------------------------------------------
VERBS = [
    ("go", "goes", "went", "going", "to school"), ("play", "plays", "played", "playing", "football"),
    ("read", "reads", "read", "reading", "a book"), ("watch", "watches", "watched", "watching", "TV"),
    ("eat", "eats", "ate", "eating", "breakfast"), ("write", "writes", "wrote", "writing", "a letter"),
    ("do", "does", "did", "doing", "homework"), ("take", "takes", "took", "taking", "the bus"),
    ("study", "studies", "studied", "studying", "English"), ("visit", "visits", "visited", "visiting", "the museum"),
    ("clean", "cleans", "cleaned", "cleaning", "the room"), ("listen", "listens", "listened", "listening", "to music"),
    ("walk", "walks", "walked", "walking", "to school"), ("cook", "cooks", "cooked", "cooking", "dinner"),
    ("wash", "washes", "washed", "washing", "the dishes"), ("draw", "draws", "drew", "drawing", "pictures"),
    ("sing", "sings", "sang", "singing", "songs"), ("swim", "swims", "swam", "swimming", "in the pool"),
    ("run", "runs", "ran", "running", "in the park"), ("buy", "buys", "bought", "buying", "some bread"),
    ("meet", "meets", "met", "meeting", "friends"), ("ride", "rides", "rode", "riding", "a bike"),
    ("fly", "flies", "flew", "flying", "kites"), ("open", "opens", "opened", "opening", "the window"),
    ("close", "closes", "closed", "closing", "the door"),
]
SUBJ = [("I", False), ("You", False), ("We", False), ("They", False), ("He", True), ("She", True), ("Tom", True), ("My sister", True)]
TIME_PRES = ["every day", "every morning", "every week", "on Sundays", "every day after school", "in the morning"]
TIME_PAST = ["yesterday", "last week", "last Sunday", "last night", "two days ago"]
PREP = [
    ("I get up ___ seven o'clock.", "at", ["on", "in", "for"]),
    ("She is good ___ math.", "at", ["on", "in", "for"]),
    ("He is interested ___ music.", "in", ["on", "at", "for"]),
    ("They arrived ___ the airport.", "at", ["in", "on", "with"]),
    ("I have lived here ___ 2020.", "since", ["for", "at", "from"]),
    ("She has worked here ___ ten years.", "for", ["since", "during", "at"]),
    ("He is afraid ___ dogs.", "of", ["from", "with", "to"]),
    ("This book was written ___ Mark Twain.", "by", ["with", "from", "of"]),
    ("I'm looking ___ my keys.", "for", ["after", "at", "to"]),
    ("We agree ___ you.", "with", ["to", "on", "for"]),
    ("She is waiting ___ the bus.", "for", ["at", "on", "with"]),
    ("I go to school ___ bus.", "by", ["on", "in", "with"]),
    ("He plays football ___ Sundays.", "on", ["in", "at", "for"]),
    ("We will meet ___ the morning.", "in", ["on", "at", "for"]),
    ("Listen ___ the teacher.", "to", ["at", "for", "with"]),
    ("Look ___ the blackboard.", "at", ["on", "in", "for"]),
    ("Please wait ___ me.", "for", ["at", "on", "to"]),
]
FIXED = [
    ("If I ___ more time, I would learn another language.", "had", ["have", "will have", "would have"]),
    ("If she ___ harder, she would pass the exam.", "worked", ["works", "will work", "would work"]),
    ("If it ___ tomorrow, we will stay at home.", "rains", ["will rain", "rained", "is raining"]),
    ("You are a student, ___?", "aren't you", ["don't you", "are you", "do you"]),
    ("He likes apples, ___?", "doesn't he", ["don't he", "does he", "isn't he"]),
    ("They went home, ___?", "didn't they", ["don't they", "did they", "weren't they"]),
    ("There ___ two books on the desk now.", "are", ["is", "was", "be"]),
    ("There ___ a pen in the box.", "is", ["are", "were", "be"]),
    ("___ you like coffee?", "Do", ["Does", "Are", "Is"]),
    ("___ she speak English?", "Does", ["Do", "Is", "Are"]),
    ("Neither of the answers ___ correct.", "is", ["are", "were", "be"]),
    ("The woman ___ is wearing a red coat is my aunt.", "who", ["which", "whom", "whose"]),
    ("You should study ___ if you want to pass.", "harder", ["hardest", "more hard", "hardly"]),
]


def gen_grammar(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 4000000:
            raise RuntimeError(f"grammar exhausted at {got}")
        kind = R.choice(["pres", "pres", "past", "cont", "fut", "prep", "fixed"])
        if kind == "pres":
            base, sg, past, ing, comp = R.choice(VERBS)
            s, is3 = R.choice(SUBJ)
            t = R.choice(TIME_PRES)
            correct = sg if is3 else base
            opts = [correct, past, ing, f"to {base}"]
            opts = list(dict.fromkeys(opts))
            if len(opts) < 4:
                opts += ["was " + ing]
            opts = opts[:4]
            for _ in range(5):
                if len(opts) >= 4:
                    break
                opts.append(R.choice([base, sg, past, ing, f"to {base}", "doing"]))
            q, letter = mcq_prompt(f"{s} ___ {comp} {t}.", opts, correct)
            if emit(q, letter, "grammar"):
                got += 1
        elif kind == "past":
            base, sg, past, ing, comp = R.choice(VERBS)
            s, _ = R.choice(SUBJ)
            t = R.choice(TIME_PAST)
            correct = past
            opts = list(dict.fromkeys([correct, base, sg, ing, f"to {base}"]))
            opts = opts[:4] if len(opts) >= 4 else opts + ["did"]
            q, letter = mcq_prompt(f"{s} ___ {comp} {t}.", opts, correct)
            if emit(q, letter, "grammar"):
                got += 1
        elif kind == "cont":
            base, sg, past, ing, comp = R.choice(VERBS)
            s, is3 = R.choice(SUBJ)
            if s == "I":
                correct = "am " + ing
            elif is3:
                correct = "is " + ing
            else:
                correct = "are " + ing
            opts = ["is " + ing, "are " + ing, "am " + ing, "was " + ing]
            q, letter = mcq_prompt(f"Look! {s} ___ {comp} now.", opts, correct)
            if emit(q, letter, "grammar"):
                got += 1
        elif kind == "fut":
            base, sg, past, ing, comp = R.choice(VERBS)
            s, _ = R.choice(SUBJ)
            correct = "will " + base
            opts = list(dict.fromkeys([correct, base, sg, past, "is " + ing]))
            opts = opts[:4]
            q, letter = mcq_prompt(f"{s} ___ {comp} tomorrow.", opts, correct)
            if emit(q, letter, "grammar"):
                got += 1
        elif kind == "prep":
            sent, correct, wrong = R.choice(PREP)
            q, letter = mcq_prompt(sent, [correct] + wrong, correct)
            if emit(q, letter, "grammar"):
                got += 1
        else:
            sent, correct, wrong = R.choice(FIXED)
            q, letter = mcq_prompt(sent, [correct] + wrong, correct)
            if emit(q, letter, "grammar"):
                got += 1


# ---------------------------------------------------------------------------
# qa (short answer)
# ---------------------------------------------------------------------------
CAPITALS = [
    ("France", "Paris"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Germany", "Berlin"), ("Japan", "Tokyo"),
    ("China", "Beijing"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("Canada", "Ottawa"), ("Australia", "Canberra"),
    ("Brazil", "Brasilia"), ("India", "New Delhi"), ("Mexico", "Mexico City"), ("Greece", "Athens"),
    ("Portugal", "Lisbon"), ("Sweden", "Stockholm"), ("Norway", "Oslo"), ("Finland", "Helsinki"),
    ("Poland", "Warsaw"), ("Austria", "Vienna"), ("Turkey", "Ankara"), ("Argentina", "Buenos Aires"),
    ("South Korea", "Seoul"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), ("Indonesia", "Jakarta"),
    ("Switzerland", "Bern"), ("Netherlands", "Amsterdam"), ("Belgium", "Brussels"), ("Denmark", "Copenhagen"),
    ("Ireland", "Dublin"), ("Cuba", "Havana"), ("Kenya", "Nairobi"), ("Morocco", "Rabat"), ("Peru", "Lima"),
]
QA_FACTS = [
    ("What do bees make?", "honey"), ("What is the largest ocean on Earth?", "the Pacific Ocean"),
    ("How many legs does a spider have?", "eight"), ("How many days are there in a week?", "seven"),
    ("What color do you get by mixing red and yellow?", "orange"), ("What is the boiling point of water in degrees Celsius?", "100"),
    ("What is the freezing point of water in degrees Celsius?", "0"), ("Which planet is known as the Red Planet?", "Mars"),
    ("What is the largest mammal?", "the blue whale"), ("How many months are there in a year?", "twelve"),
    ("What do plants need to make their own food?", "sunlight"), ("Which gas do humans need to breathe?", "oxygen"),
    ("What is the capital of Japan?", "Tokyo"), ("What is the capital of France?", "Paris"),
    ("How many continents are there on Earth?", "seven"), ("What is the longest river in the world?", "the Nile"),
    ("What is the tallest mountain in the world?", "Mount Everest"), ("What do caterpillars turn into?", "butterflies"),
    ("How many colors are in a rainbow?", "seven"), ("What is the chemical symbol for water?", "H2O"),
    ("Which animal is known as the king of the jungle?", "the lion"), ("What do cows eat?", "grass"),
    ("How many hours are there in a day?", "24"), ("How many minutes are there in an hour?", "60"),
    ("What is the opposite of hot?", "cold"), ("What is the opposite of up?", "down"),
    ("What season comes after winter?", "spring"), ("What season comes after summer?", "autumn"),
    ("How many wheels does a bicycle have?", "two"), ("How many wheels does a car have?", "four"),
    ("What do fish use to breathe?", "gills"), ("What is the hardest natural substance on Earth?", "diamond"),
    ("Which country is famous for the Great Wall?", "China"), ("Which country is famous for the Eiffel Tower?", "France"),
    ("What is the currency of the United States?", "the dollar"), ("What is the currency of Japan?", "the yen"),
]
QA_TMPL = [
    ("{q}", "{a}."), ("{q} Answer in one word or a short phrase.", "{a}."),
    ("Question: {q}", "Answer: {a}."), ("{q} Answer briefly.", "{a}."),
]


def gen_qa(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 2000000:
            raise RuntimeError(f"qa exhausted at {got}")
        if R.random() < 0.55:
            c, cap = R.choice(CAPITALS)
            q = R.choice([f"What is the capital of {c}?", f"Which city is the capital of {c}?", f"Name the capital city of {c}."])
            a = f"The capital of {c} is {cap}."
            if emit(q, a, "qa"):
                got += 1
        else:
            q, a = R.choice(QA_FACTS)
            tmpl, ta = R.choice(QA_TMPL)
            if emit(tmpl.format(q=q), ta.format(a=a), "qa"):
                got += 1


# ---------------------------------------------------------------------------
# translation (zh->en / en->zh), compositional sentence templates
# ---------------------------------------------------------------------------
T_SUBJ = [
    ("我", "I", False), ("你", "you", False), ("他", "he", True), ("她", "she", True),
    ("我们", "we", False), ("他们", "they", False), ("小明", "Xiaoming", True),
    ("我姐姐", "my sister", True), ("我的父母", "my parents", False), ("老师们", "the teachers", False),
    ("我的朋友们", "my friends", False), ("那个男孩", "that boy", True),
]
T_ACT = [
    ("去公园散步", "go for a walk in the park", "went for a walk in the park", "goes for a walk in the park"),
    ("去图书馆看书", "read books in the library", "read books in the library", "reads books in the library"),
    ("去学校", "go to school", "went to school", "goes to school"),
    ("在家做作业", "do homework at home", "did homework at home", "does homework at home"),
    ("坐公交车上班", "take the bus to work", "took the bus to work", "takes the bus to work"),
    ("去超市买东西", "go shopping at the supermarket", "went shopping at the supermarket", "goes shopping at the supermarket"),
    ("在厨房做饭", "cook in the kitchen", "cooked in the kitchen", "cooks in the kitchen"),
    ("在操场上踢足球", "play football on the playground", "played football on the playground", "plays football on the playground"),
    ("在家看电视", "watch TV at home", "watched TV at home", "watches TV at home"),
    ("给朋友写信", "write a letter to a friend", "wrote a letter to a friend", "writes a letter to a friend"),
    ("打扫房间", "clean the room", "cleaned the room", "cleans the room"),
    ("参观博物馆", "visit the museum", "visited the museum", "visits the museum"),
    ("在公园跑步", "run in the park", "ran in the park", "runs in the park"),
    ("听音乐", "listen to music", "listened to music", "listens to music"),
    ("做晚饭", "cook dinner", "cooked dinner", "cooks dinner"),
    ("洗衣服", "wash clothes", "washed clothes", "washes clothes"),
    ("看电影", "watch a movie", "watched a movie", "watches a movie"),
    ("在图书馆学习英语", "study English in the library", "studied English in the library", "studies English in the library"),
]
T_TIME = [
    ("每天", "every day", "pres"), ("每周", "every week", "pres"), ("昨天", "yesterday", "past"),
    ("上周末", "last weekend", "past"), ("明天", "tomorrow", "fut"), ("下周", "next week", "fut"),
]
NEG_ZH = {"pres": "都不", "past": "没有", "fut": "不会"}


def _zh_act(act: str, form: str, tense: str) -> str:
    if form == "aff":
        return act + ("了" if tense == "past" else "")
    if form == "neg":
        return NEG_ZH[tense] + act
    return act + "吗"


def gen_translation(n: int):
    got = 0
    tries = 0
    while got < n:
        tries += 1
        if tries > 4000000:
            raise RuntimeError(f"translation exhausted at {got}")
        szh, sen, is3 = R.choice(T_SUBJ)
        act_zh, base, past, sg = R.choice(T_ACT)
        tzh, ten, tense = R.choice(T_TIME)
        form = R.choice(["aff", "neg", "q"])
        direction = R.choice(["zh2en", "zh2en", "en2zh"])
        # English sentence
        if tense == "pres":
            v = sg if is3 else base
            aux = "does" if is3 else "do"
            if form == "aff":
                en = f"{sen.capitalize()} {v} {ten}."
            elif form == "neg":
                en = f"{sen.capitalize()} {aux} not {base} {ten}."
            else:
                en = f"{aux.capitalize()} {sen} {base} {ten}?"
        elif tense == "past":
            if form == "aff":
                en = f"{sen.capitalize()} {past} {ten}."
            elif form == "neg":
                en = f"{sen.capitalize()} did not {base} {ten}."
            else:
                en = f"Did {sen} {base} {ten}?"
        else:
            if form == "aff":
                en = f"{sen.capitalize()} will {base} {ten}."
            elif form == "neg":
                en = f"{sen.capitalize()} will not {base} {ten}."
            else:
                en = f"Will {sen} {base} {ten}?"
        # Chinese sentence
        if form == "q":
            zh = f"{szh}{tzh}{_zh_act(act_zh, 'q', tense)}？"
        elif form == "neg":
            zh = f"{szh}{tzh}{_zh_act(act_zh, 'neg', tense)}。"
        else:
            zh = f"{szh}{tzh}{_zh_act(act_zh, 'aff', tense)}。"
        if direction == "zh2en":
            prompt = f"把下面这句译成英文：{zh}"
            ans = en
        else:
            prompt = f"把下面这句译成中文：{en}"
            ans = zh
        if emit(prompt, ans, "translation"):
            got += 1


def main() -> int:
    plan = {"vocab": 11000, "grammar": 45000, "qa": 240, "translation": 7000}
    for fn, k in [(gen_vocab, "vocab"), (gen_grammar, "grammar"), (gen_qa, "qa"), (gen_translation, "translation")]:
        fn(plan[k])
        print(f"[english] {k:12s} cumulative rows {len(ROWS)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in ROWS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = sum(len(r["prompt"]) + len(r["answer"]) for r in ROWS)
    print(f"[english] wrote {OUT} rows={len(ROWS)} chars={chars / 1e6:.2f}M est_tokens~{chars / 3.5 / 1e6:.2f}M")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
