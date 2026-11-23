# -*- coding: utf-8 -*-
"""english 60 题整体换题：新事实、新句式、短答案（check 词 <8 字，天然无 8-gram）。"""
from __future__ import annotations

CAP = [
    ("Canada", "Ottawa"), ("Italy", "Rome"), ("Egypt", "Cairo"), ("Spain", "Madrid"),
    ("Germany", "Berlin"), ("Kenya", "Nairobi"), ("Japan", "Tokyo"), ("Peru", "Lima"),
    ("South Korea", "Seoul"), ("Portugal", "Lisbon"), ("Greece", "Athens"),
    ("Austria", "Vienna"), ("Turkey", "Ankara"), ("Poland", "Warsaw"), ("Russia", "Moscow"),
]
MATH = [
    ("7 multiplied by 8", "56"), ("9 squared", "81"), ("11 times 11", "121"),
    ("15 percent of 200", "30"), ("the square root of 144", "12"),
    ("three quarters as a percent", "75"), ("100 centimetres in metres", "1"),
    ("one kilogram in grams", "1000"), ("two hours in minutes", "120"),
    ("sixty minutes in seconds", "3600"), ("5 factorial", "120"),
    ("2 to the power of 10", "1024"), ("12 times 12", "144"),
    ("7 plus 8", "15"), ("100 minus 37", "63"),
]
FACT = [
    ("the chemical formula for water", "H2O", ["h2o"]),
    ("the number of days in a leap year", "366", ["366"]),
    ("what HTTP status code 200 means", "OK", ["ok"]),
    ("the largest ocean on Earth", "Pacific", ["pacific"]),
    ("the opposite of ancient", "modern", ["modern"]),
    ("the plural of mouse", "mice", ["mice"]),
    ("a synonym of big", "large", ["large"]),
    ("the number of sides on a hexagon", "six", ["six"]),
    ("the gas plants absorb in photosynthesis", "carbon dioxide", ["carbon", "dioxide"]),
    ("the largest mammal", "blue whale", ["blue", "whale"]),
    ("the number of strings on a guitar", "six", ["six"]),
    ("who wrote On the Origin of Species", "Darwin", ["darwin"]),
    ("the planet called the Red Planet", "Mars", ["mars"]),
    ("the degrees in a right angle", "90", ["90"]),
    ("the element with symbol Na", "sodium", ["sodium"]),
    ("the freezing point of water in Fahrenheit", "32", ["32"]),
    ("the country where Kyoto is located", "Japan", ["japan"]),
    ("the number of sides on a triangle", "three", ["three"]),
    ("the vitamin made by sunlight on skin", "D", ["d"]),
    ("the longest bone in the body", "femur", ["femur"]),
    ("the currency of the United Kingdom", "pound", ["pound"]),
    ("the number of players on a soccer team", "eleven", ["eleven"]),
    ("the boiling point of water in Fahrenheit", "212", ["212"]),
    ("the currency of Switzerland", "franc", ["franc"]),
    ("who created Sherlock Holmes", "Doyle", ["doyle"]),
    ("the planet closest to the Sun", "Mercury", ["mercury"]),
    ("the hardest natural substance", "diamond", ["diamond"]),
    ("the chemical symbol for iron", "Fe", ["fe"]),
    ("the largest bird", "ostrich", ["ostrich"]),
    ("the fastest land animal", "cheetah", ["cheetah"]),
]


def _capital_variants(c):
    return [f"What city is the capital of {c}?", f"Name the capital of {c}.",
            f"Which city serves as {c}'s capital?", f"Identify {c}'s capital city.",
            f"The capital of {c} is which city?", f"Where is the capital of {c}?"]


def _math_variants(e):
    return [f"What is {e}?", f"Compute {e}.", f"How much is {e}?", f"Give the result of {e}.",
            f"{e} equals what?", f"Calculate {e}."]


def _fact_variants(x):
    return [f"What is {x}?", f"Tell me {x}.", f"Which is {x}?", f"Give {x}.",
            f"Do you know {x}?", f"State {x}."]


def items():
    out = []
    for c, a in CAP:
        out.append({"kind": "capital", "q": _capital_variants(c), "ans": a,
                    "check": {"all": [[a.lower()]], "len_max": 200}})
    for e, a in MATH:
        out.append({"kind": "math", "q": _math_variants(e), "ans": a,
                    "check": {"all": [[a]], "len_max": 200}})
    for x, a, toks in FACT:
        out.append({"kind": "fact", "q": _fact_variants(x), "ans": a,
                    "check": {"all": [toks], "len_max": 200}})
    assert len(out) == 60, len(out)
    return out
