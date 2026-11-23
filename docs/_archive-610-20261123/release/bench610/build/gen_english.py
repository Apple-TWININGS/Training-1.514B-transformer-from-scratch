# -*- coding: utf-8 -*-
"""english 扩样：30 → 60（+30）。

判据是普通 `check.all`（每组命中一个，大小写不敏感、中文数字等价）。
为避免 `clean()` 去空格导致别名永不命中，所有别名都用**单个英文词/数字**。
gold 是一句含关键词的完整英文；错答是另一个常见错误答案。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genlib import emit  # noqa: E402

ITEMS = []


def add(q, want, groups, wrong, template, cls="英语问答"):
    ITEMS.append({
        "cls": cls, "q": q, "want": want,
        "check": {"all": groups, "len_max": 200},
        "template": template,
        "gold": want if len(want) > 3 else f"The answer is {want}.",
        "wrong": wrong, "max_tok": 96,
    })


BANK = [
    ("What is the capital of Canada?", "Ottawa", [["ottawa"]], ["Toronto."]),
    ("What is 7 multiplied by 8?", "56", [["56"]], ["54"]),
    ("Which planet is the largest in the solar system?", "Jupiter", [["jupiter"]], ["Saturn."]),
    ("What is the currency of Japan?", "The yen.", [["yen"]], ["The won."]),
    ("Who wrote the play Hamlet?", "William Shakespeare.", [["shakespeare"]], ["Charles Dickens."]),
    ("What is the chemical formula for water?", "H2O", [["h2o"]], ["CO2"]),
    ("How many days are there in a leap year?", "366 days.", [["366"]], ["365 days."]),
    ("What does HTTP status code 200 mean?", "OK, the request succeeded.", [["ok"]], ["Not Found."]),
    ("Which is the largest ocean on Earth?", "The Pacific Ocean.", [["pacific"]], ["The Atlantic Ocean."]),
    ("What is the capital of Italy?", "Rome", [["rome"]], ["Milan."]),
    ("What is 9 squared?", "81", [["81"]], ["72"]),
    ("What is the opposite of 'ancient'?", "Modern", [["modern"]], ["Old."]),
    ("What is the plural form of 'child'?", "Children", [["children"]], ["Childs."]),
    ("Which word means the same as 'big'?", "Large", [["large"]], ["Tiny."]),
    ("How many grams are there in one kilogram?", "1000 grams.", [["1000"]], ["100 grams."]),
    ("How many sides does a hexagon have?", "Six sides.", [["six"]], ["Five sides."]),
    ("What is the capital of Egypt?", "Cairo", [["cairo"]], ["Alexandria."]),
    ("What is the capital of Spain?", "Madrid", [["madrid"]], ["Barcelona."]),
    ("Which gas do plants absorb during photosynthesis?", "Carbon dioxide.",
     [["carbon"], ["dioxide"]], ["Oxygen."]),
    ("What is the largest mammal on Earth?", "The blue whale.",
     [["blue"], ["whale"]], ["The elephant."]),
    ("How many strings does a standard guitar have?", "Six strings.", [["six"]], ["Four strings."]),
    ("Who wrote On the Origin of Species?", "Charles Darwin.", [["darwin"]], ["Gregor Mendel."]),
    ("Which planet is known as the Red Planet?", "Mars", [["mars"]], ["Venus."]),
    ("What is the capital of Germany?", "Berlin", [["berlin"]], ["Munich."]),
    ("What is 15 percent of 200?", "30", [["30"]], ["25"]),
    ("How many degrees are there in a right angle?", "90 degrees.", [["90"]], ["180 degrees."]),
    ("What is the capital of Kenya?", "Nairobi", [["nairobi"]], ["Mombasa."]),
    ("Which element has the chemical symbol Na?", "Sodium", [["sodium"]], ["Potassium."]),
    ("How many minutes are there in two hours?", "120 minutes.", [["120"]], ["100 minutes."]),
    ("What is the largest island in the world?", "Greenland", [["greenland"]], ["Australia."]),
    ("Who composed the Ninth Symphony?", "Beethoven", [["beethoven"]], ["Mozart."]),
    ("What is the freezing point of water in Fahrenheit?", "32 degrees Fahrenheit.",
     [["32"]], ["0 degrees Fahrenheit."]),
    ("In which country is the city of Kyoto?", "Japan", [["japan"]], ["China."]),
    ("How many sides does a triangle have?", "Three sides.", [["three"]], ["Four sides."]),
    ("What is 11 times 11?", "121", [["121"]], ["111"]),
    ("What is the capital of Brazil?", "Brasilia", [["brasilia"]], ["Rio de Janeiro."]),
    ("Which vitamin is produced when sunlight hits the skin?", "Vitamin D", [["vitamin"], ["d"]],
     ["Vitamin C"]),
    ("What is the longest bone in the human body?", "The femur.", [["femur"]], ["The tibia."]),
    ("What is the currency of the United Kingdom?", "The pound.", [["pound"]], ["The euro."]),
    ("How many players are on a soccer team?", "Eleven players.", [["eleven"]], ["Nine players."]),
]
for i, (q, want, groups, wrong) in enumerate(BANK):
    add(q, want, groups, wrong, f"fact-{i % 5}")

if __name__ == "__main__":
    print(f"candidates={len(ITEMS)}, target=30")
    emit("english", ITEMS, target=30)
