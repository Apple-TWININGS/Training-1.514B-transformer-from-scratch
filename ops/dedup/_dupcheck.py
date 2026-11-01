import hashlib
import pathlib

R = pathlib.Path("/root/autodl-tmp/corpus-65k")


def sig(name: str):
    p = R / name / "train-00000.bin"
    if not p.is_file():
        return None
    h = hashlib.md5()
    with p.open("rb") as f:
        h.update(f.read(50_000_000))
    return p.stat().st_size, h.hexdigest()[:12]


for a, b in (("math3", "math_merged"), ("qa", "qa2"), ("med2", "med3"),
             ("tool", "tool2"), ("wiki-zh", "wiki2")):
    sa, sb = sig(a), sig(b)
    same = sa and sb and sa[1] == sb[1]
    print(f"{a:<12}{sa}  vs  {b:<12}{sb}   {'**完全相同**' if same else '不同'}")
