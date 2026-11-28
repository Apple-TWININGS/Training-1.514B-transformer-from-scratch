import pathlib, sys
from pptx import Presentation
from pptx.util import Emu
p=pathlib.Path(r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23.pptx")
print("exists:", p.exists(), "size MB:", round(p.stat().st_size/1e6,2))
prs=Presentation(str(p))
print("slides:", len(prs.slides), "size:", prs.slide_width, prs.slide_height, "=> inches", prs.slide_width/914400, prs.slide_height/914400)
for i,s in enumerate(prs.slides,1):
    texts=[]
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            texts.append(sh.text_frame.text.strip().replace("\n"," / ")[:60])
    print(f"--- P{i}: {len(s.shapes)} shapes | " + " || ".join(texts[:4]))
