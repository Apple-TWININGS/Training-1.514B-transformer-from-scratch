from pptx import Presentation
from pptx.util import Emu
p=r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23_已填.pptx"
prs=Presentation(p)
print("slides:", len(prs.slides))
for idx in (19,23,24):
    s=prs.slides[idx-1]
    texts=[sh.text_frame.text.strip().replace("\n"," | ") for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
    print(f"--- P{idx}: {texts[:3]}")
# 检查 P24 仍是原总结
last=prs.slides[23]
print("P24 first texts:", [sh.text_frame.text.strip()[:20] for sh in last.shapes if sh.has_text_frame and sh.text_frame.text.strip()][:4])
