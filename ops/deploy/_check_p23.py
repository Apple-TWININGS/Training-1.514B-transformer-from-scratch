from pptx import Presentation
p=Presentation(r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23_已填.pptx")
for idx in (22,23):
    s=p.slides[idx-1]
    print("="*20,"P",idx,"shapes",len(s.shapes))
    for j,sh in enumerate(s.shapes):
        if sh.has_text_frame and sh.text_frame.text.strip():
            print(f"[{j}] {sh.text_frame.text.strip()[:60]!r}")
