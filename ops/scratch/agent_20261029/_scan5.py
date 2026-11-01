import pathlib,subprocess
out=[]
r=subprocess.run(['git','grep','-n','推理优化'],capture_output=True,text=True,encoding='utf-8')
out.append('--- git grep 推理优化 (tracked) ---')
out.append(r.stdout[:3000] or '(no match)')
p=pathlib.Path('docs/gpu-training/XL_STATUS.md')
out.append(f'docs/gpu-training/XL_STATUS.md exists={p.exists()}')
sec=pathlib.Path('tests/test_persona_line_artifacts.py').read_text(encoding='utf-8').splitlines()
out.append('--- test_persona_line_artifacts.py:1-30 ---')
out += [f'{i}: {l}' for i,l in enumerate(sec[:30],1)]
pathlib.Path('__out.txt').write_text('\n'.join(out),encoding='utf-8')
