import ast
import pathlib
import re

p = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\homework_grade.py")
t = p.read_text(encoding="utf-8")
#: 该文件里所有中文双引号都换成「」，彻底避免与 Python 字符串引号打架
t = re.sub(r'"(?=[\u4e00-\u9fff])', '「', t)
t = re.sub(r'(?<=[\u4e00-\u9fff])"', '」', t)
p.write_text(t, encoding="utf-8")
ast.parse(t)
print("中文双引号已统一成「」")
