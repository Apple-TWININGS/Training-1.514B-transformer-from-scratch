Write-Output '=== python 进程 ==='
$p = Get-Process python -ErrorAction SilentlyContinue
if ($p) { foreach ($x in $p) { Write-Output ("  pid=" + $x.Id + " cpu=" + [int]$x.CPU) } } else { Write-Output '  没有' }
Write-Output '=== 首页 ==='
& curl.exe -s -o NUL -w "  HTTP=%{http_code}`n" --max-time 8 http://127.0.0.1:8765/
Write-Output '=== _web.err 尾 ==='
Get-Content '<LOCAL_DATA>\_web.err' -Tail 14 -ErrorAction SilentlyContinue
Write-Output '=== 语法自检 ==='
& '<USER_HOME>\AppData\Local\Programs\Python\Python312\python.exe' -c "import ast;ast.parse(open(r'<LOCAL_DATA>\webchat.py',encoding='utf-8').read());print('  webchat.py 语法 OK')" 2>&1 | Select-Object -First 4
