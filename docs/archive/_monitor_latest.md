# 巡检 · 第 16 轮 · 2026-10-13 17:09:50

## 服务器

- 链进程数：**0**（10 条链，每条 2–3 行，18–30 都正常；**少于 10 才有问题**）
- 当前：(不在训练)
- GPU：    磁盘：

> ⚠️ **链进程少于 10 条** —— 有链死了。

- 网页版：HTTP 200，19820 字节 ✅

## 服务器上新增的 .pt

```
python.exe : 杩炴帴 connect.nma1.seetacloud.com:15553 澶辫触锛堥噸璇?5 娆★級锛歔Errno None] Unable to connect to port 15553 on 36.137
.238.251
所在位置 D:\my_projects\_dsh_gpu\_monitor.ps1:81 字符: 14
+ ...    $newpt = & $PY (Join-Path $G 'ssh_run.py') --env $ENV -f (Join-Pat ...
+                 ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : NotSpecified: (杩炴帴 connect.nma... 36.137.238.251:String) [], RemoteException
    + FullyQualifiedErrorId : NativeCommandError
```
