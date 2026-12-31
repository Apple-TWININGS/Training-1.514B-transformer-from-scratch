#!/bin/bash
# Launch parallel downloads on 002 in background
B=/root/autodl-tmp/corpus-knowledge-cpt/_enc_build
SRC=/root/autodl-tmp/new_src
PY=/root/miniconda3/bin/python
mkdir -p $SRC/zhwiki_latest $SRC/zh_edu_v2 $B/logs
chmod +x $B/dl_par.py

if [ ! -f $B/logs/zhwiki_dl.log ] || ! pgrep -f 'zhwiki-20261201-pages-articles.xml.bz2' >/dev/null; then
  setsid nohup $PY -u $B/dl_par.py \
    'https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/20261201/zhwiki-20261201-pages-articles.xml.bz2' \
    $SRC/zhwiki_latest/zhwiki-20261201-pages-articles.xml.bz2 \
    3473127205 24 8 '' 2b4d77b3c12f0aff1cfb4e1a57846d34 \
    > $B/logs/zhwiki_dl.log 2>&1 < /dev/null &
  echo "started zhwiki download pid $!"
fi

if [ ! -f $B/logs/zh_edu_dl.log ] || ! pgrep -f 'chinese-fineweb-edu-v2' >/dev/null; then
  cat > $B/dl_zh_edu.sh <<'EOS'
#!/bin/bash
B=/root/autodl-tmp/corpus-knowledge-cpt/_enc_build
SRC=/root/autodl-tmp/new_src/zh_edu_v2
PY=/root/miniconda3/bin/python
$PY -u $B/dl_par.py 'https://hf-mirror.com/datasets/opencsg/chinese-fineweb-edu-v2/resolve/main/data/00000.parquet' $SRC/00000.parquet 973012217 8 8 4b70c1023a67fa93cef241b9f8662e435d990087cd6c73c266b1ee104affa73c ''
r1=$?
$PY -u $B/dl_par.py 'https://hf-mirror.com/datasets/opencsg/chinese-fineweb-edu-v2/resolve/main/data/00001.parquet' $SRC/00001.parquet 972126163 8 8 c22c0693d52f2d4763fc3b1a8465365057ac7281f72a8defbc39ba2a8af4d9a2 ''
r2=$?
echo "ALL_DONE r1=$r1 r2=$r2"
EOS
  chmod +x $B/dl_zh_edu.sh
  setsid nohup bash $B/dl_zh_edu.sh > $B/logs/zh_edu_dl.log 2>&1 < /dev/null &
  echo "started zh_edu download pid $!"
fi
sleep 20
echo '--- zhwiki log'; tail -3 $B/logs/zhwiki_dl.log
echo '--- zhedu log'; tail -3 $B/logs/zh_edu_dl.log
ls -la $SRC/zhwiki_latest $SRC/zh_edu_v2
df -h /root/autodl-tmp | tail -1
