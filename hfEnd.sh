set -eu
export OPENBLAS_NUM_THREADS=1
for i in 30 120 240 480; do
 while ! test -e outputs/hf01/IEBCS$i.npz || ! grep -Eq '^[0-9]{5,} ' logs/hfs$i;do
    if grep -q Traceback logs/hfs$i logs/hf01;then exit 1;fi
    sleep 3
 done
 .venv/bin/python hfStats.py $i >logs/hfst$i 2>&1 &
done
.venv/bin/python -u hfView.py >logs/hfview 2>&1
wait
