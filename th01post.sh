set -e
export OPENBLAS_NUM_THREADS=1
for c in 24 20 15 10 5;do
 until test -f outputs/th01/$c/events.npz;do sleep 3;done
 if test "$c" != 24;then .venv/bin/python -u th01stats.py $c >logs/th01stat$c 2>&1 & fi
done
until test -f outputs/th01/rgb/99.npy;do sleep 2;done
for m in full 2ms; do .venv/bin/python -u th01view.py $m >logs/th01view$m 2>&1 & done
wait
