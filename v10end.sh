set -e
export OPENBLAS_NUM_THREADS=1
finish_rate(){
 r=$1
 until grep -Eq '^[0-9]{5,} ' logs/v10s$r; do
    if grep -q Traceback logs/v10s$r; then exit 2;fi
    sleep 4
 done
 .venv/bin/python v10eval.py $r >logs/v10eval$r 2>&1
 .venv/bin/python v10view.py $r >logs/v10view$r 2>&1
}
for r in 120 240 480 960;do finish_rate $r & done
until test -s outputs/v10/scores120.csv && test -s outputs/v10/scores240.csv && test -s outputs/v10/scores480.csv && test -s outputs/v10/scores960.csv; do sleep 3; done
for s in slow two full decay;do .venv/bin/python v10view.py $s >logs/v10-$s 2>&1 & done
wait
