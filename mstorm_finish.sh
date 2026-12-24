set -eu
export OPENBLAS_NUM_THREADS=1
until grep -Eq '^[0-9]{5,} ' logs/mstorm_sensor;do
 if grep -q Traceback logs/mstorm_sensor logs/mstorm; then exit 2; fi
 sleep 2
done
.venv/bin/python mstorm_view.py >logs/mstorm_view 2>&1 &
a=$!
.venv/bin/python mstorm_more.py compare >logs/mstorm_compare 2>&1 &
b=$!
.venv/bin/python mstorm_more.py slow >logs/mstorm_slow 2>&1 &
c=$!
.venv/bin/python mstorm_eval.py 240 >logs/mstorm_eval 2>&1
wait $a;wait $b;wait $c
.venv/bin/python mstorm_media.py 240 240-views compare 2ms >logs/mstorm_media 2>&1
