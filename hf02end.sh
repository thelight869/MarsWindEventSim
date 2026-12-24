set -eu
export OPENBLAS_NUM_THREADS=1
for f in hf02s480 hf02fast960 hf02fast1920;do
 while ! grep -Eq '^[0-9]{5,} ' logs/$f; do
   if grep -q 'Traceback' logs/$f logs/hf02; then exit 2;fi
   sleep 3
 done
done
.venv/bin/python hf02metrics.py >logs/hf02metrics 2>&1 &
a=$!
.venv/bin/python hf02view.py 0 >logs/hf02real 2>&1 &
b=$!
.venv/bin/python hf02view.py 1 >logs/hf02slow 2>&1
wait $a;wait $b
