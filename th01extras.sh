set -e
export OPENBLAS_NUM_THREADS=1
for c in 24 20 15 10 5;do
 until test -f outputs/th01/$c/events.npz;do sleep 4;done
done
.venv/bin/python -u th01figure.py
.venv/bin/python -u th01timeline.py
