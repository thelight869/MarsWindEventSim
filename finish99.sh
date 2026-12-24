#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
for ((i=0;i<1200;i++));do
 if test "$(grep -c '^IEBCS ' logs/opt99 || true)" -eq 2;then
    .venv/bin/python -u score99.py pair01 >logs/score99 2>&1
    .venv/bin/python -u view99.py dual >logs/dual99 2>&1
    exit
 fi
 if grep -q 'Traceback' logs/opt99;then exit 2;fi
 sleep 2
done
exit 3
