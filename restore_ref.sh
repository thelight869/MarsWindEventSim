#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
zipfile=${1:-V97-Linux-inputs.zip}
test "$(stat -c%s "$zipfile")" = 271557382
echo "ac6cab58f64acc56d641e684ec15f45346cfb05ea10bed10be8106c02b27e1ed  $zipfile" | sha256sum -c -
mkdir -p logs
test ! -e outputs/event97/ref
unzip -n "$zipfile"
test "$(grep -c . V97-SHA256SUMS)" = 408
sha256sum -c V97-SHA256SUMS | tee logs/inputs_$(date +%s)
test -s assets/marslab_terrain/crater/terrain.json
for f in environment_config.json camera_config.json background.npz; do test -s outputs/volume92/gust_front/$f; done
for f in events.npz replay.csv; do test -s outputs/volume92r/gust_front/$f; done
for i in $(seq 0 300);do
  id=$(printf '%06d' "$i")
  test -s outputs/volume92r/gust_front/optical_depth/$id.npy
  if ((i%3==0));then test -s outputs/volume92/gust_front/volume/$id.npz;fi
done
test "$(find outputs/volume92r/gust_front/optical_depth -name '*.npy'|wc -l)" = 301
.venv/bin/python solver97.py ref | tee logs/ref_$(date +%s)
.venv/bin/python check_ref_linux.py | tee logs/check_$(date +%s).csv
