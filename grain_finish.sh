set -e
for k in control grain;do
 until grep -q '2ms complete' logs/gstats"$k" 2>/dev/null; do sleep 5; done
done
.venv/bin/python -Bu grain_compare.py >logs/graincompare 2>&1
for mode in full slow;do
 .venv/bin/python -Bu grain_view.py "$mode" >>logs/grainview 2>&1
done
for f in ../../outputs/MVP-Storm-Grain01-*.mp4;do
 ffprobe -v error -count_frames -show_entries stream=width,height,r_frame_rate,duration,nb_read_frames "$f"
done >logs/grainverify
