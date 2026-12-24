set -e
~/miniconda3/envs/mamba_ldcrf_env/bin/python -Bu retreat_sensor.py >logs/retreatsensor 2>&1
.venv/bin/python -Bu retreat_stats.py >logs/retreatstats 2>&1
.venv/bin/python -Bu retreat_check.py >logs/retreatcheck 2>&1
for mode in full slow;do
 .venv/bin/python -Bu retreat_view.py "$mode" >>logs/retreatview 2>&1
done
for f in ../../outputs/Retreat01-*.mp4 ../../outputs/MVP-Storm-Retreat01-*.mp4;do
 if test -f "$f"; then ffprobe -v error -count_frames -show_entries stream=width,height,r_frame_rate,duration,nb_read_frames "$f";fi
done >logs/retreatverify
