set -e
~/miniconda3/envs/mamba_ldcrf_env/bin/python -Bu light_sensor.py >logs/lightsensor 2>&1
.venv/bin/python -Bu light_stats.py 10 >logs/lightstats 2>&1
for mode in full slow; do
 .venv/bin/python -Bu light_view.py "$mode" >>logs/lightview 2>&1
done
for f in ../../outputs/MVP-Storm-Light01-*.mp4; do
 ffprobe -v error -count_frames -show_entries stream=width,height,r_frame_rate,duration,nb_read_frames "$f"
done >logs/lightverify
