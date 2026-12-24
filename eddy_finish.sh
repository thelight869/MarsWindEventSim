set -e
~/miniconda3/envs/mamba_ldcrf_env/bin/python -Bu eddy_sensor.py >logs/eddysensor 2>&1
.venv/bin/python -Bu eddy_stats.py 10 >logs/eddystats 2>&1
for mode in full slow; do
 .venv/bin/python -Bu eddy_view.py "$mode" >>logs/eddyview 2>&1
done
for f in ../../outputs/MVP-Storm-SGS02-*.mp4; do
 ffprobe -v error -count_frames -show_entries stream=width,height,r_frame_rate,duration,nb_read_frames "$f"
done >logs/eddyverify
