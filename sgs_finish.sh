set -e
~/miniconda3/envs/mamba_ldcrf_env/bin/python -Bu sgs_sensor.py >logs/sgssensor 2>&1
.venv/bin/python -Bu sgs_stats.py 10 >logs/sgsstats 2>&1
for mode in full slow; do
 .venv/bin/python -Bu sgs_view.py "$mode" >>logs/sgsview 2>&1
done
for f in ../../outputs/MVP-Storm-SGS01-*.mp4; do
 ffprobe -v error -count_frames -show_entries stream=width,height,r_frame_rate,duration,nb_read_frames "$f"
done >logs/sgsverify
