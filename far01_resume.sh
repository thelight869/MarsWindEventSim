set -e
~/miniconda3/envs/mamba_ldcrf_env/bin/python -Bu far01_sensor.py --resume >>logs/farsensor 2>&1
.venv/bin/python -Bu far01_stats.py >logs/farstats 2>&1
.venv/bin/python -Bu far01_check.py >logs/farcheck 2>&1
for mode in full slow;do
 .venv/bin/python -Bu far01_view.py "$mode" >>logs/farview 2>&1
done
for f in ../../outputs/MVP-Storm-Far01-*.mp4;do
 ffprobe -v error -count_frames -show_entries stream=width,height,r_frame_rate,duration,nb_read_frames "$f"
done >logs/farverify
