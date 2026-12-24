set -e
until test -f outputs/grain01/grain/10/events.npz;do sleep 10;done
.venv/bin/python -Bu grain_audit.py >logs/grainaudit 2>&1
.venv/bin/python -Bu grain_detail.py >logs/gdetail 2>&1
ffprobe -v error -count_frames -show_entries stream=width,height,r_frame_rate,duration,nb_read_frames ../../outputs/MVP-Storm-Grain01-detail.mp4 >logs/gdetailcheck
