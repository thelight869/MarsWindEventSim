set -e
p=~/miniconda3/envs/mamba_ldcrf_env/bin/python
if [ "$1" = control ]; then
 for f in outputs/sgs02/10/{part*.npy,checkpoint.npz};do cp -n "$f" outputs/grain01/control/10/; done
 "$p" -Bu grain_sensor.py control --resume >logs/gcontrol 2>&1
else
 "$p" -Bu grain_sensor.py grain >logs/ggrain 2>&1
fi
.venv/bin/python -Bu grain_stats.py "$1" >logs/gstats"$1" 2>&1
