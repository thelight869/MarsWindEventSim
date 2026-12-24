set -e
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
export TRITON_CACHE_DIR=$PWD/outputs/grain01/triton
nice -n 10 ~/miniconda3/envs/mamba_ldcrf_env/bin/python -Bu calm_run.py --resume "$@" >logs/calm01 2>&1
