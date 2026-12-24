set -e
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
export TRITON_CACHE_DIR=$PWD/outputs/retreat01/triton
nice -n 10 ~/miniconda3/envs/mamba_ldcrf_env/bin/python -Bu retreat_run.py --resume "$@" >logs/retreat01 2>&1
