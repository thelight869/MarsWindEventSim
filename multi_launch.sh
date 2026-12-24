set -e
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
export TRITON_CACHE_DIR=$PWD/outputs/light02/triton
nice -n 10 ~/miniconda3/envs/mamba_ldcrf_env/bin/python -Bu multi_run.py "$@" >logs/multi02 2>&1
