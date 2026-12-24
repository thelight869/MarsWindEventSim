set -e
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
export TRITON_CACHE_DIR=$PWD/outputs/tail01/triton
nice -n 10 ~/miniconda3/envs/mamba_ldcrf_env/bin/python -Bu tail_run.py --resume "$@" >>logs/tail01b 2>&1
