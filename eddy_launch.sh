set -e
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
export TRITON_CACHE_DIR=$PWD/outputs/sgs02/triton
nice -n 10 ~/miniconda3/envs/mamba_ldcrf_env/bin/python -Bu eddy_run.py "$@" >logs/eddy02 2>&1
