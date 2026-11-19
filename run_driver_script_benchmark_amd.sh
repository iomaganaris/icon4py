#!/usr/bin/bash --noprofile
#SBATCH --job-name=init_opt_icon4py_warm_bubble
#SBATCH --account=csstaff
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
##SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=48
#SBATCH --partition=mi300
#SBATCH --reservation=cscs
#SBATCH --time=04:00:00
#SBATCH --uenv=prgenv-gnu/7.2.3:v1
#SBATCH --view=default
##SBATCH --uenv-passthrough=use

source setup_amd_env.sh || { echo "setup_amd_env.sh failed"; exit 1; }

source $(pwd)/venv_mi300/bin/activate || { echo "Venv activation failed"; exit 1; }

# MPI related variables
export MPICH_GPU_SUPPORT_ENABLED=1
export CUDA_BUFFER_PAGE_IN_THRESHOLD_MS=0.001
export FI_CXI_SAFE_DEVMEM_COPY_THRESHOLD=0
export FI_CXI_RX_MATCH_MODE=software
export FI_MR_CACHE_MONITOR=disabled
export HSA_ENABLE_IPC_MODE_LEGACY=1
export AMD_COMGR_CACHE=0

# GT4Py related variables
export GT4PY_BUILD_CACHE_LIFETIME=PERSISTENT
export GT4PY_BUILD_CACHE_DIR="torus_100000mx100000m_res100m_danielbenchmark_gt4py_cache_${SLURM_NNODES}nodes_benchmark_roctx"
export GT4PY_UNSTRUCTURED_HORIZONTAL_HAS_UNIT_STRIDE="1"
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/user-environment/linux-neoverse_v2/nvhpc-26.1-eyhld4lfk55ld66egsyukpzmvejqlqa2/Linux_aarch64/26.1/compilers/lib

export PYTHONOPTIMIZE=2
export GT4PY_SKIP_DACE_WARNINGS=1
export GT4PY_BUILD_JOBS=${SLURM_CPUS_PER_TASK}
export GT4PY_KEEP_DACE_BUILD_FILES="1"
# profiling
export GT4PY_ADD_GPU_TRACE_MARKERS=1

# Experiment related variables
export INPUT_GRID=/capstor/scratch/cscs/cong/icon4py/testdata/grids/torus_100000mx100000m_res100m/torus_100000mx100000m_res100m.nc
# export INPUT_GRID=/capstor/scratch/cscs/cong/icon4py/testdata/grids/torus_100000mx100000m_res500m/torus_100000mx100000m_res500m.nc
# export INPUT_GRID=/capstor/scratch/cscs/cong/icon4py/testdata/grids/torus_100000mx100000m_res5000m/torus_100000mx100000m_res5000m.nc
export CONFIG_FILE=$(pwd)/warm_bubble_noIO.yaml
export ICON4PY_DRIVER_LOGGING_LEVEL="warning"
GIBS_EXTERNAL=64
export ICON4PY_BACKEND_WORKSPACE_SIZE=$((${GIBS_EXTERNAL}*1073741824)) # GIBS_EXTERNAL Gib external workspace storage per device

if [[ ! -d ${GT4PY_BUILD_CACHE_DIR} ]]; then
srun --cpu-bind=cores bash -c 'export HIP_VISIBLE_DEVICES=$SLURM_LOCALID; export CUPY_CACHE_DIR=$(pwd)/rocm_cupy_cache/rank_$SLURM_PROCID; $(pwd)/venv_mi300/bin/python $(pwd)/model/driver/src/icon4py/model/driver/main.py --config-file-path ${CONFIG_FILE} --grid-file-path $INPUT_GRID --icon4py-backend dace_gpu --log-level warning; true'
fi

export ROCPROF_OUTPUT_DIR=rocprof_reports_600steps
mkdir -p ${ROCPROF_OUTPUT_DIR}
export ICON4PY_PROFILE_MARKERS=roctx
export GT4PY_BUILD_JOBS_MODE=thread
srun --cpu-bind=cores bash --noprofile -c 'export HIP_VISIBLE_DEVICES=$SLURM_LOCALID; export CUPY_CACHE_DIR=$(pwd)/rocm_cupy_cache/rank_$SLURM_PROCID; \
    rocprofv3 --kernel-trace on --marker-trace on --rccl-trace on --output-format pftrace -o ${ROCPROF_OUTPUT_DIR}/${GT4PY_BUILD_CACHE_DIR}_rank${SLURM_PROCID} --perfetto-buffer-size 2097152 --perfetto-shmem-size-hint 16384 --perfetto-buffer-fill-policy discard -- \
        $(pwd)/venv_mi300/bin/python $(pwd)/model/driver/src/icon4py/model/driver/main.py --config-file-path ${CONFIG_FILE} --grid-file-path $INPUT_GRID --icon4py-backend dace_gpu --log-level warning; true'
