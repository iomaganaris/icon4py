#!/usr/bin/bash
#SBATCH --job-name=init_opt_icon4py_warm_bubble
#SBATCH --account=csstaff
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --uenv=icon/26.7
#SBATCH --view=default
##SBATCH --uenv-passthrough=use

source $(pwd)/.venv/bin/activate || { echo "Venv activation failed"; exit 1; }

# MPI related variables
export MPICH_GPU_SUPPORT_ENABLED=1
export CUDA_BUFFER_PAGE_IN_THRESHOLD_MS=0.001
export FI_CXI_SAFE_DEVMEM_COPY_THRESHOLD=0
export FI_CXI_RX_MATCH_MODE=software
export FI_MR_CACHE_MONITOR=disabled

# GT4Py related variables
export GT4PY_BUILD_CACHE_LIFETIME=PERSISTENT
export GT4PY_BUILD_CACHE_DIR="torus_100000mx100000m_res100m_danielbenchmark_gt4py_cache_${SLURM_NNODES}nodes_benchmark_nvtx"
export GT4PY_UNSTRUCTURED_HORIZONTAL_HAS_UNIT_STRIDE="1"
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/user-environment/linux-neoverse_v2/nvhpc-26.1-eyhld4lfk55ld66egsyukpzmvejqlqa2/Linux_aarch64/26.1/compilers/lib
export CC=$(which gcc)
export CXX=$(which g++)
export MPICH_CC=$(which gcc)
export MPICH_CXX=$(which g++)
export GHEX_USE_GPU=ON
export GHEX_GPU_TYPE=NVIDIA
export GHEX_GPU_ARCH=90
export GHEX_TRANSPORT_BACKEND=MPI
export PYTHONOPTIMIZE=2
export GT4PY_SKIP_DACE_WARNINGS=1
export GT4PY_BUILD_JOBS=${SLURM_CPUS_PER_TASK}
# profiling
export GT4PY_ADD_GPU_TRACE_MARKERS=1

# Experiment related variables
export INPUT_GRID=/capstor/scratch/cscs/cong/icon4py/testdata/grids/torus_100000mx100000m_res100m/torus_100000mx100000m_res100m.nc
# export INPUT_GRID=/capstor/scratch/cscs/cong/icon4py/testdata/grids/torus_100000mx100000m_res500m/torus_100000mx100000m_res500m.nc
# export INPUT_GRID=/capstor/scratch/cscs/cong/icon4py/testdata/grids/torus_100000mx100000m_res5000m/torus_100000mx100000m_res5000m.nc
export CONFIG_FILE=$(pwd)/warm_bubble_noIO.yaml
export ICON4PY_DRIVER_LOGGING_LEVEL="warning"
GIBS_EXTERNAL=48
export ICON4PY_BACKEND_WORKSPACE_SIZE=$((${GIBS_EXTERNAL}*1073741824)) # GIBS_EXTERNAL Gib external workspace storage per device

if [[ ! -d ${GT4PY_BUILD_CACHE_DIR} ]]; then
    srun --cpu-bind=cores --gres-flags=allow-task-sharing bash -c 'export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID; export CUPY_CACHE_DIR=$(pwd)/cupy_cache/rank_$SLURM_PROCID; $(pwd)/.venv/bin/python $(pwd)/model/driver/src/icon4py/model/driver/main.py --config-file-path ${CONFIG_FILE} --grid-file-path $INPUT_GRID --icon4py-backend dace_gpu --log-level warning; true'
fi

export NSYS_REPORT_DIR="nsys_reports_600steps"
mkdir -p ${NSYS_REPORT_DIR}
export ICON4PY_PROFILE_MARKERS=nvtx
export GT4PY_BUILD_JOBS_MODE=thread
srun --cpu-bind=cores --gres-flags=allow-task-sharing bash --noprofile -c 'export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID; export CUPY_CACHE_DIR=$(pwd)/cupy_cache/rank_$SLURM_PROCID; \
    nsys profile \
        --trace=nvtx,cuda,mpi \
        --mpi-impl=mpich \
        --wait=primary \
        --sample=none \
        --force-overwrite=true \
        -o ${NSYS_REPORT_DIR}/${GT4PY_BUILD_CACHE_DIR}_rank%q{SLURM_PROCID} \
    $(pwd)/.venv/bin/python $(pwd)/model/driver/src/icon4py/model/driver/main.py --config-file-path ${CONFIG_FILE} --grid-file-path $INPUT_GRID --icon4py-backend dace_gpu --log-level warning; true'
