#!/bin/bash
#SBATCH --job-name=ray-gfootball
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --gres=gpu:2
#SBATCH --time=3-00:00:00
#SBATCH --output=/home/john/ray_gfootball/.worktrees/dreamer/lake/ray/ray-%j.log
set -euo pipefail
ENV_DIR=/home/john/miniforge/envs/football-dev
LOG_DIR=/home/john/ray_gfootball/.worktrees/dreamer/lake/ray
NUM_GPUS=${SLURM_GPUS_ON_NODE:-2}
STATE_FILE=$LOG_DIR/current.env
GPU_CSV=$LOG_DIR/gpu_${SLURM_JOB_ID}.csv
OBJECT_STORE_GB=8
MEM_GB=$(( ${SLURM_MEM_PER_NODE:-262144} / 1024 ))
HEAP_GB=$(( MEM_GB - OBJECT_STORE_GB - 16 ))
export PATH=$ENV_DIR/bin:$PATH
unset PYTHONNOUSERSITE PYTHONPATH
RAY=$ENV_DIR/bin/ray
OFFSET=$(( SLURM_JOB_ID % 500 ))
GCS_PORT=$(( 20000 + OFFSET ))
DASHBOARD_PORT=$(( 21000 + OFFSET ))
TMP_DIR=/tmp/ray_${SLURM_JOB_ID}
SMI_PID=""
cleanup() {
    [ -n "$SMI_PID" ] && kill "$SMI_PID" >/dev/null 2>&1 || true
    rm -rf "$TMP_DIR"
    grep -q "RAY_SLURM_JOB_ID=${SLURM_JOB_ID}" "$STATE_FILE" 2>/dev/null && rm -f "$STATE_FILE"
}
trap cleanup EXIT
mkdir -p "$LOG_DIR"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader,nounits -l 30 > "$GPU_CSV" &
SMI_PID=$!
cat > "$STATE_FILE" <<EOT
RAY_SLURM_JOB_ID=${SLURM_JOB_ID}
RAY_ADDRESS=127.0.0.1:${GCS_PORT}
RAY_DASHBOARD=http://127.0.0.1:${DASHBOARD_PORT}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}
GPU_CSV=${GPU_CSV}
EOT
cat "$STATE_FILE"
export RAY_JOB_START_TIMEOUT_SECONDS=604800
"$RAY" start --head --block --port="$GCS_PORT" \
    --include-dashboard=true --dashboard-host=127.0.0.1 --dashboard-port="$DASHBOARD_PORT" \
    --ray-client-server-port=$(( 22000 + OFFSET )) --dashboard-agent-listen-port=$(( 23000 + OFFSET )) --dashboard-agent-grpc-port=$(( 24000 + OFFSET )) \
    --metrics-export-port=$(( 25000 + OFFSET )) --runtime-env-agent-port=$(( 26000 + OFFSET )) \
    --node-manager-port=$(( 27000 + OFFSET )) --object-manager-port=$(( 28000 + OFFSET )) \
    --min-worker-port=$(( 30000 + (SLURM_JOB_ID % 16) * 2000 )) --max-worker-port=$(( 31999 + (SLURM_JOB_ID % 16) * 2000 )) \
    --num-cpus="$SLURM_CPUS_PER_TASK" --num-gpus="$NUM_GPUS" --resources="{\"gpu_gb\": $(( 80 * NUM_GPUS ))}" \
    --memory=$(( HEAP_GB * 1024**3 )) --object-store-memory=$(( OBJECT_STORE_GB * 1024**3 )) --temp-dir="$TMP_DIR"
