#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src/track3:${REPO_ROOT}/src/plan_b:${PYTHONPATH:-}"
export PI05_TRACK3_ROOT="${PI05_TRACK3_ROOT:-${REPO_ROOT}/workspace/track3}"
export PI05_PLAN_B_ROOT="${PI05_PLAN_B_ROOT:-${REPO_ROOT}/workspace/plan_b}"
export PI05_BASE_CKPT="${PI05_BASE_CKPT:-${REPO_ROOT}/checkpoints/pi05_base}"
export PI05_DATASET_ROOT="${PI05_DATASET_ROOT:-${REPO_ROOT}/data/final80-v2-fast-p34-r2}"
export PI05_SIDECAR_DIR="${PI05_SIDECAR_DIR:-${REPO_ROOT}/data/data_fast_p34_r2_sidecar}"
export PI05_INIT_EXPORT="${PI05_INIT_EXPORT:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTHONUNBUFFERED=1

STOP_STEP="${1:-1500}"
if [ "$#" -gt 0 ]; then
  shift
fi
EXTRA_ARGS=("$@")

PY="${PI05_PYTHON:-python3}"
RUN_DIR="${PI05_RUN_DIR:-${REPO_ROOT}/runs/stage2-80ep-full8-fast-p34-r6-1500steps}"
EPISODES_FILE="${PI05_EPISODES_FILE:-${REPO_ROOT}/configs/episodes_80.txt}"
mapfile -t EPISODES < <(grep -v '^[[:space:]]*#' "$EPISODES_FILE" | tr '\n' ' ')

INIT_ARGS=()
if [ -n "${PI05_INIT_EXPORT}" ]; then
  INIT_ARGS=(--init-from-export "${PI05_INIT_EXPORT}" --init-weights ema)
fi
for arg in "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; do
  if [[ "$arg" == "--resume" || "$arg" == --warm-start-export* ]]; then
    INIT_ARGS=()
    break
  fi
done

exec "$PY" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" \
  "${REPO_ROOT}/src/track3/train_track3_full_fast.py" \
  --train \
  "${INIT_ARGS[@]}" \
  --dataset "${PI05_DATASET_ROOT}" \
  --sidecar-dir "${PI05_SIDECAR_DIR}" \
  --episodes ${EPISODES[*]} \
  --stages 1 2 3 4 5 6 7 8 \
  --prompts "${REPO_ROOT}/configs/pair_prompts.json" \
  --phase-weights "${REPO_ROOT}/configs/phase_weights_stage2_r6.json" \
  --pair-weights 1.8,1.5,2.6,2.6 \
  --state-noise-std 0.002 \
  --hand-noise-std 0.008 \
  --zero-state-velocities \
  --trim-static-frames \
  --trim-horizon-slots 8 \
  --final-settle-cap 0.04 \
  --base-cam-dropout 0.25 \
  --image-aug \
  --micro-batch-size 2 \
  --grad-accum 4 \
  --bf16-reduce \
  --offload-adam \
  --no-foreach-optim \
  --ema-every 4 \
  --total-steps 1500 \
  --warmup-steps 60 \
  --save-steps 0 \
  --save-at-steps 1000,1250 \
  --stop-step "$STOP_STEP" \
  --lr 8.0e-6 \
  --grad-clip 1.0 \
  --ema-decay 0.975 \
  --seed 6042 \
  --output "$RUN_DIR" \
  "${EXTRA_ARGS[@]}"
