#!/bin/bash

# ==========================================
# 1. Edit experiment knobs here each run.
# ==========================================
EXP_NAME="hook_huber_arap_w1_rot0.1"  # experiment folder (under output/)

# ----- ARAP loss on the sparse control-node graph -----
LAMBDA_ARAP=1              # node-level ARAP weight
LAMBDA_ROT=0.1                # rotation vs distance loss weight
ARAP_START_ITER=3000          # iteration when ARAP kicks in
ARAP_KNN=8                    # K for ARAP KNN on nodes (safe on ~512 pts)
ARAP_WARMUP=1000              # linear warm-up length
ARAP_DECAY_START=30000
ARAP_DECAY_END=40000
ARAP_DECAY_RATIO=0.1

# ----- AIAP loss (hardcoded in train.py: lambda=20, K=6, huber delta=0.001, start=3000) -----
# No command-line args needed — all hardcoded for best performance.

# ----- Control-node topology -----
NODE_NUM=512                  # sparse control nodes (SC-GS uses 512)
NODE_K=4                      # Gaussian -> K nearest nodes (LBS)
P2DR_KNN=8                    # K for SVD-based per-node rotation (p2dR)
USE_P2DR=true                 # enable SVD rotation (SC-GS style)

# ==========================================
# 2. Autopilot — nothing below needs edits.
# ==========================================
export CUDA_VISIBLE_DEVICES=0
OUTPUT_DIR="output/${EXP_NAME}"
mkdir -p ${OUTPUT_DIR}

echo ">>> ${EXP_NAME} | nodes=${NODE_NUM} K=${NODE_K} p2dR_K=${P2DR_KNN} | ARAP=${LAMBDA_ARAP} rot=${LAMBDA_ROT} <<<"

EXTRA_ARGS=""
if [ "${USE_P2DR}" != "true" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --no_p2dR"
fi

nvidia-smi -i 0 --query-gpu=timestamp,memory.used --format=csv -l 2 > ${OUTPUT_DIR}/vram_log.csv &
MONITOR_PID=$!

{ time python train.py -s /root/autodl-tmp/D-NeRF/hook -m ${OUTPUT_DIR} \
    --eval --is_blender \
    --lambda_arap ${LAMBDA_ARAP} \
    --lambda_rot ${LAMBDA_ROT} \
    --arap_start_iter ${ARAP_START_ITER} \
    --arap_knn ${ARAP_KNN} \
    --arap_warmup_iters ${ARAP_WARMUP} \
    --arap_decay_start ${ARAP_DECAY_START} \
    --arap_decay_end ${ARAP_DECAY_END} \
    --arap_decay_ratio ${ARAP_DECAY_RATIO} \
    --node_num ${NODE_NUM} \
    --node_K ${NODE_K} \
    --p2dR_knn ${P2DR_KNN} \
    ${EXTRA_ARGS}; } 2>&1 | tee ${OUTPUT_DIR}/terminal_log.txt

kill $MONITOR_PID

echo ">>> render test set + interpolation <<<"
python render.py -m ${OUTPUT_DIR} --mode render 2>&1 | tee ${OUTPUT_DIR}/render_log.txt
python render.py -m ${OUTPUT_DIR} --mode time

echo ">>> metrics (PSNR/SSIM/LPIPS) <<<"
python metrics.py -m ${OUTPUT_DIR} 2>&1 | tee ${OUTPUT_DIR}/evaluation_metrics.txt

echo ">>> interpolation video <<<"
ffmpeg -y -framerate 30 -pattern_type glob -i "${OUTPUT_DIR}/test/interpolate_*/renders/*.png" \
    -c:v libx264 -pix_fmt yuv420p \
    ${OUTPUT_DIR}/${EXP_NAME}_video.mp4

echo ">>> interpolation gif <<<"
ffmpeg -y -framerate 30 -pattern_type glob -i "${OUTPUT_DIR}/test/interpolate_*/renders/*.png" \
    -vf "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" -loop 0 \
    ${OUTPUT_DIR}/${EXP_NAME}_video.gif

echo ">>> ${EXP_NAME} done <<<"
