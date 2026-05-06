#!/bin/bash

# ==========================================
# 1. 在这里修改当前实验的参数 (每次只需改这里)
# ==========================================
EXP_NAME="hook_aiap_mse_w20_no_detach"   # 实验名称 (对应输出文件夹名)
LAMBDA_AIAP=20                 # AIAP 权重
KNN_K=6                         # KNN 邻居数
AIAP_MODE="mse"            # 计算模式: l1, mse, relative, huber
START_ITER=3000                 # 开始施加约束的迭代次数
# 如果想开启双向梯度流，在下面的 train.py 命令后加上 --aiap_no_detach 即可

# ==========================================
# 2. 自动化执行脚本 (以下内容无需任何修改)
# ==========================================
export CUDA_VISIBLE_DEVICES=0
OUTPUT_DIR="output/${EXP_NAME}"
mkdir -p ${OUTPUT_DIR}

echo ">>> 开始执行实验: ${EXP_NAME} | 模式: ${AIAP_MODE} | 权重: ${LAMBDA_AIAP} | K=${KNN_K} <<<"

# 启动显存监控
nvidia-smi -i 0 --query-gpu=timestamp,memory.used --format=csv -l 2 > ${OUTPUT_DIR}/vram_log.csv &
MONITOR_PID=$!

# 执行训练
{ time python train.py -s /root/autodl-tmp/D-NeRF/hook -m ${OUTPUT_DIR} \
    --eval --is_blender \
    --lambda_aiap ${LAMBDA_AIAP} \
    --knn_k ${KNN_K} \
    --aiap_mode ${AIAP_MODE} \
    --aiap_start_iter ${START_ITER} \
    --aiap_no_detach; } 2>&1 | tee ${OUTPUT_DIR}/terminal_log.txt

# 结束监控
kill $MONITOR_PID

# 渲染测试集与时间插值 (增加了渲染日志保存，方便查 FPS)
echo ">>> 开始渲染测试集与插值序列 <<<"
python render.py -m ${OUTPUT_DIR} --mode render 2>&1 | tee ${OUTPUT_DIR}/render_log.txt
python render.py -m ${OUTPUT_DIR} --mode time 

# 计算客观指标
echo ">>> 计算评估指标 (PSNR/SSIM/LPIPS) <<<"
python metrics.py -m ${OUTPUT_DIR} 2>&1 | tee ${OUTPUT_DIR}/evaluation_metrics.txt

echo ">>> 生成时间插值视频 <<<"
# 使用 libx264 编码器，保证极高的压缩率和全平台播放兼容性
ffmpeg -y -framerate 30 -pattern_type glob -i "${OUTPUT_DIR}/test/interpolate_*/renders/*.png" \
    -c:v libx264 -pix_fmt yuv420p \
    ${OUTPUT_DIR}/${EXP_NAME}_video.mp4

# 生成高质量调色板 GIF
echo ">>> 生成插值动作 GIF 动图 <<<"
ffmpeg -y -framerate 30 -pattern_type glob -i "${OUTPUT_DIR}/test/interpolate_*/renders/*.png" \
    -vf "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" -loop 0 \
    ${OUTPUT_DIR}/${EXP_NAME}_video.gif

echo ">>> 实验 ${EXP_NAME} 全流程执行完毕！ <<<"
# ==========================================