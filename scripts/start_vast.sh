#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/workspace/YoFaSoShop_AIService"
BAKED_APP="/opt/yofaso-ai"
BAKED_WEIGHTS="/opt/yofaso-weights"

mkdir -p "$APP_DIR"

# 1. Nạp mã nguồn từ /opt/yofaso-ai nếu /workspace đang trống (máy mới hoặc volume mới gắn)
#    KHÔNG ghi đè nếu /workspace đã có code (giữ nguyên code bạn vừa sync_to_gpu.ps1 hoặc sau khi Stop/Start)
if [ ! -f "$APP_DIR/api/main.py" ] && [ -d "$BAKED_APP" ]; then
  echo "[BOOT] Sao chep ma nguon YoFaSo AI tu $BAKED_APP -> $APP_DIR ..."
  cp -a "$BAKED_APP/." "$APP_DIR/"
fi

cd "$APP_DIR"
mkdir -p "$APP_DIR/data/runtime" "$APP_DIR/weights/sam2"

# 2. Gắn sẵn 3 file weight nhẹ đã bake trong image (474 MB) nếu chưa có trong /workspace
if [ -f "$BAKED_WEIGHTS/deepfashion2_yolov8s-seg.pt" ] && [ ! -e "$APP_DIR/weights/deepfashion2_yolov8s-seg.pt" ]; then
  ln -s "$BAKED_WEIGHTS/deepfashion2_yolov8s-seg.pt" "$APP_DIR/weights/deepfashion2_yolov8s-seg.pt"
fi
if [ -f "$BAKED_WEIGHTS/yolo26s-pose.pt" ] && [ ! -e "$APP_DIR/weights/yolo26s-pose.pt" ]; then
  ln -s "$BAKED_WEIGHTS/yolo26s-pose.pt" "$APP_DIR/weights/yolo26s-pose.pt"
fi
if [ -f "$BAKED_WEIGHTS/sam2/sam2.1_l.pt" ] && [ ! -e "$APP_DIR/weights/sam2/sam2.1_l.pt" ]; then
  ln -s "$BAKED_WEIGHTS/sam2/sam2.1_l.pt" "$APP_DIR/weights/sam2/sam2.1_l.pt"
fi

# 3. Xác định chính xác trình thông dịch Python đã cài PyTorch CUDA 12.6
if [ -f "/opt/yofaso-python" ] && [ -x "$(cat /opt/yofaso-python)" ]; then
  PYTHON_BIN="$(cat /opt/yofaso-python)"
elif [ -x "/venv/main/bin/python" ]; then
  PYTHON_BIN="/venv/main/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi
echo "[BOOT] Python GPU: $PYTHON_BIN"

# 4. Tạo file .env từ Environment Variables của Vast.ai Template (nếu chưa có .env thủ công)
if [ ! -f "$APP_DIR/.env" ]; then
  if [ -n "${AI_INTERNAL_API_KEY:-}" ]; then
    echo "[BOOT] Sinh $APP_DIR/.env tu bien moi truong Vast.ai Template..."
    cat > "$APP_DIR/.env" <<EOF
APP_ENV=${APP_ENV:-development}
AI_MODE=${AI_MODE:-real}
EMBEDDED_WORKER=${EMBEDDED_WORKER:-false}
EXPOSE_DOCS=${EXPOSE_DOCS:-true}
AI_INTERNAL_API_KEY=${AI_INTERNAL_API_KEY}
VTON_PROVIDER=${VTON_PROVIDER:-genlook}
FAL_KEY=${FAL_KEY:-}
FASHN_ENDPOINT=${FASHN_ENDPOINT:-fal-ai/fashn/tryon/v1.6}
FASHN_MODE=${FASHN_MODE:-quality}
FASHN_GARMENT_PHOTO_TYPE=${FASHN_GARMENT_PHOTO_TYPE:-auto}
FASHN_MODERATION_LEVEL=${FASHN_MODERATION_LEVEL:-permissive}
FASHN_SEGMENTATION_FREE=${FASHN_SEGMENTATION_FREE:-true}
FASHN_NUM_SAMPLES=${FASHN_NUM_SAMPLES:-1}
GENLOOK_API_KEY=${GENLOOK_API_KEY:-}
GENLOOK_CROP=${GENLOOK_CROP:-false}
GENLOOK_RESOLUTION=${GENLOOK_RESOLUTION:-default}
GENLOOK_WATERMARK=${GENLOOK_WATERMARK:-false}
GENLOOK_AI_LABEL=${GENLOOK_AI_LABEL:-false}
GENLOOK_USE_REFERENCE_IMAGE=${GENLOOK_USE_REFERENCE_IMAGE:-true}
GENLOOK_OUTERWEAR_LAYER_ENABLED=${GENLOOK_OUTERWEAR_LAYER_ENABLED:-false}
GENLOOK_PRESERVE_BOTTOM_LAYER_ENABLED=${GENLOOK_PRESERVE_BOTTOM_LAYER_ENABLED:-false}
GENLOOK_BLEED_GUARD_ENABLED=${GENLOOK_BLEED_GUARD_ENABLED:-true}
GENLOOK_BLEED_DELTA_E=${GENLOOK_BLEED_DELTA_E:-16.0}
HF_TOKEN=${HF_TOKEN:-}
VISION_DEVICE=${VISION_DEVICE:-cuda}
ENABLE_SAM2=${ENABLE_SAM2:-true}
RUNTIME_DIR=$APP_DIR/data/runtime
DEEPFASHION_WEIGHTS=$APP_DIR/weights/deepfashion2_yolov8s-seg.pt
POSE_WEIGHTS=$APP_DIR/weights/yolo26s-pose.pt
SAM2_WEIGHTS=$APP_DIR/weights/sam2/sam2.1_l.pt
HF_HOME=$APP_DIR/.cache/huggingface
EOF
  else
    echo "[BOOT] Chua truyen AI_INTERNAL_API_KEY qua Template -> khoi tao .env mac dinh bang init_env.py"
    "$PYTHON_BIN" scripts/init_env.py
    sed -i 's/^AI_MODE=.*/AI_MODE=real/' "$APP_DIR/.env"
    sed -i 's/^EMBEDDED_WORKER=.*/EMBEDDED_WORKER=false/' "$APP_DIR/.env"
  fi
fi

# 5. Kiểm tra đủ 3 file weight nhẹ (SAM 2.1 Large, DeepFashion2, YOLO26-Pose — đã symlink sẵn từ /opt/yofaso-weights; chỉ tải nếu thiếu)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PYTHON_BIN" scripts/setup_gpu_models.py

# 6. Khởi động 2 tiến trình (FastAPI + GPU Worker) trong tmux session cố định tên "yofaso"
LISTEN_HOST="${AI_LISTEN_HOST:-127.0.0.1}"
LISTEN_PORT="${AI_LISTEN_PORT:-8000}"

tmux kill-session -t yofaso 2>/dev/null || true
pkill -TERM -f "uvicorn api\.main:app" 2>/dev/null || true
pkill -TERM -f "workers\.runner" 2>/dev/null || true
pkill -TERM -f "multiprocessing\.spawn" 2>/dev/null || true
for _ in 1 2 3 4 5; do
  pgrep -f "workers\.runner|uvicorn api\.main:app" >/dev/null 2>&1 || break
  sleep 1
done
pkill -KILL -f "uvicorn api\.main:app" 2>/dev/null || true
pkill -KILL -f "workers\.runner" 2>/dev/null || true
pkill -KILL -f "multiprocessing\.spawn" 2>/dev/null || true
tmux new-session -d -s yofaso -n api \
  "cd $APP_DIR && $PYTHON_BIN -m uvicorn api.main:app --host $LISTEN_HOST --port $LISTEN_PORT --workers 1 2>&1 | tee -a /workspace/ai-api.log"
tmux new-window -t yofaso -n worker \
  "cd $APP_DIR && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PYTHON_BIN -m workers.runner 2>&1 | tee -a /workspace/ai-worker.log"

echo "[OK] YoFaSo AI Service dang chay trong tmux 'yofaso' ($LISTEN_HOST:$LISTEN_PORT). Xem log: tmux attach -t yofaso"
