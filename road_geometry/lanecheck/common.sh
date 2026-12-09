#!/bin/bash
# Biến và hàm dùng chung cho train.sh, lc.sh, ev.sh, diag.sh (source, không chạy riêng).
# Cùng bố cục với server/paper_run.py: model ghi vào work/paper_084_r13, mask đường lấy ở assets/ (push_to_server.ps1 gửi).
R=~/splatad_paper
PY=$R/envs/splatad/bin/python
TPY=$R/envs/tools/bin/python; [ -x "$TPY" ] || TPY=$PY
WORK=$R/work/paper_084_r13
export CUDA_HOME=$R/envs/splatad
export PATH=$CUDA_HOME/bin:$PATH
unset NVCC_PREPEND_FLAGS
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:256}

# Mask đường SegFormer đã dùng cho r1, r13: assets/ (push_to_server.ps1), hoặc bản paper_run.py đã chép vào work/
MASKS=$R/assets/road_masks_084.npz
[ -f "$MASKS" ] || MASKS=$WORK/road_masks_084.npz
# Ô đường + bản đồ độ cao của r13 (do lần train ghi), chép vào ~/splatad_paper/lanecheck
PRIOR=$R/lanecheck/road_prior.npz

need_masks() {
  [ -f "$MASKS" ] && return 0
  echo ">>> LỖI: thiếu mask đường ($R/assets/road_masks_084.npz). Đẩy mã kèm assets: road_geometry\\server\\push_to_server.ps1"
  exit 1
}

need_prior() {
  [ -f "$PRIOR" ] && return 0
  echo ">>> LỖI: thiếu $PRIOR. Chép từ run r13 đã train:"
  echo "    cp $WORK/logs/r13/road_prior.npz $R/lanecheck/"
  exit 1
}

# Chọn GPU còn trống nhiều nhất (giữ nguyên nếu CUDA_VISIBLE_DEVICES đã đặt sẵn)
pick_gpu() {
  if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
                           | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
  fi
  export CUDA_VISIBLE_DEVICES
  TORCH_CUDA_ARCH_LIST=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES")
  export TORCH_CUDA_ARCH_LIST
  echo ">>> GPU $CUDA_VISIBLE_DEVICES (còn trống $(nvidia-smi --query-gpu=memory.free --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"), compute $TORCH_CUDA_ARCH_LIST)"
}
