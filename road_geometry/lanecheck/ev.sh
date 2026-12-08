#!/bin/bash
# Đo chất lượng ảnh của model đã train (chạy trên server, nên trong tmux), CÙNG cách đã đo r1 (paper_run.py):
#   bash ev.sh r13           mỗi model: render_eval.py (PSNR/SSIM/LPIPS frame eval + FID ảnh dịch làn 2/3 m)
#                            + nvs_check.py (PSNR vùng đường / ngoài đường, PSNR dịch làn 0-3 m so với ảnh thật warp, lidar)
#   bash ev.sh show          in lại PSNR/SSIM/LPIPS đã có
# Kết quả nhỏ: ~/splatad_paper/lanecheck/eval/<model>/{metrics.json, nvs/nvs.json, log_*.txt}; kéo về bằng lanecheck.ps1 -Pull.
# Ảnh PNG tạm (vài GB/model) để ở ~/splatad_paper/work/paper_084_r6/eval_tmp và bị xoá sau khi đo xong.
# Model đã có kết quả thì bỏ qua (xoá eval/<model>/metrics.json hoặc eval/<model>/nvs/nvs.json để đo lại).
cd ~/splatad_paper/lanecheck || { echo ">>> LỖI: chưa có ~/splatad_paper/lanecheck"; exit 1; }
R=~/splatad_paper
PY=$R/envs/splatad/bin/python
export CUDA_HOME=$R/envs/splatad
export PATH=$CUDA_HOME/bin:$PATH
unset NVCC_PREPEND_FLAGS
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
MASKS=$R/work/paper_084_r5/road_masks_084.npz
PRIOR=$PWD/road_prior.npz
TMP=$R/work/paper_084_r6/eval_tmp

if [ "$1" = "show" ]; then
  for m in eval/*/metrics.json; do [ -f "$m" ] || continue
    "$PY" -c "import json,sys; d=json.load(open(sys.argv[1]))['metrics']; print(sys.argv[2].ljust(4), ' '.join(f'{k} {d[k]:.4f}' for k in ('psnr','ssim','lpips','lane_shift_2_fid','lane_shift_3_fid') if k in d))" "$m" "$(basename "$(dirname "$m")")"
  done; exit 0
fi
[ $# -ge 1 ] || { sed -n 2,8p "$0"; exit 1; }
[ -f "$MASKS" ] && [ -f "$PRIOR" ] || { echo ">>> LỖI: thiếu $MASKS hoặc $PRIOR"; exit 1; }

if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
  CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
                         | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
fi
export CUDA_VISIBLE_DEVICES
export TORCH_CUDA_ARCH_LIST=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES")
echo ">>> GPU $CUDA_VISIBLE_DEVICES (còn trống $(nvidia-smi --query-gpu=memory.free --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"))"

fail=0
for m in "$@"; do
  CFG=$(bash find_cfg.sh "$m")
  [ -n "$CFG" ] || { echo ">>> LỖI $m: không thấy checkpoint bước 30000"; fail=1; continue; }
  D=eval/$m; mkdir -p "$D"
  if [ ! -f "$D/metrics.json" ]; then
    echo ">>> [$m] 1/2 render_eval (PSNR/SSIM/LPIPS + FID dịch làn) bắt đầu $(date +%H:%M) ..."
    rm -rf "$TMP/$m"
    if "$PY" -u render_eval.py --load-config "$CFG" --out "$TMP/$m" > "$D/log_render_eval.txt" 2>&1 \
       && [ -f "$TMP/$m/metrics.json" ]; then
      cp "$TMP/$m/metrics.json" "$D/metrics.json"
      echo ">>> [$m] 1/2 xong $(date +%H:%M)"
    else
      echo ">>> [$m] 1/2 LỖI. 20 dòng cuối $PWD/$D/log_render_eval.txt:"; tail -20 "$D/log_render_eval.txt"; fail=1
    fi
    rm -rf "$TMP/$m"
  else echo ">>> [$m] 1/2 đã có $D/metrics.json, bỏ qua"; fi
  if [ ! -f "$D/nvs/nvs.json" ]; then
    echo ">>> [$m] 2/2 nvs_check (PSNR theo vùng + dịch làn) bắt đầu $(date +%H:%M) ..."
    if "$PY" -u nvs_check.py render --load-config "$CFG" --label "$m" --prior "$PRIOR" --masks "$MASKS" \
         --out "$D/nvs" > "$D/log_nvs.txt" 2>&1 && [ -f "$D/nvs/nvs.json" ]; then
      echo ">>> [$m] 2/2 xong $(date +%H:%M)"
    else
      echo ">>> [$m] 2/2 LỖI. 20 dòng cuối $PWD/$D/log_nvs.txt:"; tail -20 "$D/log_nvs.txt"; fail=1
    fi
  else echo ">>> [$m] 2/2 đã có $D/nvs/nvs.json, bỏ qua"; fi
done
echo
if [ $fail -eq 0 ]; then echo "=================== XONG đo ảnh: $* ==================="
else echo "=================== CÓ LỖI (xem trên) ==================="; fi
bash "$0" show
echo "Kéo về máy: powershell -ExecutionPolicy Bypass -File road_geometry\lanecheck\lanecheck.ps1 -Pull"
