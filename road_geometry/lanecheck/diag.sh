#!/bin/bash
# Đo bù cho model mới (r13, r15, r16, ...) ĐÚNG các phép đo mà docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md đã dùng cho base / r1 (paper_run.py), để điền đủ bảng:
#   bash diag.sh r13          (hoặc: bash diag.sh r15 r16)
# Mỗi model (bước nào đã có kết quả thì bỏ qua; xoá file tương ứng để đo lại):
#   1. ground_probe.py + ground_report.py -> diag/<m>/ : độ sâu 0-10 m theo khoảng cách, phép "tắt Gaussian dưới đất",
#      Gaussian dưới đất, verdict.md                                        (như step_probe)
#   2. render_eval.py --with-lidar --no-fid -> diag/<m>/metrics_lidar.json : lidar do model render  (như step_lidar)
#   3. road_flatness.py, dịch 0/1/2/3 m -> diag/<m>/flat/ : độ cao lệch, lệch pháp tuyến bề mặt render (như step_flat)
#   (PSNR/LPIPS/FID và nvs_check đã đo bằng ev.sh: lấy từ eval/<m>/, nếu chưa có thì báo chạy ev.sh trước)
# Rồi bảng so sánh với base, r1 (kết quả cũ ở work/paper_084/diag) -> diag/compare/:
#   compare.md (e2_compare.py), flatness.md, nvs_check.md, gaussian_theo_dai.txt (Bảng 16)
# Kéo về: powershell -ExecutionPolicy Bypass -File road_geometry\lanecheck\lanecheck.ps1 -Pull   (không kéo video / ảnh tĩnh lớn)
cd ~/splatad_paper/lanecheck || { echo ">>> LỖI: chưa có ~/splatad_paper/lanecheck"; exit 1; }
R=~/splatad_paper
PY=$R/envs/splatad/bin/python
TPY=$R/envs/tools/bin/python; [ -x "$TPY" ] || TPY=$PY
W=$R/work/paper_084
export CUDA_HOME=$R/envs/splatad
export PATH=$CUDA_HOME/bin:$PATH
unset NVCC_PREPEND_FLAGS
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
PRIOR=$PWD/road_prior.npz
MASKS=$R/work/paper_084_r5/road_masks_084.npz
CAMS="front_camera left_camera right_camera"
TMP=$R/work/paper_084_r6/eval_tmp
[ $# -ge 1 ] || { sed -n 2,12p "$0"; exit 1; }
[ -f "$PRIOR" ] || { echo ">>> LỖI: thiếu $PRIOR"; exit 1; }
[ -d "$W/diag/base" ] && [ -d "$W/diag/r1" ] || echo ">>> CẢNH BÁO: không thấy $W/diag/base hoặc /r1, bảng so sánh trên server sẽ thiếu base/r1 (dựng đủ trên máy: python road_geometry\lanecheck\cmp_local.py <model>)"

if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
  CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
                         | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
fi
export CUDA_VISIBLE_DEVICES
export TORCH_CUDA_ARCH_LIST=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES")
echo ">>> GPU $CUDA_VISIBLE_DEVICES (còn trống $(nvidia-smi --query-gpu=memory.free --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"))"

fail=0
step() {   # step <nhãn> <file log> <lệnh...>
  local name=$1 lg=$2; shift 2
  echo ">>> $name bắt đầu $(date +%H:%M) (log: $PWD/$lg)"
  if "$@" > "$lg" 2>&1; then echo ">>> $name xong $(date +%H:%M)"; return 0
  else echo ">>> $name LỖI. 20 dòng cuối $lg:"; tail -20 "$lg"; fail=1; return 1; fi
}

for m in "$@"; do
  CFG=$(bash find_cfg.sh "$m")
  [ -n "$CFG" ] || { echo ">>> LỖI $m: không thấy checkpoint bước 30000"; fail=1; continue; }
  D=diag/$m; mkdir -p "$D"
  if [ ! -f "$D/summary.csv" ]; then
    rm -rf "raw/$m"
    step "[$m] 1/3 ground_probe (độ sâu mặt đường, tắt Gaussian dưới đất)" "$D/log_probe.txt" \
      "$PY" -u ground_probe.py --load-config "$CFG" --out "raw/$m" --camera $CAMS --ds 2 --map-split eval --split eval \
    && step "[$m] 1/3 ground_report" "$D/log_report.txt" \
      "$TPY" -u ground_report.py --in "raw/$m" --out "$D" --dmax 100 --cmap inferno \
    && rm -rf "raw/$m"
  else echo ">>> [$m] 1/3 đã có $D/summary.csv, bỏ qua"; fi
  if [ ! -f "$D/metrics_lidar.json" ]; then
    rm -rf "$TMP/${m}_lidar"
    step "[$m] 2/3 lidar do model render" "$D/log_lidar.txt" \
      "$PY" -u render_eval.py --load-config "$CFG" --out "$TMP/${m}_lidar" --with-lidar --no-fid \
    && cp "$TMP/${m}_lidar/metrics.json" "$D/metrics_lidar.json"
    rm -rf "$TMP/${m}_lidar"
  else echo ">>> [$m] 2/3 đã có $D/metrics_lidar.json, bỏ qua"; fi
  if [ ! -f "$D/flat/flat.json" ]; then
    step "[$m] 3/3 road_flatness (độ phẳng, pháp tuyến khi dịch 0-3 m)" "$D/log_flat.txt" \
      "$PY" -u road_flatness.py render --load-config "$CFG" --label "$m" --prior "$PRIOR" --out "$D/flat" \
      --camera $CAMS --split eval --shifts 0 1 2 3 --ds 2
  else echo ">>> [$m] 3/3 đã có $D/flat/flat.json, bỏ qua"; fi
  if [ -f "eval/$m/metrics.json" ]; then cp "eval/$m/metrics.json" "$D/metrics.json"
  else echo ">>> CẢNH BÁO $m: chưa có eval/$m/metrics.json (PSNR/LPIPS/FID), chạy: bash ev.sh $m"; fi
  if [ -f "eval/$m/nvs/nvs.json" ]; then rm -rf "$D/nvs"; cp -r "eval/$m/nvs" "$D/nvs"
  else echo ">>> CẢNH BÁO $m: chưa có eval/$m/nvs/nvs.json, chạy: bash ev.sh $m"; fi
done

echo; echo ">>> Bảng so sánh -> diag/compare/"
mkdir -p diag/compare
ALL=(); for n in base r1; do [ -d "$W/diag/$n" ] && ALL+=("$n=$W/diag/$n"); done
for m in "$@"; do [ -d "diag/$m" ] && ALL+=("$m=$PWD/diag/$m"); done
RUN=(); MET=(); FLAT=(); NVS=(); LOGS=(); CK=()
for kv in "${ALL[@]}"; do n=${kv%%=*}; d=${kv#*=}
  [ -f "$d/summary.csv" ] && RUN+=(--run "$n=$d")
  [ -f "$d/metrics.json" ] && MET+=(--metrics "$n=$d/metrics.json")
  [ -f "$d/flat/flat.json" ] && FLAT+=(--run "$n=$d/flat")
  [ -f "$d/nvs/nvs.json" ] && NVS+=(--run "$n=$d")
  lg=$(ls -t $R/work/paper_084*/logs/"$n"/e2_log.jsonl 2>/dev/null | head -1); [ -n "$lg" ] && LOGS+=(--e2log "$n=$lg")
  c=$(bash find_cfg.sh "$n"); [ -n "$c" ] && [ -f "$(dirname "$c")/nerfstudio_models/step-000030000.ckpt" ] \
    && CK+=(--model "$n=$(dirname "$c")/nerfstudio_models/step-000030000.ckpt")
done
step "bảng compare.md (e2_compare)" diag/compare/log_compare.txt \
  "$TPY" e2_compare.py "${RUN[@]}" "${MET[@]}" "${LOGS[@]}" --base base --frames eval --out diag/compare
step "bảng flatness.md" diag/compare/log_flat_table.txt \
  "$TPY" road_flatness.py table "${FLAT[@]}" --out diag/compare/flatness.md
step "bảng nvs_check.md" diag/compare/log_nvs_table.txt \
  "$TPY" nvs_check.py table "${NVS[@]}" --out diag/compare/nvs_check.md
if step "Gaussian theo dải (Bảng 16)" diag/compare/log_gauss.txt "$PY" -u gauss_strips.py --prior "$PRIOR" "${CK[@]}"; then
  cp diag/compare/log_gauss.txt diag/compare/gaussian_theo_dai.txt; fi

echo
if [ $fail -eq 0 ]; then echo "=================== XONG đo bù: $* ==================="
else echo "=================== CÓ LỖI (xem trên) ==================="; fi
for m in "$@"; do [ -f "diag/$m/verdict.md" ] && { echo "== diag/$m/verdict.md (đầu)"; head -12 "diag/$m/verdict.md"; }; done
echo "Kéo về máy: powershell -ExecutionPolicy Bypass -File road_geometry\\lanecheck\\lanecheck.ps1 -Pull   (kết quả ở server_results\\lanecheck\\diag)"
