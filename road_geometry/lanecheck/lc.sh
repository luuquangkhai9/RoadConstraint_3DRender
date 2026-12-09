#!/bin/bash
# Một lệnh duy nhất cho bước kiểm chứng dịch làn (chạy trên server, trong ~/splatad_paper/lanecheck):
#   bash lc.sh test    chạy thử r13, 2 frame (vài phút)
#   bash lc.sh r13     đo đủ r13           (cũng được: base, r1 nếu có checkpoint)
#   bash lc.sh all     đo base, r1, r13 (model nào có checkpoint)
#   (từ 12/2026 mọi phép đo tính D* theo viewmat gsplat đã render; số liệu trước đó theo c2w dataset, lệch <= 0,4 điểm Bad15)
#   bash lc.sh vm      như all, ghi rõ D* theo viewmat (mặc định r1 r13) -> out/vm_<model>
#   bash lc.sh c2w     như all nhưng D* theo c2w dataset như cách đo cũ (mặc định r1 r13) -> out/c2w_<model>
#   bash lc.sh front   camera TRƯỚC, đo 2 lần: D* theo c2w (out/f_<model>) và theo viewmat (out/vmf_<model>), mặc định r1 r13
#   bash lc.sh ctest   phép đo tâm hạt trung bình trên tia (lane_center_check.py), chạy thử r13, 2 frame
#   bash lc.sh c       phép đo tâm hạt, đủ base, r1, r13
#   bash lc.sh viz     ẢNH so sánh base r1 r13 ở 10 góc nhìn chọn sẵn (lane_viz.py) -> viz/*.jpg (vd. bash lc.sh viz r13)
#   bash lc.sh fig     BỘ ẢNH BÁO CÁO base r1 r13: 54 góc nhìn (3 camera x nhiều frame x dịch -3..+3 m), ảnh lẻ,
#                      dải ảnh theo mức dịch, thanh màu -> figs/ ; kéo về bằng lanecheck.ps1 -PullFigs
#   (các lệnh đo nhận thêm tên model, vd. bash lc.sh c r13; không ghi thì lấy các model mặc định CÓ checkpoint,
#    r1 chỉ có khi đã train paper_run.py --runs all)
#   bash lc.sh show    in lại các bảng kết quả đã có
# Tự đặt môi trường CUDA như paper_run.py, tự chọn GPU trống nhất (hoặc theo CUDA_VISIBLE_DEVICES đã đặt sẵn).
cd ~/splatad_paper/lanecheck || { echo ">>> LỖI: chưa có ~/splatad_paper/lanecheck"; exit 1; }
source ./common.sh

models_or() {   # models_or "<mặc định>" [model do người dùng ghi...] -> mảng MS; mặc định chỉ giữ model có checkpoint
  local def=$1 m; shift
  if [ $# -gt 0 ]; then MS=("$@"); return 0; fi
  MS=(); for m in $def; do [ -n "$(bash find_cfg.sh "$m")" ] && MS+=("$m"); done
  [ ${#MS[@]} -gt 0 ] || { echo ">>> LỖI: không thấy checkpoint của model nào trong: $def"; exit 1; }
  echo ">>> Model: ${MS[*]}"
}

SCRIPT=lane_depth_check.py
run_one() {   # run_one <model> <thư mục ra> [tham số thêm]   (script đo: biến SCRIPT)
  local model=$1 out=$2; shift 2
  need_prior
  local cfg; cfg=$(bash find_cfg.sh "$model")
  if [ -z "$cfg" ]; then echo ">>> LỖI: không thấy checkpoint của $model trên server"; return 1; fi
  echo ">>> BẮT ĐẦU $model -> out/$out  ($(date +%H:%M))   log đầy đủ: log_$out.txt"
  local t0=$SECONDS
  "$PY" -u "$SCRIPT" --load-config "$cfg" --prior road_prior.npz --label "$model" --out "out/$out" "$@" 2>&1 \
    | tee "log_$out.txt" | grep --line-buffered -E "Đã nạp|lane_shift_sign|chk trung vị|^=== |frame, |Xong:|So prior|chk |Error|error:|Traceback"
  local rc=${PIPESTATUS[0]} m=$(( (SECONDS - t0) / 60 ))
  if [ "$rc" -eq 0 ] && [ -f "out/$out/summary.txt" ]; then
    echo; echo "=================== XONG $model sau $m phút. KẾT QUẢ (copy phần này gửi lại) ==================="
    cat "out/$out/summary.txt"
    echo "=================================================================================================="
  else
    echo; echo ">>> LỖI $model (mã thoát $rc) sau $m phút. 30 dòng cuối log_$out.txt (copy gửi lại):"
    tail -30 "log_$out.txt"
    return 1
  fi
}

viz_run() {   # viz_run <thư mục ra> "<các model>" [tham số thêm cho lane_viz.py]
  local out=$1 models=$2; shift 2
  need_prior; pick_gpu; local ARGS=() m cfg
  for m in $models; do
    cfg=$(bash find_cfg.sh "$m"); [ -z "$cfg" ] && { echo ">>> LỖI: không thấy checkpoint của $m"; exit 1; }
    ARGS+=(--model "$m=$cfg"); done
  rm -rf "$out"
  echo ">>> BẮT ĐẦU vẽ ảnh $models -> $out/ ($(date +%H:%M)). Log: log_$out.txt"; local t0=$SECONDS
  "$PY" -u lane_viz.py "${ARGS[@]}" --prior road_prior.npz --out "$out" "$@" 2>&1 | tee "log_$out.txt"     | grep --line-buffered -E "^=== |sai .*%|Xong:|Error|error:|Traceback"
  local rc=${PIPESTATUS[0]}; m=$(( (SECONDS - t0) / 60 ))
  if [ "$rc" -eq 0 ] && [ -f "$out/index.txt" ]; then
    echo; echo "=================== XONG vẽ ảnh sau $m phút: $(find "$out" -name '*.jpg' | wc -l) ảnh, $(du -sh "$out" | cut -f1) ==================="
    if [ "$out" = viz ]; then echo "Kéo về máy: powershell -ExecutionPolicy Bypass -File road_geometry\lanecheck\lanecheck.ps1 -Pull   (ảnh ở server_results\lanecheck\viz)"
    else echo "Kéo về máy: powershell -ExecutionPolicy Bypass -File road_geometry\lanecheck\lanecheck.ps1 -PullFigs   (ảnh ở server_results\lanecheck\figs)"; fi
  else echo; echo ">>> LỖI vẽ ảnh (mã $rc) sau $m phút. 30 dòng cuối log_$out.txt (copy gửi lại):"; tail -30 "log_$out.txt"; exit 1; fi
}

case "$1" in
  test) pick_gpu; run_one r13 test --max-frames 2 ;;
  all)  shift; models_or "base r1 r13" "$@"; pick_gpu; for m in "${MS[@]}"; do run_one "$m" "$m"; done ;;
  vm)   shift; models_or "r1 r13" "$@"; pick_gpu; for m in "${MS[@]}"; do run_one "$m" "vm_$m" --dstar-pose viewmat; done ;;
  c2w)  shift; models_or "r1 r13" "$@"; pick_gpu; for m in "${MS[@]}"; do run_one "$m" "c2w_$m" --dstar-pose c2w; done ;;
  front) shift; models_or "r1 r13" "$@"; pick_gpu; for m in "${MS[@]}"; do
           run_one "$m" "f_$m" --camera front_camera --dstar-pose c2w && run_one "$m" "vmf_$m" --camera front_camera --dstar-pose viewmat; done ;;
  ctest) SCRIPT=lane_center_check.py; pick_gpu; run_one r13 c_test --max-frames 2 ;;
  c)    shift; SCRIPT=lane_center_check.py; models_or "base r1 r13" "$@"; pick_gpu; for m in "${MS[@]}"; do run_one "$m" "c_$m"; done ;;
  viz)  shift; models_or "base r1 r13" "$@"; viz_run viz "${MS[*]}" ;;
  fig)  shift; models_or "base r1 r13" "$@"; viz_run figs "${MS[*]}" --views report --scale 2 --tiles --strips ;;
  show) for f in out/*/summary.txt; do [ -f "$f" ] && { echo "== $f"; cat "$f"; }; done ;;
  ""|-h|--help) sed -n 2,18p "$0" ;;
  *)    pick_gpu; run_one "$1" "$1" ;;
esac
