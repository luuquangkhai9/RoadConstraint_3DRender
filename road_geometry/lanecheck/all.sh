#!/bin/bash
# Gộp nhiều lệnh thành 1 (chạy trên server, nên trong tmux):
#   bash all.sh train r9 r10 r11   train đủ các run. GPU còn trống >= 40 GB thì chạy SONG SONG (mỗi run 1 GPU),
#                                  thiếu GPU thì các run còn lại xếp hàng chạy sau. Đã train xong thì bỏ qua.
#   bash all.sh do r9 r10 r11      đo đủ: độ sâu (lc.sh all), tâm hạt (lc.sh c), trọng số rò (lc.sh l), ảnh (ev.sh)
#   bash all.sh full r9 r10 r11    train rồi đo (chỉ đo run train thành công)
# Không ghi tên run thì mặc định r9 r10 r11. Đổi ngưỡng GPU trống: MIN_FREE=30000 bash all.sh train ...
# Log từng run: ~/splatad_paper/lanecheck/log_train_<run>.txt, log_do_<bước>.txt
cd ~/splatad_paper/lanecheck || { echo ">>> LỖI: chưa có ~/splatad_paper/lanecheck"; exit 1; }
MIN_FREE=${MIN_FREE:-40000}
cmd=$1; shift
runs=("$@"); [ ${#runs[@]} -eq 0 ] && runs=(r9 r10 r11)

train_all() {
  local GPUS n k j r t=0
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr \
                      | awk -F', *' -v m="$MIN_FREE" '$2 + 0 >= m {print $1}')
  n=${#GPUS[@]}
  if [ "$n" -eq 0 ]; then
    echo ">>> Không GPU nào còn trống >= $MIN_FREE MiB: chạy LẦN LƯỢT trên GPU trống nhất"; GPUS=(""); n=1
  fi
  [ "$n" -gt ${#runs[@]} ] && n=${#runs[@]}
  echo ">>> Train ${runs[*]} trên $n GPU (${GPUS[*]:0:$n}). Mỗi 10 phút in tiến độ. Log: lanecheck/log_train_<run>.txt"
  for ((k = 0; k < n; k++)); do
    (
      for ((j = k; j < ${#runs[@]}; j += n)); do
        r=${runs[j]}
        echo ">>> $(date +%H:%M) BẮT ĐẦU train $r (GPU ${GPUS[k]:-tự chọn})"
        CUDA_VISIBLE_DEVICES=${GPUS[k]} bash train.sh "$r" > "log_train_$r.txt" 2>&1
        echo $? > ".rc_train_$r"
        if [ "$(cat ".rc_train_$r")" = 0 ]; then echo ">>> $(date +%H:%M) XONG train $r"
        else echo ">>> $(date +%H:%M) LỖI train $r"; fi
      done
    ) &
  done
  while [ -n "$(jobs -rp)" ]; do
    sleep "${POLL:-60}"; t=$((t + 1))
    if [ $((t % 10)) -eq 0 ]; then
      for r in "${runs[@]}"; do
        s=$(grep -aoE "^\[E3\] bước [0-9]+" "log_train_$r.txt" 2>/dev/null | tail -1)
        echo "    $(date +%H:%M) $r: ${s:-chưa bắt đầu / đang khởi động} / 30000"
      done
    fi
  done
  wait
  OK=(); BAD=()
  for r in "${runs[@]}"; do
    if [ "$(cat ".rc_train_$r" 2>/dev/null)" = 0 ]; then OK+=("$r"); else BAD+=("$r"); fi
  done
  echo; echo "=================== KẾT QUẢ TRAIN ==================="
  for r in "${OK[@]}"; do echo "  $r: XONG   $(grep -aE "^Checkpoint:|đã train xong" "log_train_$r.txt" | tail -1)"; done
  for r in "${BAD[@]}"; do
    echo "  $r: LỖI. 15 dòng cuối log_train_$r.txt (copy gửi lại):"; tail -15 "log_train_$r.txt" | sed 's/^/      /'
  done
  echo "====================================================="
}

step() {   # step <tên log> <mô tả> <lệnh...>
  local name=$1 desc=$2; shift 2
  local t0=$SECONDS
  echo ">>> $(date +%H:%M) $desc ..."
  "$@" > "log_do_$name.txt" 2>&1
  local rc=$? m=$(( (SECONDS - t0) / 60 ))
  if [ $rc -eq 0 ] && ! grep -qaE "^>>> LỖI|CÓ LỖI" "log_do_$name.txt"; then
    echo "    xong sau $m phút"
  else
    echo "    CÓ LỖI sau $m phút. 15 dòng cuối log_do_$name.txt (copy gửi lại):"; tail -15 "log_do_$name.txt" | sed 's/^/      /'
  fi
}

do_all() {
  [ $# -eq 0 ] && { echo ">>> Không có run nào để đo"; return 1; }
  echo ">>> Đo ${*}: 4 bước, chạy lần lượt. Log: lanecheck/log_do_<bước>.txt"
  step depth   "1/4 độ sâu khi dịch làn (lc.sh all)"    bash lc.sh all "$@"
  step center  "2/4 tâm hạt trung bình (lc.sh c)"       bash lc.sh c "$@"
  step leak    "3/4 trọng số rò theo loại hạt (lc.sh l)" bash lc.sh l "$@"
  step image   "4/4 chất lượng ảnh PSNR/LPIPS/FID (ev.sh)" bash ev.sh "$@"
  echo; echo "=================== KẾT QUẢ ĐO (có đủ file chưa) ==================="
  local r f miss
  for r in "$@"; do
    miss=""
    for f in "out/$r/summary.txt" "out/c_$r/summary.txt" "out/l_$r/summary.txt" "eval/$r/metrics.json" "eval/$r/nvs/nvs.json"; do
      [ -f "$f" ] || miss="$miss $f"
    done
    if [ -z "$miss" ]; then echo "  $r: ĐỦ"; else echo "  $r: THIẾU$miss"; fi
  done
  echo "Kéo về máy: powershell -ExecutionPolicy Bypass -File road_geometry\\lanecheck\\lanecheck.ps1 -Pull"
  echo "==================================================================="
}

case "$cmd" in
  train) train_all ;;
  do)    do_all "${runs[@]}" ;;
  full)  train_all; [ ${#OK[@]} -gt 0 ] && do_all "${OK[@]}" ;;
  *)     sed -n 2,9p "$0"; exit 1 ;;
esac
