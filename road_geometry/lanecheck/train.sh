#!/bin/bash
# Train lại r1 + loss giới hạn độ rộng hạt mặt đường (chạy trên server, nên trong tmux):
#   bash train.sh r6 quick   chạy thử 1001 bước (~30-40 phút): kiểm tra không lỗi, loss độ rộng có tác dụng
#   bash train.sh r6         train đủ 30001 bước như bài báo (vài giờ); chạy lại lệnh này để train tiếp nếu bị ngắt
#   bash train.sh r7         như r6 + neo độ cao (giữ lớp đường đúng độ cao khi hạt nhỏ đi)
#   bash train.sh r8         như r6 + loss độ rộng áp cả hạt DƯỚI mặt đường + phạt độ đục hạt sâu hơn 5 cm dưới đất
#   Ba cải tiến TÁCH RIÊNG, cùng nền r8 (để biết từng cái có tác dụng gì):
#   bash train.sh r9         r8 + camera ảo: dịch ngang ±0,5-2 m, chỉ phạt độ sâu XA hơn mặt đường
#   bash train.sh r10        r8 + BỎ phạt độ đục cho hạt mặt đường (chỉ ô đường, ±0,3 m)
#   bash train.sh r11        r8 + phạt độ đục hạt dưới đất ở MỌI ô có prior (ô không phải đường: sâu hơn 30 cm)
#   Ablation camera ảo (bỏ bớt thành phần khỏi r9; (1) loss độ rộng, (2) độ rộng cả dưới đất, (3) phạt hạt sâu, (4) camera ảo):
#   bash train.sh r12        r6 + camera ảo            = r9 bỏ (2)+(3)
#   bash train.sh r13        r6 + (2) + camera ảo      = r9 bỏ (3) phạt độ đục hạt sâu
#   bash train.sh r14        r1 + camera ảo            = r9 bỏ (1)+(2) loss độ rộng
#   Từ 12/2026 mã mặc định đã sửa theo rà soát r13: D* camera thật theo viewmat gsplat, D* trên bản đồ đã nâng 1,2 cm,
#   RNG riêng cho camera ảo. r1-r14 ở trên đã train bằng mã cũ (chạy lại sẽ dùng mặc định mới, kết quả có thể lệch nhẹ).
#   bash train.sh r16        cùng cờ với r13, train lại bằng mã mới (tên khác để không đè checkpoint r13)
#   bash train.sh r15        r16 BỎ camera ảo           = tách riêng đóng góp của camera ảo (so với r16)
# r6 = r1 (D*, bỏ init dưới đất, dẹt + pháp tuyến 0,1, vẫn phạt độ đục) + λ độ rộng 0,1, trục lớn ≤ 10 cm.
# r8 lý do: ở r6, pixel còn lỗi khi dịch làn có tâm hạt TB ~56 cm dưới mặt đường, hạt rộng ~56 cm (ngoài dải ±0,3 m).
# Mã: road_geometry/splatad_tools (trước 12/2026 là code_r1) trong ~/splatad_paper/lanecheck (đã thêm --e3-extent, mặc định tắt). Kết quả: ~/splatad_paper/work/paper_084_r6
# Chọn GPU: tự lấy GPU trống nhất, hoặc đặt trước: CUDA_VISIBLE_DEVICES=2 bash train.sh r6
cd ~/splatad_paper/lanecheck || { echo ">>> LỖI: chưa có ~/splatad_paper/lanecheck"; exit 1; }
R=~/splatad_paper
PY=$R/envs/splatad/bin/python
export CUDA_HOME=$R/envs/splatad
export PATH=$CUDA_HOME/bin:$PATH
unset NVCC_PREPEND_FLAGS

run=$1; mode=$2
R1="--e2-depth-loss True --e2-drop-ug-init True --e2-road-no-opacity-reg False --e3-pseudo False --e3-flat 0.1 --e3-normal 0.1 --e3-band 0.3 --e3-floor 0.003"
EXT="--e3-extent 0.1 --e3-extent-max 0.10"
R8="$R1 --e3-anchor 0 $EXT --e3-extent-down True --e3-deep 0.1 --e3-deep-margin 0.05"
VC="--vc 0.1 --vc-min 0.5 --vc-max 2.0 --vc-margin 0.05 --vc-down 4 --vc-every 1"
case "$run" in
  r6) FLAGS="$R1 --e3-anchor 0 $EXT" ;;
  r7) FLAGS="$R1 --e3-anchor 0.1 --e3-delta 0.03 $EXT" ;;
  r8) FLAGS="$R8" ;;
  r9) FLAGS="$R8 $VC" ;;
  r10) FLAGS="$R8 --e2-road-no-opacity-reg True --e2-reg-scope road --e2-road-band 0.3" ;;
  r11) FLAGS="$R8 --e3-deep-all True --e3-deep-margin-off 0.3" ;;
  r12) FLAGS="$R1 --e3-anchor 0 $EXT $VC" ;;
  r13) FLAGS="$R1 --e3-anchor 0 $EXT --e3-extent-down True $VC" ;;
  r14) FLAGS="$R1 --e3-anchor 0 $VC" ;;
  r15) FLAGS="$R1 --e3-anchor 0 $EXT --e3-extent-down True" ;;
  r16) FLAGS="$R1 --e3-anchor 0 $EXT --e3-extent-down True $VC" ;;
  *)  sed -n 2,22p "$0"; exit 1 ;;
esac
if [ "$mode" = "quick" ]; then
  ITERS=1001; TAG="-paper-quick"; WORK=$R/work/paper_084_r6_quick
  E2="--e2-lambda 0.1 --e2-start 100 --e2-ramp 100 --e2-dmax 40"; EXTRA="--pipeline.model.resolution-schedule 100"
else
  ITERS=30001; TAG="-paper"; WORK=$R/work/paper_084_r6
  E2="--e2-lambda 0.1 --e2-start 1000 --e2-ramp 1000 --e2-dmax 40"; EXTRA=""
fi
MASKS=$R/work/paper_084_r5/road_masks_084.npz
[ -f "$MASKS" ] || { echo ">>> LỖI: thiếu $MASKS"; exit 1; }
mkdir -p "$WORK/logs/$run"
EXP=pandaset-084-$run$TAG
LAST=$(ls -d "$WORK"/splatad_outputs/"$EXP"/splatad/*/nerfstudio_models 2>/dev/null | tail -1)
RESUME=""
if [ -n "$LAST" ] && ls "$LAST"/step-*.ckpt >/dev/null 2>&1; then
  STEP=$(ls "$LAST"/step-*.ckpt | sed 's/.*step-0*//; s/\.ckpt//' | sort -n | tail -1)
  if [ "$STEP" -ge $((ITERS - 1)) ]; then echo ">>> $run$TAG đã train xong (bước $STEP): $LAST"; exit 0; fi
  RESUME="--load-dir $LAST"; echo ">>> Train tiếp $run từ bước $STEP"
fi

if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
  CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
                         | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
fi
export CUDA_VISIBLE_DEVICES
export TORCH_CUDA_ARCH_LIST=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES")
echo ">>> GPU $CUDA_VISIBLE_DEVICES (còn trống $(nvidia-smi --query-gpu=memory.free --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"))"

LOG=$WORK/logs/train_$run.log
echo ">>> BẮT ĐẦU train $run$TAG, $ITERS bước ($(date +%H:%M)). Log đầy đủ: $LOG"
echo ">>> Mỗi 500 bước in 1 dòng [E3]. Xem phần đuôi: 'p99 ... cm' và '>30 cm ... hạt' (hạt rộng gây lỗi dịch làn) phải nhỏ dần / giữ thấp"
case "$run" in
  r8|r10|r11) echo ">>> $run: phần 'DƯỚI ĐẤT': 'rộng >30 cm' và 'độ đục TB' phải giảm dần" ;;&
  r9|r12|r13|r14|r16)  echo ">>> $run: mỗi 500 bước thêm 1 dòng [VC]: 'pixel đường báo XA >15%' phải giảm dần; dòng [VC] có 'lần lỗi' thì gửi lại" ;;
  r10) echo ">>> r10: dòng [E2] 'miễn phạt độ đục ... Gaussian' cho biết số hạt mặt đường không bị phạt" ;;
  r11) echo ">>> r11: phần '(gồm ... hạt ở ô KHÔNG phải đường ...)' là số hạt dưới đất ngoài đường đang bị phạt" ;;
esac
t0=$SECONDS
"$PY" -u splatad_e2.py $E2 $FLAGS --e2-masks "$MASKS" --e2-out "$WORK/logs/$run" -- \
  splatad --output-dir "$WORK/splatad_outputs" --experiment-name "$EXP" --vis tensorboard \
  --max-num-iterations $ITERS $RESUME --steps-per-eval-all-images 1000000000 --pipeline.model.mcmc-cap-max 5000000 $EXTRA \
  pandaset-data --data $R/data/pandaset --sequence 084 --cameras front front_left front_right back left right \
  --include-deformable-actors False 2>&1 | tee -a "$LOG" \
  | grep --line-buffered -E "^\[E2\] (đã vá|bước)|^\[E3\]|^\[VC\]|Error|error:|Traceback|out of memory"
rc=${PIPESTATUS[0]}; m=$(( (SECONDS - t0) / 60 ))
CK=$(ls "$WORK"/splatad_outputs/"$EXP"/splatad/*/nerfstudio_models/step-*.ckpt 2>/dev/null | sort | tail -1)
if [ "$rc" -eq 0 ] && [ -n "$CK" ]; then
  echo; echo "=================== XONG train $run$TAG sau $m phút ==================="
  echo "Checkpoint: $CK"
  grep -E "^\[E3\]|^\[VC\]" "$LOG" | tail -4
  [ "$mode" = "quick" ] || echo "Đo tiếp: bash ~/splatad_paper/lanecheck/lc.sh all $run ; bash ~/splatad_paper/lanecheck/lc.sh c $run ; bash ~/splatad_paper/lanecheck/lc.sh l $run ; bash ~/splatad_paper/lanecheck/ev.sh $run"
else
  echo; echo ">>> LỖI train $run (mã thoát $rc) sau $m phút. 30 dòng cuối $LOG (copy gửi lại):"
  tail -30 "$LOG"
  exit 1
fi
