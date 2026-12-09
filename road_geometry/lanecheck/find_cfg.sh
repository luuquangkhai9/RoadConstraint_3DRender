#!/bin/bash
# In đường dẫn config.yml dùng được cho run $1 (checkpoint bước 30000), hoặc không in gì.
# 0) checkpoint đẩy từ máy lên (push_ckpt.py); 1) thư mục train, work/paper_084_r13 (paper_run.py, train.sh) trước
# các work/paper_084* cũ; 2) bản sao lưu ckpt_backup (dựng lại cây thư mục kiểu nerfstudio).
run="$1"
R=~/splatad_paper
d0="$R/lanecheck/models/pandaset-084-$run-paper/splatad/backup"
[ -f "$d0/config.yml" ] && [ -e "$d0/nerfstudio_models/step-000030000.ckpt" ] && { echo "$d0/config.yml"; exit 0; }
for c in "$R"/work/paper_084_r13/splatad_outputs/pandaset-084-"$run"-paper/splatad/*/config.yml \
         "$R"/work/paper_084*/splatad_outputs/pandaset-084-"$run"-paper/splatad/*/config.yml; do
  [ -f "$c" ] || continue
  [ -f "$(dirname "$c")/nerfstudio_models/step-000030000.ckpt" ] && { echo "$c"; exit 0; }
done
for b in "$R"/work/*/ckpt_backup/"$run"; do
  ck=$(ls "$b"/step-000030000.ckpt 2>/dev/null)
  [ -n "$ck" ] && [ -f "$b/config.yml" ] || continue
  d="$R/lanecheck/models/pandaset-084-$run-paper/splatad/backup"
  mkdir -p "$d/nerfstudio_models"
  cp -f "$b/config.yml" "$d/config.yml"      # cp, không symlink: load_pipeline dùng resolve().parent
  ln -sf "$ck" "$d/nerfstudio_models/step-000030000.ckpt"
  [ -f "$b/dataparser_transforms.json" ] && ln -sf "$b/dataparser_transforms.json" "$d/dataparser_transforms.json"
  echo "$d/config.yml"; exit 0
done
