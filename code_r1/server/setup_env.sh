#!/usr/bin/env bash
# Cài môi trường cho chế độ bài báo SplatAD trên server GPU riêng. KHÔNG cần sudo. Chạy lại an toàn (bước nào xong thì bỏ qua).
#
#   bash ~/splatad_paper/server/setup_env.sh          # GPU dùng để biên dịch + kiểm tra kernel: 1 (GPU 0 đang có người dùng)
#   GPU=2 bash ~/splatad_paper/server/setup_env.sh
#
# Tạo 2 môi trường trong $ROOT/envs (mặc định ROOT=~/splatad_paper):
#   splatad: Python 3.10 + CUDA toolkit 11.8 + torch 2.0.1 + gsplat bản SplatAD + neurad-studio  (GIỐNG HỆT Kaggle notebook 02,
#            cùng commit neurad-studio / splatad mà Kaggle đã dùng) -> train, render, đo
#   tools:   Python 3.11 + torch mới + transformers (SegFormer), pandas, matplotlib, imageio-ffmpeg...  (thay cho Python
#            mặc định của Kaggle) -> mask đường, báo cáo, so sánh, ghép hình/video
set -eo pipefail
ROOT="${ROOT:-$HOME/splatad_paper}"
ENV="$ROOT/envs/splatad"
TENV="$ROOT/envs/tools"
MM="$ROOT/bin/micromamba"
SRC="$ROOT/src"
NEURAD_REV="${NEURAD_REV:-0d14d8e2a3d6c914b059823675748ec175a9ae88}"    # commit Kaggle đã dùng (splatad_results/neurad-studio)
SPLATAD_REV="${SPLATAD_REV:-6e31ad766d39e0c33f9034a2ed772d51364b2343}"  # commit Kaggle đã dùng (splatad_results/splatad)
GPU="${GPU:-1}"
export MAMBA_ROOT_PREFIX="$ROOT/mamba"
export CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p "$ROOT/bin" "$SRC"
log() { echo "[$(date +%H:%M:%S)] $*"; }

# ---- gcc: nvcc 11.8 chỉ hỗ trợ gcc <= 11 (server: gcc 11.4 -> dùng thẳng)
GCC_MAJOR=$(gcc -dumpversion | cut -d. -f1)
unset NVCC_PREPEND_FLAGS
if [ "$GCC_MAJOR" -gt 11 ]; then
  if [ -x /usr/bin/g++-11 ]; then export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-11"
  else echo "LỖI: gcc $GCC_MAJOR > 11 và không có /usr/bin/g++-11 (nvcc 11.8 không biên dịch được)"; exit 1; fi
fi
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$GPU" | head -1 | tr -d ' ')
log "GPU $GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader -i "$GPU"), compute capability $CAP; gcc $GCC_MAJOR"

# ---- 1) micromamba
if [ ! -x "$MM" ]; then
  log "Tải micromamba"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$ROOT" bin/micromamba
fi

# ---- 2) môi trường splatad: Python 3.10 + CUDA toolkit 11.8
if [ ! -x "$ENV/bin/nvcc" ]; then
  log "Tạo $ENV: Python 3.10 + CUDA toolkit 11.8 (~5-10 phút)"
  "$MM" create -y -q -p "$ENV" -c conda-forge python=3.10 pip
  "$MM" install -y -q -p "$ENV" -c nvidia/label/cuda-11.8.0 -c conda-forge cuda-toolkit=11.8
fi
# PyTorch liên kết kernel với -L $CUDA_HOME/lib64 -lcudart, conda để libcudart chỗ khác -> tạo liên kết
mkdir -p "$ENV/lib64"
if [ ! -e "$ENV/lib64/libcudart.so" ]; then
  rm -f "$ENV/lib64/libcudart.so"
  src=$(ls "$ENV"/lib/libcudart.so "$ENV"/targets/*/lib/libcudart.so "$ENV"/lib/libcudart.so.* "$ENV"/targets/*/lib/libcudart.so.* 2>/dev/null | head -1 || true)
  if [ -n "$src" ]; then ln -s "$(readlink -f "$src")" "$ENV/lib64/libcudart.so"; log "libcudart.so -> $(readlink -f "$src")"
  else log "CẢNH BÁO: không thấy libcudart.so trong $ENV"; fi
fi
export CUDA_HOME="$ENV" PATH="$ENV/bin:$PATH" TORCH_CUDA_ARCH_LIST="$CAP" TCNN_CUDA_ARCHITECTURES="${CAP/./}" MAX_JOBS=16
"$ENV/bin/python" --version; "$ENV/bin/nvcc" --version | tail -1

# ---- 3) torch 2.0.1 + gsplat (SplatAD) + neurad-studio, cùng commit với Kaggle
CHECK="import torch, gsplat, nerfstudio, zod, pandaset; import dataclass_wizard as d; \
assert torch.__version__.startswith('2.0.1') and 'splatad' in gsplat.__file__ and hasattr(d, 'JSONSerializable')"
if (cd /tmp && "$ENV/bin/python" -c "$CHECK") >/dev/null 2>&1; then
  log "Đã cài torch 2.0.1 + gsplat (SplatAD) + neurad-studio -> bỏ qua"
else
  log "Cài torch 2.0.1 + gsplat (SplatAD) + neurad-studio (~10-15 phút)"
  "$ENV/bin/pip" install -q --upgrade pip "setuptools<70.0" ninja dill wheel tomli
  "$ENV/bin/pip" install -q torch==2.0.1+cu118 torchvision==0.15.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
  if [ ! -d "$SRC/splatad/.git" ]; then git clone -q https://github.com/carlinds/splatad.git "$SRC/splatad"; fi
  git -C "$SRC/splatad" checkout -q "$SPLATAD_REV" && git -C "$SRC/splatad" submodule update -q --init --recursive
  (cd "$SRC/splatad" && BUILD_NO_CUDA=1 "$ENV/bin/pip" install -q --no-build-isolation -e .)
  if [ ! -d "$SRC/neurad-studio/.git" ]; then git clone -q https://github.com/georghess/neurad-studio.git "$SRC/neurad-studio"; fi
  git -C "$SRC/neurad-studio" checkout -q "$NEURAD_REV"
  REQ="$ROOT/neurad_req.txt"; CONS="$ROOT/neurad_constraints.txt"
  "$ENV/bin/python" - "$SRC/neurad-studio/pyproject.toml" > "$REQ" <<'PY'
import re, sys, tomli
deps = tomli.load(open(sys.argv[1], "rb"))["project"]["dependencies"]
skip = {"torch", "torchvision", "gsplat"}
print("\n".join(d for d in deps if re.split(r"[<>=!~@\[; ]", d, maxsplit=1)[0].strip().lower() not in skip))
PY
  # zod (devkit dataset) cần JSONSerializable, đã bị bỏ ở dataclass-wizard 1.0
  printf 'torch==2.0.1+cu118\ntorchvision==0.15.2+cu118\nnumpy<2.0\ndataclass-wizard<1.0\n' > "$CONS"
  log "Cài $(grep -c . "$REQ") gói phụ thuộc của neurad-studio"
  "$ENV/bin/pip" install -q -r "$REQ" -c "$CONS" --extra-index-url https://download.pytorch.org/whl/cu118
  "$ENV/bin/pip" install -q --no-deps -e "$SRC/neurad-studio"
fi
(cd /tmp && "$ENV/bin/python" -c "import torch, gsplat, nerfstudio; print('torch', torch.__version__, '| gsplat', gsplat.__file__)")

# ---- 4) biên dịch kernel CUDA của SplatAD (lần đầu ~5-15 phút, lưu ở ~/.cache/torch_extensions) + kiểm tra
log "Biên dịch + kiểm tra kernel SplatAD trên GPU $GPU (TORCH_CUDA_ARCH_LIST=$CAP)"
(cd "$SRC/neurad-studio" && "$ENV/bin/python" "$ROOT/server/check_splatad.py")

# ---- 5) môi trường tools
if ! "$TENV/bin/python" -c "import torch, transformers, skimage, scipy, pandas, matplotlib, imageio_ffmpeg, cv2, remotezip, requests" >/dev/null 2>&1; then
  log "Tạo $TENV: Python 3.11 + torch + transformers + pandas + matplotlib... (~5 phút)"
  [ -x "$TENV/bin/python" ] || "$MM" create -y -q -p "$TENV" -c conda-forge python=3.11 pip
  "$TENV/bin/pip" install -q torch torchvision "transformers>=4.40,<5" scikit-image scipy pandas matplotlib pillow \
      imageio imageio-ffmpeg opencv-python-headless remotezip requests pyyaml
fi
"$TENV/bin/python" -c "import torch, transformers; print('tools: torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| transformers', transformers.__version__)"

log "XONG. Môi trường: $ENV (train/render), $TENV (công cụ). Bước tiếp: python3 $ROOT/server/paper_run.py run --quick"
