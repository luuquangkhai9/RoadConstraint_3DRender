"""Dựng các notebook Kaggle từ các khối code bên dưới (và nhúng các script trong splatad_tools/).
Chạy lại script này mỗi khi sửa pandaset_tools.py / render_eval.py / eval_regions.py:
    python road_geometry/archive/splatad_tools_kaggle/build_notebooks.py
(bản lưu trữ: notebook 01, 02 ghi vào familiarization/notebooks/, 03..06 vào road_geometry/notebooks/)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))   # HERE = road_geometry/archive/splatad_tools_kaggle


def nb_dir(name):
    """01, 02: phần làm quen; 03..06: đề tài mặt đường."""
    sub = ("familiarization", "notebooks") if name[:3] in ("01_", "02_") else ("road_geometry", "notebooks")
    return os.path.join(REPO, *sub)


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def writefile(path_in_kaggle, local_name):
    with open(os.path.join(HERE, local_name), encoding="utf-8") as f:
        return code(f"%%writefile {path_in_kaggle}\n" + f.read())


def save(cells, name):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            # KHÔNG ghi mục "kaggle" (accelerator...): khi import, Kaggle sẽ đè cài đặt GPU của phiên
            # -> đổi accelerator = cấp máy mới -> mất môi trường đã cài. Chọn GPU T4 x2 + Internet bằng tay.
        },
        "nbformat": 4, "nbformat_minor": 4,
    }
    for c in cells:  # nbformat lưu source dạng list các dòng
        c["source"] = c["source"].splitlines(keepends=True)
    out = os.path.join(nb_dir(name), name)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("Đã ghi", out, f"({len(cells)} ô)")


# ---------------------------------------------------------------------------
# Khối dùng chung: môi trường Python 3.10 + CUDA 11.8 riêng (micromamba)
def env_cells(env, title_note):
    return [
        md(f"""
## Môi trường riêng: Python 3.10 + CUDA 11.8 (micromamba)

Kaggle hiện dùng Python mới (3.12/3.13) và CUDA 12, trong khi {title_note} được kiểm thử với **Python 3.10 + PyTorch cu118**.
Vì vậy ta tạo một môi trường riêng ở `{env}` bằng **micromamba** (bản nhỏ gọn của conda), có kèm **CUDA toolkit 11.8**
(cần `nvcc` để biên dịch kernel CUDA của gsplat ở lần chạy đầu).

- Ô biến môi trường đưa `{env}/bin` lên đầu `PATH` (để nvcc/ninja tìm được) → sau ô đó `!python`, `!pip` trỏ vào **môi trường mới**.
  Lệnh trong môi trường mới gọi rõ bằng `{env}/bin/...`; Python của Kaggle gọi bằng `sys.executable` (biến `PY`).
- Môi trường nằm ở `/tmp` nên **mất khi phiên kết thúc**, phiên sau phải cài lại.
- Ô dưới đây đặt biến môi trường. **Nếu restart kernel, chạy lại ô này** (không cần cài lại).
"""),
        code(f"""
import os, subprocess, torch
ENV = "{env}"
MM  = "/tmp/bin/micromamba"
cap = torch.cuda.get_device_capability(0)
os.environ["TORCH_CUDA_ARCH_LIST"] = f"{{cap[0]}}.{{cap[1]}}"   # chỉ biên dịch cho đúng GPU đang có -> nhanh
os.environ["TCNN_CUDA_ARCHITECTURES"] = f"{{cap[0]}}{{cap[1]}}"
os.environ["MAX_JOBS"] = "2"   # số nvcc chạy song song khi biên dịch kernel; mỗi tiến trình tốn vài GB RAM -> 2 để không vượt RAM của Kaggle
os.environ["CUDA_HOME"] = ENV                                   # nvcc 11.8 trong môi trường riêng
os.environ["PATH"] = f"{{ENV}}/bin:" + os.environ["PATH"].replace(f"{{ENV}}/bin:", "")

# CUDA 11.8 (nvcc) chỉ hỗ trợ gcc <= 11. Kaggle (Ubuntu 24.04) có gcc 13.
# -> CHỈ nvcc dùng g++-11 (qua NVCC_PREPEND_FLAGS); các gói C/C++ thường vẫn dùng gcc hệ thống.
#    (Không đặt CC/CXX toàn cục: nếu gcc-11 không có, mọi lần build C sẽ hỏng mà không báo lỗi rõ.)
for k in ("CC", "CXX", "NVCC_PREPEND_FLAGS"):
    os.environ.pop(k, None)
gcc_major = int(subprocess.run("gcc -dumpversion", shell=True, capture_output=True, text=True).stdout.split(".")[0])
if gcc_major > 11:
    if not os.path.exists("/usr/bin/g++-11"):
        !apt-get -qq update > /dev/null 2>&1; apt-get -qq install -y gcc-11 g++-11 > /dev/null 2>&1
    if os.path.exists("/usr/bin/g++-11"):
        os.environ["NVCC_PREPEND_FLAGS"] = "-ccbin /usr/bin/g++-11"
    else:
        os.environ["NVCC_PREPEND_FLAGS"] = "-allow-unsupported-compiler"
        print("CẢNH BÁO: không cài được g++-11 -> nvcc dùng gcc", gcc_major, "(có thể lỗi khi biên dịch kernel CUDA)")
print("GPU:", torch.cuda.get_device_name(0), cap, "| gcc hệ thống:", gcc_major,
      "| nvcc host compiler:", os.environ.get("NVCC_PREPEND_FLAGS", "gcc mặc định"))
"""),
        code(f"""
# Cài micromamba + Python 3.10 + CUDA toolkit 11.8  (~5 phút). Đã có môi trường -> bỏ qua (chạy lại ô này an toàn).
import glob
if os.path.exists(f"{{ENV}}/bin/nvcc"):
    print("Đã có môi trường", ENV, "-> bỏ qua bước cài")
else:
    !curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /tmp bin/micromamba
    !{{MM}} create -y -q -p {{ENV}} -c conda-forge python=3.10 pip > /dev/null
    !{{MM}} install -y -q -p {{ENV}} -c nvidia/label/cuda-11.8.0 -c conda-forge cuda-toolkit=11.8 > /dev/null

# PyTorch biên dịch kernel CUDA rồi liên kết với `-L $CUDA_HOME/lib64 -lcudart`, nhưng conda để libcudart ở chỗ khác
# -> tạo liên kết libcudart.so vào {{ENV}}/lib64 (không có bước này: "cannot find -lcudart").
os.makedirs(f"{{ENV}}/lib64", exist_ok=True)
if os.path.lexists(f"{{ENV}}/lib64/libcudart.so") and not os.path.exists(f"{{ENV}}/lib64/libcudart.so"):
    os.remove(f"{{ENV}}/lib64/libcudart.so")   # liên kết hỏng
if not os.path.exists(f"{{ENV}}/lib64/libcudart.so"):
    cands = [p for pat in ("lib/libcudart.so*", "targets/*/lib/libcudart.so*", "lib/python3.10/site-packages/nvidia/cuda_runtime/lib/libcudart.so*")
             for p in sorted(glob.glob(f"{{ENV}}/{{pat}}"))]
    if cands:
        src = next((p for p in cands if p.endswith("libcudart.so")), cands[0])
        os.symlink(os.path.realpath(src), f"{{ENV}}/lib64/libcudart.so")
        print("Liên kết", f"{{ENV}}/lib64/libcudart.so", "->", os.path.realpath(src))
    else:
        print("CẢNH BÁO: không tìm thấy libcudart.so trong", ENV)
!{{ENV}}/bin/python --version && {{ENV}}/bin/nvcc --version | tail -2 && ls -l {{ENV}}/lib64/libcudart.so
"""),
    ]


# ===========================================================================
# Notebook 1: nerfstudio splatfacto trên dữ liệu tự capture
# ===========================================================================
NS_ENV = "/tmp/envs/ns"
ns = [
    md("""
# 3DGS với nerfstudio (`splatfacto`) trên dữ liệu **tự capture** — Kaggle

Mục tiêu (deliverable 3): từ một video/bộ ảnh căn phòng hoặc vật thể do bạn tự quay → dựng mô hình 3D Gaussian Splatting
→ **xuất video demo** bay quanh cảnh + file `.ply` xem trên trình duyệt.

Pipeline:
`video` → **ns-process-data** (trích frame + COLMAP: pose camera + point cloud thưa) → **ns-train splatfacto**
(3DGS của nerfstudio, dùng gsplat) → **ns-render** (video demo) / **ns-export** (.ply) / **ns-eval** (PSNR, SSIM, LPIPS).

**Cài đặt phiên Kaggle (thanh bên phải):** Accelerator → **GPU T4 x2** (hoặc P100), Internet → **On**.

**Thời gian dự kiến (T4):** cài môi trường ~15–20 phút · COLMAP 300 frame ~15–30 phút (CPU) · train 30k bước ~30–50 phút · render video ~5 phút.
"""),
    md("""
## 0. Quay dữ liệu (làm trước, trên điện thoại)

**Vật thể** (dễ nhất, nên làm trước): đặt vật trên bàn có texture (báo, khăn hoa văn), đi **2–3 vòng quanh vật ở 2–3 độ cao khác nhau**, camera luôn hướng vào vật.

**Căn phòng**: đi chậm dọc tường, camera hướng **vào giữa phòng**; thêm một vòng đứng giữa phòng xoay ra các phía. Tránh quay thẳng vào tường trắng trơn.

Quy tắc chung:
- Video **1–2 phút**, 1080p hoặc 4K, 30 fps. Đi **chậm**, tránh lắc → tránh ảnh nhoè (motion blur là kẻ thù số 1 của COLMAP).
- **Khoá phơi sáng / lấy nét** (iPhone: giữ tay vào màn hình đến khi hiện *AE/AF LOCK*; Android: chế độ Pro).
- Ánh sáng đều, không đổi trong lúc quay; tránh vật phản chiếu/gương/kính, tránh người/vật chuyển động trong cảnh.
- Các frame liền kề nên **chồng lấn ≥ 60%**.

**Đưa dữ liệu lên Kaggle:** *Add Input → Upload → New Dataset*, đặt tên ví dụ `my-capture`, tải video lên (vd. `room.mp4`).
Dữ liệu sẽ nằm ở `/kaggle/input/my-capture/room.mp4`. Có thể upload thư mục ảnh thay cho video.
"""),
    md("""
### Chạy thử nhanh trước khi chạy thật

`QUICK_TEST = True` (mặc định): toàn bộ notebook chạy với cấu hình nhỏ (60 frame, 500 bước, video ngắn) → **~30–40 phút**
(phần lớn là cài môi trường). Mô hình sẽ xấu, nhưng **mọi ô đều được chạy** → bắt được lỗi cài đặt, đường dẫn, tham số.
Kết quả lưu riêng ở `/kaggle/working/<SCENE>_quick`.

Khi mọi ô chạy hết không lỗi: đổi `QUICK_TEST = False` → **Save Version → Save & Run All** để chạy thật.
Lỗi chỉ lộ ra khi chạy lớn (hết VRAM/RAM, đầy đĩa) thì lần thử không bắt được → xem tốc độ và dung lượng ở lần thử để ước lượng.
"""),
    code("""
# ==== SỬA Ở ĐÂY ====
QUICK_TEST = True                              # True = chạy thử nhanh để dò lỗi; False = chạy thật
INPUT = "/kaggle/input/my-capture/room.mp4"   # file video, HOẶC thư mục chứa ảnh .jpg/.png
SCENE = "room"                                 # tên cảnh, dùng đặt tên thư mục kết quả
NUM_FRAMES = 300                               # số frame trích từ video (200-400 là hợp lý)
METHOD = "splatfacto"                          # "splatfacto" (nhanh) hoặc "splatfacto-big" (đẹp hơn, chậm hơn, tốn VRAM hơn)
MAX_ITERS = 30000
VIDEO_SECONDS, INTERP_STEPS = 10, 4            # độ dài video xoắn ốc (giây), số frame chèn giữa 2 pose khi render
if QUICK_TEST:
    NUM_FRAMES, MAX_ITERS, VIDEO_SECONDS, INTERP_STEPS = 60, 500, 3, 1
    SCENE += "_quick"                          # để riêng, không lẫn với kết quả chạy thật
    print("CHẾ ĐỘ CHẠY THỬ: 60 frame, 500 bước. Đổi QUICK_TEST = False để chạy thật.")
RESUME_FROM = ""   # "" = chạy mới. Chạy tiếp: thư mục {SCENE} trong output đã lưu, vd "/kaggle/input/<tên>/room" (xem mục "Tạm dừng & chạy tiếp")

# Mọi thứ cần giữ lại đều nằm trong /kaggle/working -> được lưu khi Save Version
SAVE = f"/kaggle/working/{SCENE}"              # video, ply, metrics
PROC = f"{SAVE}/proc"                          # dữ liệu sau COLMAP (ảnh + pose)
OUTS = f"{SAVE}/outputs"                       # checkpoint nerfstudio (lưu mỗi 2000 bước, chỉ giữ bản mới nhất)
import os, glob, re, shutil
os.makedirs(SAVE, exist_ok=True)

LOAD_DIR, DONE_STEP = None, -1
if RESUME_FROM:
    assert os.path.isdir(f"{RESUME_FROM}/proc"), f"Không thấy {RESUME_FROM}/proc"
    if not os.path.exists(f"{PROC}/transforms.json"):
        shutil.copytree(f"{RESUME_FROM}/proc", PROC, dirs_exist_ok=True)   # dùng lại đúng pose COLMAP cũ
    ckpts = glob.glob(f"{RESUME_FROM}/outputs/**/nerfstudio_models/step-*.ckpt", recursive=True)
    step_of = lambda p: int(re.search(r"step-(\\d+)", p).group(1))
    if ckpts:
        best = max(ckpts, key=step_of)
        DONE_STEP, LOAD_DIR = step_of(best), os.path.dirname(best)
        if DONE_STEP >= MAX_ITERS - 1:   # đã train xong -> chép model sang OUTS để render/export
            run = os.path.dirname(LOAD_DIR)
            shutil.copytree(run, os.path.join(OUTS, os.path.relpath(run, f"{RESUME_FROM}/outputs")), dirs_exist_ok=True)
    print(f"CHẠY TIẾP từ {RESUME_FROM}: checkpoint bước {DONE_STEP}" if ckpts else "Có dữ liệu COLMAP nhưng chưa có checkpoint -> train từ đầu")
else:
    assert os.path.exists(INPUT), f"Không thấy {INPUT}. Kiểm tra lại tên dataset ở mục Input bên phải."
    print("Chạy mới. Input:", INPUT)
    found = glob.glob("/kaggle/input/*/**/proc/transforms.json", recursive=True)
    if found:
        print("Gợi ý: có output cũ dùng được cho RESUME_FROM:", [os.path.dirname(os.path.dirname(f)) for f in found])
SKIP_TRAIN = DONE_STEP >= MAX_ITERS - 1
"""),
    md("""
### Tạm dừng & chạy tiếp (khi phải tắt máy giữa chừng)

Kaggle không chuyển được một phiên đang chạy sang chạy ngầm, nhưng có thể **lưu checkpoint rồi train tiếp ở lần chạy sau**.
Notebook này đặt dữ liệu COLMAP (`proc/`) và checkpoint (`outputs/`) trong `/kaggle/working/<SCENE>`; nerfstudio ghi checkpoint **mỗi 2000 bước**.

**Khi cần tắt máy lúc đang train:**
1. **Save Version** → chọn **Quick Save** → mở **Advanced Settings** → chọn **luôn lưu output** cho Quick Save (*Always save output…*) → **Save**.
   Kaggle chụp lại notebook + toàn bộ `/kaggle/working`. Bạn mất tối đa phần train từ checkpoint gần nhất (< 2000 bước).
   *Dự phòng:* tải thư mục `<SCENE>` ở panel **Output** bên phải về máy, rồi upload lên thành một Dataset mới.
2. Đợi version lưu xong (biểu tượng phiên bản / *View versions*) rồi mới tắt máy.

**Khi muốn chạy tiếp:**
3. Mở notebook → **Add Input** → *Your Work* → chọn **output của version vừa lưu** (hoặc dataset dự phòng).
4. Chạy ô cấu hình ở trên: nó in **gợi ý đường dẫn** cho `RESUME_FROM`. Điền vào, ví dụ `RESUME_FROM = "/kaggle/input/<tên>/room"`.
5. **Save Version → Save & Run All**. Notebook cài lại môi trường (~20 phút, vì môi trường nằm trong `/tmp`), **bỏ qua COLMAP**,
   train tiếp từ checkpoint mới nhất tới `MAX_ITERS`, rồi đánh giá, render video, export như bình thường.

Output của một lần *Save & Run All* cũng có cấu trúc này → cũng dùng để chạy tiếp được (ví dụ khi bị cắt ở mốc 12 giờ).
"""),
    md("## 1. Kiểm tra GPU"),
    code("""
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"""),
    *env_cells(NS_ENV, "nerfstudio 1.1.x"),
    md("""
### Cài PyTorch 2.1.2 (cu118), nerfstudio, gsplat 1.4.0, COLMAP, ffmpeg  (~10 phút)

- `nerfstudio==1.1.5` yêu cầu đúng `gsplat==1.4.0`. Cài bản **đã biên dịch sẵn** `gsplat-1.4.0+pt21cu118` (không cần nvcc)
  với `--no-deps` (kho wheel của gsplat không chứa các gói phụ thuộc như `jaxtyping`; các gói đó cài cùng nerfstudio từ PyPI).
- File *constraints* giữ cố định torch, gsplat, `numpy<2`, và `fpsample<1.0` (bản 1.x không có wheel cho Python 3.10, phải biên dịch C++).
- COLMAP và ffmpeg cài bằng `apt` (COLMAP bản Ubuntu chạy CPU, đủ cho vài trăm ảnh).
- Log pip chỉ in **30 dòng cuối** → nếu lỗi, thông báo lỗi nằm ở đó.
"""),
    code("""
# Đã cài xong ở lần chạy trước trên CÙNG máy (vd. chỉ restart kernel) -> bỏ qua. Chạy lại ô này an toàn.
CHECK = "import torch, gsplat, nerfstudio, fpsample; assert torch.__version__.startswith('2.1.2')"
installed = (subprocess.run([f"{ENV}/bin/python", "-c", CHECK], cwd="/tmp", capture_output=True).returncode == 0
             and subprocess.run("which colmap ffmpeg", shell=True, capture_output=True).returncode == 0)
if installed:
    print("Đã cài torch + gsplat + nerfstudio + colmap -> bỏ qua bước cài")
else:
    !{ENV}/bin/pip install -q --upgrade pip "setuptools<70" ninja wheel
    !{ENV}/bin/pip install -q torch==2.1.2+cu118 torchvision==0.16.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
    !{ENV}/bin/pip install -q --no-deps "gsplat==1.4.0+pt21cu118" --index-url https://docs.gsplat.studio/whl/pt21cu118
    !printf "torch==2.1.2+cu118\\ntorchvision==0.16.2+cu118\\ngsplat==1.4.0+pt21cu118\\nnumpy<2\\nfpsample<1.0\\n" > /tmp/ns_constraints.txt
    !{ENV}/bin/pip install nerfstudio==1.1.5 -c /tmp/ns_constraints.txt --extra-index-url https://download.pytorch.org/whl/cu118 --find-links https://docs.gsplat.studio/whl/pt21cu118/gsplat/ 2>&1 | grep -v -i "already satisfied" | tail -30
    !apt-get -qq update > /dev/null 2>&1; apt-get -qq install -y colmap ffmpeg > /dev/null 2>&1
!which colmap ffmpeg ns-train && {ENV}/bin/python -c "import torch, gsplat, nerfstudio, fpsample; print('torch', torch.__version__, '| gsplat', gsplat.__version__, '| CUDA ok:', torch.cuda.is_available())"
"""),
    code("""
%%writefile /tmp/check_gsplat.py
# Render thử 1 Gaussian -> buộc gsplat biên dịch kernel CUDA ngay bây giờ (lần đầu ~5-10 phút nếu không có wheel)
import time, torch
t = time.time()
from gsplat import rasterization
d = "cuda"
img, alpha, meta = rasterization(
    torch.tensor([[0., 0., 3.]], device=d), torch.tensor([[1., 0, 0, 0]], device=d),
    torch.tensor([[0.3, 0.1, 0.1]], device=d), torch.tensor([0.9], device=d), torch.tensor([[1., 0, 0]], device=d),
    torch.eye(4, device=d)[None], torch.tensor([[[100., 0, 64], [0, 100., 64], [0, 0, 1]]], device=d), 128, 128)
torch.cuda.synchronize()
print(f"OK: render {tuple(img.shape)}, alpha max {alpha.max().item():.3f}, {time.time()-t:.0f}s")
"""),
    code("""
!{ENV}/bin/python /tmp/check_gsplat.py
"""),
    md("""
## 2. Xử lý dữ liệu: trích frame + COLMAP (`ns-process-data`)

**Input:** video (hoặc thư mục ảnh). **Output** trong `PROC`:
- `images/` (+ `images_2/4/8` thu nhỏ): các frame đã trích.
- `colmap/sparse/0/`: kết quả COLMAP gốc.
- `transforms.json`: **nội tham số** (fl_x, fl_y, cx, cy, hệ số méo) + **pose camera-to-world 4×4** từng ảnh — đây là input của `ns-train`.
- `sparse_pc.ply`: point cloud thưa → dùng **khởi tạo Gaussian**.

`--matching-method sequential` hợp với video (chỉ ghép các frame gần nhau → nhanh). Nếu COLMAP chỉ khớp được ít ảnh, thử `exhaustive`.
"""),
    code("""
if os.path.exists(f"{PROC}/transforms.json"):
    print("Đã có dữ liệu COLMAP ở", PROC, "-> bỏ qua bước này (giữ nguyên pose để checkpoint cũ còn khớp)")
else:
    mode = "video" if os.path.isfile(INPUT) else "images"
    extra = f"--num-frames-target {NUM_FRAMES}" if mode == "video" else ""
    !ns-process-data {mode} --data "{INPUT}" --output-dir {PROC} {extra} --matching-method sequential --no-gpu 2>&1 | tail -25
"""),
    code("""
import json, glob
tf = json.load(open(f"{PROC}/transforms.json"))
n_img = len(glob.glob(f"{PROC}/images/*"))
print(f"COLMAP khớp được {len(tf['frames'])}/{n_img} ảnh  ({100*len(tf['frames'])/max(n_img,1):.0f}%)")
print("Nội tham số:", {k: tf[k] for k in ("w", "h", "fl_x", "fl_y", "cx", "cy") if k in tf})
print("Pose ảnh đầu (camera-to-world):")
for row in tf["frames"][0]["transform_matrix"]: print("  ", [round(v, 3) for v in row])
# < ~70% ảnh được khớp -> video bị nhoè / ít texture / đi quá nhanh -> nên quay lại hoặc dùng exhaustive matching
"""),
    md("""
## 3. Huấn luyện `splatfacto` (có viewer trực tiếp)

Chạy nền + mở **viewer web của nerfstudio** (cổng 7007) và **TensorBoard** (6006) qua đường hầm cloudflared, giống notebook garden.
- Hai link `...trycloudflare.com` là **link công khai tạm thời**, ai có link đều xem được khi phiên còn chạy.
- Chạy *Save & Run All* (chạy ngầm): vẫn hoạt động, chỉ là không ai mở link.
- Viewer của nerfstudio 1.x (viser) chạy ngay tại link thứ nhất: xoay/zoom cảnh, xem số Gaussian, tab *Render* để thiết kế đường bay camera.
"""),
    code("""
import subprocess, time, re
LOG = f"/kaggle/working/train_{SCENE}.log"
!wget -q -nc -O /kaggle/working/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /kaggle/working/cloudflared
!pkill -f ns-train; pkill -f cloudflared; pkill -f tensorboard; sleep 2

if SKIP_TRAIN:
    print(f"Checkpoint đã ở bước {DONE_STEP} >= MAX_ITERS -> bỏ qua train, chuyển sang render.")
    train_proc = None
else:
    resume = f"--load-dir {LOAD_DIR}" if LOAD_DIR else ""   # train tiếp từ checkpoint (khôi phục cả optimizer + số bước)
    if LOAD_DIR: print(f"Train tiếp từ bước {DONE_STEP} ({LOAD_DIR})")
    train_proc = subprocess.Popen(
        f"CUDA_VISIBLE_DEVICES=0 exec {ENV}/bin/ns-train {METHOD} --data {PROC} --output-dir {OUTS} "
        f"--experiment-name {SCENE} --max-num-iterations {MAX_ITERS} {resume} "
        f"--vis viewer+tensorboard --viewer.websocket-port 7007 --viewer.quit-on-train-completion True "
        f"> {LOG} 2>&1", shell=True)
tb_proc = subprocess.Popen(f"{ENV}/bin/tensorboard --logdir {OUTS}/{SCENE} --port 6006 --bind_all > /tmp/tb.log 2>&1", shell=True)

def open_tunnel(port):
    log = f"/tmp/tunnel_{port}.log"
    subprocess.Popen(f"/kaggle/working/cloudflared tunnel --url http://localhost:{port} > {log} 2>&1", shell=True)
    for _ in range(60):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", open(log).read())
        if m: return m.group(0)
    return f"(chưa có link, xem {log})"

viewer_url, tb_url = open_tunnel(7007), open_tunnel(6006)
print("Viewer nerfstudio:", viewer_url, " (mở được sau khi trainer nạp xong dữ liệu)")
print("TensorBoard      :", tb_url)
"""),
    code("""
# Theo dõi tiến độ mỗi 20 giây. Bấm Stop (■) để thoát vòng lặp, việc train VẪN chạy nền.
from IPython.display import clear_output
try:
    while train_proc is not None:
        txt = open(LOG, errors="ignore").read()
        lines = [l for l in re.split(r"[\\r\\n]", txt) if l.strip()]
        table = [l for l in lines if re.match(r"^\\s*\\d+ \\(\\s*[\\d.]+%\\)", l)]
        clear_output(wait=True)
        print("Viewer:", viewer_url, "\\nTensorBoard:", tb_url, "\\n")
        print("Step (% xong) | thời gian/bước | ETA ...")
        print("\\n".join(table[-5:]) if table else "\\n".join(lines[-8:]))
        if train_proc.poll() is not None:
            print("\\nTrainer đã dừng (mã thoát", train_proc.returncode, "). 20 dòng cuối log:\\n", "\\n".join(lines[-20:]))
            break
        time.sleep(20)
except KeyboardInterrupt:
    print("Thoát bảng tiến độ (train vẫn chạy nền).")
"""),
    md("""
## 4. Đánh giá + render **video demo**

- `ns-eval`: PSNR / SSIM / LPIPS trên ảnh eval (ảnh không dùng khi train; nerfstudio giữ lại ~10% ảnh).
- `ns-render interpolate`: camera đi mượt qua **các pose camera lúc quay** → video giống đường quay nhưng render từ mô hình 3D.
- `ns-render spiral`: camera xoắn ốc quanh cảnh → video kiểu "bay quanh vật thể".
- Video thứ 3 ghép **RGB | depth** (độ sâu) để chứng minh mô hình có hình học 3D thật.

**Đường bay tự thiết kế (đẹp nhất cho demo):** mở viewer → tab *Render* → thêm keyframe → *Generate command*,
tải `camera_path.json` lên (hoặc copy vào `/kaggle/working`) rồi chạy:
`ns-render camera-path --load-config <config.yml> --camera-path-filename camera_path.json --output-path demo_custom.mp4`.
"""),
    code("""
CFG = sorted(glob.glob(f"{OUTS}/{SCENE}/*/*/config.yml"))[-1]
print("Config:", CFG)
!ns-eval --load-config {CFG} --output-path {SAVE}/eval_metrics.json
m = json.load(open(f"{SAVE}/eval_metrics.json"))["results"]
print({k: round(v, 4) for k, v in m.items() if not k.endswith("_std")})
"""),
    code("""
!ns-render interpolate --load-config {CFG} --pose-source train --interpolation-steps {INTERP_STEPS} --frame-rate 30 --output-path {SAVE}/demo_trajectory.mp4
!ns-render spiral --load-config {CFG} --seconds {VIDEO_SECONDS} --frame-rate 30 --output-path {SAVE}/demo_spiral.mp4
!ns-render interpolate --load-config {CFG} --pose-source train --interpolation-steps {INTERP_STEPS} --frame-rate 30 --rendered-output-names rgb depth --output-path {SAVE}/demo_rgb_depth.mp4
!ls -lh {SAVE}/*.mp4
"""),
    code("""
from IPython.display import Video, display
for v in ("demo_trajectory", "demo_spiral", "demo_rgb_depth"):
    p = f"{SAVE}/{v}.mp4"
    if os.path.exists(p):
        print(v); display(Video(p, embed=True, width=900))
"""),
    md("""
## 5. Xuất Gaussian ra `.ply` (xem trên laptop)

`ns-export gaussian-splat` → `splat.ply`. Tải về từ tab **Output**, kéo thả vào https://superspl.at/editor để xoay/zoom
(chạy WebGL, card đồ hoạ tích hợp vẫn mượt). Có thể dùng SuperSplat để cắt bỏ "floaters" (đám Gaussian lơ lửng) rồi quay video màn hình.
"""),
    code("""
!ns-export gaussian-splat --load-config {CFG} --output-dir {SAVE}/export
!ls -lh {SAVE}/export
# Config + checkpoint đã nằm sẵn trong {SAVE}/outputs -> lần sau đặt RESUME_FROM để render lại mà không phải train
!du -sh {SAVE}/*
"""),
    md("""
## 6. Gợi ý viết báo cáo

| Mục | Lấy từ đâu |
|---|---|
| Ảnh minh hoạ dữ liệu | vài frame trong `PROC/images` + số ảnh COLMAP khớp được (ô kiểm tra ở mục 2) |
| Đường cong loss, số Gaussian | TensorBoard (`train/loss`, `num_gaussians` ...) |
| Chỉ số | `eval_metrics.json` (PSNR thường 25–32 dB với cảnh trong nhà quay tốt) |
| Demo | `demo_trajectory.mp4`, `demo_spiral.mp4`, `demo_rgb_depth.mp4` |
| Lỗi hay gặp | floaters, mờ ở vùng ít được quay, phản chiếu sai → liên hệ kiến trúc (densification, SH, thiếu góc nhìn) |

Thí nghiệm thêm: `METHOD = "splatfacto-big"`; số frame 150 vs 300; quay nhoè vs quay chậm → so PSNR.
"""),
]
save(ns, "01_nerfstudio_splatfacto_custom_kaggle.ipynb")


# ===========================================================================
# Notebook 2: SplatAD trên PandaSet + lọc scene có vấn đề người / đường
# ===========================================================================
SA_ENV = "/tmp/envs/splatad"
TOOLS = "/kaggle/working/tools"
sa = [
    md("""
# SplatAD trên PandaSet + lọc scene có vấn đề về **người** và **đường** — Kaggle

Deliverable 4. Quy trình 3 bước:

| Bước | Việc | Cần GPU? | Thời gian (T4) |
|---|---|---|---|
| **A** | Thống kê nhãn của **103 sequence** PandaSet (người đi bộ, mặt đường, tốc độ, rẽ) → chọn ứng viên | Không | ~10–20 phút |
| **B** | Cài neurad-studio + SplatAD, tải các sequence ứng viên, **train SplatAD** | Có | cài ~30 phút; train ~2–5 giờ/sequence với 30k bước |
| **C** | Render frame eval + ảnh **dịch làn**, phân đoạn người/đường (SegFormer), đo **PSNR/SSIM/IoU theo vùng** → gắn cờ scene | Có | ~10 phút/sequence |

Lý do người & đường khó với SplatAD (chi tiết: `docs/01_kien_truc_3DGS_SplatAD.md`):
- Người đi bộ **mặc định không được mô hình hoá như vật thể động** (`include_deformable_actors=False`) → bị học như nền tĩnh → bóng mờ; kể cả khi bật thì vẫn coi là vật cứng.
- Mặt đường ít texture, nhìn rất xiên, chỉ từ 1 làn xe → dịch làn 2–3 m dễ vỡ.

**Cài đặt phiên Kaggle:** Accelerator → **GPU T4 x2** (2 GPU → train 2 sequence song song), Internet → **On**.
Train nhiều sequence mất nhiều giờ → dùng **Save Version → Save & Run All** (chạy ngầm tối đa 12 giờ).
"""),
    md("""
## 1. Cấu hình, kiểm tra GPU, ghi các script công cụ

### Chạy thử nhanh trước khi chạy thật

`QUICK_TEST = True` (mặc định): bước A chỉ thống kê 8 sequence, train **1 sequence, 1 camera, 501 bước**, đánh giá 20 ảnh
→ cả notebook chạy hết trong **~1–1,5 giờ** (phần lớn là cài môi trường + biên dịch kernel). Mô hình xấu, nhưng **mọi ô đều được chạy**
→ bắt được lỗi cài đặt, đường dẫn, tham số. Kết quả chạy thử có hậu tố `-quick`, không lẫn với kết quả thật.

Khi chạy hết không lỗi: đổi `QUICK_TEST = False` → **Save Version → Save & Run All**.
Ở lần thử, ghi lại **giây/bước** và **dung lượng checkpoint** để ước lượng thời gian và đĩa cho lần chạy thật.
"""),
    code("""
QUICK_TEST = True                 # True = chạy thử nhanh để dò lỗi; False = chạy thật
TOOLS = "/kaggle/working/tools"   # nơi lưu các script công cụ
STATS_CSV = "/kaggle/working/pandaset_scene_stats" + ("_quick" if QUICK_TEST else "") + ".csv"
if QUICK_TEST:
    print("CHẾ ĐỘ CHẠY THỬ: 8 sequence ở bước A, train 1 sequence / 1 camera / 501 bước. Đổi QUICK_TEST = False để chạy thật.")
OUT_ROOT = "/kaggle/working/splatad_outputs"   # checkpoint SplatAD (lưu mỗi 2000 bước) -> giữ lại khi Save Version
RESUME_FROM = ""   # "" = chạy mới. Chạy tiếp: thư mục output đã lưu, vd "/kaggle/input/<tên>" (xem mục "Tạm dừng & chạy tiếp")

import os, glob, shutil, sys
PY = sys.executable   # Python của Kaggle (pandas, transformers...). Dùng {PY} thay cho !python: sau ô "biến môi trường", PATH trỏ vào môi trường riêng
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
!mkdir -p {TOOLS} {OUT_ROOT}
if RESUME_FROM:
    assert os.path.isdir(f"{RESUME_FROM}/splatad_outputs") or os.path.exists(f"{RESUME_FROM}/pandaset_scene_stats.csv"), \\
        f"{RESUME_FROM} không giống output của notebook này"
    # Chép lại phần nhỏ: bảng thống kê (khỏi chạy lại bước A), báo cáo đã có, video. Checkpoint thì đọc thẳng từ RESUME_FROM.
    for item in ("pandaset_scene_stats.csv", "pandaset_scene_stats_quick.csv", "region_report", "videos"):
        src = f"{RESUME_FROM}/{item}"
        if os.path.isdir(src): shutil.copytree(src, f"/kaggle/working/{item}", dirs_exist_ok=True)
        elif os.path.exists(src): shutil.copy(src, f"/kaggle/working/{item}")
    print("CHẠY TIẾP từ", RESUME_FROM)
else:
    found = [os.path.dirname(p) for p in glob.glob("/kaggle/input/*/**/splatad_outputs", recursive=True)]
    if found: print("Gợi ý: có output cũ dùng được cho RESUME_FROM:", found)
"""),
    md("""
### Tạm dừng & chạy tiếp (khi phải tắt máy, hoặc bị cắt ở mốc 12 giờ)

Checkpoint SplatAD nằm ở `/kaggle/working/splatad_outputs` (mỗi 2000 bước, chỉ giữ bản mới nhất của mỗi sequence).

**Khi cần tắt máy lúc đang chạy tương tác:**
1. **Save Version** → chọn **Quick Save** → **Advanced Settings** → chọn **luôn lưu output** cho Quick Save → **Save**.
   Kaggle chụp lại toàn bộ `/kaggle/working` (checkpoint + bảng thống kê + báo cáo đã có).
   *Dự phòng:* tải `splatad_outputs/`, `pandaset_scene_stats.csv`, `region_report/` ở panel **Output** về máy rồi upload thành Dataset.
2. Đợi version lưu xong rồi mới tắt máy.

**Khi muốn chạy tiếp:**
3. **Add Input** → *Your Work* → chọn output của version đã lưu.
4. Chạy ô trên để xem **gợi ý đường dẫn**, điền `RESUME_FROM`, rồi **Save Version → Save & Run All**.
5. Notebook tự: bỏ qua bước A (dùng bảng cũ, nên `SEQS` giữ nguyên), **bỏ qua sequence đã train xong**,
   **train tiếp** sequence dở dang từ checkpoint, và không render lại sequence đã có báo cáo.

**Dung lượng:** `/kaggle/working` tối đa **20 GB**. Mỗi checkpoint SplatAD có thể 1–3 GB → nếu train nhiều sequence,
chia `SEQS` ra nhiều lần chạy.
"""),
    writefile(f"{TOOLS}/pandaset_tools.py", "pandaset_tools.py"),
    writefile(f"{TOOLS}/render_eval.py", "render_eval.py"),
    writefile(f"{TOOLS}/eval_regions.py", "eval_regions.py"),
    md("""
## 2. Bước A — Thống kê 103 sequence từ nhãn (không cần GPU)

PandaSet trên HuggingFace là **một file zip 44.5 GB**. `pandaset_tools.py` dùng `remotezip` để chỉ tải phần cần
(nhãn cuboid + semseg + pose ≈ 0.3 GB). Với mỗi sequence tính:

| Cột | Ý nghĩa |
|---|---|
| `ped_tracks`, `ped_moving` | số người đi bộ (khác nhau) / số người **di chuyển** |
| `ped_moving_near20m`, `ped_obs_near20m` | người di chuyển đến gần xe < 20 m / số lần xuất hiện gần |
| `ego_speed_mean_ms`, `ego_turn_deg` | tốc độ xe (m/s), tổng góc rẽ (độ) |
| `road_frac`, `marking_frac` | tỉ lệ điểm lidar thuộc **mặt đường** / **vạch kẻ** (chỉ 76 sequence có semseg) |
| `person_score`, `road_score` | điểm khó tổng hợp (trung bình z-score), cao = khó |
"""),
    code("""
!{PY} -m pip install -q remotezip
STATS_SEQS = "--seqs 001 011 016 028 053 063 084 106" if QUICK_TEST else ""   # chạy thử: chỉ 8 sequence
if os.path.exists(STATS_CSV):
    print(f"Đã có {STATS_CSV} -> bỏ qua bước A (xoá file này nếu muốn tính lại)")
else:
    !{PY} {TOOLS}/pandaset_tools.py stats --cache /tmp/pandaset_ann --out {STATS_CSV} --top 10 {STATS_SEQS}
"""),
    code("""
import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv(STATS_CSV, dtype={"seq": str})
fig, ax = plt.subplots(figsize=(9, 7))
sc = ax.scatter(df.person_score, df.road_score, c=df.ped_moving, cmap="viridis", s=25)
for _, r in df.iterrows():
    ax.annotate(r.seq, (r.person_score, r.road_score), fontsize=7, alpha=0.8)
ax.axhline(0, c="gray", lw=0.5); ax.axvline(0, c="gray", lw=0.5)
ax.set_xlabel("person_score (khó về người →)"); ax.set_ylabel("road_score (khó về đường →)")
plt.colorbar(sc, label="số người đi bộ di chuyển"); ax.set_title("103 sequence PandaSet"); plt.show()
"""),
    md("""
### Chọn sequence để train

Mặc định (`TOP_K = 2`): 2 sequence khó nhất về người + 2 khó nhất về đường + 1 sequence "dễ" làm **đối chứng** (để hiệu chỉnh ngưỡng ở bước C)
→ 5 sequence, ~7–8 giờ (vừa 1 phiên Kaggle 12 giờ). `TOP_K = 1` → 3 sequence, ~4.5 giờ.
Có thể sửa tay `SEQS`. Mỗi sequence tải ~0.45 GB (6 camera + lidar).
"""),
    code("""
# Số sequence = 2*TOP_K + 1. Đo trên T4: train ~1 giờ/sequence (10001 bước, 6 camera, ~0.45 s/bước, 2 GPU song song),
# render eval + FID ~45 phút/sequence (chạy lần lượt), cài đặt + bước A ~20 phút.
# TOP_K = 2 -> 5 sequence: ~7-8 giờ (dưới 12 giờ/phiên của Kaggle).   TOP_K = 1 -> 3 sequence: ~4.5 giờ.
TOP_K = 2
# Sequence dữ liệu lidar không dùng được với neurad-studio -> loại trước khi chọn.
#   052: dataparser lỗi (_add_channel_info: argmin trên mảng rỗng); train với --add-missing-points False
#        thì chạy hết nhưng model hỏng (render chỉ ra màu nền) -> kết quả vô nghĩa.
EXCLUDE = ["052"]
cand = df[~df.seq.isin(EXCLUDE)]
person_top = cand.nlargest(TOP_K, "person_score").seq.tolist()
road_top = cand[~cand.seq.isin(person_top)].nlargest(TOP_K, "road_score").seq.tolist()
easy = cand[~cand.seq.isin(person_top + road_top)].nsmallest(1, "combined_score").seq.tolist()
SEQS = person_top + road_top + easy
# SEQS = ["001", "011", "016"]      # <- hoặc tự chọn
if QUICK_TEST:
    SEQS = SEQS[:1]                    # chạy thử: chỉ 1 sequence
SEQ_ARGS = " ".join(SEQS)
print("Khó về người:", person_top, "| khó về đường:", road_top, "| đối chứng:", easy)
print("SEQS =", SEQS)
"""),
    md("## 3. Bước B — Cài neurad-studio + SplatAD"),
    *env_cells(SA_ENV, "neurad-studio / SplatAD"),
    md("""
### Cài PyTorch 2.0.1 (cu118), fork gsplat của SplatAD, neurad-studio  (~15 phút)

Làm theo `Dockerfile` của neurad-studio:
- `carlinds/splatad` = fork của gsplat có thêm **kernel rasterize lidar** + rolling shutter. Cài với `BUILD_NO_CUDA=1` → kernel được biên dịch ở lần import đầu.
- `neurad-studio` = fork của nerfstudio chứa model `splatad`, dataparser `pandaset-data`. Danh sách phụ thuộc được lọc bỏ `torch`, `gsplat`
  (đã cài ở trên) để pip không cài đè; file *constraints* giữ cố định bản torch.
- Nếu máy vẫn là máy cũ (chỉ restart kernel / import lại notebook) và mọi thứ đã cài → ô tự **bỏ qua** trong vài giây.
"""),
    code("""
# Đã cài xong ở lần chạy trước trên CÙNG máy (vd. chỉ restart kernel) -> bỏ qua. Chạy lại ô này an toàn.
CHECK = ("import torch, gsplat, nerfstudio, zod, pandaset; import dataclass_wizard as d; "
         "assert torch.__version__.startswith('2.0.1') and 'splatad' in gsplat.__file__ and hasattr(d, 'JSONSerializable')")
installed = subprocess.run([f"{ENV}/bin/python", "-c", CHECK], cwd="/tmp", capture_output=True).returncode == 0
if installed:
    print("Đã cài torch 2.0.1 + gsplat (SplatAD) + neurad-studio -> bỏ qua bước cài")
else:
    !{ENV}/bin/pip install -q --upgrade pip "setuptools<70.0" ninja dill wheel
    !{ENV}/bin/pip install -q torch==2.0.1+cu118 torchvision==0.15.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118

    !rm -rf /kaggle/working/splatad /kaggle/working/neurad-studio
    !git clone -q --recurse-submodules https://github.com/carlinds/splatad.git /kaggle/working/splatad
    !cd /kaggle/working/splatad && BUILD_NO_CUDA=1 {ENV}/bin/pip install -q --no-build-isolation -e .
    !git clone -q https://github.com/georghess/neurad-studio.git /kaggle/working/neurad-studio

    import re, tomllib
    deps = tomllib.load(open("/kaggle/working/neurad-studio/pyproject.toml", "rb"))["project"]["dependencies"]
    skip = {"torch", "torchvision", "gsplat"}
    keep = [d for d in deps if re.split(r"[<>=!~@\\[; ]", d, maxsplit=1)[0].strip().lower() not in skip]
    open("/tmp/neurad_req.txt", "w").write("\\n".join(keep) + "\\n")
    open("/tmp/neurad_constraints.txt", "w").write("torch==2.0.1+cu118\\ntorchvision==0.15.2+cu118\\nnumpy<2.0\\ndataclass-wizard<1.0\\n")   # zod (devkit dataset) cần JSONSerializable, đã bị bỏ ở dataclass-wizard 1.0
    print(f"Cài {len(keep)} gói phụ thuộc (bỏ {sorted(skip)})")
    !{ENV}/bin/pip install -q -r /tmp/neurad_req.txt -c /tmp/neurad_constraints.txt --extra-index-url https://download.pytorch.org/whl/cu118
    !{ENV}/bin/pip install -q --no-deps -e /kaggle/working/neurad-studio
!cd /tmp && {ENV}/bin/python -c "import torch, gsplat, nerfstudio; print('torch', torch.__version__, '| gsplat (splatad)', gsplat.__file__)"
"""),
    code(f"""
%%writefile {TOOLS}/check_splatad.py
# Biên dịch kernel CUDA của SplatAD (lần đầu ~5-15 phút) + kiểm tra method 'splatad' đã đăng ký
import time, traceback, torch
ok = True

# 1) Kernel camera của SplatAD. Bản gsplat của SplatAD có thêm tham số `velocities` (cho rolling shutter):
#    rasterization(means, quats, scales, opacities, colors, velocities, viewmats, Ks, width, height, ...)
try:
    t = time.time()
    from gsplat.rendering import rasterization, lidar_rasterization  # noqa: F401  (lidar = kernel riêng của SplatAD)
    d = "cuda"
    img, alpha, _ = rasterization(
        torch.tensor([[0., 0., 3.]], device=d), torch.tensor([[1., 0, 0, 0]], device=d),
        torch.tensor([[0.3, 0.1, 0.1]], device=d), torch.tensor([0.9], device=d), torch.tensor([[1., 0, 0]], device=d),
        torch.zeros(1, 3, device=d),
        torch.eye(4, device=d)[None], torch.tensor([[[100., 0, 64], [0, 100., 64], [0, 0, 1]]], device=d), 128, 128)
    torch.cuda.synchronize()
    print(f"[OK] kernel camera: ảnh {{tuple(img.shape)}}, alpha max {{alpha.max().item():.3f}}, {{time.time()-t:.0f}}s")
except Exception:
    ok = False; traceback.print_exc(); print("[LỖI] kernel camera của SplatAD\\n")

# 2) Dataparser PandaSet (import cả devkit pandaset + zod, giống lúc train)
try:
    import zod, pandaset  # noqa: F401
    from nerfstudio.data.dataparsers import pandaset_dataparser  # noqa: F401
    print("[OK] import pandaset + zod + pandaset_dataparser")
except Exception as e:
    ok = False; traceback.print_exc(); print("[LỖI] import dataparser PandaSet\\n")

# 3) Method 'splatad' đã đăng ký
try:
    from nerfstudio.configs.method_configs import method_configs
    has = "splatad" in method_configs
    ok &= has
    print("[OK]" if has else "[LỖI]", "method 'splatad' có trong neurad-studio:", has)
except Exception as e:
    ok = False; traceback.print_exc(); print("[LỖI] nạp method_configs")
    if "tinycudann" in repr(e) or "tcnn" in repr(e):
        print("-> Cần tiny-cuda-nn: chạy ô 'tuỳ chọn tiny-cuda-nn' bên dưới.")

print("\\n==> TẤT CẢ OK, train được" if ok else "\\n==> CÓ LỖI ở trên -> sửa trước khi train")
raise SystemExit(0 if ok else 1)
"""),
    code(f"""
!cd /kaggle/working/neurad-studio && {{ENV}}/bin/python {TOOLS}/check_splatad.py
"""),
    code("""
# (Tuỳ chọn) CHỈ chạy nếu ô trên báo thiếu tinycudann. Biên dịch ~20-30 phút.
# !{ENV}/bin/pip install -q --no-build-isolation git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
"""),
    md("## 4. Tải các sequence đã chọn"),
    code(f"""
!{{PY}} -m pip install -q remotezip
!{{PY}} {TOOLS}/pandaset_tools.py download --seqs {{SEQ_ARGS}} --out /tmp/data
!du -sh /tmp/data/pandaset/* && df -h /tmp | tail -1
"""),
    md("""
## 5. Train SplatAD

Lệnh gốc trong README neurad-studio: `python nerfstudio/scripts/train.py splatad pandaset-data --data <thư mục> --sequence <seq>`.

| Biến | Ý nghĩa |
|---|---|
| `ITERS` | 30001 = như paper. **10001** để sàng lọc nhanh (lịch learning rate vẫn tính cho 30k → chất lượng thấp hơn, nhưng đủ để so sánh giữa các scene **cùng điều kiện**) |
| `CAMERAS` | `""` = cả 6 camera. Nếu hết VRAM (OOM) trên T4: `"front front_left front_right"` |
| `DEFORMABLE` | `False` = mặc định (người là nền tĩnh). `True` = người được mô hình hoá như vật cứng chuyển động theo box → thí nghiệm so sánh |
| `MCMC_CAP` | Số Gaussian tối đa. Paper dùng 5 triệu trên A100; T4 chỉ có 15 GB VRAM → mặc định **3 triệu** cho an toàn |

Với **2 GPU**, các sequence được chia cho 2 hàng đợi chạy song song. Nếu bị kill vì hết RAM, đặt `GPUS = [0]`.

Mặc định neurad-studio chạy **eval toàn bộ ảnh + lidar mỗi 2500 bước** trong lúc train. Bước đó tốn thời gian và từng làm
hết VRAM ở bản chạy thử → tắt đi (`--steps-per-eval-all-images`); việc đánh giá làm riêng ở mục 6 sau khi train xong.
"""),
    code("""
import subprocess, glob, time, re, torch
ITERS = 10001
CAMERAS = ""
DEFORMABLE = False
MCMC_CAP = 3_000_000
GPUS = list(range(torch.cuda.device_count()))
if QUICK_TEST:
    ITERS, CAMERAS, GPUS = 501, "front", GPUS[:1]
TAG = ("-deform" if DEFORMABLE else "") + ("-quick" if QUICK_TEST else "")   # tên thí nghiệm, không lẫn giữa các chế độ
EVAL_ARGS = "--max_images 20" if QUICK_TEST else ""

def latest_ckpt(seq):
    \"\"\"Checkpoint mới nhất của 1 sequence, tìm trong phiên này và trong RESUME_FROM -> (bước, thư mục ckpt, config.yml) hoặc None\"\"\"
    roots = [OUT_ROOT] + ([f"{RESUME_FROM}/splatad_outputs"] if RESUME_FROM else [])
    best = None
    for root in roots:
        for ck in glob.glob(f"{root}/pandaset-{seq}{TAG}/*/*/nerfstudio_models/step-*.ckpt"):
            step = int(re.search(r"step-(\\d+)", ck).group(1))
            if best is None or step > best[0]:
                d = os.path.dirname(ck)
                best = (step, d, os.path.join(os.path.dirname(d), "config.yml"))
    return best

def train_cmd(seq, load_dir=None):
    cams = f"--cameras {CAMERAS}" if CAMERAS else ""
    resume = f"--load-dir {load_dir}" if load_dir else ""   # train tiếp: khôi phục model + optimizer + số bước
    return (f"{ENV}/bin/python nerfstudio/scripts/train.py splatad --output-dir {OUT_ROOT} "
            f"--experiment-name pandaset-{seq}{TAG} --vis tensorboard --max-num-iterations {ITERS} {resume} "
            f"--steps-per-eval-all-images 1000000000 --pipeline.model.mcmc-cap-max {MCMC_CAP} "
            f"pandaset-data --data /tmp/data/pandaset --sequence {seq} {cams} "
            f"--include-deformable-actors {DEFORMABLE}")

todo = []
for s in SEQS:
    lc = latest_ckpt(s)
    if lc and lc[0] >= ITERS - 1:
        print(f"[{s}] đã train xong (bước {lc[0]}) -> bỏ qua")
    else:
        todo.append((s, lc[1] if lc else None))
        print(f"[{s}] " + (f"train tiếp từ bước {lc[0]}" if lc else "train mới"))

procs, logs = [], []
for g in GPUS:
    queue = todo[g::len(GPUS)]
    if not queue: continue
    sh, log = f"/kaggle/working/train_gpu{g}.sh", f"/kaggle/working/train_gpu{g}.log"
    with open(sh, "w") as f:
        f.write("cd /kaggle/working/neurad-studio\\n")
        for s, load_dir in queue:
            # Sequence lỗi thì bỏ qua, hàng đợi chạy tiếp sequence sau (không có model -> mục 6 tự bỏ qua).
            # Không "chữa" bằng --add-missing-points False: thử với 052 thì model hỏng, cho kết quả sai.
            f.write(f"echo '===== SEQUENCE {s} ====='\\nCUDA_VISIBLE_DEVICES={g} {train_cmd(s, load_dir)}\\n"
                    f"[ $? -ne 0 ] && echo '===== SEQUENCE {s}: LỖI khi train -> bỏ qua ====='\\n")
    procs.append(subprocess.Popen(f"bash {sh} > {log} 2>&1", shell=True)); logs.append(log)
    print(f"GPU {g}: {[s for s, _ in queue]} -> log {log}")
if todo: print("\\nVí dụ lệnh:", train_cmd(*todo[0]))
"""),
    code("""
# Theo dõi (chặn đến khi train xong -> phù hợp Save & Run All). Bấm Stop để thoát, train VẪN chạy nền.
from IPython.display import clear_output
try:
    while True:
        clear_output(wait=True)
        for log in logs:
            lines = [l for l in re.split(r"[\\r\\n]", open(log, errors="ignore").read()) if l.strip()]
            seq = [l for l in lines if "===== SEQUENCE" in l]
            table = [l for l in lines if re.match(r"^\\s*\\d+ \\(\\s*[\\d.]+%\\)", l)]
            print(f"--- {log} | {seq[-1] if seq else ''}")
            print("\\n".join(table[-3:]) if table else "\\n".join(lines[-6:]))
        !nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
        if all(p.poll() is not None for p in procs):
            print("\\nTất cả hàng đợi đã xong."); break
        time.sleep(60)
except KeyboardInterrupt:
    print("Thoát theo dõi (train vẫn chạy nền).")
"""),
    md("""
## 6. Bước C — Render eval + đánh giá theo vùng người / đường

Với mỗi sequence:
1. `render_eval.py` (môi trường neurad): nạp model, chạy pipeline eval của neurad-studio với `dump_img_to_disk=True`
   → `fid/gt_rgb`, `fid/pred_rgb` (frame eval), `fid/lane_shift_2|3` (dịch làn), cùng PSNR/SSIM/LPIPS/FID tổng.
2. Làm video demo **ảnh thật | SplatAD** và **SplatAD | dịch làn 3 m**.
3. `eval_regions.py` (Python Kaggle mặc định, có `transformers`): SegFormer-Cityscapes tách vùng **person/rider** và **road** →
   PSNR/SSIM trong vùng, IoU mask render vs thật, độ tin cậy vùng đường khi dịch làn.
4. Xoá PNG (mỗi sequence vài GB) sau khi đã đánh giá; kết quả tóm tắt được lưu lại.
"""),
    code("""
!{PY} -m pip install -q imageio-ffmpeg
import os, glob, shutil
import numpy as np
from PIL import Image

def make_video(dirs, labels, out_mp4, width=1280, fps=5, camera="front_camera"):
    \"\"\"Ghép các thư mục ảnh cùng tên file theo chiều dọc thành video.
    camera: chỉ lấy ảnh của 1 camera, sắp theo thời gian (dựa vào fid/frames.json do render_eval.py ghi);
            None = mọi camera. Frame eval = 1/2 số frame của PandaSet (10 Hz) -> fps=5 ~ tốc độ thật.
    6 camera PandaSet có kích thước ảnh khác nhau -> mọi ô được co về cùng (width x H) và đệm nền đen.\"\"\"
    import imageio.v2 as iio, cv2, json
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(dirs[0], "*.png")))
    idx_file = os.path.join(os.path.dirname(dirs[0]), "frames.json")
    if camera and os.path.exists(idx_file):
        frames = [f for f in json.load(open(idx_file)) if f["camera"] == camera]
        frames.sort(key=lambda f: (f["time"] if f["time"] is not None else 0, f["frame"]))
        wanted = [f"{f['idx']:06d}.png" for f in frames]
        if wanted:
            names = [n for n in wanted if n in set(names)]
        else:
            print(f"  (không có ảnh của camera {camera} -> dùng mọi camera)")
    names = [n for n in names if all(os.path.exists(os.path.join(d, n)) for d in dirs)]
    if not names: return print("  (không có ảnh cho", out_mp4, ")")
    sizes = [Image.open(os.path.join(dirs[0], n)).size for n in names]
    H = int(max(h * width / w for w, h in sizes)) // 16 * 16 + 16      # chiều cao chung (bội 16 cho libx264)

    def tile(path, lab):
        im = Image.open(path).convert("RGB")
        h = min(H, int(round(im.height * width / im.width)))
        canvas = np.zeros((H, width, 3), np.uint8)
        canvas[:h] = np.array(im.resize((width, h)))
        cv2.putText(canvas, lab, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 0), 3)
        return canvas

    w = iio.get_writer(out_mp4, fps=fps, codec="libx264", quality=7, macro_block_size=16)
    for n in names:
        w.append_data(np.concatenate([tile(os.path.join(d, n), lab) for d, lab in zip(dirs, labels)], 0))
    w.close(); print("  video:", out_mp4, f"({len(names)} frame)")

os.makedirs("/kaggle/working/videos", exist_ok=True)
for seq in SEQS:
    name = f"{seq}{TAG}"
    if os.path.exists(f"/kaggle/working/region_report/{name}/summary.json"):
        print(f"[{name}] đã có báo cáo -> bỏ qua (xoá region_report/{name} nếu muốn đánh giá lại)"); continue
    lc = latest_ckpt(seq)
    if not lc:
        print(f"[{name}] chưa có model, bỏ qua"); continue
    if lc[0] < ITERS - 1:
        print(f"[{name}] CẢNH BÁO: model mới train tới bước {lc[0]}/{ITERS}, kết quả chưa phải cuối cùng")
    cfg = lc[2]
    ev = f"/tmp/splatad_eval/{name}"
    rep = f"/kaggle/working/region_report/{name}"
    os.makedirs(rep, exist_ok=True)
    n_png = len(glob.glob(f"{ev}/fid/gt_rgb/*.png"))
    if n_png:
        print(f"[{name}] đã có {n_png} ảnh eval ở {ev} -> bỏ qua render")
    else:
        print(f"===== {name}: render eval (bước {lc[0]}) — log đầy đủ: {rep}/render_eval.log =====")
        !cd /kaggle/working/neurad-studio && {ENV}/bin/python {TOOLS}/render_eval.py --load-config {cfg} --out {ev} > {rep}/render_eval.log 2>&1; tail -40 {rep}/render_eval.log
        n_png = len(glob.glob(f"{ev}/fid/gt_rgb/*.png"))
    if not n_png:
        print(f"\\n[{name}] LỖI: render_eval không ghi ra ảnh nào -> xem {rep}/render_eval.log (40 dòng cuối ở trên)\\n"); continue
    if os.path.exists(f"{ev}/metrics.json"):
        shutil.copy(f"{ev}/metrics.json", f"{rep}/splatad_metrics.json")
    try:   # lỗi làm video không được dừng cả notebook (Save & Run All) -> chỉ báo rồi đánh giá tiếp
        make_video([f"{ev}/fid/gt_rgb", f"{ev}/fid/pred_rgb"], ["GT", "SplatAD"], f"/kaggle/working/videos/splatad_{name}_front_gt_vs_pred.mp4")
        make_video([f"{ev}/fid/pred_rgb", f"{ev}/fid/lane_shift_3"], ["SplatAD", "Lane shift 3m"], f"/kaggle/working/videos/splatad_{name}_front_laneshift.mp4")
    except Exception as e:
        print(f"  [{name}] LỖI khi làm video (bỏ qua, vẫn đánh giá tiếp):", repr(e))
    print(f"===== {name}: đánh giá theo vùng =====")
    !{PY} {TOOLS}/eval_regions.py --scenes {ev} --out /kaggle/working/region_report {EVAL_ARGS}
    if os.path.exists(f"{rep}/summary.json"):
        shutil.rmtree(ev, ignore_errors=True)   # xoá PNG cho đỡ tốn đĩa (tóm tắt đã lưu)
    else:
        print(f"\\n[{name}] LỖI: eval_regions không tạo được summary.json (xem log ngay trên). Giữ lại ảnh ở {ev} để chạy lại ô này.\\n")
"""),
    md("""
### Tổng hợp & gắn cờ

Ngưỡng mặc định (đổi bằng tham số của `eval_regions.py`):
- **Người có vấn đề**: PSNR toàn ảnh − PSNR vùng người > 4 dB, **hoặc** IoU mask người (render vs thật) < 0.5.
- **Đường có vấn đề**: PSNR toàn ảnh − PSNR vùng đường > 2 dB, **hoặc** IoU mask đường < 0.85, **hoặc** độ tin cậy SegFormer trên vùng đường giảm > 0.05 khi dịch làn 3 m.

Ngưỡng là **heuristic** → so với sequence đối chứng (dễ) để hiệu chỉnh, và luôn **xem ảnh minh hoạ** trước khi kết luận.
"""),
    code("""
names = [f"{s}{TAG}" for s in SEQS]
done = [n for n in names if os.path.exists(f"/kaggle/working/region_report/{n}/summary.json")]
missing = [n for n in names if n not in done]
if missing:
    print("CHƯA có kết quả đánh giá cho:", missing, "-> xem output ô render ở trên và",
          [f"region_report/{n}/render_eval.log" for n in missing])
if not done:
    raise RuntimeError("Chưa scene nào đánh giá xong -> sửa lỗi ở ô render eval phía trên rồi chạy lại ô đó.")
scene_args = " ".join("/tmp/splatad_eval/" + n for n in done)
!{PY} {TOOLS}/eval_regions.py --scenes {scene_args} --out /kaggle/working/region_report
S = pd.read_csv("/kaggle/working/region_report/scene_summary.csv", dtype={"scene": str})
S
"""),
    md("""
### Kết luận lọc scene

Với mỗi scene: **nhóm theo bước A** (khó về người / khó về đường / đối chứng theo nhãn), **lý do gắn cờ** ở bước C,
và **chênh lệch so với scene đối chứng** (cùng điều kiện train). Chênh lệch giúp tách phần lỗi do *người/đường*
khỏi phần chất lượng chung của model (vd. PSNR vùng người của scene khó thấp hơn đối chứng bao nhiêu dB).
Bảng được lưu ở `region_report/ket_luan_loc_scene.csv`.
"""),
    code("""
import json, math
th = json.load(open("/kaggle/working/region_report/thresholds.json"))
group = {**{f"{s}{TAG}": "khó về người (bước A)" for s in person_top},
         **{f"{s}{TAG}": "khó về đường (bước A)" for s in road_top},
         **{f"{s}{TAG}": "đối chứng" for s in easy}}
ctrl = [n for n in S.scene if group.get(n) == "đối chứng"]
C = S.set_index("scene").loc[ctrl[0]] if ctrl else None
if C is not None and not C.psnr_full >= 15.0:
    print(f"CẢNH BÁO: model đối chứng {ctrl[0]} hỏng -> không so sánh với đối chứng"); C = None

def fmt(v, nd=2):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"

MIN_PSNR = 15.0   # dưới mức này model gần như không học được gì (vd. chỉ ra màu nền) -> không đánh giá người/đường được
rows, broken = [], []
for _, r in S.iterrows():
    if not r.psnr_full >= MIN_PSNR:
        broken.append(r.scene)
        rows.append({"scene": r.scene, "nhóm bước A": group.get(r.scene, "tự chọn"), "psnr_full": r.psnr_full,
                     "vấn đề NGƯỜI": "MODEL HỎNG - loại", "vấn đề ĐƯỜNG": "MODEL HỎNG - loại"})
        continue
    why_p, why_r = [], []
    if r.person_gap_db > th["person_gap_db"]: why_p.append(f"PSNR người thấp hơn toàn ảnh {r.person_gap_db:.1f} dB")
    if r.iou_person < th["person_iou"]:       why_p.append(f"IoU mask người {r.iou_person:.2f} < {th['person_iou']}")
    if r.road_gap_db > th["road_gap_db"]:     why_r.append(f"PSNR đường thấp hơn toàn ảnh {r.road_gap_db:.1f} dB")
    if r.iou_road < th["road_iou"]:           why_r.append(f"IoU mask đường {r.iou_road:.2f} < {th['road_iou']}")
    if r.road_conf_drop_laneshift > th["road_conf_drop"]:
        why_r.append(f"độ tin cậy vùng đường giảm {r.road_conf_drop_laneshift:.3f} khi dịch làn")
    row = {"scene": r.scene, "nhóm bước A": group.get(r.scene, "tự chọn"),
           "psnr_full": r.psnr_full, "psnr_person": r.psnr_person, "iou_person": r.iou_person,
           "psnr_road": r.psnr_road, "iou_road": r.iou_road, "road_conf_drop": r.road_conf_drop_laneshift,
           "vấn đề NGƯỜI": "; ".join(why_p) or "không", "vấn đề ĐƯỜNG": "; ".join(why_r) or "không"}
    if C is not None and r.scene != ctrl[0]:
        row["Δpsnr_person vs đối chứng"] = r.psnr_person - C.psnr_person
        row["Δiou_person vs đối chứng"] = r.iou_person - C.iou_person
        row["Δiou_road vs đối chứng"] = r.iou_road - C.iou_road
    rows.append(row)
K = pd.DataFrame(rows)
K.round(3).to_csv("/kaggle/working/region_report/ket_luan_loc_scene.csv", index=False)

print("Đối chứng:", ctrl[0] if ctrl else "(không có trong SEQS)")
for r in rows:
    print(f"\\n[{r['scene']}] {r['nhóm bước A']} | PSNR toàn ảnh {fmt(r['psnr_full'])} dB")
    if r["scene"] in broken:
        print(f"  MODEL HỎNG (PSNR toàn ảnh < {MIN_PSNR} dB) -> loại khỏi kết luận. Xem video/ảnh của scene này, "
              "thường do dữ liệu lidar của sequence không dùng được với neurad-studio -> thêm vào EXCLUDE ở ô chọn sequence.")
        continue
    print(f"  NGƯỜI: {r['vấn đề NGƯỜI']}  (PSNR {fmt(r['psnr_person'])} dB, IoU {fmt(r['iou_person'])}"
          + (f", Δ so với đối chứng {fmt(r['Δpsnr_person vs đối chứng'], 1)} dB)" if "Δpsnr_person vs đối chứng" in r else ")"))
    print(f"  ĐƯỜNG: {r['vấn đề ĐƯỜNG']}  (PSNR {fmt(r['psnr_road'])} dB, IoU {fmt(r['iou_road'])}"
          + (f", Δ IoU so với đối chứng {fmt(r['Δiou_road vs đối chứng'])})" if "Δiou_road vs đối chứng" in r else ")"))
flag_p = [r["scene"] for r in rows if r["scene"] not in broken and r["vấn đề NGƯỜI"] != "không"]
flag_r = [r["scene"] for r in rows if r["scene"] not in broken and r["vấn đề ĐƯỜNG"] != "không"]
if broken: print("\\n==> Model hỏng, đã loại:", broken)
print("\\n==> Scene có vấn đề về NGƯỜI:", flag_p, "\\n==> Scene có vấn đề về ĐƯỜNG:", flag_r)
if ctrl and (ctrl[0] in flag_p or ctrl[0] in flag_r):
    print("LƯU Ý: scene đối chứng cũng bị gắn cờ -> ngưỡng đang quá chặt so với chất lượng chung; "
          "nên dựa vào cột Δ so với đối chứng, hoặc nới ngưỡng trong eval_regions.py.")
K
"""),
    code("""
from IPython.display import Image as IImage, Video, display
for n in names:
    ex = sorted(glob.glob(f"/kaggle/working/region_report/{n}/worst_*.jpg"))
    print(f"===== {n}: {len(ex)} ảnh minh hoạ (trái: ảnh thật + mask, giữa: SplatAD, phải: |sai số|×3) =====")
    for p in ex[:4]:
        print(os.path.basename(p)); display(IImage(p, width=1100))
vids = sorted(glob.glob("/kaggle/working/videos/*.mp4")); print(vids)
if vids: display(Video(vids[0], embed=True, width=800))
"""),
    md("""
## 7. Thí nghiệm gợi ý cho báo cáo

1. **Người: `DEFORMABLE = True`** trên sequence khó nhất về người (chạy lại mục 5–6, kết quả có hậu tố `-deform`).
   So `psnr_person`, `iou_person` với bản mặc định → mô hình hoá người như vật cứng có giúp không?
2. **Đường**: so `road_conf_drop_laneshift` giữa sequence khó về đường và sequence đối chứng; xem video `*_laneshift.mp4`.
3. Tương quan **bước A ↔ bước C**: `person_score` (từ nhãn) có dự đoán đúng `person_gap_db` (từ render) không? → nếu có,
   bước A dùng được để **lọc nhanh cả 103 sequence mà không cần train**.

Kết quả nằm trong `/kaggle/working`: `pandaset_scene_stats.csv` (bước A, 103 sequence),
`region_report/ket_luan_loc_scene.csv` (kết luận lọc scene), `region_report/scene_summary.csv` + ảnh `worst_*.jpg`,
`videos/*_front_*.mp4` (camera trước: ảnh thật | SplatAD, SplatAD | dịch làn 3 m).
"""),
]
save(sa, "02_splatad_pandaset_kaggle.ipynb")


# ===========================================================================
# Notebook 3: video RGB | độ sâu + kiểm tra độ sâu vùng đường cho 1 scene đã train (084)
# ===========================================================================
def pick(cells, *markers):
    """Lấy lại (bản sao) một ô của notebook khác, nhận diện bằng đoạn chữ có trong ô."""
    import copy
    for c in cells:
        src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        if all(m in src for m in markers):
            c2 = copy.deepcopy(c)
            c2["source"] = src
            return c2
    raise KeyError(markers)


dp = [
    md("""
# SplatAD scene 084: video **RGB | độ sâu** + kiểm tra độ sâu **mặt đường** — Kaggle

Dùng model SplatAD **đã train** của sequence PandaSet **084** (checkpoint 10k bước) → không train lại.

Chạy cho **nhiều camera** (mặc định cả 6) để so camera trước với hai bên hông / phía sau. Câu hỏi cần trả lời:
*phần đường sát xe ở camera hông nằm trong vùng mù của lidar Pandar64 (lidar duy nhất SplatAD dùng) → độ sâu ở đó có kém hơn không,
dù ảnh RGB vẫn đẹp?*

| Kết quả (trong `/kaggle/working/depth_084`) | Nội dung |
|---|---|
| `camera_compare.csv`, `camera_compare.png` | ★ **so sánh các camera**: độ phủ lidar trên mặt đường theo khoảng cách, sai số độ sâu mặt đường, PSNR |
| `<camera>/rgb_depth.mp4` | trái: ảnh SplatAD render · phải: **bản đồ độ sâu** tô màu + thang màu *Depth (m)* (80 frame = 8 giây) |
| `<camera>/rgb_depth_laneshift3.mp4` | như trên nhưng camera **dịch ngang 3 m** (vị trí xe chưa từng đi qua) |
| `<camera>/road_depth_error.mp4` | trái: ảnh thật, **điểm lidar trên mặt đường** tô màu theo sai số độ sâu (xanh = đúng, đỏ = sai ≥ 2 m) · phải: độ sâu SplatAD |
| `<camera>/road_depth_diagnosis.mp4`, `road_depth_diagnosis.png` | ★ **chẩn đoán vì sao sai**: mỗi điểm lidar trên mặt đường tô theo nguyên nhân (đúng / mặt đường trong suốt / Gaussian chắn phía trước / ED bị kéo) · phải: độ sâu **trung vị** của camera. Biểu đồ: sai số camera vs **lidar do model render** trên cùng các điểm |
| `camera_compare_diagnosis.png` | tỉ lệ từng nguyên nhân, mỗi camera một cột |
| `<camera>/road_depth_metrics.json`, `per_frame.csv`, `road_depth_error_plot.png`, `stills/` | số liệu + hình tĩnh cho báo cáo |

**Độ sâu thật = lidar.** Độ sâu SplatAD (gsplat `RGB+ED`) là khoảng cách theo trục nhìn của camera, đơn vị mét → so trực tiếp với
điểm lidar chiếu vào ảnh. Vùng đường = SegFormer (Cityscapes, lớp *road*). Video gồm cả frame **train** (model đã thấy) và
**eval** (chưa thấy) — chữ ở góc ảnh ghi rõ; chỉ số tách riêng hai nhóm.

**Cài đặt phiên Kaggle:** GPU **T4** (1 GPU là đủ), Internet **On**.
**Thời gian:** cài môi trường ~30–45 phút · tải sequence 084 ~2–5 phút · model render lại 80 lần quét lidar ~1–3 phút ·
render ~3 phút/camera · dựng video + đo ~3 phút/camera → 6 camera tổng cộng ~1,1–1,4 giờ.
"""),
    md("""
## 1. Cấu hình + tìm checkpoint của 084

Checkpoint phải có trong phiên này. Cách đưa vào: **Add Input** → *Your Work* → chọn **output của version notebook 02 đã train 084**
(chứa `splatad_outputs/pandaset-084/...`). Nếu output đó không còn: upload thư mục `splatad_results/splatad_outputs/pandaset-084`
trên máy bạn (≈1,5 GB) thành một **Dataset** rồi Add Input.
"""),
    code("""
import os, sys, glob, re
SEQ = "084"
CAMERAS = "front_camera front_left_camera front_right_camera left_camera right_camera back_camera"   # bớt để chạy nhanh hơn
SHOW = ["front_camera", "left_camera"]   # camera hiện video ngay trong notebook (video mọi camera vẫn được lưu)
SHIFTS = "0 3"               # mức dịch làn (m) cần render; 0 = đúng vị trí xe
DMAX = 100                   # màu sáng nhất của thang độ sâu (m). Ảnh mẫu 1 dùng 100, ảnh mẫu 2 dùng 200
CMAP = "inferno"             # "inferno" (giống ảnh mẫu 1) hoặc "gray" (giống ảnh mẫu 2)
PY = sys.executable          # Python của Kaggle (dùng thay !python sau khi PATH trỏ vào môi trường riêng)
TOOLS = "/kaggle/working/tools"
RAW = f"/tmp/depth_{SEQ}"                 # ảnh/độ sâu thô (nặng, không lưu)
OUT = f"/kaggle/working/depth_{SEQ}"      # video + số liệu (được lưu khi Save Version)

cands = []
for root in ("/kaggle/working/splatad_outputs", "/kaggle/input"):
    for ck in glob.glob(f"{root}/**/pandaset-{SEQ}/*/*/nerfstudio_models/step-*.ckpt", recursive=True):
        cands.append((int(re.search(r"step-(\\d+)", ck).group(1)), ck))
assert cands, (f"Không thấy checkpoint của pandaset-{SEQ} trong /kaggle/input. "
               "Add Input output của notebook 02 (hoặc dataset chứa splatad_outputs/pandaset-084).")
step, ck = max(cands)
CFG = os.path.join(os.path.dirname(os.path.dirname(ck)), "config.yml")
assert os.path.exists(CFG), CFG
print(f"Checkpoint bước {step}: {ck}\\nConfig: {CFG}")
!mkdir -p {TOOLS} {OUT}
"""),
    writefile(f"{TOOLS}/pandaset_tools.py", "pandaset_tools.py"),
    writefile(f"{TOOLS}/eval_regions.py", "eval_regions.py"),
    writefile(f"{TOOLS}/render_depth.py", "render_depth.py"),
    writefile(f"{TOOLS}/depth_report.py", "depth_report.py"),
    md("## 2. Cài neurad-studio + SplatAD (giống notebook 02)"),
    *env_cells(SA_ENV, "neurad-studio / SplatAD"),
    pick(sa, 'CHECK = ("import torch, gsplat, nerfstudio, zod'),
    pick(sa, "%%writefile", "check_splatad.py"),
    pick(sa, "!cd /kaggle/working/neurad-studio", "check_splatad.py"),
    md("## 3. Tải sequence 084 (camera + lidar, ~0,45 GB)"),
    code(f"""
if os.path.isdir(f"/tmp/data/pandaset/{{SEQ}}/lidar"):
    print("Đã có dữ liệu", SEQ)
else:
    !{{PY}} -m pip install -q remotezip
    !{{PY}} {TOOLS}/pandaset_tools.py download --seqs {{SEQ}} --out /tmp/data
!du -sh /tmp/data/pandaset/{{SEQ}}
"""),
    md("""
## 4. Render RGB + độ sâu + chiếu lidar (môi trường neurad-studio, GPU)

Với mỗi camera trong `CAMERAS`, mỗi frame (cả train lẫn eval, theo thời gian): render ảnh + độ sâu ở từng mức dịch làn
trong `SHIFTS`, lưu ảnh thật, và chiếu lần quét lidar gần thời điểm nhất vào ảnh (giữ điểm gần nhất ở mỗi pixel).
Nạp model một lần cho mọi camera. Camera nào không có trong model (vd. train chỉ với camera trước) sẽ được bỏ qua kèm thông báo.

**Phần chẩn đoán** (thêm `--no-diagnose` để bỏ):
- **Lidar do model render:** model render lại đúng các tia của mọi lần quét lidar thật (giống lúc tính loss lidar khi train).
  Mỗi điểm lidar chiếu vào ảnh mang theo khoảng cách model đoán *theo tia lidar*.
- **Đường cong độ đục của tia camera:** render thêm 1 lần, "màu" của Gaussian = [độ sâu < Z] với 64 mốc Z từ 0,8 đến 200 m
  → biết tia camera đã đục bao nhiêu khi tới mỗi độ sâu. Từ đó có độ sâu **trung vị** (nơi độ đục chạm 0,5) và độ đục tại 0,85·d / 1,15·d
  của mỗi điểm lidar.

Nếu một phần chẩn đoán lỗi (khác phiên bản neurad-studio), script in cảnh báo và chạy tiếp phần chính như cũ.
"""),
    code(f"""
!cd /kaggle/working/neurad-studio && {{ENV}}/bin/python {TOOLS}/render_depth.py --load-config {{CFG}} --out {{RAW}} --camera {{CAMERAS}} --shifts {{SHIFTS}}
!du -sh {{RAW}}/*
"""),
    md("## 5. Dựng video + đo độ sâu vùng đường (Python mặc định của Kaggle: SegFormer, matplotlib)"),
    code(f"""
!{{PY}} -m pip install -q imageio-ffmpeg
!{{PY}} {TOOLS}/depth_report.py --in {{RAW}} --out {{OUT}} --dmax {{DMAX}} --cmap {{CMAP}}
"""),
    md("### So sánh các camera"),
    code("""
import json, pandas as pd
from IPython.display import Video, Image as IImage, display
C = pd.read_csv(f"{OUT}/camera_compare.csv")
for c in [c for c in C.columns if c.startswith("coverage_")]:
    C[c] = (100 * C[c]).round(0)          # % pixel mặt đường có lidar
display(C.round(3))
display(IImage(f"{OUT}/camera_compare.png", width=1200))
if os.path.exists(f"{OUT}/camera_compare_diagnosis.png"):
    display(IImage(f"{OUT}/camera_compare_diagnosis.png", width=900))
"""),
    md("### Video + chi tiết từng camera (chỉ các camera trong `SHOW`; mọi camera đều đã được lưu trong `OUT`)"),
    code("""
for cam in SHOW:
    d = f"{OUT}/{cam}"
    if not os.path.isdir(d):
        print("Không có", d); continue
    print(f"=================== {cam} ===================")
    for v in ("rgb_depth", "rgb_depth_laneshift3", "road_depth_error", "road_depth_diagnosis"):
        p = f"{d}/{v}.mp4"
        if os.path.exists(p):
            print(v); display(Video(p, embed=True, width=1100))
    display(IImage(f"{d}/road_depth_error_plot.png", width=1100))
    m = json.load(open(f"{d}/road_depth_metrics.json"))
    rows = [{"nhóm": sp, "vùng": grp, "khoảng cách": rng, **v}
            for sp in ("train", "eval") for grp in ("road", "non_road")
            for rng, v in m["lidar_depth_error"].get(sp, {}).get(grp, {}).items() if v.get("n")]
    display(pd.DataFrame(rows).round(3))
    display(pd.DataFrame(m["road_flatness"]).T.round(3))
    if "diagnosis" in m:
        print("Chẩn đoán (mọi frame / chỉ eval), theo khoảng cách:")
        display(IImage(f"{d}/road_depth_diagnosis.png", width=1100))
        rows = [{"nhóm": sp, "khoảng cách": rng, **v} for sp in ("all", "eval")
                for rng, v in m["diagnosis"]["by_split"].get(sp, {}).items() if v.get("n")]
        display(pd.DataFrame(rows).round(3))
"""),
    md("""
## 6. Đọc kết quả

**So sánh camera** (`camera_compare.csv`) — kiểm chứng giả thuyết vùng mù lidar:
- `coverage_0-10m` … `coverage_40-80m`: % pixel mặt đường (xếp theo khoảng cách) có điểm lidar trong bán kính vài pixel.
  Pandar64 đặt trên nóc xe, tia thấp nhất −25° → không chạm đất trong khoảng ~4–5 m quanh xe. Camera hông nhìn đúng phần đường
  sát xe → `coverage_0-10m` thấp hơn camera trước là **đúng giả thuyết** (nửa đầu).
- `road_lidar_near_m`: khoảng cách gần nhất mà lidar chạm mặt đường thấy được trong ảnh (≈ bán kính vùng mù theo hướng camera).
- `road_err_eval_*`: sai số độ sâu mặt đường ở frame eval. **Chỉ đo được ở nơi có lidar** → phần đường trong vùng mù **không có
  sai số** (không phải là đúng). Muốn đo đúng chỗ đó cần gộp nhiều lần quét lidar (mặt đường tĩnh, xe đã chạy qua đó trước/sau).
- `psnr_full_eval`, `psnr_road_eval`: ảnh RGB có tốt không. Camera hông thường thấp hơn (cảnh trôi ngang nhanh → nhoè).
- `flat_median_cm_shift0/3`: độ phẳng mặt đường dựng từ độ sâu render — đo được **cả trong vùng mù** (không cần lidar).
  Camera hông lệch nhiều hơn camera trước ở `shift0` → hình học đường sát xe kém (nửa sau của giả thuyết).
- Lưu ý: SplatAD học **một cảnh tĩnh chung** cho cả sequence, nên phần đường sát hông ở frame này vẫn có thể được lidar quét ở
  frame khác (khi xe còn ở xa) → được ràng buộc độ sâu, chỉ là thưa và xiên hơn.

**Sai số so với lidar** (`lidar_depth_error` của từng camera, chỉ có ở đúng vị trí xe):
- `abs_rel` = |d_SplatAD − d_lidar| / d_lidar trung bình; `median_abs_m`, `rmse_m` tính bằng mét; `bias_m` > 0 = SplatAD đoán **xa hơn** thật;
  `delta1` = tỉ lệ điểm sai < 25%.
- So **road (eval)** với **road (train)**: chênh nhiều → hình học đường chỉ đúng ở góc nhìn đã thấy.
- So theo **khoảng cách**: đường xa thường sai nhiều hơn (lidar thưa, nhìn rất xiên).
- Điểm đỏ tập trung ở đâu trong `road_depth_error.mp4`: vạch kẻ? chỗ bóng râm? dưới xe khác? mép đường?

**Chẩn đoán vì sao sai** (`road_depth_diagnosis.*`, mục `diagnosis` trong JSON). Mỗi điểm lidar thật trên mặt đường (độ sâu thật d):

| Nhóm | Điều kiện | Nghĩa |
|---|---|---|
| đúng | \\|ED − d\\| ≤ 15% d | độ sâu camera đúng |
| mặt đường trong suốt | độ đục tia camera tới 1,15·d vẫn < 0,5 | tia camera đi xuyên mặt đường, ED bị kéo về Gaussian ở xa phía sau → mảng vàng |
| Gaussian chắn phía trước | độ đục đã ≥ 0,5 trước 0,85·d | có Gaussian thừa (floater) nằm giữa camera và mặt đường |
| ED bị kéo | còn lại | mặt đường đủ đục, đúng chỗ (độ sâu trung vị đúng) nhưng ED lệch vì phần đuôi phía sau |

- `medrel_cam_ed` vs `medrel_cam_median`: nếu độ sâu **trung vị** đúng hơn hẳn ED → phần lớn sai số là do cách tính ED
  (trung bình có trọng số), không phải mặt đường sai chỗ.
- `medrel_lidar_raw` (Σ w·r theo tia lidar, đúng đại lượng loss lidar dùng khi train) và `frac_lidar_ok_among_cam_wrong`:
  **lidar đúng mà camera sai** → hình học chỉ đúng *theo góc nhìn của lidar*. Loss lidar có phạt mặt đường mờ, nhưng chỉ dọc
  các tia lidar (từ nóc xe); tia camera (thấp hơn, góc khác) đi qua vùng không gian khác mà lidar không giám sát.
- `road_cam_opacity_mean` (JSON) / `road_cam_acc_mean` (per_frame.csv): độ đục tích luỹ trung bình của tia camera trên vùng đường.

**Độ phẳng mặt đường** (`road_flatness`, cả khi dịch làn — không cần lidar): dựng điểm 3D mặt đường (2–30 m) từ độ sâu render,
khớp một mặt phẳng, đo độ lệch. Đường thật gần như phẳng → độ lệch vài cm. `shift3m` lệch nhiều hơn hẳn `shift0m`
→ mặt đường **vỡ khi dịch làn** (Gaussian lơ lửng / lõm). Lưu ý: đường dốc, vồng, hoặc mask SegFormer lẫn vỉa hè cũng làm tăng độ lệch.

**Giới hạn:** lidar đặt cao hơn camera nên vài điểm bị che từ góc camera vẫn được chiếu vào; dịch thời gian camera–lidar
(cột `lidar_dt` trong `frames.json`) không ảnh hưởng mặt đường (tĩnh) nhưng ảnh hưởng xe đang chạy → chỉ đánh giá vùng đường.
"""),
]
save(dp, "03_splatad_depth_084_kaggle.ipynb")


# ===========================================================================
# Notebook 4: BƯỚC 0 của đề xuất cải tiến — chẩn đoán mặt đường gần xe trên checkpoint 084 (không train)
# ===========================================================================
gd = [
    md("""
# SplatAD scene 084 — **Bước 0**: chẩn đoán lỗi độ sâu mặt đường gần xe (không train lại) — Kaggle

Bước 0 trong `docs/02_de_xuat_cai_tien_splatad_mat_duong.md`: trước khi sửa SplatAD, đo xem lỗi đến từ đâu, trên checkpoint 084 đã có.

| Câu hỏi | Cách đo |
|---|---|
| **B'** Gaussian rác *dưới mặt đất* (300k `close_points` ngẫu nhiên lúc khởi tạo, z ∈ [−25, 25] m) có kéo độ sâu ra xa không? | đếm Gaussian tĩnh nằm dưới mặt đất; render thêm 1 lần **tắt** chúng (độ đục × 0) → so độ sâu + ảnh |
| **C** Bao nhiêu lỗi do **cách tính ED** (độ sâu tâm Gaussian, chuẩn hoá theo độ đục)? | render độ sâu **không lệch** kiểu PGSR: giao tia với mặt phẳng của từng Gaussian |
| Gaussian sát mặt đất có **dài / dẹt** bất thường không? | thống kê kích thước, tỉ lệ dài/rộng |

**Độ sâu thật ở mọi pixel mặt đường, kể cả vùng mù lidar** = cắt tia camera với **bản đồ độ cao mặt đất** dựng từ lidar gộp
của mọi lần quét *train* (mặt đường tĩnh: chỗ sát xe ở frame t đã được quét khi xe còn ở phía sau). Bản đồ được kiểm tra lại
với lidar thật (in trong kết luận).

| Kết quả (trong `/kaggle/working/ground_084`) | Nội dung |
|---|---|
| `verdict.md` | ★ **kết luận bằng chữ** cho từng camera (xác nhận / bác bỏ từng nguyên nhân, kèm số liệu) |
| `bad_rate_by_distance.png` | tỉ lệ pixel đường sai > 15% và tỉ lệ "mảng sáng" (báo xa ≥ 1,5×) theo khoảng cách, 4 cách tính độ sâu |
| `underground_gaussians.png` | Gaussian theo độ cao so với mặt đất (số lượng + độ đục) + bản đồ vị trí Gaussian dưới đất |
| `<camera>/ground_diag.mp4`, `stills/` | 6 ô: ảnh thật + mask đường · ED (độ sâu SplatAD) · ED khi tắt Gaussian dưới đất · độ sâu không lệch · độ đục · phần độ đục do Gaussian dưới đất |
| `summary.csv`, `summary.json`, `<camera>/per_frame.csv` | số liệu |

**Cài đặt phiên Kaggle:** GPU **T4** (1 GPU là đủ), Internet **On**.
**Thời gian:** cài môi trường ~30–45 phút · tải 084 ~2–5 phút · bản đồ độ cao + thống kê ~1–2 phút ·
render 4 lần/frame ~10 phút/camera · báo cáo ~3 phút/camera → 3 camera tổng cộng ~1–1,3 giờ.
"""),
    md("""
## 1. Cấu hình + tìm checkpoint của 084

Giống notebook 03: **Add Input** output của version notebook 02 đã train 084 (hoặc dataset chứa `splatad_outputs/pandaset-084`).
"""),
    code("""
import os, sys, glob, re
SEQ = "084"
CAMERAS = "front_camera left_camera right_camera"   # camera hông nhìn nhiều mặt đường sát xe nhất
SHOW = ["front_camera", "left_camera"]              # camera hiện video ngay trong notebook
DS = 2                       # lưu bản đồ ở 1/2 độ phân giải (960x540) cho nhẹ
DMAX = 100                   # màu sáng nhất của thang độ sâu (m)
CMAP = "inferno"
PY = sys.executable
TOOLS = "/kaggle/working/tools"
RAW = f"/tmp/ground_{SEQ}"                 # dữ liệu thô (nặng, không lưu)
OUT = f"/kaggle/working/ground_{SEQ}"      # kết luận + hình + video (được lưu khi Save Version)

cands = []
for root in ("/kaggle/working/splatad_outputs", "/kaggle/input"):
    for ck in glob.glob(f"{root}/**/pandaset-{SEQ}/*/*/nerfstudio_models/step-*.ckpt", recursive=True):
        cands.append((int(re.search(r"step-(\\d+)", ck).group(1)), ck))
assert cands, (f"Không thấy checkpoint của pandaset-{SEQ} trong /kaggle/input. "
               "Add Input output của notebook 02 (hoặc dataset chứa splatad_outputs/pandaset-084).")
step, ck = max(cands)
CFG = os.path.join(os.path.dirname(os.path.dirname(ck)), "config.yml")
assert os.path.exists(CFG), CFG
print(f"Checkpoint bước {step}: {ck}\\nConfig: {CFG}")
!mkdir -p {TOOLS} {OUT}
"""),
    writefile(f"{TOOLS}/pandaset_tools.py", "pandaset_tools.py"),
    writefile(f"{TOOLS}/eval_regions.py", "eval_regions.py"),
    writefile(f"{TOOLS}/render_depth.py", "render_depth.py"),
    writefile(f"{TOOLS}/depth_report.py", "depth_report.py"),
    writefile(f"{TOOLS}/ground_probe.py", "ground_probe.py"),
    writefile(f"{TOOLS}/ground_report.py", "ground_report.py"),
    md("## 2. Cài neurad-studio + SplatAD (giống notebook 02)"),
    *env_cells(SA_ENV, "neurad-studio / SplatAD"),
    pick(sa, 'CHECK = ("import torch, gsplat, nerfstudio, zod'),
    pick(sa, "%%writefile", "check_splatad.py"),
    pick(sa, "!cd /kaggle/working/neurad-studio", "check_splatad.py"),
    md("## 3. Tải sequence 084 (camera + lidar, ~0,45 GB)"),
    code(f"""
if os.path.isdir(f"/tmp/data/pandaset/{{SEQ}}/lidar"):
    print("Đã có dữ liệu", SEQ)
else:
    !{{PY}} -m pip install -q remotezip
    !{{PY}} {TOOLS}/pandaset_tools.py download --seqs {{SEQ}} --out /tmp/data
!du -sh /tmp/data/pandaset/{{SEQ}}
"""),
    md("""
## 4. Đo trên model (môi trường neurad-studio, GPU)

1. **Bản đồ độ cao mặt đất**: gộp mọi lần quét lidar *train*, lưới 0,5 m, mỗi ô lấy phân vị 10% của z (bỏ xe/cây), bỏ ô lệch so
   với lân cận, lấp lỗ ≤ 3 m. Dòng in "Lidar cao hơn mặt đất" phải ≈ 1,7–2 m (chiều cao lắp Pandar64); nếu không, bản đồ sai.
2. **Thống kê Gaussian**: Gaussian tĩnh có tâm thấp hơn mặt đất > 0,5 m = *dưới đất*.
3. **Mỗi frame, 4 lần render**: model đầy đủ · model **tắt** Gaussian dưới đất (ra cả ảnh RGB) · 2 lần render "hình học"
   (pháp tuyến, khoảng cách tới mặt phẳng, z, độ dẹt, cờ dưới đất làm "màu" của Gaussian) → ED, độ sâu không lệch, phần độ đục
   do Gaussian dưới đất. Dòng "kiểm tra: ED tự tính vs độ sâu model" phải ≈ 0 (cách đo khớp với model).
4. **Độ sâu mặt đất D\\*** mỗi pixel: đi dọc tia camera tới khi cắt bản đồ độ cao (≤ 80 m).
"""),
    code(f"""
!cd /kaggle/working/neurad-studio && {{ENV}}/bin/python {TOOLS}/ground_probe.py --load-config {{CFG}} --out {{RAW}} --camera {{CAMERAS}} --ds {{DS}}
!du -sh {{RAW}}/*
"""),
    md("## 5. Báo cáo + kết luận (Python mặc định của Kaggle: SegFormer, matplotlib)"),
    code(f"""
!{{PY}} -m pip install -q imageio-ffmpeg
!{{PY}} {TOOLS}/ground_report.py --in {{RAW}} --out {{OUT}} --dmax {{DMAX}} --cmap {{CMAP}}
"""),
    code("""
import json, pandas as pd
from IPython.display import Markdown, Video, Image as IImage, display
display(Markdown(open(f"{OUT}/verdict.md", encoding="utf-8").read()))
display(IImage(f"{OUT}/bad_rate_by_distance.png", width=1300))
display(IImage(f"{OUT}/underground_gaussians.png", width=1300))
S = pd.read_csv(f"{OUT}/summary.csv")
cols = ["camera", "frames", "dist", "n_px", "ed_bad", "ed_ab_bad", "dunb_bad", "dunb_ab_bad", "ed_far", "ed_ab_far",
        "hole_rate", "hole_rate_ab", "ug_share_mean", "flat_mean"]
display(S[S.frames.isin(["all", "eval"])][cols].round(3))
for cam in SHOW:
    p = f"{OUT}/{cam}/ground_diag.mp4"
    if os.path.exists(p):
        print(cam); display(Video(p, embed=True, width=1300))
"""),
    md("""
## 6. Đọc kết quả → chọn thí nghiệm tiếp theo

| Cột | Nghĩa |
|---|---|
| `ed_bad` | % pixel đường (theo khoảng cách D\\*) mà độ sâu SplatAD (ED) sai > 15% |
| `ed_far` | % pixel báo xa ≥ 1,5 lần (hoặc tia không chạm Gaussian nào) = **mảng sáng** trong video độ sâu |
| `ed_ab_*` | như trên khi **tắt** Gaussian dưới đất |
| `dunb_*`, `dunb_ab_*` | độ sâu **không lệch** (giao tia–mặt phẳng), đầy đủ / tắt dưới đất |
| `hole_rate`, `hole_rate_ab` | % pixel đường có độ đục tích luỹ < 0,5 (mặt đường thủng) |
| `ug_share_mean` | phần độ đục của tia camera trên mặt đường do Gaussian dưới đất đóng góp |
| `flat_mean` | độ dẹt trung bình (1 = rất dẹt → pháp tuyến và độ sâu không lệch đáng tin) |

**Quy tắc quyết định** (cũng là logic của `verdict.md`; ngưỡng đơn giản, luôn xem kèm video):

| Quan sát | Kết luận | Thí nghiệm nên ưu tiên |
|---|---|---|
| `ed_ab_bad` ≪ `ed_bad` và `hole_rate_ab` ≈ `hole_rate` | Gaussian dưới đất chỉ làm hỏng độ sâu | **E0'** (bỏ `close_points` dưới đất): rẻ nhất, có thể đã đủ |
| `ed_ab_bad` ≪ `ed_bad` nhưng `hole_rate_ab` tăng mạnh / PSNR đường giảm | mặt đường thật quá mỏng, camera "vẽ" mặt đường từ Gaussian dưới đất | E0' **kèm** P1 (Gaussian mặt đường đục, phẳng) + P2 (giám sát độ sâu) |
| `dunb_bad` ≪ `ed_bad` | một phần lỗi do cách tính ED (độ sâu tâm Gaussian) | P3 (độ sâu không lệch + nhất quán pháp tuyến) |
| `dunb_ab_bad` vẫn cao | lỗi hình học thật ở vùng không được giám sát | P1 + P2 |
| `ed_ab_bad` ≫ `ed_bad`, độ đục vẫn ≈ 1 (kết quả thật của 084) | **mặt đường bị rò**: tia đi xuyên mặt đường, phần trọng số còn lại rơi vào Gaussian dưới đất; tắt chúng thì rơi vào thứ còn xa hơn | **E2** (notebook 05): giám sát độ sâu mặt đường + bỏ init dưới đất + không phạt độ đục lớp mặt đường |

**Giới hạn:** D\\* giả định mặt đường liên tục giữa các điểm lidar (lấp lỗ ≤ 3 m) và mask SegFormer đúng; lề đường, gờ giảm tốc
và xe đỗ sát lề có thể làm D\\* lệch vài chục cm (xem dòng kiểm tra D\\* với lidar trong `verdict.md`). Bản đồ dựng từ lidar *train*;
frame eval dùng chung bản đồ (mặt đường tĩnh) nên đây là phép đo hình học, không phải đo khả năng tổng quát hoá của ảnh.
"""),
]
save(gd, "04_splatad_ground_diag_084_kaggle.ipynb")


# ===========================================================================
# Notebook 5: thí nghiệm E2 — train lại 084 với giám sát độ sâu mặt đường, so với SplatAD gốc
# ===========================================================================
e2 = [
    md("""
# SplatAD scene 084 — **Thí nghiệm E2**: sửa "mặt đường gần xe bị rò" — Kaggle

Bước 0 (notebook 04) cho thấy: lớp Gaussian mặt đường gần xe **không đủ đục** (độ đục trung vị 0,2, hạt 4 cm), tia camera đi
xuyên qua và lấy 20–30% trọng số từ Gaussian **dưới đất** → ED (độ sâu SplatAD) bị kéo ra xa → mảng sáng.
Ảnh train sai như ảnh eval: đây là lỗi hình học, không phải lỗi tổng quát hoá.

**E2** = SplatAD + 3 thay đổi (`splatad_tools/splatad_e2.py`, vá trong tiến trình, không sửa neurad-studio):

| # | Thay đổi | Nhắm vào |
|---|---|---|
| 1 | **Giám sát độ sâu mặt đường dày đặc** (P2a): D\\* = tia camera cắt bản đồ độ cao mặt đất (lidar *train* gộp) trên mask đường SegFormer, cả vùng mù lidar. Loss λ·mean\\|log ED − log D\\*\\|, λ = 0,1 | phạt thẳng trọng số nằm **sau** mặt đường |
| 2 | Bỏ `close_points` khởi tạo nằm dưới mặt đất (E0') | Gaussian rác dưới đất |
| 3 | Không phạt độ đục (`mcmc_opacity_reg`) với Gaussian lớp mặt đường (±0,3 m) | cho mặt đường được đục hẳn |

Các model (mỗi model 1 GPU, 2 GPU chạy song song), cùng số bước, số Gaussian tối đa, camera như checkpoint gốc (đọc từ
`config.yml` của nó):

| run | Thay đổi | Để trả lời |
|---|---|---|
| `e2` | 1 + 2 + 3, λ = 0,1 | E2 đầy đủ (vòng 1: pixel sai 0–10 m 35–81% → 0,3–1%; SSIM −0,007, LPIPS +0,008) |
| `e0p` | chỉ 2 | đối chứng (vòng 1: **tệ hơn** gốc → gốc lỗi là mặt đường không đục, không phải init) |
| `e2_reg` | 1 + 2, **giữ** phạt độ đục mặt đường | thay đổi 3 có cần không? Nó có làm MCMC dồn Gaussian về mặt đường (2,3 triệu, 54%) và kéo SSIM/LPIPS xuống không? |
| `e2_l05` | 1 + 2 + 3, **λ = 0,05** | λ nhỏ hơn có giữ được mặt đường mà bớt ảnh hưởng chất lượng ảnh không? |

**Dùng lại vòng 1, khỏi train lại `e2`/`e0p`:** Add Input thêm **output của lần chạy notebook 05 trước** (thư mục `e2_084`
có `splatad_outputs/`, `diag/`, `logs/`). Notebook tự nhận checkpoint, báo cáo đo và metric cũ, chỉ train / đo / render 2 run
mới. Không có Input đó thì train lại cả 4 run (~7–8 giờ).

**Đánh giá công bằng (không vòng tròn):** E2 học theo bản đồ dựng từ lidar *train*, nên phép đo dùng bản đồ dựng từ lidar
**eval** (`ground_probe.py --map-split eval`) và chỉ đo **frame eval**. Model gốc được đo lại cùng cách.

| Kết quả (trong `/kaggle/working/e2_084`) | Nội dung |
|---|---|
| `compare/compare.md` | ★ bảng so sánh + kết luận theo tiêu chí thành công (pixel sai 0–10 m giảm ≥ một nửa, PSNR không giảm > 0,3 dB) |
| `compare/compare_bad_rate.png`, `compare/e2_training.png` | tỉ lệ pixel sai / mảng sáng theo khoảng cách; đường học của loss E2 |
| `diag/<run>/` | báo cáo `ground_report.py` từng model (verdict, video 6 ô, ảnh tĩnh) + `metrics.json` (PSNR/SSIM/LPIPS/FID toàn bộ ảnh eval) |
| `splatad_outputs/pandaset-084-<run>/` | checkpoint (Save Version để giữ lại) |

**Cài đặt phiên Kaggle:** GPU **T4 x2**, Internet **On**, **Add Input**: output notebook 02 có checkpoint 084 (như notebook 03/04)
và (nên có) output notebook 05 lần trước.
**Thời gian** (chạy thật, có dùng lại vòng 1): cài môi trường ~30–45 phút · mask đường ~3 phút · train 2 run mới 10001 bước
~1–1,3 giờ (song song) · đo 2 model ~30 phút · render eval ~1–1,5 giờ → tổng **~3,5–4,5 giờ** → **Save Version → Save & Run All**.
Chạy thử trước với `QUICK_TEST = True` (~1 giờ, 501 bước, chỉ `e2_l05`) để dò lỗi.

**Chế độ bài báo (`PAPER = True`):** train đúng điều kiện bài báo SplatAD: **30001 bước**, MCMC tối đa **5 triệu Gaussian**
(`PAPER_CAP`), lịch độ phân giải (1/4 → 1/2 ở bước 3000 → đầy đủ ở bước 6000) và lịch learning rate giữ nguyên như code gốc.
Mặc định (`PAPER = False`) là 10001 bước, 3 triệu Gaussian: rẻ hơn ~3 lần, vẫn công bằng giữa các model vì cùng điều kiện,
nhưng không đặt cạnh bảng số của bài báo được.
- Mỗi run 30001 bước trên 1 T4 ước tính **~5–6,5 giờ** (đo ở 3 triệu Gaussian: ~0,55 s/bước sau bước 3000; 5 triệu chậm hơn).
- Kết quả ghi vào thư mục / tên thí nghiệm có hậu tố `-paper`, không lẫn với bản 10k.
- **Giới hạn 12 giờ/phiên Kaggle:** train tự dừng trước hạn (`SESSION_H`, chừa `POST_H` giờ cho đo + render eval). Checkpoint lưu mỗi
  2000 bước. Run chưa xong thì chưa đo; **chạy lại notebook với output phiên trước làm Input** → train tiếp từ checkpoint gần nhất.
- **Hết VRAM ở 5 triệu Gaussian** (T4 15 GB): chạy thử `QUICK_TEST = True` + `PAPER = True` trước (1001 bước, lên độ phân giải đầy đủ
  từ bước 200, đạt trần Gaussian quanh bước 800 → lộ lỗi bộ nhớ trong ~15 phút). Nếu hết bộ nhớ: giảm `PAPER_CAP` (4 triệu) và ghi rõ
  khi báo cáo.

Chế độ bài báo chỉ train `base` (SplatAD gốc, train lại qua cùng script với mọi thay đổi E2 tắt) và `e2`: 2 run song song
~5–6,5 giờ → tổng ~9–10 giờ, vừa 1 phiên nếu không hết VRAM.
"""),
    md("## 1. Cấu hình"),
    code("""
import os, sys, glob, re, json, subprocess, time, shutil
QUICK_TEST = True            # True: 501 bước, chỉ e2_l05, đo 3 frame/camera -> dò lỗi. False: chạy thật (Save & Run All)
PAPER = False                # True = điều kiện bài báo SplatAD: 30001 bước, tối đa PAPER_CAP Gaussian, train lại cả gốc
PAPER_CAP = 5_000_000        # hết VRAM trên T4 -> 4_000_000 (ghi rõ khi báo cáo)
SESSION_H, POST_H = 11.5, 3.0  # giờ tối đa của phiên Kaggle; giờ chừa cho đo + render eval sau train (train tự dừng trước)
T0 = time.time()
SEQ = "084"
RUNS = {                     # tên -> cờ của splatad_e2.py (mỗi model 1 GPU; nhiều model hơn GPU thì xếp hàng)
    "e2":     "--e2-depth-loss True  --e2-drop-ug-init True --e2-road-no-opacity-reg True",
    "e0p":    "--e2-depth-loss False --e2-drop-ug-init True --e2-road-no-opacity-reg False",
    # vòng 2: tách vai trò của từng phần (cờ riêng của run đứng SAU E2_ARGS nên ghi đè được, vd --e2-lambda)
    "e2_reg": "--e2-depth-loss True  --e2-drop-ug-init True --e2-road-no-opacity-reg False",   # giữ phạt độ đục mặt đường
    "e2_l05": "--e2-depth-loss True  --e2-drop-ug-init True --e2-road-no-opacity-reg True --e2-lambda 0.05",
    # "e0":  "--e2-depth-loss False --e2-drop-ug-init False --e2-road-no-opacity-reg False",   # train lại gốc, cùng môi trường
}
E2_LAMBDA, E2_START, E2_RAMP = 0.1, 1000, 1000   # λ của loss độ sâu; bật từ bước E2_START, tăng dần trong E2_RAMP bước
PROBE_CAMERAS = "front_camera left_camera right_camera"
SHOW = ["left_camera", "front_camera"]
RUN_RENDER_EVAL = True       # PSNR/SSIM/LPIPS/FID toàn bộ ảnh eval (~45 phút/model, chạy song song 2 GPU)
DS, DMAX, CMAP = 2, 100, "inferno"
PY = sys.executable
TOOLS = "/kaggle/working/tools"
TAG = ("-paper" if PAPER else "") + ("-quick" if QUICK_TEST else "")
WORK = f"/kaggle/working/e2_{SEQ}{TAG}"
OUT_ROOT = f"{WORK}/splatad_outputs"
RAW = f"/tmp/e2_raw_{SEQ}{TAG}"
MASKS = f"/tmp/road_masks_{SEQ}.npz"
MAXF = "--max-frames 3" if QUICK_TEST else ""
if PAPER:                     # train lại gốc cùng điều kiện (mọi thay đổi E2 tắt) + E2 đầy đủ
    RUNS = {"base": "--e2-depth-loss False --e2-drop-ug-init False --e2-road-no-opacity-reg False", "e2": RUNS["e2"]}
EXTRA = ""                   # cờ train thêm
if QUICK_TEST:
    RUNS = {"e2": RUNS["e2"]} if PAPER else {"e2_l05": RUNS["e2_l05"]}   # thử cả cờ ghi đè λ
    RUN_RENDER_EVAL = False
    E2_START, E2_RAMP = 100, 100     # chạy ngắn: bật loss sớm để chạy thử có kiểm tra cả loss
    if PAPER:                        # thử VRAM: độ phân giải đầy đủ từ bước 200, MCMC chạm trần quanh bước 800
        EXTRA = "--pipeline.model.resolution-schedule 100"
E2_ARGS = f"--e2-lambda {E2_LAMBDA} --e2-start {E2_START} --e2-ramp {E2_RAMP} --e2-dmax 40"

# checkpoint gốc (giống notebook 03/04)
cands = []
for root in ("/kaggle/working/splatad_outputs", "/kaggle/input"):
    for ck in glob.glob(f"{root}/**/pandaset-{SEQ}/*/*/nerfstudio_models/step-*.ckpt", recursive=True):
        cands.append((int(re.search(r"step-(\\d+)", ck).group(1)), ck))
assert cands, f"Không thấy checkpoint gốc pandaset-{SEQ}: Add Input output của notebook 02 (như notebook 03/04)."
_, ck = max(cands)
BASE_CFG = os.path.join(os.path.dirname(os.path.dirname(ck)), "config.yml")
print("Checkpoint gốc:", ck)
os.makedirs(TOOLS, exist_ok=True); os.makedirs(WORK, exist_ok=True)

# Dùng lại kết quả lần chạy trước (Add Input output notebook 05 cũ): checkpoint tự tìm thấy trong /kaggle/input
# (bỏ qua train), còn báo cáo đo + metric + log E2 thì chép về WORK (bỏ qua đo / render eval).
prev = [os.path.dirname(os.path.dirname(p)) for p in glob.glob(f"/kaggle/input/**/e2_{SEQ}{TAG}/compare/compare.md", recursive=True)]
for P in prev[:1]:
    print("Dùng lại kết quả cũ:", P)
    for d in sorted(glob.glob(f"{P}/diag/*")):
        n = os.path.basename(d)
        if not os.path.exists(f"{WORK}/diag/{n}"):
            shutil.copytree(d, f"{WORK}/diag/{n}"); print("  diag:", n)
    for d in sorted(glob.glob(f"{P}/logs/*/")):
        n = os.path.basename(os.path.normpath(d))
        if not os.path.exists(f"{WORK}/logs/{n}"):
            shutil.copytree(d, f"{WORK}/logs/{n}"); print("  log E2:", n)
if not prev and not QUICK_TEST:
    print("Không thấy kết quả cũ trong Input -> train mới", list(RUNS))
"""),
    writefile(f"{TOOLS}/pandaset_tools.py", "pandaset_tools.py"),
    writefile(f"{TOOLS}/eval_regions.py", "eval_regions.py"),
    writefile(f"{TOOLS}/render_depth.py", "render_depth.py"),
    writefile(f"{TOOLS}/depth_report.py", "depth_report.py"),
    writefile(f"{TOOLS}/ground_probe.py", "ground_probe.py"),
    writefile(f"{TOOLS}/ground_report.py", "ground_report.py"),
    writefile(f"{TOOLS}/render_eval.py", "render_eval.py"),
    writefile(f"{TOOLS}/road_masks.py", "road_masks.py"),
    writefile(f"{TOOLS}/splatad_e2.py", "splatad_e2.py"),
    writefile(f"{TOOLS}/e2_compare.py", "e2_compare.py"),
    md("## 2. Cài neurad-studio + SplatAD (giống notebook 02)"),
    *env_cells(SA_ENV, "neurad-studio / SplatAD"),
    pick(sa, 'CHECK = ("import torch, gsplat, nerfstudio, zod'),
    pick(sa, "%%writefile", "check_splatad.py"),
    pick(sa, "!cd /kaggle/working/neurad-studio", "check_splatad.py"),
    md("## 3. Tải sequence 084 + đọc cấu hình train của model gốc"),
    code(f"""
if os.path.isdir(f"/tmp/data/pandaset/{{SEQ}}/lidar"):
    print("Đã có dữ liệu", SEQ)
else:
    !{{PY}} -m pip install -q remotezip
    !{{PY}} {TOOLS}/pandaset_tools.py download --seqs {{SEQ}} --out /tmp/data
!du -sh /tmp/data/pandaset/{{SEQ}}
"""),
    code("""
# E2 phải train CÙNG điều kiện với model gốc: số bước, số Gaussian tối đa, camera, actor biến dạng
src = ("import yaml, json; c = yaml.load(open('%s'), Loader=yaml.Loader); dp = c.pipeline.datamanager.dataparser; "
       "print(json.dumps({'iters': c.max_num_iterations, 'cap': c.pipeline.model.mcmc_cap_max, "
       "'cams': list(dp.cameras), 'deform': bool(getattr(dp, 'include_deformable_actors', False))}))" % BASE_CFG)
r = subprocess.run([f"{ENV}/bin/python", "-c", src], cwd="/kaggle/working/neurad-studio", capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
BASE = json.loads(r.stdout.strip().splitlines()[-1])
if PAPER:
    BASE["iters"], BASE["cap"] = 30001, PAPER_CAP     # lịch độ phân giải + learning rate: giữ mặc định của SplatAD
ITERS = (1001 if PAPER else 501) if QUICK_TEST else BASE["iters"]
print("Model gốc:", BASE, "| E2 train", ITERS, "bước")
"""),
    md("""
## 4. Mask mặt đường cho mọi ảnh (SegFormer, Python mặc định của Kaggle)

Lớp `road` của Cityscapes, độ tin cậy ≥ 0,7, co mép 1 ô (4 px) để bỏ vỉa hè / chân xe. Lưu ở 1/4 độ phân giải.
"""),
    code("""
MASK_CAMS = ("--cameras " + " ".join(c if c.endswith("_camera") else f"{c}_camera" for c in BASE["cams"])
             if "all" not in BASE["cams"] else "")       # "" = cả 6 camera
if os.path.exists(MASKS):
    print("Đã có", MASKS)
else:
    !{PY} {TOOLS}/road_masks.py --data /tmp/data/pandaset --seq {SEQ} {MASK_CAMS} --out {MASKS} --preview {WORK}/mask_preview
from IPython.display import Image as IImage, display
for p in sorted(glob.glob(f"{WORK}/mask_preview/*.jpg"))[:4]:
    display(IImage(p, width=700))
"""),
    md("""
## 5. Train (mỗi model 1 GPU, chạy nền)

Lệnh = lệnh train của notebook 02 với `splatad_e2.py <cờ E2> --` đứng trước. Dòng log `[E2] …` cho biết:
- **bản đồ độ cao**: "lidar cao hơn mặt đất" phải ≈ 2,1 m (như bước 0);
- **khởi tạo**: số `close_points` dưới đất đã bỏ (~150k / 300k);
- `[E2] N ảnh train, M ảnh có mask đường` (M phải > 0);
- cứ 500 bước: sai số tương đối trung vị ED vs D\\* và % pixel báo xa trên **ảnh train** → phải giảm dần sau bước 1000.
"""),
    code("""
GPUS = list(range(torch.cuda.device_count()))
CAMS_ARG = f"--cameras {' '.join(BASE['cams'])}"

def latest_ckpt(run):
    best = None
    for root in (OUT_ROOT, "/kaggle/input"):
        for ck in glob.glob(f"{root}/**/pandaset-{SEQ}-{run}{TAG}/*/*/nerfstudio_models/step-*.ckpt", recursive=True):
            step = int(re.search(r"step-(\\d+)", ck).group(1))
            if best is None or step > best[0]:
                d = os.path.dirname(ck)
                best = (step, d, os.path.join(os.path.dirname(d), "config.yml"))
    return best

def train_cmd(run, flags, load_dir=None):
    resume = f"--load-dir {load_dir}" if load_dir else ""
    return (f"{ENV}/bin/python {TOOLS}/splatad_e2.py {E2_ARGS} {flags} --e2-masks {MASKS} --e2-out {WORK}/logs/{run} -- "
            f"splatad --output-dir {OUT_ROOT} --experiment-name pandaset-{SEQ}-{run}{TAG} --vis tensorboard "
            f"--max-num-iterations {ITERS} {resume} --steps-per-eval-all-images 1000000000 "
            f"--pipeline.model.mcmc-cap-max {BASE['cap']} {EXTRA} "
            f"pandaset-data --data /tmp/data/pandaset --sequence {SEQ} {CAMS_ARG} --include-deformable-actors {BASE['deform']}")

todo = []
for run, flags in RUNS.items():
    lc = latest_ckpt(run)
    if lc and lc[0] >= ITERS - 1:
        print(f"[{run}] đã train xong (bước {lc[0]}) -> bỏ qua")
    else:
        todo.append((run, flags, lc[1] if lc else None))
        print(f"[{run}] " + (f"train tiếp từ bước {lc[0]}" if lc else "train mới"))
procs, logs = [], []
os.makedirs(f"{WORK}/logs", exist_ok=True)
DEADLINE = int(T0 + (SESSION_H - POST_H) * 3600)   # train dừng lúc này (giữ giờ cho đo + render eval, tránh mất output)
print(f"Train dừng muộn nhất sau {(DEADLINE - time.time()) / 3600:.1f} giờ nữa (SESSION_H={SESSION_H}, POST_H={POST_H})")
for g in GPUS:
    queue = todo[g::len(GPUS)]
    if not queue: continue
    sh, log = f"{WORK}/logs/train_gpu{g}.sh", f"{WORK}/logs/train_gpu{g}.log"
    with open(sh, "w") as f:
        f.write("cd /kaggle/working/neurad-studio\\n")
        for run, flags, load_dir in queue:
            f.write(f"echo '===== RUN {run} ====='\\nleft=$(( {DEADLINE} - $(date +%s) ))\\n"
                    f"if [ $left -gt 600 ]; then CUDA_VISIBLE_DEVICES={g} timeout $left {train_cmd(run, flags, load_dir)}; rc=$?\\n"
                    f"  [ $rc -eq 124 ] && echo '===== RUN {run}: HẾT GIỜ PHIÊN, dừng (checkpoint 2000 bước gần nhất còn giữ) ====='\\n"
                    f"  [ $rc -ne 0 ] && [ $rc -ne 124 ] && echo '===== RUN {run}: LỖI khi train ====='\\n"
                    f"else echo '===== RUN {run}: bỏ qua, không còn giờ trong phiên ====='; fi\\n")
    procs.append(subprocess.Popen(f"bash {sh} > {log} 2>&1", shell=True)); logs.append(log)
    print(f"GPU {g}: {[r for r, _, _ in queue]} -> log {log}")
if todo: print("\\nVí dụ lệnh:", train_cmd(*todo[0]))
"""),
    code("""
# Theo dõi (chặn đến khi train xong -> phù hợp Save & Run All). Bấm Stop để thoát, train VẪN chạy nền.
from IPython.display import clear_output
try:
    while procs:
        clear_output(wait=True)
        for log in logs:
            lines = [l for l in re.split(r"[\\r\\n]", open(log, errors="ignore").read()) if l.strip()]
            head = [l for l in lines if "===== RUN" in l or l.startswith("[E2]") and ("bản đồ" in l or "khởi tạo" in l or "ảnh train," in l)]
            e2l = [l for l in lines if l.startswith("[E2] bước")]
            table = [l for l in lines if re.match(r"^\\s*\\d+ \\(\\s*[\\d.]+%\\)", l)]
            print(f"--- {log}"); print("\\n".join(head[-4:]))
            print("\\n".join(e2l[-2:])); print("\\n".join(table[-2:]) if table else "\\n".join(lines[-5:]))
        !nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
        if all(p.poll() is not None for p in procs):
            print("\\nĐã train xong."); break
        time.sleep(60)
except KeyboardInterrupt:
    print("Thoát theo dõi (train vẫn chạy nền).")
for run in RUNS:
    lc = latest_ckpt(run)
    print(run, "->", f"bước {lc[0]}/{ITERS}: {lc[2]}" if lc else "KHÔNG có checkpoint (xem log)")
    if lc and lc[0] < ITERS - 1:
        print(f"   CHƯA XONG -> Save Version, rồi chạy lại notebook với output phiên này làm Input để train tiếp")
for log in logs:
    if "out of memory" in open(log, errors="ignore").read().lower():
        print(f"!! HẾT VRAM trong {log}: giảm PAPER_CAP (vd 4_000_000) / bớt camera, ghi rõ khi báo cáo")
"""),
    md("""
## 6. Đo mặt đường gần xe trên cả model gốc và model mới (cùng cách đo)

`ground_probe.py --map-split eval --split eval`: bản đồ độ cao dựng từ lidar **eval** (E2 không học từ đó), chỉ đo frame
**eval**. Mỗi model 1 GPU, chạy song song; sau đó `ground_report.py` cho từng model.
"""),
    code("""
MODELS = {} if PAPER else {"base": BASE_CFG}   # chế độ bài báo: gốc là run "base" train lại 30k
for run in RUNS:
    lc = latest_ckpt(run)
    if lc and lc[0] >= ITERS - 1: MODELS[run] = lc[2]
    elif lc: print(f"[{run}] mới tới bước {lc[0]}/{ITERS} -> chưa đo (chạy lại notebook với output này làm Input)")
    else: print(f"[{run}] chưa có checkpoint -> bỏ qua")
print("Model được đo:", list(MODELS))

def run_parallel(jobs):
    \"\"\"jobs: [(tên, lệnh shell)] -> chạy mỗi GPU một hàng đợi, chờ xong, in đuôi log.\"\"\"
    ps = []
    for g in GPUS:
        q = jobs[g::len(GPUS)]
        if not q: continue
        sh = f"{WORK}/logs/jobs_gpu{g}.sh"
        with open(sh, "w") as f:
            f.write("cd /kaggle/working/neurad-studio\\n")
            for name, cmd in q:
                f.write(f"CUDA_VISIBLE_DEVICES={g} {cmd} > {WORK}/logs/{name}.log 2>&1\\n")
        ps.append(subprocess.Popen(["bash", sh]))
    for p in ps: p.wait()
    for name, _ in jobs:
        print(f"===== {name} =====\\n" + "".join(open(f"{WORK}/logs/{name}.log", errors="ignore").readlines()[-6:]))

jobs = [(f"probe_{n}", f"{ENV}/bin/python {TOOLS}/ground_probe.py --load-config {cfg} --out {RAW}/{n} "
                       f"--camera {PROBE_CAMERAS} --ds {DS} --map-split eval --split eval {MAXF}")
        for n, cfg in MODELS.items() if not os.path.exists(f"{WORK}/diag/{n}/summary.csv")]
run_parallel(jobs)
!{PY} -m pip install -q imageio-ffmpeg
for n in MODELS:
    if os.path.exists(f"{WORK}/diag/{n}/summary.csv"):
        print(n, "đã có báo cáo"); continue
    !{PY} {TOOLS}/ground_report.py --in {RAW}/{n} --out {WORK}/diag/{n} --dmax {DMAX} --cmap {CMAP} 2>&1 | tail -3
miss = [n for n in MODELS if not os.path.exists(f"{WORK}/diag/{n}/summary.csv")]
assert not miss, f"ground_report.py lỗi với {miss} (xem traceback ở trên)"
"""),
    md("""
## 7. Chất lượng ảnh trên toàn bộ ảnh eval (PSNR / SSIM / LPIPS / FID dịch làn)

Dùng lại `render_eval.py` của notebook 02. Nếu Input có sẵn `region_report/084/splatad_metrics.json` của model gốc thì dùng
lại, khỏi render model gốc. Ảnh PNG được xoá sau khi tính xong (mỗi model vài GB).
"""),
    code("""
if RUN_RENDER_EVAL:
    found = glob.glob(f"/kaggle/input/**/region_report/{SEQ}/splatad_metrics.json", recursive=True)
    if found and not PAPER and os.path.exists(f"{WORK}/diag/base") and not os.path.exists(f"{WORK}/diag/base/metrics.json"):
        shutil.copy(found[0], f"{WORK}/diag/base/metrics.json"); print("Dùng lại metric model gốc:", found[0])
    jobs = [(f"eval_{n}", f"{ENV}/bin/python {TOOLS}/render_eval.py --load-config {cfg} --out /tmp/e2_eval/{n}")
            for n, cfg in MODELS.items() if not os.path.exists(f"{WORK}/diag/{n}/metrics.json")]
    run_parallel(jobs)
    for n in MODELS:
        if os.path.exists(f"/tmp/e2_eval/{n}/metrics.json"):
            os.makedirs(f"{WORK}/diag/{n}", exist_ok=True)
            shutil.copy(f"/tmp/e2_eval/{n}/metrics.json", f"{WORK}/diag/{n}/metrics.json")
    !rm -rf /tmp/e2_eval
"""),
    md("## 8. So sánh"),
    code("""
from IPython.display import Markdown, Video
if "base" not in MODELS or len(MODELS) < 2:
    print("Chưa đủ model đã train xong để so sánh:", list(MODELS))
else:
    args = " ".join(f"--run {n}={WORK}/diag/{n}" for n in MODELS)
    args += " " + " ".join(f"--metrics {n}={WORK}/diag/{n}/metrics.json" for n in MODELS if os.path.exists(f"{WORK}/diag/{n}/metrics.json"))
    args += " " + " ".join(f"--e2log {r}={WORK}/logs/{r}/e2_log.jsonl" for r in RUNS if os.path.exists(f"{WORK}/logs/{r}/e2_log.jsonl"))
    !{PY} {TOOLS}/e2_compare.py {args} --base base --frames eval --out {WORK}/compare > /dev/null
    display(Markdown(open(f"{WORK}/compare/compare.md", encoding="utf-8").read()))
    display(IImage(f"{WORK}/compare/compare_bad_rate.png", width=1300))
    if os.path.exists(f"{WORK}/compare/e2_training.png"):
        display(IImage(f"{WORK}/compare/e2_training.png", width=1100))
"""),
    code("""
# Cùng một frame: model gốc (trên) và từng model mới (dưới)
for cam in SHOW:
    for p in sorted(glob.glob(f"{WORK}/diag/base/{cam}/stills/*.png"))[1:2]:
        for n in MODELS:
            q = p.replace("/diag/base/", f"/diag/{n}/")
            if os.path.exists(q):
                print(n, cam, os.path.basename(q)); display(IImage(q, width=1300))
for n in MODELS:
    p = f"{WORK}/diag/{n}/{SHOW[0]}/ground_diag.mp4"
    if n != "base" and os.path.exists(p):
        print(n, SHOW[0]); display(Video(p, embed=True, width=1300))
"""),
    md("""
## 9. Đọc kết quả

| Quan sát (trong `compare.md`) | Ý nghĩa | Bước tiếp |
|---|---|---|
| `e2`: pixel sai 0–10 m giảm ≥ một nửa, PSNR không giảm > 0,3 dB | giám sát độ sâu sửa được mặt đường rò | thêm P1 (E3: Gaussian mặt đường phẳng) để mặt đường phẳng khi dịch làn; thử scene khác |
| `e0p` gần bằng `e2` | phần lớn cải thiện đến từ việc bỏ init dưới đất | giữ E0' (gần như miễn phí); λ của E2 có thể giảm |
| `e0p` ≈ gốc, `e2` tốt hơn nhiều | lỗi do thiếu giám sát vùng mù (nguyên nhân A/B) | đúng hướng P2; thử P2b (độ sâu đơn ảnh) cho vùng ngoài mặt đường |
| `e2` giảm pixel sai nhưng PSNR giảm > 0,3 dB | loss độ sâu tranh chấp với ảnh | giảm `--e2-lambda` (0,05), hoặc tăng `--e2-start` |
| `e2` không đổi | kiểm tra log `[E2]`: số ảnh có mask, sai số trên ảnh train có giảm không | nếu ảnh train đã khớp D\\* mà eval không → xem `ug_share` (rò còn không) |
| "phần độ đục dưới đất" (bảng 1) | thước đo trực tiếp của rò | phải giảm mạnh ở `e2` |
| `e2_reg` ≈ `e2` về mặt đường, SSIM/LPIPS ≈ gốc, lớp sát đất (bảng 4) không phình | thay đổi 3 không cần, chính nó gây tác dụng phụ | bỏ thay đổi 3: cấu hình chuẩn = 1 + 2 |
| `e2_reg` mặt đường kém hơn rõ (pixel sai 0–10 m > vài %) | phạt độ đục vẫn kéo mặt đường mờ đi, cần thay đổi 3 | giữ 3; nếu muốn bớt dồn Gaussian thì giới hạn số Gaussian mặt đường / loại khỏi tái sinh MCMC |
| `e2_l05` ≈ `e2` về mặt đường, ảnh tốt hơn `e2` | λ = 0,1 thừa | dùng λ = 0,05 |
| `e2_l05` mặt đường kém hơn rõ | λ = 0,05 chưa đủ | giữ λ = 0,1 |
| Chênh PSNR < ~0,1 dB, SSIM < ~0,003 giữa các run | nằm trong dao động giữa 2 lần train (vòng 1: `e0p` hơn gốc 0,12 dB) | không kết luận từ chênh lệch nhỏ này |

**Giới hạn:** D\\* giả định mặt đường liên tục (lấp lỗ ≤ 3 m); mask SegFormer có thể lẫn vỉa hè. Giám sát và đánh giá đều chỉ
trên pixel **đường**; vỉa hè / bãi cỏ sát xe vẫn chưa được giám sát.
"""),
]
save(e2, "05_splatad_e2_road_depth_084_kaggle.ipynb")


# ===========================================================================
# Notebook 6: thí nghiệm E3 — mặt đường hình học (bản đồ độ cao + điểm giả + Gaussian dẹt, pháp tuyến, neo)
# ===========================================================================
def variant(cell, *pairs):
    """Bản sao 1 ô (từ pick) có thay vài đoạn chữ; báo lỗi nếu không thấy đoạn cần thay."""
    import copy
    c = copy.deepcopy(cell)
    s = c["source"]
    for a, b in pairs:
        assert a in s, f"variant: không thấy {a[:60]!r}"
        s = s.replace(a, b)
    c["source"] = s
    return c


e3 = [
    md("""
# SplatAD scene 084 — **Thí nghiệm E3**: mặt đường hình học — Kaggle

E2 (notebook 05) sửa được "mặt đường rò" bằng giám sát độ sâu D\\*. E3 thêm **hình học mặt đường** vào chính các Gaussian:

| # | Thay đổi (`splatad_e2.py --e3-*`) | Ý nghĩa |
|---|---|---|
| 4 | **Ô đường + điểm giả**: mỗi tia camera trên mask đường SegFormer cắt bản đồ độ cao (lidar train) → bỏ phiếu ô đường (lưới 0,5 m). Ô đường camera thấy mà **chưa có điểm lidar** → thêm điểm khởi tạo giả nằm đúng trên mặt đường (k×k điểm/ô, màu lấy từ ảnh). Tổng số Gaussian không vượt model gốc | Gaussian mặt đường có sẵn ở vùng lidar không phủ |
| 5 | **Loss dẹt**: relu(log s_min − log 3 mm) | Gaussian mặt đường thành "đĩa" mỏng (sàn 3 mm, không ép = 0 để tránh suy biến) |
| 6 | **Loss pháp tuyến**: 1 − \\|n_G · n_đường\\| (n_đường từ độ dốc bản đồ độ cao) | đĩa nằm song song mặt đường |
| 7 | **Neo mềm**: Huber((z_G − h(x,y))·n_z / 3 cm) | giữ Gaussian quanh mặt đường mà vẫn cho dịch nhẹ (bản đồ có sai số vài cm) |

Áp lên Gaussian **tĩnh**, nằm trên ô đường, tâm cách mặt đất ≤ 0,3 m. λ = 0,1 cho cả 3, bật từ bước 1000, tăng dần đến 2000
(cùng lịch với loss độ sâu E2). Mặt đường là **bản đồ độ cao cục bộ** (không phải 1 mặt phẳng); để so sánh, notebook vẽ cả
sai lệch nếu coi cả đường là 1 mặt phẳng.

| run | Thay đổi | Để trả lời |
|---|---|---|
| `e3` | E2 đầy đủ (1 + 2 + 3) + 4 + 5 + 6 + 7 | mặt đường có phẳng hơn, ít mảng sáng hơn E2 không? ảnh dịch làn 1–2 m có tốt hơn không? |
| `e3_nd` | như `e3` nhưng **tắt loss độ sâu** (bỏ 1) | chỉ hình học (điểm giả + dẹt + pháp tuyến + neo) đã đủ sửa mặt đường rò chưa? |
| `base`, `e2` | dùng lại checkpoint + báo cáo đo từ Input (notebook 02, notebook 05) | đối chứng |

**Các kết quả bạn yêu cầu** (trong `/kaggle/working/e3_084`):

| Yêu cầu | File |
|---|---|
| Segment map | `01_segment_map/*.jpg`: ảnh gốc \\| segment map SegFormer đủ lớp \\| mask đường được dùng |
| Lọc điểm lidar thuộc đường | `visuals/02_lidar_road/`: nhìn từ trên xuống (xanh = thuộc đường, tím = điểm giả) + lidar chiếu lên ảnh |
| Mặt đường (hình) | `visuals/03_road_surface/`: bản đồ độ cao, ô đường có/không lidar, độ nghiêng, lệch nếu là 1 mặt phẳng; lưới 1 m chiếu lên ảnh |
| Cách tính loss | `visuals/04_loss/`: pixel được tính loss, D\\*, ED, \\|log ED − log D\\*\\| từng model; Gaussian mặt đường (độ dày, lệch pháp tuyến, khoảng cách) từng model; đường học loss E3 |
| Ảnh depth chiếu và depth GT | `visuals/05_depth/`: D\\* (dày, cả vùng mù) \\| lidar thật chiếu (thưa) \\| depth render gốc / E2 / E3 \\| sai số trên đường |
| So sánh GT / render chưa áp / đã áp | `visuals/06_compare/`: ảnh thật + render gốc / E2 / E3 (RGB, độ sâu, dịch làn 2 m) |
| Video | `visuals/07_video/*.mp4`: mỗi hàng 1 model (gốc = chưa áp loss, E2, E3 = đã áp); cột = ảnh thật (không seg) \\| render \\| dịch 1 m \\| dịch 2 m \\| độ sâu; PSNR vùng đường từng frame |
| Bảng số | `compare/compare.md` (cùng cách đo với notebook 05, thêm `e3`, `e3_nd`), `visuals/summary.md`, `visuals/per_frame.csv` |

**Cài đặt phiên Kaggle:** GPU **T4 x2**, Internet **On**, **Add Input**: output notebook 02 (checkpoint 084 gốc) và output notebook 05
(thư mục `e2_084`: checkpoint `e2` + báo cáo đo). Thiếu output notebook 05 thì notebook vẫn chạy, chỉ so `e3` với gốc.
**Thời gian** (chạy thật): cài môi trường ~30–45 phút · mask ~3 phút · train 2 run song song ~1–1,3 giờ · đo 2 model ~30 phút ·
render eval ~1–1,5 giờ · hình + video ~20 phút → **~3,5–4,5 giờ** → **Save Version → Save & Run All**.
Chạy thử trước với `QUICK_TEST = True` (~1 giờ, 501 bước, chỉ `e3`).

**Chế độ bài báo (`PAPER = True`):** train đúng điều kiện bài báo SplatAD: **30001 bước**, MCMC tối đa **5 triệu Gaussian**
(`PAPER_CAP`), lịch độ phân giải (1/4 → 1/2 ở bước 3000 → đầy đủ ở bước 6000) và lịch learning rate giữ nguyên như code gốc.
Mặc định (`PAPER = False`) là 10001 bước, 3 triệu Gaussian: rẻ hơn ~3 lần, vẫn công bằng giữa các model vì cùng điều kiện,
nhưng không đặt cạnh bảng số của bài báo được.
- Mỗi run 30001 bước trên 1 T4 ước tính **~5–6,5 giờ** (đo ở 3 triệu Gaussian: ~0,55 s/bước sau bước 3000; 5 triệu chậm hơn).
- Kết quả ghi vào thư mục / tên thí nghiệm có hậu tố `-paper`, không lẫn với bản 10k.
- **Giới hạn 12 giờ/phiên Kaggle:** train tự dừng trước hạn (`SESSION_H`, chừa `POST_H` giờ cho đo + render eval). Checkpoint lưu mỗi
  2000 bước. Run chưa xong thì chưa đo; **chạy lại notebook với output phiên trước làm Input** → train tiếp từ checkpoint gần nhất.
- **Hết VRAM ở 5 triệu Gaussian** (T4 15 GB): chạy thử `QUICK_TEST = True` + `PAPER = True` trước (1001 bước, lên độ phân giải đầy đủ
  từ bước 200, đạt trần Gaussian quanh bước 800 → lộ lỗi bộ nhớ trong ~15 phút). Nếu hết bộ nhớ: giảm `PAPER_CAP` (4 triệu) và ghi rõ
  khi báo cáo.

Chế độ bài báo ở notebook này **cần output notebook 05 chạy chế độ bài báo** (thư mục `e2_084-paper`: `base` và `e2` 30k) làm
Input; chỉ train `e3`, `e3_nd` (2 run song song ~5–6,5 giờ → tổng ~9–10,5 giờ).
"""),
    md("## 1. Cấu hình"),
    code("""
import os, sys, glob, re, json, subprocess, time, shutil
QUICK_TEST = False           # True: 501 bước, chỉ e3, đo/vẽ vài frame -> dò lỗi. False: chạy thật (Save & Run All)
PAPER = False                # True = điều kiện bài báo SplatAD (30001 bước, tối đa PAPER_CAP Gaussian); cần output notebook 05 chế độ bài báo
PAPER_CAP = 5_000_000        # phải giống notebook 05 chế độ bài báo
SESSION_H, POST_H = 11.5, 3.5  # giờ tối đa của phiên Kaggle; giờ chừa cho đo + render eval + hình (train tự dừng trước)
T0 = time.time()
SEQ = "084"
E3_LAMBDA = 0.1              # λ chung cho loss dẹt / pháp tuyến / neo
E3_FLAGS = (f"--e3-pseudo True --e3-flat {E3_LAMBDA} --e3-normal {E3_LAMBDA} --e3-anchor {E3_LAMBDA} "
            "--e3-band 0.3 --e3-floor 0.003 --e3-delta 0.03")
RUNS = {                     # tên -> cờ của splatad_e2.py (mỗi model 1 GPU)
    "e3":    "--e2-depth-loss True  --e2-drop-ug-init True --e2-road-no-opacity-reg True " + E3_FLAGS,
    "e3_nd": "--e2-depth-loss False --e2-drop-ug-init True --e2-road-no-opacity-reg True " + E3_FLAGS,
}
E2_LAMBDA, E2_START, E2_RAMP = 0.1, 1000, 1000   # như notebook 05 (lịch bật dần dùng chung cho loss E3)
PROBE_CAMERAS = "front_camera left_camera right_camera"   # giữ như notebook 05 để dùng lại báo cáo gốc / E2
SHOW = ["front_camera", "left_camera"]                     # camera vẽ hình + video E3
RUN_RENDER_EVAL = True
DS, DMAX, CMAP = 2, 100, "inferno"
PY = sys.executable
TOOLS = "/kaggle/working/tools"
TAG = ("-paper" if PAPER else "") + ("-quick" if QUICK_TEST else "")
PTAG = "-paper" if PAPER else ""   # gốc / E2 dùng lại: bản chạy thật cùng chế độ của notebook 05
WORK = f"/kaggle/working/e3_{SEQ}{TAG}"
OUT_ROOT = f"{WORK}/splatad_outputs"
RAW = f"/tmp/e3_raw_{SEQ}{TAG}"
VRAW = f"/tmp/e3_vis_{SEQ}{TAG}"
MASKS = f"/tmp/road_masks_{SEQ}.npz"
MAXF = "--max-frames 3" if QUICK_TEST else ""
VMAXF = "--max-frames 4" if QUICK_TEST else ""
EXTRA = ""
if QUICK_TEST:
    RUNS = {"e3": RUNS["e3"]}
    RUN_RENDER_EVAL = False
    E2_START, E2_RAMP = 100, 100
    if PAPER:                        # thử VRAM: độ phân giải đầy đủ từ bước 200, MCMC chạm trần quanh bước 800
        EXTRA = "--pipeline.model.resolution-schedule 100"
E2_ARGS = f"--e2-lambda {E2_LAMBDA} --e2-start {E2_START} --e2-ramp {E2_RAMP} --e2-dmax 40"

# checkpoint gốc: output notebook 02 (10k) hoặc run "base" của notebook 05 chế độ bài báo (30k)
cands = []
pat = f"pandaset-{SEQ}-base-paper" if PAPER else f"pandaset-{SEQ}"
for root in ("/kaggle/working/splatad_outputs", "/kaggle/input"):
    for ck in glob.glob(f"{root}/**/{pat}/*/*/nerfstudio_models/step-*.ckpt", recursive=True):
        cands.append((int(re.search(r"step-(\\d+)", ck).group(1)), ck))
if PAPER:
    cands = [c for c in cands if c[0] >= 30000]
assert cands, (f"Không thấy checkpoint gốc {pat}" + (" đã train xong 30k: Add Input output notebook 05 chạy PAPER = True"
                                                     if PAPER else ": Add Input output của notebook 02."))
_, ck = max(cands)
BASE_CFG = os.path.join(os.path.dirname(os.path.dirname(ck)), "config.yml")
print("Checkpoint gốc:", ck)
os.makedirs(TOOLS, exist_ok=True); os.makedirs(WORK, exist_ok=True)

def copy_prev(P, names=None):
    \"\"\"Chép báo cáo đo (diag/<run>) + log (logs/<run>) của 1 output cũ về WORK (không ghi đè).\"\"\"
    for kind in ("diag", "logs"):
        for d in sorted(glob.glob(f"{P}/{kind}/*/")):
            n = os.path.basename(os.path.normpath(d))
            if (names is None or n in names) and not os.path.exists(f"{WORK}/{kind}/{n}"):
                shutil.copytree(d, f"{WORK}/{kind}/{n}"); print(f"  {kind}: {n}")

# E2 + báo cáo gốc từ output notebook 05 (bản chạy thật e2_084, không lấy bản -quick)
E2_CFG = None
prev_e2 = [os.path.dirname(os.path.dirname(p)) for p in glob.glob(f"/kaggle/input/**/e2_{SEQ}{PTAG}/compare/compare.md", recursive=True)]
if prev_e2:
    print("Output notebook 05:", prev_e2[0]); copy_prev(prev_e2[0], {"base", "e2"})
e2c = []
for ck in glob.glob(f"/kaggle/input/**/pandaset-{SEQ}-e2{PTAG}/*/*/nerfstudio_models/step-*.ckpt", recursive=True):
    e2c.append((int(re.search(r"step-(\\d+)", ck).group(1)), ck))
if e2c:
    E2_CFG = os.path.join(os.path.dirname(os.path.dirname(max(e2c)[1])), "config.yml"); print("Checkpoint E2:", max(e2c)[1])
else:
    print("KHÔNG thấy checkpoint E2 (Add Input output notebook 05) -> chỉ so e3 với gốc")
# Chạy lại notebook này với output lần trước làm Input (kể cả lần bị lỗi giữa chừng): checkpoint e3 / e3_nd đã train xong
# được tìm thấy ở bước 5 -> không train lại; báo cáo đo / log / road_prior.npz đã có được chép về -> không làm lại
for P in [p.rsplit("/logs/e3/", 1)[0] for p in glob.glob(f"/kaggle/input/**/e3_{SEQ}{TAG}/logs/e3/road_prior.npz", recursive=True)][:1]:
    print("Dùng lại kết quả E3 cũ:", P); copy_prev(P)
"""),
    writefile(f"{TOOLS}/pandaset_tools.py", "pandaset_tools.py"),
    writefile(f"{TOOLS}/eval_regions.py", "eval_regions.py"),
    writefile(f"{TOOLS}/render_depth.py", "render_depth.py"),
    writefile(f"{TOOLS}/depth_report.py", "depth_report.py"),
    writefile(f"{TOOLS}/ground_probe.py", "ground_probe.py"),
    writefile(f"{TOOLS}/ground_report.py", "ground_report.py"),
    writefile(f"{TOOLS}/render_eval.py", "render_eval.py"),
    writefile(f"{TOOLS}/road_masks.py", "road_masks.py"),
    writefile(f"{TOOLS}/splatad_e2.py", "splatad_e2.py"),
    writefile(f"{TOOLS}/e2_compare.py", "e2_compare.py"),
    writefile(f"{TOOLS}/e3_visuals.py", "e3_visuals.py"),
    md("## 2. Cài neurad-studio + SplatAD (giống notebook 02)"),
    *env_cells(SA_ENV, "neurad-studio / SplatAD"),
    pick(sa, 'CHECK = ("import torch, gsplat, nerfstudio, zod'),
    pick(sa, "%%writefile", "check_splatad.py"),
    pick(sa, "!cd /kaggle/working/neurad-studio", "check_splatad.py"),
    md("## 3. Tải sequence 084 + đọc cấu hình train của model gốc"),
    pick(e2, "Đã có dữ liệu", "download --seqs"),
    variant(pick(e2, "E2 phải train CÙNG điều kiện"), ('"| E2 train"', '"| E3 train"')),
    md("""
## 4. Segment map + mask mặt đường (SegFormer, Python mặc định của Kaggle)

Mỗi ảnh xem trước gồm 3 ô: **ảnh gốc** | **segment map** SegFormer-Cityscapes đủ 19 lớp (chú thích các lớp chiếm nhiều nhất) |
**mask đường được dùng** (xanh; cam = SegFormer nói "đường" nhưng độ tin cậy < 0,7 nên bị bỏ). Mask dùng cho cả loss độ sâu
và bỏ phiếu ô đường của E3.
"""),
    variant(pick(e2, "MASK_CAMS = (", "--preview"),
            ("if os.path.exists(MASKS):", 'if os.path.exists(MASKS) and glob.glob(f"{WORK}/01_segment_map/*.jpg"):'),
            ("--preview {WORK}/mask_preview", "--preview {WORK}/01_segment_map"),
            ('for p in sorted(glob.glob(f"{WORK}/mask_preview/*.jpg"))[:4]:\n    display(IImage(p, width=700))',
             'for p in sorted(glob.glob(f"{WORK}/01_segment_map/*.jpg")):\n    print(os.path.basename(p)); display(IImage(p, width=1500))')),
    md("""
## 5. Train `e3`, `e3_nd` (mỗi model 1 GPU, chạy nền)

Dòng log cần xem:
- `[E3] mặt đường: … ô đường … điểm giả …`: số ô đường phải lớn (hàng nghìn), phần lớn có lidar; điểm giả = ô camera thấy mà lidar không có;
- `[E3] nếu coi cả đường là 1 mặt phẳng: lệch …`: vài cm trở lên → đúng là cần bản đồ độ cao thay vì 1 mặt phẳng;
- `[E2] khởi tạo: …`: số Gaussian khởi tạo ≤ model gốc (điểm giả thay chỗ `close_points` dưới đất đã bỏ);
- cứ 500 bước `[E3] bước …`: độ dày trung vị phải giảm về vài mm, lệch pháp tuyến về vài độ sau bước 2000.
"""),
    pick(e2, "def train_cmd(run, flags, load_dir=None):"),
    variant(pick(e2, "Theo dõi (chặn đến khi train xong"),
            ('"===== RUN" in l or', '"===== RUN" in l or l.startswith("[E3]") and " bước " not in l or'),
            ('e2l = [l for l in lines if l.startswith("[E2] bước")]',
             'e2l = [l for l in lines if l.startswith(("[E2] bước", "[E3] bước"))]'),
            ("head[-4:]", "head[-7:]"),
            ("e2l[-2:]", "e2l[-4:]")),
    md("""
## 6. Đo mặt đường gần xe (cùng cách đo với notebook 05)

Bản đồ độ cao dựng từ lidar **eval**, chỉ frame **eval**. Gốc và E2 dùng lại báo cáo của notebook 05 nếu có.
"""),
    variant(pick(e2, "def run_parallel(jobs):"),
            ('MODELS = {} if PAPER else {"base": BASE_CFG}   # chế độ bài báo: gốc là run "base" train lại 30k\n',
             'MODELS = {"base": BASE_CFG}   # chế độ bài báo: BASE_CFG = run "base" 30k của notebook 05\nif E2_CFG: MODELS["e2"] = E2_CFG\n')),
    md("## 7. Chất lượng ảnh trên toàn bộ ảnh eval (PSNR / SSIM / LPIPS / FID dịch làn)"),
    variant(pick(e2, "if RUN_RENDER_EVAL:"), ("/tmp/e2_eval", "/tmp/e3_eval")),
    md("## 8. So sánh số liệu: gốc / E2 / E3 / E3 không loss độ sâu"),
    variant(pick(e2, "e2_compare.py {args}"),
            ('for r in RUNS if os.path.exists(f"{WORK}/logs/{r}/e2_log.jsonl")',
             'for r in ["e2", *RUNS] if os.path.exists(f"{WORK}/logs/{r}/e2_log.jsonl")')),
    md("""
## 9. Hình minh hoạ + video (gốc = chưa áp loss, E2, E3 = đã áp)

`e3_visuals.py render` (mỗi model 1 tiến trình GPU, chạy song song): ảnh render đúng vị trí + dịch làn 1 m, 2 m, độ sâu, thống kê
Gaussian mặt đường. Lần render model gốc ghi thêm phần chung (`--common`): ảnh thật, mask, D\\* (bản đồ lidar eval và train),
lidar thật chiếu vào ảnh. Rồi `e3_visuals.py compose` (CPU) ghép hình + video.

Mọi model được đo Gaussian mặt đường trên **cùng** ô đường / bản đồ của E3 (`logs/e3/road_prior.npz`) → so sánh được.
"""),
    code("""
PRIOR = f"{WORK}/logs/e3/road_prior.npz"
if "e3" not in MODELS or not os.path.exists(PRIOR):
    print("Run e3 chưa train xong / thiếu", PRIOR, "-> bỏ qua hình + video (chạy lại notebook với output này làm Input)")
else:
    VIS = [n for n in ("base", "e2", "e3") if n in MODELS]
    jobs = [(f"vis_{n}", f"{ENV}/bin/python {TOOLS}/e3_visuals.py render --load-config {MODELS[n]} --label {n} --out {VRAW}/{n} "
                         f"--prior {PRIOR} --masks {MASKS} --camera {' '.join(SHOW)} --split eval --shifts 0 1 2 --ds {DS} {VMAXF}"
                         + (" --common" if n == "base" else ""))
            for n in VIS if not os.path.exists(f"{VRAW}/{n}/{SHOW[-1]}/frames.json")]
    run_parallel(jobs)
    !{PY} -m pip install -q imageio-ffmpeg
    VIS_ARGS = " ".join(VIS) + " " + " ".join(f"--e3log {r}={WORK}/logs/{r}/e2_log.jsonl" for r in ["e2", *RUNS]
                                             if os.path.exists(f"{WORK}/logs/{r}/e2_log.jsonl"))
    !{PY} {TOOLS}/e3_visuals.py compose --raw {VRAW} --models {VIS_ARGS} --prior {PRIOR} --out {WORK}/visuals > {WORK}/logs/compose.log 2>&1; tail -3 {WORK}/logs/compose.log
"""),
    code("""
from IPython.display import Markdown, Video, Image as IImage, display
V = f"{WORK}/visuals"
def show(pattern, width=1500, n=None):
    for p in sorted(glob.glob(f"{V}/{pattern}"))[:n]:
        print(os.path.relpath(p, V)); display(IImage(p, width=width))
if os.path.exists(f"{V}/summary.md"):
    display(Markdown(open(f"{V}/summary.md", encoding="utf-8").read()))
display(Markdown("### Lọc điểm lidar thuộc mặt đường + điểm giả"))
show("02_lidar_road/bev_lidar_road.png"); show(f"02_lidar_road/{SHOW[0]}_frame*.png", n=2)
display(Markdown("### Mặt đường (bản đồ độ cao)"))
show("03_road_surface/bev_road_surface.png", 1300); show(f"03_road_surface/{SHOW[0]}_grid_*.png", 900, n=2)
"""),
    code("""
display(Markdown("### Cách tính loss: D*, ED, |log ED − log D*| từng model"))
show(f"04_loss/{SHOW[0]}_loss_frame*.png", n=1)
display(Markdown("### Gaussian mặt đường: độ dày / lệch pháp tuyến / khoảng cách tới mặt đường"))
show("04_loss/road_gaussians.png"); show("04_loss/e3_training.png")
display(Markdown("### Depth chiếu (D*) | depth GT (lidar) | depth render từng model"))
for cam in SHOW: show(f"05_depth/{cam}_depth_frame*.png", n=1)
display(Markdown("### Ảnh thật | render gốc / E2 / E3 (RGB, độ sâu, dịch làn 2 m)"))
for cam in SHOW: show(f"06_compare/{cam}_compare_frame*.png", n=2)
"""),
    code("""
# Video: hàng = gốc (chưa áp loss) / E2 / E3 (đã áp); cột = ảnh thật | render | dịch 1 m | dịch 2 m | độ sâu; PSNR vùng đường
for cam in SHOW:
    p = f"{V}/07_video/{cam}_video.mp4"
    if os.path.exists(p):
        print(cam); display(Video(p, embed=True, width=1500))
"""),
    md("""
## 10. Đọc kết quả

| Quan sát | Ý nghĩa | Bước tiếp |
|---|---|---|
| `e3` ≈ `e2` về pixel sai 0–10 m, Gaussian mặt đường dày vài mm, lệch pháp tuyến vài độ (bảng Gaussian trong `summary.md`) | E3 làm mặt đường đúng hình học mà không mất phần E2 đã sửa | xem ảnh dịch làn 1–2 m: mặt đường có liền, ít vệt hơn E2 không |
| PSNR vùng đường `e3` ≥ `e2`, SSIM/LPIPS không xấu đi | Gaussian dẹt không làm mất chi tiết vạch kẻ / mặt nhựa | chọn E3 làm cấu hình chuẩn; thử scene khác |
| PSNR vùng đường `e3` giảm rõ (> 0,3 dB) | ép dẹt / neo quá mạnh, che mất kết cấu | giảm λ E3 (0,03), hoặc chỉ giữ pháp tuyến + neo |
| `e3_nd` ≈ `e3` | chỉ hình học đã đủ sửa mặt đường rò, không cần D\\* | bỏ loss độ sâu (đỡ phụ thuộc mask + bản đồ) |
| `e3_nd` ≈ gốc (vẫn mảng sáng) | Gaussian dẹt nằm đúng chỗ nhưng **không đủ đục** → vẫn rò | độ đục cần giám sát độ sâu (E2) — giữ loss độ sâu |
| Đường học: độ dày không xuống dưới ~1 cm sau bước 2000 | MCMC tái sinh liên tục Gaussian mới (dày) vào lớp mặt đường | tăng λ dẹt hoặc áp loss cả lúc tái sinh |
| `[E3] nếu coi cả đường là 1 mặt phẳng: lệch` chỉ ~1–2 cm | đường gần phẳng, 1 mặt phẳng cũng đủ | giữ bản đồ độ cao (không tốn thêm), nhưng biết là không phải lý do chính |
| Chênh PSNR < ~0,1 dB, SSIM < ~0,003 | trong dao động giữa 2 lần train | không kết luận từ chênh lệch nhỏ này |

**Giới hạn:** điểm giả chỉ có ở nơi bản đồ độ cao có giá trị (lấp lỗ ≤ 3 m quanh lidar), không tạo mặt đường ở nơi lidar
không thấy mặt đất trong bán kính đó. Mask SegFormer có thể lẫn vỉa hè → ô vỉa hè có thể bị coi là đường (cần ≥ 60% phiếu).
"""),
]
save(e3, "06_splatad_e3_road_surface_084_kaggle.ipynb")
