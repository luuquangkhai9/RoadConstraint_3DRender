"""Sinh notebook Kaggle 05_splatad_r13_084_kaggle.ipynb: train + đo SplatAD gốc (base) và phương pháp đề xuất (r13) trên
Kaggle (2 GPU T4), cho người KHÔNG có server GPU riêng.

Notebook tự chứa: mã của road_geometry/ (splatad_tools/*.py, lanecheck/lane_depth_check.py, server/check_splatad.py) và mask
đường assets/road_masks_084.npz được nhúng nguyên văn; cờ của r13 lấy từ lanecheck/train.sh, của base từ server/paper_run.py.
Sửa mã thì chạy lại script này (tests/test_core.py báo lỗi nếu notebook lệch mã hiện tại):

    python road_geometry/notebooks/build_r13_kaggle.py
"""
import base64
import hashlib
import json
import re
import sys
from pathlib import Path

RG = Path(__file__).resolve().parents[1]
OUT = RG / "notebooks" / "05_splatad_r13_084_kaggle.ipynb"
TOOLS = ["render_depth.py", "ground_probe.py", "splatad_e2.py", "eval_regions.py", "depth_report.py", "ground_report.py",
         "road_masks.py", "pandaset_tools.py", "render_eval.py", "e2_compare.py"]
EXTRA = [RG / "lanecheck" / "lane_depth_check.py", RG / "server" / "check_splatad.py"]
MASKS = RG / "assets" / "road_masks_084.npz"


def flags():
    s = (RG / "lanecheck" / "train.sh").read_text(encoding="utf-8")
    g = {k: re.search(rf'^{k}="([^"]*)"', s, re.M).group(1) for k in ("R1", "EXT", "VC")}
    p = (RG / "server" / "paper_run.py").read_text(encoding="utf-8")
    base = re.search(r'^\s*"base":\s*"([^"]*)"', p, re.M).group(1)
    sha = re.search(r'^MASK_SHA = "([0-9a-f]+)"', p, re.M).group(1)
    env = (RG / "server" / "setup_env.sh").read_text(encoding="utf-8")
    neurad = re.search(r'NEURAD_REV="\$\{NEURAD_REV:-([0-9a-f]+)\}"', env).group(1)
    splatad = re.search(r'SPLATAD_REV="\$\{SPLATAD_REV:-([0-9a-f]+)\}"', env).group(1)
    return {"@@R1@@": g["R1"], "@@EXT@@": g["EXT"], "@@VC@@": g["VC"], "@@BASE@@": base, "@@MASK_SHA@@": sha,
            "@@NEURAD_REV@@": neurad, "@@SPLATAD_REV@@": splatad}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def code(src, verbatim=False):
    """verbatim: giữ nguyên nội dung (ô %%writefile phải ghi ra đúng từng byte của file trong repo)."""
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": (src if verbatim else src.strip("\n")).splitlines(True)}


INTRO = r"""
# SplatAD scene 084: phương pháp đề xuất **r13** trên Kaggle

Notebook này dành cho người **không có server GPU riêng**. Nó train và đo hai mô hình trên 2 GPU T4 của Kaggle:
- `base`: SplatAD gốc;
- `r13`: phương pháp đề xuất D+G+W+V, có I (xem `README.md` ở gốc repo và báo cáo `road_geometry/docs/03_...md`).

Notebook **được sinh tự động** bằng `road_geometry/notebooks/build_r13_kaggle.py`: mã công cụ và mask đường được nhúng nguyên văn từ repo, cờ của r13 lấy từ `lanecheck/train.sh`. Đừng sửa tay các ô `%%writefile`; sửa mã trong repo rồi sinh lại notebook.

**Cài đặt phiên Kaggle:**
- Accelerator **GPU T4 x2**, Internet **On**.
- Chạy thử trước với `QUICK_TEST = True`: 1001 bước, chỉ `r13`, đo 2 frame. Không lỗi thì đổi sang `False` rồi *Save Version → Save & Run All*.

**Thời gian.** Các con số dưới đây là ước tính từ các lần chạy E2/E3 trước trên Kaggle; r13 **chưa được chạy thử trên Kaggle**.
- Cài môi trường mất 30–45 phút mỗi phiên (môi trường nằm ở `/tmp`).
- `MODE = "paper"` (30001 bước, tối đa 5 triệu Gaussian, như bài báo và như số trong báo cáo) **không xong trong một phiên 12 giờ**. Train tự dừng trước hạn, giữ lại `POST_H` giờ cho phần đo. Checkpoint được lưu mỗi 2000 bước.
- **Chạy tiếp:** *Add Input* = output của **mọi** phiên trước (Notebook Output; mỗi output chỉ giữ checkpoint của phiên đó), rồi chạy lại notebook. Run nào đã xong thì bỏ qua, run dở train tiếp, phần đo đã có thì không làm lại.
- `MODE = "10k"` (10001 bước, tối đa 3 triệu Gaussian) rẻ hơn khoảng 3 lần. Base và r13 vẫn so sánh công bằng với nhau, nhưng **không đặt cạnh số của báo cáo** được.
- T4 chỉ có 15 GB VRAM. Nếu hết VRAM ở 5 triệu Gaussian, giảm `CAP` (ví dụ 4 000 000) và ghi rõ khi báo cáo.

**Kết quả** nằm ở `/kaggle/working/r13_084<hậu tố>/`:

| Thư mục | Nội dung |
|---|---|
| `diag/<model>/` | Độ sâu mặt đường theo khoảng cách ở tư thế camera thật (`summary.csv`, `verdict.md`), PSNR/SSIM/LPIPS/FID (`metrics.json`) |
| `lane/<model>/summary.txt` | Độ sâu khi dịch làn 0 / ±3 m, camera trái và phải (`lane_depth_check.py`, như `lc.sh all` trên server) |
| `compare/compare.md` | Bảng so sánh base với r13 |
| `logs/` | Log train, `e2_log.jsonl`, `road_prior.npz` của r13 |
"""

CONFIG = r"""
import os, sys, glob, re, json, subprocess, time, shutil, base64, hashlib
T0 = time.time()
QUICK_TEST = True            # True: chạy thử 1001 bước, chỉ r13, đo 2 frame. False: chạy thật (Save & Run All)
MODE = "paper"               # "paper": 30001 bước, tối đa 5 triệu Gaussian (như báo cáo). "10k": 10001 bước, 3 triệu
CAP = 5_000_000 if MODE == "paper" else 3_000_000   # hết VRAM thì giảm và ghi rõ khi báo cáo
SESSION_H, POST_H = 11.5, 3.0  # giờ tối đa của phiên Kaggle; giờ chừa cho phần đo (train tự dừng trước)
RUN_RENDER_EVAL = True       # PSNR/SSIM/LPIPS/FID trên mọi ảnh eval (lâu nhất trong phần đo)
SEQ = "084"
# Cờ sinh từ repo: r13 = lanecheck/train.sh, base = server/paper_run.py
R1 = "@@R1@@"
EXT = "@@EXT@@"
VC = "@@VC@@"
RUNS = {"base": "@@BASE@@", "r13": f"{R1} {EXT} {VC}"}
CAMS = "front front_left front_right back left right"          # 6 camera, như báo cáo
PROBE_CAMERAS = "front_camera left_camera right_camera"
NEURAD_REV, SPLATAD_REV = "@@NEURAD_REV@@", "@@SPLATAD_REV@@"   # cùng commit với server/setup_env.sh
PY = sys.executable                                            # Python của Kaggle: mask, báo cáo, bảng
TOOLS = "/kaggle/working/tools"
ITERS = 1001 if QUICK_TEST else (30001 if MODE == "paper" else 10001)
TAG = ("-paper" if MODE == "paper" else "-10k") + ("-quick" if QUICK_TEST else "")
WORK = f"/kaggle/working/r13_{SEQ}{TAG}"
OUT_ROOT = f"{WORK}/splatad_outputs"
MASKS = f"{WORK}/road_masks_{SEQ}.npz"
START, RAMP = (100, 100) if QUICK_TEST else (1000, 1000)
E2_ARGS = f"--e2-lambda 0.1 --e2-start {START} --e2-ramp {RAMP} --e2-dmax 40"
EXTRA = "--pipeline.model.resolution-schedule 100" if QUICK_TEST else ""   # chạy thử: lộ sớm lỗi hết VRAM
MAXF = "--max-frames 2" if QUICK_TEST else ""
if QUICK_TEST:
    RUNS = {"r13": RUNS["r13"]}
    RUN_RENDER_EVAL = False
os.makedirs(TOOLS, exist_ok=True); os.makedirs(f"{WORK}/logs", exist_ok=True)

# Chạy tiếp từ output phiên trước (Add Input): chép log, phần đo đã xong về WORK (không ghi đè). Checkpoint đọc thẳng từ Input.
for P in sorted({p.rsplit("/logs/", 1)[0] for p in glob.glob(f"/kaggle/input/**/r13_{SEQ}{TAG}/logs/", recursive=True)}):
    print("Dùng lại output phiên trước:", P)
    for kind in ("logs", "diag", "lane", "compare"):
        for d in sorted(glob.glob(f"{P}/{kind}/*")):
            dst = f"{WORK}/{kind}/{os.path.basename(d)}"
            if not os.path.exists(dst):
                (shutil.copytree if os.path.isdir(d) else shutil.copy)(d, dst); print("  ", kind, os.path.basename(d))
print(f"Chế độ {MODE}{' (chạy thử)' if QUICK_TEST else ''}: {ITERS} bước, tối đa {CAP:,} Gaussian, run {list(RUNS)} -> {WORK}")
"""

MASK_CELL = r"""
# Mask đường SegFormer đã dùng cho r1, r13 (assets/road_masks_084.npz của repo, kiểm sha256)
MASK_B64 = '''
@@MASK_B64@@
'''
if not os.path.exists(MASKS):
    open(MASKS, "wb").write(base64.b64decode(MASK_B64))
assert hashlib.sha256(open(MASKS, "rb").read()).hexdigest() == "@@MASK_SHA@@", "mask khác bản đã dùng cho r13"
print("Mask đường:", MASKS)
"""

ENV_VARS = r"""
# Môi trường riêng Python 3.10 + CUDA 11.8 ở /tmp (mất khi hết phiên). Restart kernel thì chạy lại ô này, không cần cài lại.
import torch
ENV = "/tmp/envs/splatad"
MM = "/tmp/bin/micromamba"
cap = torch.cuda.get_device_capability(0)
os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"   # chỉ biên dịch cho GPU đang có
os.environ["TCNN_CUDA_ARCHITECTURES"] = f"{cap[0]}{cap[1]}"
os.environ["MAX_JOBS"] = "2"                                 # nvcc song song: mỗi tiến trình vài GB RAM
os.environ["CUDA_HOME"] = ENV
os.environ["PATH"] = f"{ENV}/bin:" + os.environ["PATH"].replace(f"{ENV}/bin:", "")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"
# nvcc 11.8 chỉ hỗ trợ gcc <= 11; Kaggle có gcc mới hơn -> chỉ nvcc dùng g++-11
for k in ("CC", "CXX", "NVCC_PREPEND_FLAGS"):
    os.environ.pop(k, None)
gcc_major = int(subprocess.run("gcc -dumpversion", shell=True, capture_output=True, text=True).stdout.split(".")[0])
if gcc_major > 11:
    if not os.path.exists("/usr/bin/g++-11"):
        !apt-get -qq update > /dev/null 2>&1; apt-get -qq install -y gcc-11 g++-11 > /dev/null 2>&1
    os.environ["NVCC_PREPEND_FLAGS"] = ("-ccbin /usr/bin/g++-11" if os.path.exists("/usr/bin/g++-11")
                                        else "-allow-unsupported-compiler")
print("GPU:", torch.cuda.device_count(), "x", torch.cuda.get_device_name(0), cap, "| gcc", gcc_major,
      "| nvcc:", os.environ.get("NVCC_PREPEND_FLAGS", "gcc mặc định"))
"""

ENV_CUDA = r"""
# micromamba + Python 3.10 + CUDA toolkit 11.8 (~5 phút). Đã có thì bỏ qua.
if not os.path.exists(f"{ENV}/bin/nvcc"):
    !curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /tmp bin/micromamba
    !{MM} create -y -q -p {ENV} -c conda-forge python=3.10 pip > /dev/null
    !{MM} install -y -q -p {ENV} -c nvidia/label/cuda-11.8.0 -c conda-forge cuda-toolkit=11.8 > /dev/null
# PyTorch liên kết kernel với -L $CUDA_HOME/lib64 -lcudart, conda để libcudart chỗ khác -> tạo liên kết
os.makedirs(f"{ENV}/lib64", exist_ok=True)
if os.path.lexists(f"{ENV}/lib64/libcudart.so") and not os.path.exists(f"{ENV}/lib64/libcudart.so"):
    os.remove(f"{ENV}/lib64/libcudart.so")
if not os.path.exists(f"{ENV}/lib64/libcudart.so"):
    cands = [p for pat in ("lib/libcudart.so*", "targets/*/lib/libcudart.so*") for p in sorted(glob.glob(f"{ENV}/{pat}"))]
    assert cands, f"không thấy libcudart.so trong {ENV}"
    os.symlink(os.path.realpath(next((p for p in cands if p.endswith("libcudart.so")), cands[0])), f"{ENV}/lib64/libcudart.so")
!{ENV}/bin/python --version && {ENV}/bin/nvcc --version | tail -1
"""

ENV_PKGS = r"""
# torch 2.0.1 + gsplat bản SplatAD + neurad-studio, đúng commit đã dùng trên server (~20-30 phút). Đã cài thì bỏ qua.
CHECK = ("import torch, gsplat, nerfstudio, zod, pandaset; import dataclass_wizard as d; "
         "assert torch.__version__.startswith('2.0.1') and 'splatad' in gsplat.__file__ and hasattr(d, 'JSONSerializable')")
if subprocess.run([f"{ENV}/bin/python", "-c", CHECK], cwd="/tmp", capture_output=True).returncode != 0:
    !{ENV}/bin/pip install -q --upgrade pip "setuptools<70.0" ninja dill wheel
    !{ENV}/bin/pip install -q torch==2.0.1+cu118 torchvision==0.15.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
    !rm -rf /kaggle/working/splatad /kaggle/working/neurad-studio
    !git clone -q https://github.com/carlinds/splatad.git /kaggle/working/splatad
    !cd /kaggle/working/splatad && git checkout -q {SPLATAD_REV} && git submodule update -q --init --recursive
    !cd /kaggle/working/splatad && BUILD_NO_CUDA=1 {ENV}/bin/pip install -q --no-build-isolation -e .
    !git clone -q https://github.com/georghess/neurad-studio.git /kaggle/working/neurad-studio
    !cd /kaggle/working/neurad-studio && git checkout -q {NEURAD_REV}
    try:
        import tomllib                       # Python >= 3.11
    except ModuleNotFoundError:              # ảnh Kaggle cũ (Python 3.10)
        !{PY} -m pip install -q tomli
        import tomli as tomllib
    deps = tomllib.load(open("/kaggle/working/neurad-studio/pyproject.toml", "rb"))["project"]["dependencies"]
    keep = [d for d in deps if re.split(r"[<>=!~@\[; ]", d, maxsplit=1)[0].strip().lower() not in {"torch", "torchvision", "gsplat"}]
    open("/tmp/neurad_req.txt", "w").write("\n".join(keep) + "\n")
    # zod cần JSONSerializable (đã bỏ ở dataclass-wizard 1.0)
    open("/tmp/neurad_constraints.txt", "w").write("torch==2.0.1+cu118\ntorchvision==0.15.2+cu118\nnumpy<2.0\ndataclass-wizard<1.0\n")
    !{ENV}/bin/pip install -q -r /tmp/neurad_req.txt -c /tmp/neurad_constraints.txt --extra-index-url https://download.pytorch.org/whl/cu118
    !{ENV}/bin/pip install -q --no-deps -e /kaggle/working/neurad-studio
!cd /tmp && {ENV}/bin/python -c "import torch, gsplat, nerfstudio; print('torch', torch.__version__, '| gsplat', gsplat.__file__)"
# Biên dịch kernel CUDA của SplatAD lần đầu (5-15 phút) + kiểm tra method 'splatad'
!cd /kaggle/working/neurad-studio && {ENV}/bin/python {TOOLS}/check_splatad.py
"""

DATA = r"""
if os.path.isdir(f"/tmp/data/pandaset/{SEQ}/lidar"):
    print("Đã có dữ liệu", SEQ)
else:
    !{PY} -m pip install -q remotezip
    !{PY} {TOOLS}/pandaset_tools.py download --seqs {SEQ} --out /tmp/data
!du -sh /tmp/data/pandaset/{SEQ}
"""

TRAIN_MD = r"""
## 4. Train `base` và `r13` (mỗi run 1 GPU, chạy nền)

Dòng log cần xem (mỗi 500 bước):
- `[E2] bước …`: sai số tương đối trung vị của độ sâu mặt đường phải giảm sau bước bật loss;
- `[E3] bước …`: độ dày trung vị về vài mm, `>30 cm … hạt` giữ thấp;
- `[VC] bước …`: `pixel đường báo XA >15%` giảm dần. Dòng `[VC]` có `lần lỗi` nghĩa là camera ảo lỗi; quá 5% thì train tự dừng.
"""

TRAIN = r"""
GPUS = list(range(torch.cuda.device_count()))

def latest_ckpt(run):
    best = None
    for root in (OUT_ROOT, "/kaggle/input"):
        for ck in glob.glob(f"{root}/**/pandaset-{SEQ}-{run}{TAG}/*/*/nerfstudio_models/step-*.ckpt", recursive=True):
            step = int(re.search(r"step-(\d+)", ck).group(1))
            if best is None or step > best[0]:
                d = os.path.dirname(ck)
                best = (step, d, os.path.join(os.path.dirname(d), "config.yml"))
    return best

def train_cmd(run, load_dir=None):
    resume = f"--load-dir {load_dir}" if load_dir else ""
    return (f"{ENV}/bin/python {TOOLS}/splatad_e2.py {E2_ARGS} {RUNS[run]} --e2-masks {MASKS} --e2-out {WORK}/logs/{run} -- "
            f"splatad --output-dir {OUT_ROOT} --experiment-name pandaset-{SEQ}-{run}{TAG} --vis tensorboard "
            f"--max-num-iterations {ITERS} {resume} --steps-per-eval-all-images 1000000000 "
            f"--pipeline.model.mcmc-cap-max {CAP} {EXTRA} "
            f"pandaset-data --data /tmp/data/pandaset --sequence {SEQ} --cameras {CAMS} --include-deformable-actors False")

todo = []
for run in RUNS:
    lc = latest_ckpt(run)
    if lc and lc[0] >= ITERS - 1:
        print(f"[{run}] đã train xong (bước {lc[0]})")
    else:
        todo.append((run, lc[1] if lc else None)); print(f"[{run}] " + (f"train tiếp từ bước {lc[0]}" if lc else "train mới"))
DEADLINE = int(T0 + (SESSION_H - POST_H) * 3600)
print(f"Train dừng muộn nhất sau {(DEADLINE - time.time()) / 3600:.1f} giờ nữa")
procs, logs = [], []
for g in GPUS:
    queue = todo[g::len(GPUS)]
    if not queue:
        continue
    sh, log = f"{WORK}/logs/train_gpu{g}.sh", f"{WORK}/logs/train_gpu{g}.log"
    with open(sh, "w", encoding="utf-8") as f:
        f.write("cd /kaggle/working/neurad-studio\n")
        for run, load_dir in queue:
            f.write(f"echo '===== RUN {run} ====='\nleft=$(( {DEADLINE} - $(date +%s) ))\n"
                    f"if [ $left -gt 600 ]; then CUDA_VISIBLE_DEVICES={g} timeout $left {train_cmd(run, load_dir)}; rc=$?\n"
                    f"  [ $rc -eq 124 ] && echo '===== RUN {run}: HẾT GIỜ PHIÊN (giữ checkpoint gần nhất) ====='\n"
                    f"  [ $rc -ne 0 ] && [ $rc -ne 124 ] && echo '===== RUN {run}: LỖI khi train ====='\n"
                    f"else echo '===== RUN {run}: bỏ qua, hết giờ phiên ====='; fi\n")
    procs.append(subprocess.Popen(f"bash {sh} > {log} 2>&1", shell=True)); logs.append(log)
    print(f"GPU {g}: {[r for r, _ in queue]} -> {log}")
if todo:
    print("\nVí dụ lệnh:", train_cmd(*todo[0]))
"""

MONITOR = r"""
# Theo dõi đến khi train xong (hợp với Save & Run All). Bấm Stop để thoát theo dõi; train vẫn chạy nền.
from IPython.display import clear_output
try:
    while procs:
        clear_output(wait=True)
        for log in logs:
            lines = [l for l in re.split(r"[\r\n]", open(log, errors="ignore").read()) if l.strip()]
            keep = [l for l in lines if l.startswith(("=====", "[E2] bước", "[E3] bước", "[VC] bước", "[E3] mặt đường", "[E2] khởi tạo"))]
            print(f"--- {log}"); print("\n".join(keep[-6:] or lines[-5:]))
        !nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
        if all(p.poll() is not None for p in procs):
            print("\nĐã train xong."); break
        time.sleep(60)
except KeyboardInterrupt:
    print("Thoát theo dõi (train vẫn chạy nền).")
for run in RUNS:
    lc = latest_ckpt(run)
    print(run, "->", f"bước {lc[0]}/{ITERS}: {lc[2]}" if lc else "KHÔNG có checkpoint (xem log)")
    if lc and lc[0] < ITERS - 1:
        print("   CHƯA XONG -> Save Version, rồi chạy lại notebook với output phiên này (và mọi phiên trước) làm Input")
for log in logs:
    txt = open(log, errors="ignore").read()
    if "out of memory" in txt.lower():
        print(f"!! HẾT VRAM trong {log}: giảm CAP (vd 4_000_000) và ghi rõ khi báo cáo")
    if "Traceback" in txt:
        print(f"!! Có lỗi trong {log}:\n" + txt[txt.rfind("Traceback"):][-3000:])
"""

MEASURE = r"""
MODELS = {}
for run in RUNS:
    lc = latest_ckpt(run)
    if lc and lc[0] >= ITERS - 1:
        MODELS[run] = lc[2]
    else:
        print(f"[{run}] chưa train xong -> chưa đo")
PRIOR = f"{WORK}/logs/r13/road_prior.npz"            # ô đường của r13: dùng chung để đo mọi model (như lc.sh)
print("Model được đo:", list(MODELS))

def run_parallel(jobs):
    # jobs: [(tên, lệnh)] -> mỗi GPU một hàng đợi, chờ xong, in đuôi log
    ps = []
    for g in GPUS:
        q = jobs[g::len(GPUS)]
        if not q:
            continue
        sh = f"{WORK}/logs/jobs_gpu{g}.sh"
        with open(sh, "w", encoding="utf-8") as f:
            f.write("cd /kaggle/working/neurad-studio\n")
            for name, cmd in q:
                f.write(f"CUDA_VISIBLE_DEVICES={g} {cmd} > {WORK}/logs/{name}.log 2>&1\n")
        ps.append(subprocess.Popen(["bash", sh]))
    for p in ps:
        p.wait()
    for name, _ in jobs:
        print(f"===== {name} =====\n" + "".join(open(f"{WORK}/logs/{name}.log", errors="ignore").readlines()[-5:]))

# (a) độ sâu mặt đường theo khoảng cách, tư thế camera thật (bản đồ lidar EVAL, frame eval), như paper_run.py
RAW = "/tmp/r13_raw"
run_parallel([(f"probe_{n}", f"{ENV}/bin/python {TOOLS}/ground_probe.py --load-config {c} --out {RAW}/{n} "
                             f"--camera {PROBE_CAMERAS} --ds 2 --map-split eval --split eval {MAXF}")
              for n, c in MODELS.items() if not os.path.exists(f"{WORK}/diag/{n}/summary.csv")])
!{PY} -m pip install -q imageio-ffmpeg
for n in MODELS:
    if not os.path.exists(f"{WORK}/diag/{n}/summary.csv"):
        !{PY} {TOOLS}/ground_report.py --in {RAW}/{n} --out {WORK}/diag/{n} --dmax 100 --cmap inferno 2>&1 | tail -3

# (b) độ sâu khi dịch làn 0 / ±3 m, camera trái + phải (như lc.sh all trên server)
if os.path.exists(PRIOR):
    run_parallel([(f"lane_{n}", f"{ENV}/bin/python {TOOLS}/lane_depth_check.py --load-config {c} --prior {PRIOR} "
                                f"--label {n} --out {WORK}/lane/{n} {MAXF}")
                  for n, c in MODELS.items() if not os.path.exists(f"{WORK}/lane/{n}/summary.txt")])
else:
    print("Thiếu", PRIOR, "(r13 chưa train) -> bỏ qua đo dịch làn")
"""

EVAL = r"""
# (c) PSNR / SSIM / LPIPS trên mọi ảnh eval + FID ảnh dịch làn 2 / 3 m
if RUN_RENDER_EVAL:
    run_parallel([(f"eval_{n}", f"{ENV}/bin/python {TOOLS}/render_eval.py --load-config {c} --out /tmp/r13_eval/{n}")
                  for n, c in MODELS.items() if not os.path.exists(f"{WORK}/diag/{n}/metrics.json")])
    for n in MODELS:
        if os.path.exists(f"/tmp/r13_eval/{n}/metrics.json"):
            os.makedirs(f"{WORK}/diag/{n}", exist_ok=True)
            shutil.copy(f"/tmp/r13_eval/{n}/metrics.json", f"{WORK}/diag/{n}/metrics.json")
    !rm -rf /tmp/r13_eval
"""

COMPARE = r"""
from IPython.display import Markdown, Image as IImage, display
for n in MODELS:
    p = f"{WORK}/lane/{n}/summary.txt"
    if os.path.exists(p):
        print(f"===== dịch làn: {n}\n" + open(p, encoding="utf-8").read())
ok = [n for n in MODELS if os.path.exists(f"{WORK}/diag/{n}/summary.csv")]
if "base" in ok and len(ok) > 1:
    args = " ".join(f"--run {n}={WORK}/diag/{n}" for n in ok)
    args += " " + " ".join(f"--metrics {n}={WORK}/diag/{n}/metrics.json" for n in ok if os.path.exists(f"{WORK}/diag/{n}/metrics.json"))
    args += " " + " ".join(f"--e2log {r}={WORK}/logs/{r}/e2_log.jsonl" for r in ok if os.path.exists(f"{WORK}/logs/{r}/e2_log.jsonl"))
    !{PY} {TOOLS}/e2_compare.py {args} --base base --frames eval --out {WORK}/compare > /dev/null
    display(Markdown(open(f"{WORK}/compare/compare.md", encoding="utf-8").read()))
    display(IImage(f"{WORK}/compare/compare_bad_rate.png", width=1300))
else:
    print("Chưa đủ base + r13 đã đo để so sánh:", ok)
    for n in ok:
        display(Markdown(open(f"{WORK}/diag/{n}/verdict.md", encoding="utf-8").read()))
# Ảnh render trung gian ở /tmp (không vào output). Checkpoint ở {OUT_ROOT}: cần cho phiên sau nếu chưa train xong.
!du -sh {WORK}
"""

OUTRO = r"""
## 7. Mang kết quả về máy

- Tải output của notebook (*Output → Download*), giải nén vào `server_results/kaggle_084/` ở gốc repo.
- Các bảng `diag/`, `lane/`, `compare/` đọc trực tiếp được.
- Thống kê Gaussian từ checkpoint chạy trên CPU:

  `python road_geometry/lanecheck/gauss_strips.py --prior <logs/r13/road_prior.npz> --model r13=<step-*.ckpt>`

**Đọc kết quả:**
- Chênh PSNR < ~0,1 dB hoặc SSIM < ~0,003 nằm trong dao động giữa hai lần train. Đừng kết luận từ chênh lệch nhỏ như vậy.
- `MODE = "10k"` và chạy thử chỉ dùng để so base với r13 trong cùng notebook.
- Mọi số liệu thuộc một scene và một seed.
"""


def build():
    F = flags()

    def sub(s):
        for k, v in F.items():
            s = s.replace(k, v)
        return s

    cells = [md(INTRO), md("## 1. Cấu hình"), code(sub(CONFIG)),
             md("## 2. Mã nguồn và mask đường (sinh từ repo, đừng sửa tay)")]
    for p in [RG / "splatad_tools" / n for n in TOOLS] + EXTRA:
        cells.append(code(f"%%writefile /kaggle/working/tools/{p.name}\n" + p.read_text(encoding="utf-8"), verbatim=True))
    b64 = base64.encodebytes(MASKS.read_bytes()).decode().strip()
    assert hashlib.sha256(MASKS.read_bytes()).hexdigest() == F["@@MASK_SHA@@"], "assets/road_masks_084.npz khác MASK_SHA"
    cells.append(code(sub(MASK_CELL).replace("@@MASK_B64@@", b64)))
    cells += [md("## 3. Môi trường neurad-studio + SplatAD và dữ liệu 084"), code(ENV_VARS), code(ENV_CUDA),
              code(sub(ENV_PKGS)), code(DATA), md(TRAIN_MD), code(TRAIN), code(MONITOR),
              md("## 5. Đo: độ sâu mặt đường, dịch làn"), code(MEASURE),
              md("## 6. Chất lượng ảnh và bảng so sánh"), code(EVAL), code(COMPARE), md(OUTRO)]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    return json.dumps(nb, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    text = build()
    if "--check" in sys.argv:
        same = OUT.exists() and OUT.read_text(encoding="utf-8").replace("\r\n", "\n") == text
        print("notebook khớp mã hiện tại" if same else f"notebook LỆCH mã hiện tại: chạy lại {Path(__file__).name}")
        sys.exit(0 if same else 1)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"Đã ghi {OUT} ({len(text) / 1e6:.2f} MB)")
