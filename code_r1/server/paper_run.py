#!/usr/bin/env python3
"""Chế độ bài báo SplatAD trên server GPU riêng (thay notebook 05 + 06 với PAPER = True trên Kaggle).

Điều kiện train như bài báo SplatAD: 30001 bước, MCMC tối đa 5 triệu Gaussian, 6 camera, lịch độ phân giải + learning rate
mặc định của code gốc. 4 run, mỗi run 1 GPU, xếp hàng trên các GPU được chọn:
    base   SplatAD gốc train lại (qua splatad_e2.py, mọi thay đổi tắt)
    e2     + loss độ sâu mặt đường D*, bỏ init dưới đất, không phạt độ đục mặt đường
    e3     E2 + mặt đường hình học (điểm giả, Gaussian dẹt, pháp tuyến, neo mềm)
    e3_nd  như e3, tắt loss độ sâu
    e2nf   ablation: e2 + loss pháp tuyến + loss dẹt (không điểm giả, không neo)
Vòng cuối (docs/03 mục 5.8, `--runs final` = r1 r2 r2b r3 r4):
    r1     e2nf nhưng vẫn phạt độ đục mọi nơi (bỏ thay đổi 3)
    r2     e2nf, chỉ miễn phạt độ đục trên Ô ĐƯỜNG
    r2b    e2, chỉ miễn phạt độ đục trên Ô ĐƯỜNG
    r3     r2 + MCMC dời/thêm Gaussian tới bước 25000 (gốc: 15000)
    r4     base + MCMC tới bước 25000
Chạy thêm sau khi server reset (bản mã code_r1: đúng mã đã tạo r1, chỉ thêm r5; kết quả ở work/paper_084_r5):
    r5     e3 nhưng vẫn phạt độ đục mọi nơi (r1 + điểm giả + neo): có giữ được hình học dịch làn mà không hại ảnh không
    <run>_s<seed>   run bất kỳ với seed khác, vd. base_s43, r2_s43 (gốc: seed 42)
Rồi đo mặt đường (bản đồ lidar EVAL, frame eval), PSNR/SSIM/LPIPS/FID, bảng so sánh, độ kín/phẳng khi dịch làn
(compare/flatness.md), phép đo bổ sung (compare/nvs_check.md, xem nvs_check.py), hình + video (gốc / E2 / E3).

Chạy (trong tmux, bằng python3 hệ thống: script này chỉ dùng thư viện chuẩn):
    python3 ~/splatad_paper/server/paper_run.py run --quick     # chạy thử ~30-40 phút: 1001 bước, base + e3, kiểm tra VRAM 5 triệu Gaussian
    python3 ~/splatad_paper/server/paper_run.py run             # chạy thật; chạy lại lệnh này để tiếp tục nếu bị ngắt
    python3 ~/splatad_paper/server/paper_run.py status          # tiến độ train
Mọi bước đã xong thì bỏ qua (checkpoint lưu mỗi 2000 bước; train tiếp từ checkpoint mới nhất).
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", Path.home() / "splatad_paper"))
ENV = ROOT / "envs" / "splatad"
TENV = ROOT / "envs" / "tools"
TOOLS = ROOT / "splatad_tools"
NEURAD = ROOT / "src" / "neurad-studio"
DATA = ROOT / "data"
SEQ = "084"
CAMS = "front front_left front_right back left right"          # như checkpoint gốc 084 trên Kaggle
PROBE_CAMERAS = "front_camera left_camera right_camera"            # như notebook 05/06
SHOW = ["front_camera", "left_camera"]
ALL_CAMS = ["front_camera", "front_left_camera", "front_right_camera", "back_camera", "left_camera", "right_camera"]
E3_FLAGS = ("--e3-pseudo True --e3-flat 0.1 --e3-normal 0.1 --e3-anchor 0.1 --e3-band 0.3 --e3-floor 0.003 "
            "--e3-delta 0.03")
RUNS = {
    "base":  "--e2-depth-loss False --e2-drop-ug-init False --e2-road-no-opacity-reg False",
    "e2":    "--e2-depth-loss True  --e2-drop-ug-init True  --e2-road-no-opacity-reg True",
    "e3":    "--e2-depth-loss True  --e2-drop-ug-init True  --e2-road-no-opacity-reg True " + E3_FLAGS,
    "e3_nd": "--e2-depth-loss False --e2-drop-ug-init True  --e2-road-no-opacity-reg True " + E3_FLAGS,
    # ablation: E2 + loss pháp tuyến + loss dẹt (bỏ điểm giả, bỏ neo) -> phần nào của E3 thật sự cần
    "e2nf":  "--e2-depth-loss True  --e2-drop-ug-init True  --e2-road-no-opacity-reg True "
             "--e3-pseudo False --e3-flat 0.1 --e3-normal 0.1 --e3-anchor 0 --e3-band 0.3 --e3-floor 0.003",
}
NF_FLAGS = "--e3-pseudo False --e3-flat 0.1 --e3-normal 0.1 --e3-anchor 0 --e3-band 0.3 --e3-floor 0.003"
_E2 = "--e2-depth-loss True  --e2-drop-ug-init True  "
RUNS.update({
    "r1":  _E2 + "--e2-road-no-opacity-reg False " + NF_FLAGS,
    "r2":  _E2 + "--e2-road-no-opacity-reg True --e2-reg-scope road " + NF_FLAGS,
    "r2b": _E2 + "--e2-road-no-opacity-reg True --e2-reg-scope road",
    "r3":  _E2 + "--e2-road-no-opacity-reg True --e2-reg-scope road " + NF_FLAGS,
    "r4":  RUNS["base"],
})
RUNS["r5"] = _E2 + "--e2-road-no-opacity-reg False " + E3_FLAGS
EXTRA = {r: "--pipeline.model.stop-split-at 25000" for r in ("r3", "r4")}      # cờ train riêng của từng run
GROUPS = {"final": ["r1", "r2", "r2b", "r3", "r4"]}


def split_seed(run):
    """'r2_s43' -> ('r2', 43); 'r2' -> ('r2', None)."""
    m = re.fullmatch(r"(.+)_s(\d+)", run)
    return (m.group(1), int(m.group(2))) if m and m.group(1) in RUNS else (run, None)


def run_arg(s):
    if s not in GROUPS and split_seed(s)[0] not in RUNS:
        raise argparse.ArgumentTypeError(f"không có run '{s}'; chọn trong {list(RUNS)}, nhóm {list(GROUPS)}, hoặc <run>_s<seed>")
    return s


def train_extra(run):
    b, seed = split_seed(run)
    return " ".join(x for x in (EXTRA.get(b, ""), f"--machine.seed {seed}" if seed is not None else "") if x)


# road_prior.npz của scene 084: 7 run cũ (e3, e3_nd, e2nf, r1, r2, r2b, r3) giống nhau từng byte
PRIOR_SHA = "043d4509e128f531b6b5d48efb8bb5b42aef349fa6df02c4cfc52bdb4234a309"
MASK_SHA = "a00934318a7371e33a1038c001fd7c3141bb6876578af6007a2469df3116cd26"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def find_prior(cfg):
    """Ô đường để đo: của e3 nếu có, không thì của run đã train (nội dung như nhau vì chỉ phụ thuộc mask + lidar train)."""
    for r in ["e3"] + [x for x in known_runs(cfg) if x != "e3"]:
        p = cfg.logs / r / "road_prior.npz"
        if p.exists():
            same = sha256(p) == PRIOR_SHA
            log(f"Ô đường để đo: {p} " + ("(giống hệt các run cũ)" if same else
                "!! KHÁC sha256 với các run cũ: gửi lại file này để đối chiếu từng mảng trước khi so r5 với run cũ"), cfg)
            return p
    return cfg.logs / "e3" / "road_prior.npz"


FLAT_SHIFTS = "0 1 2 3"
LOCK = threading.Lock()


class Cfg:
    def __init__(self, a):
        self.a = a
        self.quick = a.quick
        self.tag = "-paper" + ("-quick" if a.quick else "")
        self.work = ROOT / "work" / f"paper_{SEQ}_r5{'_quick' if a.quick else ''}"     # riêng: không đè paper_084 (10 model) khi kéo về máy
        self.out_root = self.work / "splatad_outputs"
        self.logs = self.work / "logs"
        self.masks = self.work / f"road_masks_{SEQ}.npz"
        self.iters = 1001 if a.quick else a.iters
        runs = [x for n in (a.runs or ["r5"]) for x in GROUPS.get(n, [n])]
        self.runs = list(dict.fromkeys(runs))
        start, ramp = (100, 100) if a.quick else (1000, 1000)
        self.e2_args = f"--e2-lambda 0.1 --e2-start {start} --e2-ramp {ramp} --e2-dmax 40"
        # chạy thử: độ phân giải đầy đủ từ bước 200, MCMC chạm trần quanh bước 800 -> lộ lỗi hết VRAM sớm
        self.extra = "--pipeline.model.resolution-schedule 100" if a.quick else ""
        self.maxf = "--max-frames 3" if a.quick else ""
        self.vmaxf = "--max-frames 4" if a.quick else ""


def log(msg, cfg=None):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with LOCK:
        print(line, flush=True)
        if cfg is not None:
            cfg.logs.mkdir(parents=True, exist_ok=True)
            with open(cfg.logs / "paper_run.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")


def gpu_env(gpu=None):
    env = dict(os.environ)
    env["CUDA_HOME"] = str(ENV)
    env["PATH"] = f"{ENV}/bin:" + env.get("PATH", "")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        try:
            cap = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", str(gpu)],
                                 capture_output=True, text=True).stdout.strip()
            if cap:
                env["TORCH_CUDA_ARCH_LIST"] = cap         # giống setup_env.sh -> dùng lại kernel đã biên dịch
        except FileNotFoundError:
            pass
    env.pop("NVCC_PREPEND_FLAGS", None)
    return env


def sh(cmd, logfile, gpu=None, cwd=None, cfg=None):
    """Chạy lệnh shell, ghi stdout/stderr vào logfile. Trả mã thoát."""
    logfile = Path(logfile)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    if cfg is not None and cfg.a.dry_run:
        log(f"(dry-run) GPU={gpu} cwd={cwd}: {cmd}", cfg)
        return 0
    with open(logfile, "a", encoding="utf-8") as f:
        f.write(f"\n===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} GPU={gpu}\n$ {cmd}\n")
        f.flush()
        return subprocess.run(cmd, shell=True, cwd=cwd, env=gpu_env(gpu), stdout=f, stderr=subprocess.STDOUT).returncode


def gpu_pool(jobs, cfg):
    """jobs: [(tên, lệnh, logfile)] -> mỗi GPU (x per_gpu) 1 luồng lấy việc từ hàng đợi chung. Trả {tên: mã thoát}."""
    q, res = queue.Queue(), {}
    for j in jobs:
        q.put(j)

    def worker(g):
        while True:
            try:
                name, cmd, lf = q.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            log(f"[GPU {g}] bắt đầu {name} (log: {lf})", cfg)
            rc = sh(cmd, lf, gpu=g, cwd=NEURAD, cfg=cfg)
            res[name] = rc
            log(f"[GPU {g}] {'xong' if rc == 0 else f'LỖI (mã {rc})'} {name} sau {(time.time() - t0) / 60:.0f} phút", cfg)

    th = [threading.Thread(target=worker, args=(g,)) for g in cfg.a.gpus for _ in range(cfg.a.per_gpu)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res


def latest_ckpt(cfg, run):
    best = None
    for ck in glob.glob(f"{cfg.out_root}/pandaset-{SEQ}-{run}{cfg.tag}/*/*/nerfstudio_models/step-*.ckpt"):
        step = int(re.search(r"step-(\d+)", ck).group(1))
        if best is None or step > best[0]:
            d = os.path.dirname(ck)
            best = (step, d, os.path.join(os.path.dirname(d), "config.yml"))
    return best


def known_runs(cfg):
    """Run đang chọn + mọi run khác đã có checkpoint (để bảng so sánh luôn đủ model, kể cả khi --runs chỉ train vài run)."""
    found = [re.sub(rf"^pandaset-{SEQ}-|{cfg.tag}$", "", os.path.basename(d))
             for d in sorted(glob.glob(f"{cfg.out_root}/pandaset-{SEQ}-*{cfg.tag}"))]
    found = [x for x in found if split_seed(x)[0] in RUNS]
    return [x for x in RUNS if x in cfg.runs or x in found] + \
           [x for x in dict.fromkeys(cfg.runs + found) if x not in RUNS]


def done_models(cfg):
    m = {}
    for run in known_runs(cfg):
        lc = latest_ckpt(cfg, run)
        if lc and lc[0] >= cfg.iters - 1:
            m[run] = lc[2]
    return m


# ---------------------------------------------------------------------------
def step_data(cfg):
    mark = DATA / "pandaset" / SEQ / ".download_ok"
    if mark.exists():
        log(f"Dữ liệu {SEQ} đã có", cfg)
        return
    log(f"Tải PandaSet {SEQ} -> {DATA} (file đã đủ thì bỏ qua)", cfg)
    rc = sh(f"{TENV}/bin/python {TOOLS}/pandaset_tools.py download --seqs {SEQ} --out {DATA}", cfg.logs / "data.log", cfg=cfg)
    assert rc == 0 or cfg.a.dry_run, f"Tải dữ liệu lỗi, xem {cfg.logs / 'data.log'}"
    if not cfg.a.dry_run:
        mark.write_text(datetime.datetime.now().isoformat())


def step_masks(cfg):
    saved = ROOT / "assets" / f"road_masks_{SEQ}.npz"
    if not cfg.masks.exists() and saved.exists() and not cfg.a.dry_run:      # đúng mask của 10 run cũ
        assert sha256(saved) == MASK_SHA, f"{saved} khác mask cũ"
        cfg.work.mkdir(parents=True, exist_ok=True)
        shutil.copy(saved, cfg.masks)
        log("Dùng lại mask đường của 10 run cũ", cfg)
        return
    if cfg.masks.exists() and sha256(cfg.masks) == MASK_SHA:
        log("Mask đường của 10 run cũ đã có", cfg)
        return
    if cfg.masks.exists() and glob.glob(f"{cfg.work}/01_segment_map/*.jpg"):
        log("Mask đường đã có", cfg)
        return
    log("Mask đường SegFormer + ảnh segment map", cfg)
    rc = sh(f"{TENV}/bin/python {TOOLS}/road_masks.py --data {DATA}/pandaset --seq {SEQ} --out {cfg.masks} "
            f"--preview {cfg.work}/01_segment_map", cfg.logs / "masks.log", gpu=cfg.a.gpus[0], cfg=cfg)
    assert rc == 0 or cfg.a.dry_run, f"Mask lỗi, xem {cfg.logs / 'masks.log'}"


def train_cmd(cfg, run, load_dir=None):
    resume = f"--load-dir {load_dir}" if load_dir else ""
    return (f"{ENV}/bin/python {TOOLS}/splatad_e2.py {cfg.e2_args} {RUNS[split_seed(run)[0]]} --e2-masks {cfg.masks} "
            f"--e2-out {cfg.logs}/{run} -- "
            f"splatad --output-dir {cfg.out_root} --experiment-name pandaset-{SEQ}-{run}{cfg.tag} --vis tensorboard "
            f"--max-num-iterations {cfg.iters} {resume} --steps-per-eval-all-images 1000000000 "
            f"--pipeline.model.mcmc-cap-max {cfg.a.cap} {train_extra(run)} {cfg.extra} "
            f"pandaset-data --data {DATA}/pandaset --sequence {SEQ} --cameras {CAMS} --include-deformable-actors False")


def step_train(cfg):
    jobs = []
    for run in cfg.runs:
        lc = latest_ckpt(cfg, run)
        if lc and lc[0] >= cfg.iters - 1:
            log(f"[{run}] đã train xong (bước {lc[0]})", cfg)
            continue
        log(f"[{run}] " + (f"train tiếp từ bước {lc[0]}" if lc else "train mới") + f" tới {cfg.iters} bước, "
            f"tối đa {cfg.a.cap:,} Gaussian", cfg)
        jobs.append((f"train_{run}", train_cmd(cfg, run, lc[1] if lc else None), cfg.logs / f"train_{run}.log"))
    if jobs:
        log(f"Ví dụ lệnh: {jobs[0][1]}", cfg)
        gpu_pool(jobs, cfg)
    for run in cfg.runs:
        lc = latest_ckpt(cfg, run)
        log(f"[{run}] " + (f"bước {lc[0]}/{cfg.iters}" if lc else "KHÔNG có checkpoint"), cfg)
        lf = cfg.logs / f"train_{run}.log"
        if lf.exists() and "out of memory" in lf.read_text(encoding="utf-8", errors="ignore").lower():
            log(f"!! [{run}] HẾT VRAM: thử --cap 4000000 và ghi rõ khi báo cáo", cfg)


def step_probe(cfg, models):
    raw = cfg.work / "raw"
    jobs = [(f"probe_{n}", f"{ENV}/bin/python {TOOLS}/ground_probe.py --load-config {c} --out {raw}/{n} "
                           f"--camera {PROBE_CAMERAS} --ds 2 --map-split eval --split eval {cfg.maxf}",
             cfg.logs / f"probe_{n}.log")
            for n, c in models.items() if not (cfg.work / "diag" / n / "summary.csv").exists()]
    if jobs:
        log(f"Đo mặt đường: {[j[0] for j in jobs]}", cfg)
        gpu_pool(jobs, cfg)
    for n in models:
        if (cfg.work / "diag" / n / "summary.csv").exists():
            continue
        rc = sh(f"{TENV}/bin/python {TOOLS}/ground_report.py --in {raw}/{n} --out {cfg.work}/diag/{n} --dmax 100 "
                f"--cmap inferno", cfg.logs / f"report_{n}.log", gpu=cfg.a.gpus[0], cfg=cfg)
        log(f"Báo cáo mặt đường {n}: {'xong' if rc == 0 else 'LỖI, xem ' + str(cfg.logs / f'report_{n}.log')}", cfg)


def step_eval(cfg, models):
    if cfg.quick or cfg.a.no_eval:
        log("Bỏ qua render eval (PSNR/SSIM/LPIPS/FID)", cfg)
        return
    tmp = cfg.work / "eval_tmp"
    jobs = [(f"eval_{n}", f"{ENV}/bin/python {TOOLS}/render_eval.py --load-config {c} --out {tmp}/{n}",
             cfg.logs / f"eval_{n}.log")
            for n, c in models.items() if not (cfg.work / "diag" / n / "metrics.json").exists()]
    if jobs:
        log(f"Render eval: {[j[0] for j in jobs]}", cfg)
        gpu_pool(jobs, cfg)
    for n in models:
        m = tmp / n / "metrics.json"
        if m.exists():
            (cfg.work / "diag" / n).mkdir(parents=True, exist_ok=True)
            shutil.copy(m, cfg.work / "diag" / n / "metrics.json")
            shutil.rmtree(tmp / n, ignore_errors=True)      # ảnh PNG eval: vài GB/model


def step_lidar(cfg, models):
    """Chỉ số lidar do model render (điểm eval) -> diag/<model>/metrics_lidar.json."""
    if cfg.quick or cfg.a.no_eval:
        return
    tmp = cfg.work / "eval_tmp"
    jobs = [(f"lidar_{n}", f"{ENV}/bin/python {TOOLS}/render_eval.py --load-config {c} --out {tmp}/{n}_lidar --with-lidar --no-fid",
             cfg.logs / f"lidar_{n}.log")
            for n, c in models.items() if not (cfg.work / "diag" / n / "metrics_lidar.json").exists()]
    if jobs:
        log(f"Eval lidar: {[j[0] for j in jobs]}", cfg)
        gpu_pool(jobs, cfg)
    for n in models:
        m = tmp / f"{n}_lidar" / "metrics.json"
        if m.exists():
            (cfg.work / "diag" / n).mkdir(parents=True, exist_ok=True)
            shutil.copy(m, cfg.work / "diag" / n / "metrics_lidar.json")
            shutil.rmtree(tmp / f"{n}_lidar", ignore_errors=True)


def step_nvs(cfg, models):
    """Phép đo bổ sung (nvs_check.py): lidar thật, vùng ảnh, trọng số sau mặt đường, PSNR dịch làn -> compare/nvs_check.md."""
    prior = find_prior(cfg)
    if not prior.exists():
        log(f"Bỏ qua phép đo bổ sung: thiếu {prior}", cfg)
        return
    d = cfg.work / "diag"
    jobs = [(f"nvs_{n}", f"{ENV}/bin/python {TOOLS}/nvs_check.py render --load-config {c} --label {n} --prior {prior} "
                         f"--masks {cfg.masks} --out {d}/{n}/nvs {cfg.maxf}", cfg.logs / f"nvs_{n}.log")
            for n, c in models.items() if not (d / n / "nvs" / "nvs.json").exists()]
    if jobs:
        log(f"Phép đo bổ sung: {[j[0] for j in jobs]}", cfg)
        gpu_pool(jobs, cfg)
    runs = " ".join(f"--run {n}={d}/{n}" for n in models if (d / n / "nvs" / "nvs.json").exists())
    if not runs:
        return
    rc = sh(f"{TENV}/bin/python {TOOLS}/nvs_check.py table {runs} --out {cfg.work}/compare/nvs_check.md",
            cfg.logs / "nvs_table.log", cfg=cfg)
    log(f"Phép đo bổ sung: {'xong -> ' + str(cfg.work / 'compare' / 'nvs_check.md') if rc == 0 else 'LỖI, xem nvs_table.log'}", cfg)


def step_compare(cfg, models):
    if "base" not in models or len(models) < 2:
        log(f"Chưa đủ model để so sánh: {list(models)}", cfg)
        return
    d = cfg.work / "diag"
    args = " ".join(f"--run {n}={d}/{n}" for n in models if (d / n / "summary.csv").exists())
    args += " " + " ".join(f"--metrics {n}={d}/{n}/metrics.json" for n in models if (d / n / "metrics.json").exists())
    args += " " + " ".join(f"--e2log {r}={cfg.logs}/{r}/e2_log.jsonl" for r in models
                           if (cfg.logs / r / "e2_log.jsonl").exists())
    rc = sh(f"{TENV}/bin/python {TOOLS}/e2_compare.py {args} --base base --frames eval --out {cfg.work}/compare",
            cfg.logs / "compare.log", cfg=cfg)
    log(f"So sánh: {'xong -> ' + str(cfg.work / 'compare' / 'compare.md') if rc == 0 else 'LỖI, xem compare.log'}", cfg)


def step_flat(cfg, models):
    """Mặt đường có kín, phẳng khi dịch làn 0-3 m? (road_flatness.py) -> diag/<model>/flat/, compare/flatness.md."""
    prior = find_prior(cfg)
    if not prior.exists():
        log(f"Bỏ qua đo độ phẳng: thiếu {prior}", cfg)
        return
    d = cfg.work / "diag"
    jobs = [(f"flat_{n}", f"{ENV}/bin/python {TOOLS}/road_flatness.py render --load-config {c} --label {n} "
                          f"--prior {prior} --out {d}/{n}/flat --camera {PROBE_CAMERAS} --split eval "
                          f"--shifts {FLAT_SHIFTS} --ds 2 {cfg.maxf}",
             cfg.logs / f"flat_{n}.log")
            for n, c in models.items() if not (d / n / "flat" / "flat.json").exists()]
    if jobs:
        log(f"Đo độ kín/phẳng khi dịch làn: {[j[0] for j in jobs]}", cfg)
        gpu_pool(jobs, cfg)
    order = [n for n in ("base", "e2", "e2nf", "e3", "e3_nd") if n in models] + \
            [n for n in models if n not in ("base", "e2", "e2nf", "e3", "e3_nd")]
    runs = " ".join(f"--run {n}={d}/{n}/flat" for n in order if (d / n / "flat" / "flat.json").exists())
    if not runs:
        return
    rc = sh(f"{TENV}/bin/python {TOOLS}/road_flatness.py table {runs} --out {cfg.work}/compare/flatness.md",
            cfg.logs / "flat_table.log", cfg=cfg)
    log(f"Độ phẳng: {'xong -> ' + str(cfg.work / 'compare' / 'flatness.md') if rc == 0 else 'LỖI, xem flat_table.log'}", cfg)


def step_visuals(cfg, models):
    prior = cfg.logs / "e3" / "road_prior.npz"
    if "e3" not in models or not prior.exists():
        log(f"Bỏ qua hình + video: e3 chưa train xong hoặc thiếu {prior}", cfg)
        return
    vraw = cfg.work / "vis_raw"
    vis = [n for n in ("base", "e2", "e3") if n in models]
    jobs = [(f"vis_{n}", f"{ENV}/bin/python {TOOLS}/e3_visuals.py render --load-config {models[n]} --label {n} "
                         f"--out {vraw}/{n} --prior {prior} --masks {cfg.masks} --camera {' '.join(SHOW)} --split eval "
                         f"--shifts 0 1 2 --ds 2 {cfg.vmaxf}" + (" --common" if n == "base" else ""),
             cfg.logs / f"vis_{n}.log")
            for n in vis if not (vraw / n / SHOW[-1] / "frames.json").exists()]
    if jobs:
        log(f"Render hình: {[j[0] for j in jobs]}", cfg)
        gpu_pool(jobs, cfg)
    if "base" in vis:      # mask đường căn theo ảnh đã cắt đáy (back_camera)
        sh(f"{TENV}/bin/python {TOOLS}/e3_visuals.py remask --raw {vraw}/base --masks {cfg.masks}",
           cfg.logs / "vis_remask.log", cfg=cfg)
    logs = " ".join(f"--e3log {r}={cfg.logs}/{r}/e2_log.jsonl" for r in ("e2", "e3", "e3_nd")
                    if (cfg.logs / r / "e2_log.jsonl").exists())
    rc = sh(f"{TENV}/bin/python {TOOLS}/e3_visuals.py compose --raw {vraw} --models {' '.join(vis)} --prior {prior} "
            f"{logs} --out {cfg.work}/visuals", cfg.logs / "compose.log", cfg=cfg)
    log(f"Hình + video: {'xong -> ' + str(cfg.work / 'visuals') if rc == 0 else 'LỖI, xem compose.log'}", cfg)


def step_clips(cfg, models):
    """Mỗi (model, camera) 1 clip 2x2: ảnh thật | ảnh thật + mask đường / render + PSNR đường | độ sâu + sai số đường."""
    cm = [n for n in cfg.a.clip_models if n in models]
    if not cm:
        log(f"Bỏ qua clip: chưa có model nào trong {cfg.a.clip_models} train xong", cfg)
        return
    craw = cfg.work / "clips_raw"
    common = "base" if "base" in cm else cm[0]        # ảnh thật, mask, D* chỉ cần ghi 1 lần
    jobs = [(f"clips_{n}", f"{ENV}/bin/python {TOOLS}/e3_visuals.py render --load-config {models[n]} --label {n} "
                           f"--out {craw}/{n} --masks {cfg.masks} --camera {' '.join(ALL_CAMS)} --split all --shifts 0 "
                           f"--ds 2 {cfg.vmaxf}" + (" --common" if n == common else ""),
             cfg.logs / f"clips_{n}.log")
            for n in cm if not (craw / n / ALL_CAMS[-1] / "frames.json").exists()]
    if jobs:
        log(f"Render clip ({len(ALL_CAMS)} camera, mọi frame): {[j[0] for j in jobs]}", cfg)
        gpu_pool(jobs, cfg)
    # mask đường căn theo ảnh đã cắt đáy (back_camera); sửa luôn bản render cũ, không cần GPU
    sh(f"{TENV}/bin/python {TOOLS}/e3_visuals.py remask --raw {craw}/{common} --masks {cfg.masks}",
       cfg.logs / "clips_remask.log", cfg=cfg)
    rc = sh(f"{TENV}/bin/python {TOOLS}/e3_visuals.py clips --raw {craw} --models {' '.join(cm)} "
            f"--cameras {' '.join(ALL_CAMS)} --scene {SEQ} --out {cfg.work}/clips", cfg.logs / "clips.log", cfg=cfg)
    log(f"Clip: {'xong -> ' + str(cfg.work / 'clips') if rc == 0 else 'LỖI, xem ' + str(cfg.logs / 'clips.log')}", cfg)


# ---------------------------------------------------------------------------
def check_setup(cfg):
    miss = [str(p) for p in (ENV / "bin" / "python", TENV / "bin" / "python", NEURAD, TOOLS / "splatad_e2.py") if not p.exists()]
    if miss and not cfg.a.dry_run:
        sys.exit("Thiếu: " + ", ".join(miss) + f"\n-> chạy trước: bash {ROOT}/server/setup_env.sh")
    for g in cfg.a.gpus:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                                "--format=csv,noheader,nounits", "-i", str(g)], capture_output=True, text=True)
            name, used, total, util = [x.strip() for x in r.stdout.strip().split(",")]
            log(f"GPU {g}: {name}, đang dùng {used}/{total} MiB, {util}%", cfg)
            if int(used) > 2000:
                log(f"!! GPU {g} đang có tiến trình khác dùng {used} MiB -> chọn GPU khác bằng --gpus nếu có thể", cfg)
        except Exception as ex:      # noqa: BLE001
            log(f"Không đọc được GPU {g}: {ex}", cfg)


def cmd_run(cfg):
    check_setup(cfg)
    cfg.work.mkdir(parents=True, exist_ok=True)
    info = {"seq": SEQ, "iters": cfg.iters, "mcmc_cap_max": cfg.a.cap, "cameras": CAMS, "runs": {r: RUNS[split_seed(r)[0]] for r in known_runs(cfg)},
            "train_extra": {r: train_extra(r) for r in known_runs(cfg) if train_extra(r)}, "e2_args": cfg.e2_args, "extra": cfg.extra, "gpus": cfg.a.gpus, "quick": cfg.quick}
    for name, d in (("neurad_studio", NEURAD), ("splatad", ROOT / "src" / "splatad")):
        r = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True)
        info[f"{name}_commit"] = r.stdout.strip()
    (cfg.work / "run_config.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    log(f"===== Chế độ bài báo: {cfg.iters} bước, tối đa {cfg.a.cap:,} Gaussian, run {cfg.runs}, GPU {cfg.a.gpus} "
        f"-> {cfg.work}", cfg)
    steps = cfg.a.steps
    if "data" in steps:
        step_data(cfg)
    if "masks" in steps:
        step_masks(cfg)
    if "train" in steps:
        step_train(cfg)
    models = done_models(cfg)
    log(f"Model đã train xong: {list(models)}", cfg)
    if "probe" in steps:
        step_probe(cfg, models)
    if "eval" in steps:
        step_eval(cfg, models)
    if "lidar" in steps:
        step_lidar(cfg, models)
    if "nvs" in steps:
        step_nvs(cfg, models)
    if "compare" in steps:
        step_compare(cfg, models)
    if "flat" in steps:
        step_flat(cfg, models)
    if "visuals" in steps:
        step_visuals(cfg, models)
    if "clips" in steps:
        step_clips(cfg, models)
    log(f"===== Kết thúc. Kết quả: {cfg.work} (compare/compare.md, compare/flatness.md, "
        f"compare/nvs_check.md, visuals/summary.md, clips/README.md)", cfg)


def cmd_status(cfg):
    for run in cfg.runs:
        lc = latest_ckpt(cfg, run)
        lf = cfg.logs / f"train_{run}.log"
        last = ""
        if lf.exists():
            lines = [l for l in re.split(r"[\r\n]", lf.read_text(encoding="utf-8", errors="ignore")) if re.match(r"^\s*\d+ \(\s*[\d.]+%\)", l)]
            last = re.sub(r"\x1b\[[0-9;]*m", "", lines[-1]).strip() if lines else ""
        print(f"{run:9s} checkpoint: {('bước ' + str(lc[0])) if lc else '—':12s} | {last[:110]}")
    subprocess.run("nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader", shell=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--quick", action="store_true", help="Chạy thử: 1001 bước, r5, vài frame, bỏ render eval")
    ap.add_argument("--gpus", type=int, nargs="+", default=[1, 2], help="GPU dùng (mặc định 1 2: GPU 0 đang có người dùng)")
    ap.add_argument("--per-gpu", type=int, default=1, help="Số tiến trình mỗi GPU (48 GB: thử 2 nếu GPU chưa bận hết)")
    ap.add_argument("--runs", nargs="+", type=run_arg, default=None,
                    help=f"Run cần train (mặc định: r5). Nhóm: {GROUPS}. Seed khác: <run>_s<seed>. "
                         "Phần đo luôn gồm mọi run đã train xong")
    ap.add_argument("--iters", type=int, default=30001)
    ap.add_argument("--cap", type=int, default=5_000_000, help="Số Gaussian tối đa (bài báo: 5 triệu)")
    steps = ["data", "masks", "train", "probe", "eval", "lidar", "nvs", "compare", "flat", "visuals", "clips"]
    ap.add_argument("--steps", nargs="+", default=steps, choices=steps)
    ap.add_argument("--clip-models", nargs="+", default=["base", "e2", "e3"], type=run_arg,
                    help="Model làm clip (mỗi model x 6 camera)")
    ap.add_argument("--no-eval", action="store_true", help="Bỏ render eval PSNR/SSIM/LPIPS/FID")
    ap.add_argument("--dry-run", action="store_true", help="Chỉ in lệnh, không chạy")
    a = ap.parse_args()
    cfg = Cfg(a)
    cmd_run(cfg) if a.cmd == "run" else cmd_status(cfg)


if __name__ == "__main__":
    main()
