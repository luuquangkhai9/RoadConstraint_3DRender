#!/usr/bin/env python3
r"""Đo lại độ phẳng mặt đường với độ sâu TRUNG VỊ của tia camera (road_flatness.py --median) cho các model đã train.

Chạy trên server bằng python3 hệ thống (trong tmux):
    python3 ~/splatad_paper/server/median_flat.py --runs base r1 --gpus 1 2

Tìm checkpoint của từng run theo thứ tự:
  1. ~/splatad_paper/work/median_084/ckpt/<run>/{config.yml, step-*.ckpt}   (đẩy từ máy bằng server\push_ckpt.ps1, nhận bằng recv_files.py)
  2. mọi ~/splatad_paper/work/*/splatad_outputs/pandaset-084-<run>-paper/splatad/*/  (run còn trên server, vd r5)
Ô đường để đo: road_prior.npz đầu tiên tìm thấy trong ~/splatad_paper/work/*/logs/*/ có sha256 giống các run cũ.

Ra (kéo về máy: powershell -File road_geometry\server\pull_from_server.ps1 -Work median_084):
    work/median_084/diag/<run>/flat_med/flat.json   (có cả ED lẫn trung vị, cùng pixel)
    work/median_084/compare/flatness_median.md      (mục cuối: "ED và độ sâu trung vị")
    work/median_084/logs/flat_med_<run>.log
"""
import argparse
import glob
import os
import queue
import re
import shutil
import sys
import threading
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_run as P  # noqa: E402  (dùng chung đường dẫn môi trường, gpu_env, sh, PRIOR_SHA)

WORK = P.ROOT / "work" / "median_084"


def say(msg):
    P.log(msg)
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    with open(WORK / "logs" / "median_flat.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def restored_config(run):
    """Dựng lại cây thư mục nerfstudio từ ckpt/<run>/ để load_pipeline tìm được checkpoint."""
    src = WORK / "ckpt" / run
    cks = sorted(src.glob("step-*.ckpt"))
    if not (src / "config.yml").exists() or not cks:
        return None
    run_dir = WORK / "splatad_outputs" / f"pandaset-{P.SEQ}-{run}-paper" / "splatad" / "restored"
    models = run_dir / "nerfstudio_models"
    models.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "config.yml", run_dir / "config.yml")
    for old in models.glob("step-*.ckpt"):
        old.unlink()
    try:
        os.link(cks[-1], models / cks[-1].name)          # liên kết cứng: không tốn thêm 545 MB
    except OSError:
        shutil.copy2(cks[-1], models / cks[-1].name)
    return run_dir / "config.yml"


def existing_config(run):
    best = None
    for ck in glob.glob(str(P.ROOT / "work" / "*" / "splatad_outputs" / f"pandaset-{P.SEQ}-{run}-paper" / "splatad" / "*"
                            / "nerfstudio_models" / "step-*.ckpt")):
        if "median_084" in Path(ck).parts:
            continue
        step = int(re.search(r"step-(\d+)", ck).group(1))
        cfg = Path(ck).parent.parent / "config.yml"
        if cfg.exists() and (best is None or step > best[0]):
            best = (step, cfg)
    return best[1] if best else None


def find_prior():
    cands = sorted(glob.glob(str(P.ROOT / "work" / "*" / "logs" / "*" / "road_prior.npz")))
    for p in cands:
        if P.sha256(p) == P.PRIOR_SHA:
            return Path(p)
    if cands:
        say(f"!! Không có road_prior.npz nào trùng sha256 các run cũ; dùng {cands[0]} (số liệu có thể không so được)")
        return Path(cands[0])
    return None


def ensure_data():
    mark = P.DATA / "pandaset" / P.SEQ / ".download_ok"
    if mark.exists():
        return True
    say(f"Chưa có dữ liệu PandaSet {P.SEQ}: tải về {P.DATA}")
    rc = P.sh(f"{P.TENV}/bin/python {P.TOOLS}/pandaset_tools.py download --seqs {P.SEQ} --out {P.DATA}",
              WORK / "logs" / "data.log")
    ok = rc == 0 and (P.DATA / "pandaset" / P.SEQ).exists()
    if ok:
        mark.write_text("ok")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", default=["base", "r1"])
    ap.add_argument("--gpus", nargs="+", default=["1", "2"], help="GPU rảnh (xem nvidia-smi trước), mỗi GPU 1 model")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = mọi frame eval (như lần đo chính thức)")
    ap.add_argument("--force", action="store_true", help="Đo lại cả run đã có flat.json")
    a = ap.parse_args()

    say(f"=== Đo độ sâu trung vị: {' '.join(a.runs)} trên GPU {' '.join(a.gpus)}")
    if not ensure_data():
        say("LỖI: thiếu dữ liệu PandaSet, xem logs/data.log")
        sys.exit(1)
    prior = find_prior()
    if prior is None:
        say("LỖI: không tìm thấy road_prior.npz nào trong ~/splatad_paper/work/*/logs/*/")
        sys.exit(1)
    say(f"Ô đường để đo: {prior}")

    jobs = []
    for run in a.runs:
        cfg = restored_config(run) or existing_config(run)
        if cfg is None:
            say(f"[{run}] KHÔNG có checkpoint: đẩy từ máy bằng  server\\push_ckpt.ps1 -Runs \"{run}\"  rồi chạy lại")
            continue
        out = WORK / "diag" / run / "flat_med"
        if (out / "flat.json").exists() and not a.force and '"all_median"' in (out / "flat.json").read_text():
            say(f"[{run}] đã đo ({out / 'flat.json'}), bỏ qua")
            continue
        say(f"[{run}] config: {cfg}")
        cmd = (f"{P.ENV}/bin/python {P.TOOLS}/road_flatness.py render --load-config {cfg} --label {run} "
               f"--prior {prior} --out {out} --camera {P.PROBE_CAMERAS} --split eval --shifts {P.FLAT_SHIFTS} --ds 2 "
               f"--median --data-root {P.DATA / 'pandaset'}"
               + (f" --max-frames {a.max_frames}" if a.max_frames else ""))
        jobs.append((run, cmd))

    q = queue.Queue()
    for j in jobs:
        q.put(j)
    fails = []

    def worker(gpu):
        while True:
            try:
                run, cmd = q.get_nowait()
            except queue.Empty:
                return
            say(f"[{run}] bắt đầu trên GPU {gpu} (log: {WORK / 'logs' / f'flat_med_{run}.log'})")
            rc = P.sh(cmd, WORK / "logs" / f"flat_med_{run}.log", gpu=gpu, cwd=P.NEURAD)
            say(f"[{run}] {'xong' if rc == 0 else f'LỖI (mã {rc}), xem log'}")
            if rc:
                fails.append(run)

    ts = [threading.Thread(target=worker, args=(g,)) for g in a.gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    done = [r for r in a.runs if (WORK / "diag" / r / "flat_med" / "flat.json").exists()]
    if not done:
        say("Không có kết quả nào để lập bảng")
        sys.exit(1)
    runs = " ".join(f"--run {r}={WORK / 'diag' / r / 'flat_med'}" for r in done)
    md = WORK / "compare" / "flatness_median.md"
    rc = P.sh(f"{P.TENV}/bin/python {P.TOOLS}/road_flatness.py table {runs} --out {md}", WORK / "logs" / "flat_med_table.log")
    if rc == 0:
        text = md.read_text(encoding="utf-8")
        print(text[text.find("## ED và độ sâu trung vị"):] if "## ED và độ sâu trung vị" in text else text)
        say(f"XONG -> {md}" + (f" (lỗi: {' '.join(fails)})" if fails else ""))
    else:
        say("LỖI lập bảng, xem logs/flat_med_table.log")


if __name__ == "__main__":
    main()
