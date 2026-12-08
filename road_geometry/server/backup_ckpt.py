"""Chuẩn bị bản sao lưu checkpoint gọn để kéo về máy (pull_from_server.ps1 -Checkpoints gọi script này).

Với mỗi run: lấy checkpoint MỚI NHẤT, chỉ giữ {"step", "pipeline"} (trọng số model), bỏ trạng thái optimizer/scheduler/
scaler -> nhỏ khoảng 3 lần. Đủ để render, đo, làm clip (eval_setup / render_eval.py / e3_visuals.py chỉ đọc "pipeline" và
"step"); KHÔNG đủ để train tiếp (optimizer bắt đầu lại từ đầu).

    ~/splatad_paper/envs/splatad/bin/python backup_ckpt.py --work ~/splatad_paper/work/paper_084 --runs base e2 e3 e3_nd
Ra: <work>/ckpt_backup/<run>/{step-XXXXXXXXX.ckpt, config.yml, dataparser_transforms.json}, manifest.json.
Đã có bản sao đúng bước đó thì bỏ qua.
"""
import argparse
import glob
import json
import os
import re
import shutil
import time
from pathlib import Path


def latest(work, run):
    best = None
    for ck in glob.glob(f"{work}/splatad_outputs/pandaset-*-{run}-paper*/*/*/nerfstudio_models/step-*.ckpt"):
        if re.search(rf"pandaset-\d+-{re.escape(run)}-paper(-quick)?[/\\]", ck) is None:
            continue
        step = int(re.search(r"step-(\d+)", ck).group(1))
        if best is None or step > best[0]:
            best = (step, Path(ck))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--runs", nargs="+", default=["base", "e2", "e3", "e3_nd", "e2nf", "r1", "r2", "r2b", "r3", "r4", "s0", "s1", "s2", "s3", "s4"])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.work / "ckpt_backup"
    out.mkdir(parents=True, exist_ok=True)
    man_p = out / "manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    import torch
    for run in a.runs:
        lc = latest(a.work, run)
        if lc is None:
            print(f"[{run}] không có checkpoint -> bỏ qua", flush=True)
            continue
        step, ck = lc
        d = out / run
        dst = d / ck.name
        if dst.exists() and man.get(run, {}).get("step") == step and man[run].get("source") == str(ck):
            print(f"[{run}] đã có bản sao bước {step}", flush=True)
            continue
        t0 = time.time()
        st = torch.load(ck, map_location="cpu")        # hỏng thì dừng ở đây, bản gọn cũ còn nguyên
        d.mkdir(parents=True, exist_ok=True)
        part = d / "new.part"
        torch.save({"step": st["step"], "pipeline": st["pipeline"]}, part)
        del st
        for f in d.iterdir():
            if f != part:
                f.unlink()
        part.replace(dst)
        run_dir = ck.parent.parent                     # .../<timestamp>/
        for f in ("config.yml", "dataparser_transforms.json"):
            if (run_dir / f).exists():
                shutil.copy(run_dir / f, d / f)
        man[run] = {"step": step, "source": str(ck), "source_mb": round(ck.stat().st_size / 2**20),
                    "backup_mb": round(dst.stat().st_size / 2**20), "run_dir": str(run_dir)}
        man_p.write_text(json.dumps(man, indent=1))
        print(f"[{run}] bước {step}: {man[run]['source_mb']} MB -> {man[run]['backup_mb']} MB "
              f"({time.time() - t0:.0f}s)", flush=True)
    tot = sum(v["backup_mb"] for v in man.values())
    print(f"Tổng {tot} MB trong {out}", flush=True)


if __name__ == "__main__":
    main()
