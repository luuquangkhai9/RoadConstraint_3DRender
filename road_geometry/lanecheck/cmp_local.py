r"""Dựng bảng so sánh base / r1 / model mới TRÊN MÁY (không cần server), sau khi đã kéo kết quả diag.sh về.

    python road_geometry\lanecheck\cmp_local.py r13

base, r1: mỗi model lấy ở server_results\paper_084_r13\diag\<m> (paper_run.py, mã hiện tại) nếu có, không thì
server_results\paper_084\diag\<m> (lần chạy cũ, số trong docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md).
Model mới: server_results\lanecheck\diag\<m> (diag.sh + lanecheck.ps1 -Pull).
Ra: server_results\lanecheck\diag\compare_full\ : compare.md (e2_compare), flatness.md, nvs_check.md.
(Bảng Gaussian theo dải đã gồm base, r1 sẵn: server_results\lanecheck\diag\compare\gaussian_theo_dai.txt.)
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # thư mục gốc repo (chứa server_results/)
T = ROOT / "road_geometry" / "splatad_tools"
OLDS = [ROOT / "server_results" / "paper_084_r13", ROOT / "server_results" / "paper_084"]   # mới trước, cũ sau
NEW = ROOT / "server_results" / "lanecheck" / "diag"
OUT = NEW / "compare_full"
env = dict(os.environ, PYTHONIOENCODING="utf-8")

new = sys.argv[1:] or ["r13"]
dirs, logs = {}, {}
for m in ("base", "r1"):      # mỗi model lấy từ nguồn đầu tiên có kết quả (paper_run mặc định không train r1)
    src = next((p for p in OLDS if (p / "diag" / m / "summary.csv").exists()), None)
    if src is None:
        print(f"Không thấy diag/{m}/summary.csv trong {', '.join(str(p) for p in OLDS)}: bảng không có {m}")
        continue
    print(f"{m}: {src / 'diag' / m}")
    dirs[m] = src / "diag" / m
    logs[m] = src / "logs" / m / "e2_log.jsonl"
for m in new:
    d = NEW / m
    if not (d / "summary.csv").exists():
        sys.exit(f"LỖI: chưa có {d}\\summary.csv. Chạy xong 'bash diag.sh {m}' trên server rồi lanecheck.ps1 -Pull trước.")
    dirs[m] = d
OUT.mkdir(parents=True, exist_ok=True)

run, met, flat, nvs, e2l = [], [], [], [], []
for n, d in dirs.items():
    run += ["--run", f"{n}={d}"]
    if (d / "metrics.json").exists():
        met += ["--metrics", f"{n}={d / 'metrics.json'}"]
    if (d / "flat" / "flat.json").exists():
        flat += ["--run", f"{n}={d / 'flat'}"]
    else:
        print(f"Thiếu {d / 'flat' / 'flat.json'}: bảng độ phẳng không có {n}")
    if (d / "nvs" / "nvs.json").exists():
        nvs += ["--run", f"{n}={d}"]
    if n in logs and logs[n].exists():
        e2l += ["--e2log", f"{n}={logs[n]}"]

ok = True
for name, cmd in [
    ("compare.md", [sys.executable, str(T / "e2_compare.py"), *run, *met, *e2l, "--base", "base", "--frames", "eval",
                    "--out", str(OUT)]),
    ("flatness.md", [sys.executable, str(T / "road_flatness.py"), "table", *flat, "--out", str(OUT / "flatness.md")]),
    ("nvs_check.md", [sys.executable, str(T / "nvs_check.py"), "table", *nvs, "--out", str(OUT / "nvs_check.md")]),
]:
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode == 0:
        print(f"OK  {name}")
    else:
        ok = False
        print(f"LỖI {name}:\n{r.stderr[-1500:]}")
print(("XONG" if ok else "CÓ LỖI") + f": {OUT}")
sys.exit(0 if ok else 1)
