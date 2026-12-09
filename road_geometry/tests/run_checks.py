"""Kiểm chứng mã KHÔNG cần GPU (chạy ở máy cá nhân, từ gốc repo):

    python road_geometry/tests/run_checks.py            # biên dịch mọi .py, unit test CPU, cú pháp .sh và .ps1
    python road_geometry/tests/run_checks.py --report   # thêm: dựng lại bảng / hình báo cáo từ server_results/ (nếu có)

Cần: Python 3.10+, numpy, scipy, torch (bản CPU), pandas, matplotlib, pillow. Bước nào thiếu công cụ (bash, PowerShell,
server_results/) thì ghi BỎ QUA, không tính là lỗi. Mã thoát 0 = mọi bước đã chạy đều đạt.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # gốc repo
RG = ROOT / "road_geometry"
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

results = []


def report(name, status, detail=""):
    results.append((name, status))
    print(f"[{status:7s}] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(cmd, cwd=ROOT, timeout=1800):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    return r.returncode, (r.stdout + r.stderr), time.time() - t0


def find_bash():
    cands = [shutil.which("bash")]
    if os.name == "nt":                                 # bash của Git for Windows, không lấy bash.exe của WSL
        cands = [r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"] + cands
    for c in cands:
        if c and Path(c).exists() and "System32" not in c:
            try:
                if subprocess.run([c, "-c", "true"], capture_output=True, timeout=30).returncode == 0:
                    return c
            except (OSError, subprocess.TimeoutExpired):
                pass
    return None


def check_compile():
    bad = []
    files = sorted(RG.rglob("*.py"))
    for f in files:
        try:
            compile(f.read_bytes(), str(f), "exec")          # chỉ kiểm cú pháp, không ghi .pyc
        except SyntaxError as ex:
            bad.append(f"{f.relative_to(ROOT)}:{ex.lineno}: {ex.msg}")
    report(f"biên dịch {len(files)} file .py", "LỖI" if bad else "ĐẠT", "; ".join(bad))


def check_unittest():
    rc, out, dt = run([sys.executable, "-m", "unittest", "discover", "-s", str(RG / "tests")])
    last = [ln for ln in out.splitlines() if ln.startswith(("Ran ", "OK", "FAILED"))]
    report("unit test CPU (road_geometry/tests)", "ĐẠT" if rc == 0 else "LỖI", f"{' '.join(last)} ({dt:.0f}s)")
    if rc:
        print(out[-4000:])


def check_shell():
    sh = sorted(RG.rglob("*.sh"))
    bash = find_bash()
    if not bash:
        report(f"cú pháp {len(sh)} file .sh (bash -n)", "BỎ QUA", "không thấy bash")
        return
    bad = []
    for f in sh:
        rc, out, _ = run([bash, "-n", f.relative_to(ROOT).as_posix()])
        if rc:
            bad.append(f"{f.name}: {out.strip()}")
        if b"\r\n" in f.read_bytes():
            bad.append(f"{f.name}: có CRLF (bash trên server sẽ lỗi)")
    report(f"cú pháp {len(sh)} file .sh (bash -n, LF)", "LỖI" if bad else "ĐẠT", "; ".join(bad))


def check_powershell():
    ps1 = sorted(RG.rglob("*.ps1"))
    exe = shutil.which("powershell") or shutil.which("pwsh")
    if not exe:
        report(f"cú pháp {len(ps1)} file .ps1", "BỎ QUA", "không thấy PowerShell")
        return
    bad = []
    for f in ps1:
        code = ("$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile("
                f"'{f}', [ref]$null, [ref]$e); if ($e) {{ $e | % {{ $_.Message }}; exit 1 }}")
        rc, out, _ = run([exe, "-NoProfile", "-NonInteractive", "-Command", code])
        if rc:
            bad.append(f"{f.name}: {out.strip()[:300]}")
    report(f"cú pháp {len(ps1)} file .ps1", "LỖI" if bad else "ĐẠT", "; ".join(bad))


def check_report():
    """Dựng lại bảng / hình của docs/03 từ kết quả đã kéo về (server_results/, không có trên git)."""
    sr = ROOT / "server_results"
    D = RG / "docs" / "phan_tich_03"
    jobs = [("so_cap_psnr.py", ROOT, ["paper_084/diag/r1", "paper_084_r5/diag/r5"]),
            ("so_cap_dich_lan.py", ROOT, ["paper_084/diag/r1/flat", "paper_084_r5/diag/r5/flat"]),
            ("hinh_bao_cao.py", ROOT, ["lanecheck/figs/tiles", "paper_084/01_segment_map"]),
            ("vung_nhin_dich_lan.py", sr / "paper_084", ["paper_084/logs/e3/road_prior.npz"]),
            ("gaussian_theo_dai.py", sr / "paper_084", ["paper_084/ckpt_backup/r1", "paper_084/logs/e3/road_prior.npz"])]
    for script, cwd, need in jobs:
        miss = [n for n in need if not (sr / n).exists()]
        if miss:
            report(f"báo cáo: {script}", "BỎ QUA", f"thiếu server_results/{miss[0]}")
            continue
        rc, out, dt = run([sys.executable, str(D / script)], cwd=cwd)
        tail = out.strip().splitlines()[-1][:160] if out.strip() else ""
        report(f"báo cáo: {script}", "ĐẠT" if rc == 0 else "LỖI", f"{dt:.0f}s, dòng cuối: {tail}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", action="store_true", help="dựng lại bảng / hình báo cáo từ server_results/")
    a = ap.parse_args()
    check_compile()
    check_unittest()
    check_shell()
    check_powershell()
    if a.report:
        check_report()
    bad = [n for n, s in results if s == "LỖI"]
    print("\n" + ("TẤT CẢ ĐẠT" if not bad else f"CÓ LỖI: {', '.join(bad)}")
          + f" ({sum(s == 'ĐẠT' for _, s in results)} đạt, {sum(s == 'BỎ QUA' for _, s in results)} bỏ qua)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
