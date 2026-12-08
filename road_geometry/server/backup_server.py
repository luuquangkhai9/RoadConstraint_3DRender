"""Sao lưu TOÀN BỘ kết quả trên server về máy, có đối chiếu sha256 từng file (chạy trên MÁY BẠN, PowerShell):

    python road_geometry\\server\\backup_server.py              # kéo mọi thứ còn thiếu; chạy lại đến khi hiện "ĐỦ"
    python road_geometry\\server\\backup_server.py --check      # chỉ xem còn thiếu gì, không kéo
    python road_geometry\\server\\backup_server.py --include clips_raw raw     # kéo thêm cả ảnh render trung gian (nặng)

Gồm: mọi thư mục work/* (compare, diag, visuals, clips kể cả video, logs, TensorBoard, config, mask, run_config), checkpoint
cuối của MỌI run tìm thấy (bỏ optimizer, vẫn render / đo / làm clip được), mã trên server, phiên bản thư viện, git diff.
Không gồm: môi trường, mã gốc neurad-studio/splatad, dữ liệu PandaSet, ảnh trung gian (tất cả cài / tải / render lại được);
chương trình in rõ từng nhóm bị bỏ và dung lượng.

Bạn gõ mật khẩu ssh 1 lần. Đứt mạng giữa chừng: chạy lại, chỉ gửi phần còn thiếu. File ở máy khác nội dung với server được
chuyển vào server_results\\_old\\<thời điểm>\\ trước khi ghi đè. Không xoá gì trên server.
"""
import argparse
import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1] / "server_results"   # HERE = road_geometry/server -> gốc repo


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2 ** 20), b""):
            h.update(b)
    return h.hexdigest()


def b64(b, width=76):
    s = base64.b64encode(b).decode()
    return "\n".join(s[i:i + width] for i in range(0, len(s), width))


def long(p):
    """Đường dẫn Windows dài trên 260 ký tự."""
    p = str(Path(p).resolve()) if not str(p).startswith("\\\\?\\") else str(p)
    return "\\\\?\\" + p if os.name == "nt" and not p.startswith("\\\\?\\") else p


def local_files(dest):
    out = {}
    for dp, dn, fn in os.walk(dest):
        rel = os.path.relpath(dp, dest).replace(os.sep, "/")
        dn[:] = [x for x in dn if not (rel == "." and x in ("_tmp", "_old"))]
        for x in fn:
            out[x if rel == "." else f"{rel}/{x}"] = os.path.join(dp, x)
    return out


def remote_script(have_gz, a):
    """Lệnh gõ vào phiên ssh (chỉ ký tự ASCII; file truyền dạng base64 nên không vướng tab / UTF-8 của terminal)."""
    L = ["stty -echo 2>/dev/null", "B=$(mktemp -d)"]
    for name, data in (("backup_remote.py", (HERE / "backup_remote.py").read_bytes().replace(b"\r\n", b"\n")),
                       ("backup_ckpt.py", (HERE / "backup_ckpt.py").read_bytes().replace(b"\r\n", b"\n")), ("have.json.gz", have_gz)):
        L += [f"cat > $B/x.b64 <<'__SPLATAD_EOF__'", b64(data), "__SPLATAD_EOF__", f"base64 -d $B/x.b64 > $B/{name}"]
    L.append(f"PYTHONIOENCODING=utf-8 {a.remote_python} $B/backup_remote.py --root {a.root} --have $B/have.json.gz --tmp $B"
             + (" --check" if a.check else "") + (" --include " + " ".join(a.include) if a.include else "") + " < /dev/null")
    L += ["rm -rf $B", "stty echo 2>/dev/null", "exit", ""]
    return "\n".join(L).encode("ascii")


def safe_target(dest, name):
    p = (dest / name).resolve()
    if not p.is_relative_to(dest.resolve()) or name.startswith("/") or ".." in name.split("/"):
        raise ValueError(f"tên file không an toàn: {name}")
    return p


def extract(tar_path, dest, old_dir, want):
    """Giải nén 1 phần: file ghi vào chỗ tạm rồi mới thay; file cũ khác nội dung được giữ trong old_dir."""
    n = 0
    with tarfile.open(tar_path, "r:*") as t:
        for m in t:
            if not m.isfile():
                continue
            p = safe_target(dest, m.name)
            os.makedirs(long(p.parent), exist_ok=True)
            tmp = long(str(p) + ".part")
            with t.extractfile(m) as src, open(tmp, "wb") as f:
                shutil.copyfileobj(src, f, 2 ** 20)
            if want.get(m.name) and os.path.exists(long(p)) and sha(long(p)) != want[m.name]:
                o = old_dir / m.name
                os.makedirs(long(o.parent), exist_ok=True)
                shutil.move(long(p), long(o))
            os.replace(tmp, long(p))
            os.utime(long(p), (m.mtime, m.mtime))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="Chỉ xem còn thiếu gì")
    ap.add_argument("--include", nargs="+", default=[], choices=["raw", "clips_raw", "eval_tmp", "data", "src", "fullckpt", "quickckpt"],
                    help="Kéo thêm nhóm mặc định bị bỏ (fullckpt = checkpoint đủ optimizer, chỉ cần khi muốn train tiếp)")
    ap.add_argument("--host", default="bcse-kit")
    ap.add_argument("--root", default="$HOME/splatad_paper")
    ap.add_argument("--dest", type=Path, default=DEST)
    ap.add_argument("--remote-python", default="python3", help=argparse.SUPPRESS)
    ap.add_argument("--shell", nargs="+", default=None, help=argparse.SUPPRESS)       # kiểm thử: thay ssh bằng bash
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    dest = a.dest.resolve()
    tmp = dest / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    old_dir = dest / "_old" / time.strftime("%Y%m%d_%H%M%S")

    print("Tính sha256 các file đã có ở máy ...", flush=True)
    loc = local_files(dest)
    have = {k: sha(long(p)) for k, p in loc.items()}
    print(f"  {len(have)} file", flush=True)
    have_gz = gzip.compress(json.dumps(have).encode())
    script = remote_script(have_gz, a)
    print(f"Kết nối {a.host}: gõ mật khẩu khi được hỏi. Server kiểm kê vài phút rồi mới bắt đầu gửi.", flush=True)

    inv, need, done_parts, bad, finished, fatal = None, None, 0, [], False, None
    got_bytes, t0 = 0, time.time()
    with tempfile.TemporaryFile(dir=tmp) as fin:
        fin.write(script)
        fin.seek(0)
        proc = subprocess.Popen(a.shell or ["ssh", a.host], stdin=fin, stdout=subprocess.PIPE)
        part = None              # (chỉ số, tổng, file, tên file)
        inv_buf = None
        try:
            for raw in proc.stdout:
                line = raw.decode("utf-8", "replace").strip()
                if part is not None and not line.startswith("__PART_END__"):
                    try:
                        part["f"].write(base64.b64decode(line, validate=True))
                    except Exception:       # noqa: BLE001  dòng lạ chen vào -> sha256 cuối phần sẽ báo sai
                        part["junk"] = line[:80]
                    continue
                if inv_buf is not None and "__INV_END__" not in line:
                    inv_buf.append(line)
                    continue
                if m := re.search(r"__PART_BEGIN__ (\d+) (\d+) (\d+)", line):
                    part = {"i": int(m[1]), "n": int(m[2]), "p": tmp / f"part_{m[1]}.tar"}
                    part["f"] = open(part["p"], "wb")
                elif m := re.search(r"__PART_END__ (\d+) (\d+) ([0-9a-f]{64})", line):
                    if part is None:
                        continue
                    part["f"].close()
                    p = part["p"]
                    if sha(p) != m[3]:
                        bad.append(int(m[1]))
                        print(f"  phần {m[1]}: SAI sha256, bỏ (chạy lại sẽ gửi lại)", flush=True)
                    else:
                        try:
                            n = extract(p, dest, old_dir, inv["files"] if inv else {})
                            done_parts += 1
                            got_bytes += int(m[2])
                            dt = max(time.time() - t0, 1)
                            print(f"  phần {part['i']}/{part['n']}: {n} file OK, tổng đã nhận {got_bytes / 2**20:,.0f} MB "
                                  f"({dt / 60:.0f} phút)", flush=True)
                        except Exception as e:      # noqa: BLE001
                            bad.append(int(m[1]))
                            print(f"  phần {m[1]}: LỖI giải nén: {e}", flush=True)
                    p.unlink(missing_ok=True)
                    part = None
                elif "__INV_BEGIN__" in line:
                    inv_buf = []
                elif m := re.search(r"__INV_END__ ([0-9a-f]{64})", line):
                    blob = base64.b64decode("".join(inv_buf))
                    inv_buf = None
                    if hashlib.sha256(blob).hexdigest() == m[1]:
                        inv = json.loads(gzip.decompress(blob))
                elif m := re.search(r"__NEED__ (\d+) (\d+)", line):
                    need = (int(m[1]), int(m[2]))
                    print(f"  Cần kéo: {need[0]} file, {need[1] / 2**20:,.0f} MB", flush=True)
                elif "__FATAL__" in line:
                    fatal = line.split("__FATAL__", 1)[1].strip()
                elif "__ALL_DONE__" in line:
                    finished = True
                elif line.startswith(("!!", "Traceback", "  File")) or raw.startswith(b"   ") or "Error" in line:
                    print("  " + line, flush=True)
        except KeyboardInterrupt:
            print("Đã dừng.")
        finally:
            if part is not None:
                part["f"].close()
                part["p"].unlink(missing_ok=True)
            proc.kill() if not finished else None
            proc.wait()

    # ---- đối chiếu cuối
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n========== KẾT LUẬN ==========")
    if fatal or inv is None:
        print("KHÔNG ĐỦ: " + (fatal or "không nhận được danh sách file từ server (sai mật khẩu / mất kết nối / server không có python3?)"))
        return 1
    if a.check:
        hv = have
    else:
        print("Đối chiếu lại sha256 trên đĩa ...", flush=True)
        hv = {k: sha(long(p)) for k, p in local_files(dest).items()}
    miss = [k for k in inv["files"] if hv.get(k) != inv["files"][k]]
    n = len(inv["files"])
    if old_dir.exists():
        print(f"Bản cũ khác nội dung được giữ ở: {old_dir}")
    if inv["failed"]:
        print(f"!! Server báo lỗi ở {len(inv['failed'])} mục (checkpoint chưa gọn được / file không đọc được):")
        for x in inv["failed"]:
            print("     " + x)
    if inv["running"]:
        print("!! Có tiến trình train/đo ĐANG CHẠY trên server: kết quả chưa cuối cùng. Chạy lại lệnh này sau khi chúng xong.")
    if miss:
        print(f"CHƯA ĐỦ: {n - len(miss)}/{n} file khớp, thiếu hoặc khác {len(miss)} file:")
        for x in miss[:30]:
            print("     " + x)
        if len(miss) > 30:
            print(f"     ... và {len(miss) - 30} file nữa")
        print("-> chạy lại đúng lệnh này." if not a.check else "-> bỏ --check để kéo về.")
        return 1
    if inv.get("unfinished"):
        print("Lưu ý: run CHƯA train xong (chỉ có trọng số, muốn train tiếp sau này thì thêm --include fullckpt): "
              + ", ".join(inv["unfinished"]))
    if inv["failed"] or inv["running"]:
        print(f"{n}/{n} file khớp sha256, nhưng còn cảnh báo !! ở trên: xử lý rồi chạy lại.")
        return 1
    print(f"ĐỦ: {n}/{n} file khớp sha256 -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
