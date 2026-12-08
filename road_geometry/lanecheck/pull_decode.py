"""Giải mã đầu ra ssh của lanecheck.ps1 -Pull / -PullCkpt: đọc từng dòng giữa __LC_B64_BEGIN__ và __LC_B64_END__,
giải base64 (không nạp cả file vào bộ nhớ), kiểm sha256 (dòng __LC_SHA__ <sha>), giải nén tar / tar.gz vào thư mục đích.

    python pull_decode.py <file đầu ra ssh> <thư mục đích>
"""
import base64
import hashlib
import sys
import tarfile
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
tmp = src.with_suffix(".bin")
h = hashlib.sha256()
want, state, n = None, 0, 0
with open(src, "rb") as fi, open(tmp, "wb") as fo:
    buf = b""
    for raw in fi:
        line = raw.strip()
        if state == 0:
            if line.startswith(b"__LC_SHA__"):
                want = line.split()[1].decode()
            elif line == b"__LC_B64_BEGIN__":
                state = 1
        elif state == 1:
            if line == b"__LC_B64_END__":
                state = 2
                break
            buf += line
            k = len(buf) // 4 * 4
            if k >= 1 << 20:
                chunk = base64.b64decode(buf[:k])
                h.update(chunk)
                fo.write(chunk)
                n += len(chunk)
                buf = buf[k:]
    if buf:
        chunk = base64.b64decode(buf)
        h.update(chunk)
        fo.write(chunk)
        n += len(chunk)
if state != 2:
    tmp.unlink(missing_ok=True)
    sys.exit(f"KHÔNG THẤY DỮ LIỆU ĐỦ trong {src} (thiếu dấu kết thúc: mất kết nối giữa chừng?)")
if want and h.hexdigest() != want:
    tmp.unlink(missing_ok=True)
    sys.exit(f"SAI sha256 ({n} byte nhận được): dữ liệu hỏng, kéo lại")
dst.mkdir(parents=True, exist_ok=True)
with tarfile.open(tmp) as tf:
    for m in tf.getmembers():
        p = (dst / m.name).resolve()
        if not str(p).startswith(str(dst.resolve())):
            sys.exit(f"Bỏ qua đường dẫn lạ trong gói: {m.name}")
    if hasattr(tarfile, "data_filter"):
        tf.extractall(dst, filter="data")
    else:
        tf.extractall(dst)
    names = tf.getnames()
tmp.unlink(missing_ok=True)
print(f"OK: {n / 1e6:.1f} MB, sha256 {'khớp' if want else 'không có để kiểm'}, {len(names)} mục -> {dst}")
