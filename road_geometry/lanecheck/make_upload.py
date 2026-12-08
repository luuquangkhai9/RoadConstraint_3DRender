r"""Tạo file lệnh để đẩy 1 checkpoint sao lưu (config.yml + step-000030000.ckpt) lên server qua stdin của ssh.

Host bcse-kit ép TTY + RemoteCommand nên không dùng được scp: dữ liệu đi dạng base64 (dòng 76 ký tự), phía server
`head -n <số dòng>` đọc đúng phần dữ liệu (TTY chế độ chính tắc trả từng dòng một), giải mã, kiểm sha256 rồi giải nén vào
~/splatad_paper/lanecheck/models/pandaset-084-<run>-paper/splatad/backup/ (cây thư mục kiểu nerfstudio).

    python road_geometry\lanecheck\make_upload.py server_results\paper_084\ckpt_backup\r1 r1 <file ra>
"""
import base64
import hashlib
import io
import os
import sys
import tarfile

src, run, out = sys.argv[1], sys.argv[2], sys.argv[3]
tar_path = out + ".tar"
with tarfile.open(tar_path, "w") as tf:
    tf.add(os.path.join(src, "config.yml"), arcname="config.yml")
    tf.add(os.path.join(src, "step-000030000.ckpt"), arcname="nerfstudio_models/step-000030000.ckpt")
h = hashlib.sha256()
n_bytes = os.path.getsize(tar_path)
n_lines = (n_bytes + 56) // 57
D = f"~/splatad_paper/lanecheck/models/pandaset-084-{run}-paper/splatad/backup"
with open(out, "wb") as fo, open(tar_path, "rb") as fi:
    fo.write((f"stty -echo 2>/dev/null\nmkdir -p {D} && cd {D} && rm -f up.tar\n"
              f"head -n {n_lines} | base64 -d > up.tar\n").encode())
    while True:
        chunk = fi.read(57 * 20000)
        if not chunk:
            break
        h.update(chunk)
        b = io.BytesIO()
        for i in range(0, len(chunk), 57):
            b.write(base64.b64encode(chunk[i:i + 57]) + b"\n")
        fo.write(b.getvalue())
    fo.write((f'echo "{h.hexdigest()}  up.tar" | sha256sum -c --status && tar xf up.tar && rm -f up.tar '
              f'&& echo "LC_UP_OK {run}: $(pwd)/config.yml" || echo "LC_UP_FAILED {run} ($(stat -c %s up.tar 2>/dev/null) / {n_bytes} byte)"\n'
              f"ls -la . nerfstudio_models\nstty echo 2>/dev/null\nexit\n").encode())
os.remove(tar_path)
print(f"{out}: {os.path.getsize(out) / 1e6:.0f} MB, {n_lines} lines, tar {n_bytes} bytes")
