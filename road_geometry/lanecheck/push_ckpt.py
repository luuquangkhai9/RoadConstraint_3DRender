r"""Đẩy 1 checkpoint (config.yml + step-000030000.ckpt) lên server THEO TỪNG PHẦN, có phần trăm, tự nối lại khi đứt.

    python road_geometry\lanecheck\push_ckpt.py server_results\paper_084\ckpt_backup\base base

Thay cho make_upload.py khi gửi một lèo 770 MB hay bị đứt (client_loop: send disconnect).
- Tar được chia thành các phần ~21 MB. Mỗi phần gửi dạng base64 qua stdin của ssh (host ép TTY nên không dùng được scp),
  server kiểm sha256 của từng phần rồi mới giữ lại.
- Đứt kết nối: script tự nối lại (anh gõ lại mật khẩu), hỏi server đã có những phần nào và chỉ gửi phần còn thiếu.
  Dừng hẳn rồi chạy lại lệnh cũng tiếp tục được như vậy.
- Đủ phần: ghép, kiểm sha256 toàn bộ, giải nén vào
  ~/splatad_paper/lanecheck/models/pandaset-084-<run>-paper/splatad/backup/ (cùng chỗ make_upload.py, find_cfg.sh tìm được).
Toàn bộ đầu ra của server ghi vào %TEMP%\splatad_lanecheck\push_<run>_log.txt.
"""
import argparse
import base64
import hashlib
import os
import queue
import re
import subprocess
import sys
import tarfile
import threading
import time

PART = 57 * 368000  # 20 976 000 byte; bội của 57 nên base64 ra đúng các dòng 76 ký tự
BLOCK = 57 * 4096   # mỗi lần ghi vào ssh
MARK = re.compile(r"LC_(HAVE|GO|PART_OK|PART_BAD|UP_OK|UP_FAILED)\b([^\r\n]*)")
ANSI = re.compile(rb"\x1b\[[0-9;?]*[A-Za-z]")


class Drop(Exception):
    pass


class Reader(threading.Thread):
    """Đọc stdout của ssh, ghi log, bắt các dòng mốc LC_*.

    Lệnh gửi đi luôn viết mốc dạng LC_""XYZ, nên nếu terminal còn bật echo thì dòng lệnh bị in lại cũng không khớp."""

    def __init__(self, stream, log):
        super().__init__(daemon=True)
        self.s, self.log, self.q, self.buf = stream, log, queue.Queue(), b""

    def run(self):
        while True:
            try:
                b = self.s.read(65536)
            except Exception:
                b = b""
            if not b:
                self.q.put(("EOF", ""))
                return
            self.log.write(b)
            self.log.flush()
            *lines, self.buf = (self.buf + b).split(b"\n")
            for ln in lines:
                m = MARK.search(ANSI.sub(b"", ln).decode("utf-8", "replace"))
                if m:
                    self.q.put((m.group(1), m.group(2).strip()))


def wait(rd, want, timeout, arg=None):
    end = time.time() + timeout
    while True:
        left = end - time.time()
        if left <= 0:
            raise Drop(f"chờ {want} quá {timeout:.0f} giây")
        try:
            k, v = rd.q.get(timeout=min(left, 1.0))
        except queue.Empty:
            continue
        if k == "EOF":
            raise Drop("server đóng kết nối")
        if k in want and (arg is None or v.split()[:1] == [str(arg)]):
            return k, v


def build_tar(src, tar_path):
    files = [os.path.join(src, "config.yml"), os.path.join(src, "step-000030000.ckpt")]
    if os.path.exists(tar_path) and os.path.getmtime(tar_path) >= max(os.path.getmtime(f) for f in files):
        return
    print("Đang đóng gói tar ...", flush=True)
    with tarfile.open(tar_path + ".tmp", "w") as tf:
        tf.add(files[0], arcname="config.yml")
        tf.add(files[1], arcname="nerfstudio_models/step-000030000.ckpt")
    os.replace(tar_path + ".tmp", tar_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("run")
    ap.add_argument("--retries", type=int, default=10)
    ap.add_argument("--ssh", default="ssh -o ServerAliveInterval=20 -o ServerAliveCountMax=6 bcse-kit",
                    help="lệnh kết nối (để thử trên máy thì thay bằng server giả)")
    ap.add_argument("--remote-base", default="~/splatad_paper/lanecheck/models")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

    work = os.path.join(os.environ.get("TEMP", "."), "splatad_lanecheck")
    os.makedirs(work, exist_ok=True)
    tar_path = os.path.join(work, f"push_{a.run}.tar")
    build_tar(a.src, tar_path)
    size = os.path.getsize(tar_path)

    print("Đang tính sha256 ...", flush=True)
    parts, full = [], hashlib.sha256()
    with open(tar_path, "rb") as f:
        off = 0
        while off < size:
            b = f.read(PART)
            full.update(b)
            parts.append((off, len(b), (len(b) + 56) // 57, hashlib.sha256(b).hexdigest()))
            off += len(b)
    fsha, n = full.hexdigest(), len(parts)
    D = f"{a.remote_base}/pandaset-084-{a.run}-paper/splatad/backup"
    U = f"up_{fsha[:12]}"  # thư mục phần, gắn với đúng nội dung tar này
    print(f"{a.run}: {size / 1e6:.0f} MB, {n} phần, sha {fsha[:16]}…", flush=True)

    log = open(os.path.join(work, f"push_{a.run}_log.txt"), "ab")
    have_q = (f'echo LC_""HAVE $(ls {U} 2>/dev/null | grep -o "^p[0-9]*\\.bin$" | tr -dc "0-9\\n" | tr "\\n" " ")\n')

    def session(attempt):
        proc = subprocess.Popen(a.ssh.split(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        rd = Reader(proc.stdout, log)
        rd.start()

        def send(data):
            mv = memoryview(data if isinstance(data, bytes) else data.encode())
            while mv:
                k = proc.stdin.write(mv)
                if not k:
                    raise Drop("ssh không nhận dữ liệu")
                mv = mv[k:]

        try:
            send(f"stty -echo 2>/dev/null\nmkdir -p {D}/{U} && cd {D} && rm -f up.tar && " + have_q)
            if attempt == 0:
                print("Gõ mật khẩu khi ssh hỏi. Sau đó script tự chạy.", flush=True)
            _, v = wait(rd, ("HAVE",), 900)  # gồm cả thời gian gõ mật khẩu
            for rnd in range(4):
                have = {int(x) for x in v.split()}
                miss = [i for i in range(n) if i not in have]
                print(f"Server đã có {len(have)}/{n} phần.", flush=True)
                if not miss:
                    break
                if rnd == 3:
                    raise Drop("vẫn thiếu phần sau 3 lượt gửi (sha sai?)")
                done = sum(parts[i][1] for i in have if i < n)
                t0, sent, last = None, 0, 0.0
                with open(tar_path, "rb") as f:
                    for i in miss:
                        off, ln, nl, sha = parts[i]
                        p = f"{U}/p{i:04d}"
                        send(f'echo LC_""GO {i}; head -n {nl} > {p}.b64; base64 -d {p}.b64 > {p}.tmp; rm -f {p}.b64; '
                             f'if echo "{sha}  {p}.tmp" | sha256sum -c --status; then mv {p}.tmp {p}.bin; '
                             f'echo LC_""PART_OK {i}; else rm -f {p}.tmp; echo LC_""PART_BAD {i}; fi\n')
                        wait(rd, ("GO",), 600, i)  # server đã xử lý xong phần trước và đang chờ dữ liệu
                        t0 = t0 or time.time()
                        f.seek(off)
                        left = ln
                        while left:
                            b = f.read(min(BLOCK, left))
                            left -= len(b)
                            send(base64.encodebytes(b))
                            sent += len(b)
                            now = time.time()
                            if now - last > 0.5 or not left:
                                last = now
                                sp = sent / max(now - t0, 1e-3)
                                rest = (size - done - sent) / max(sp, 1)
                                print(f"\r  [{100 * (done + sent) / size:5.1f}%] phần {i + 1}/{n} | "
                                      f"{sp / 1e6:.2f} MB/s | còn ~{rest / 60:.0f} phút   ", end="", flush=True)
                print(flush=True)
                send(have_q)
                _, v = wait(rd, ("HAVE",), 600)

            print("Đủ phần. Đang ghép, kiểm sha256, giải nén trên server ...", flush=True)
            send(f'c=$(ls {U}/p*.bin | wc -l); if [ "$c" = "{n}" ] && cat {U}/p*.bin > up.tar '
                 f'&& echo "{fsha}  up.tar" | sha256sum -c --status && tar xf up.tar; then rm -rf up.tar {U}; '
                 f'echo LC_""UP_OK {a.run}: $(pwd)/config.yml; else rm -f up.tar; echo LC_""UP_FAILED {a.run} co $c/{n} phan; fi\n')
            k, v = wait(rd, ("UP_OK", "UP_FAILED"), 900)
            try:
                send("ls -la . nerfstudio_models\nstty echo 2>/dev/null\nexit\n")
                proc.stdin.close()
                proc.wait(timeout=60)
            except Exception:
                pass
            print(f"LC_{k} {v}", flush=True)
            return k == "UP_OK"
        except (OSError, ValueError) as e:
            raise Drop(f"ghi vào ssh lỗi ({e.__class__.__name__})")
        finally:
            if proc.poll() is None:
                proc.kill()

    for attempt in range(a.retries + 1):
        try:
            ok = session(attempt)
            print("XONG" if ok else "LỖI: ghép/kiểm tra trên server không đạt, xem log", flush=True)
            sys.exit(0 if ok else 1)
        except Drop as e:
            print(f"\nMất kết nối: {e}. Các phần đã lên server được giữ.", flush=True)
            if attempt == a.retries:
                break
            print(f"Nối lại lần {attempt + 1}/{a.retries} sau 5 giây — gõ lại mật khẩu khi được hỏi (Ctrl+C để dừng; "
                  "chạy lại lệnh sau vẫn tiếp tục được).", flush=True)
            time.sleep(5)
    print("LỖI: hết số lần nối lại. Chạy lại đúng lệnh này để gửi tiếp các phần còn thiếu.", flush=True)
    sys.exit(1)


if __name__ == "__main__":
    main()
