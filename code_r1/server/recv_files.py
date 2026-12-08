#!/usr/bin/env python3
"""Nhận file lớn (checkpoint) gửi qua stdin của phiên ssh, dùng với server\\push_ckpt.ps1 trên máy.

Host có RequestTTY force + RemoteCommand nên không dùng được scp/sftp; heredoc của bash cũng không hợp với file
hàng trăm MB (bash đọc qua readline và giữ cả khối trong bộ nhớ/lịch sử). Script này tự đọc stdin, giải mã từng dòng.

Giao thức (mỗi dòng kết thúc bằng LF):
    FILE <đường dẫn tương đối với ~/splatad_paper> <số byte> <sha256>
    <các dòng base64, mỗi dòng giải mã độc lập>
    END_FILE
    ...
    ALL_DONE
File ghi ra <đích>.part, chỉ đổi tên thành <đích> khi đủ số byte và đúng sha256.
"""
import binascii
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", Path.home() / "splatad_paper"))


def main():
    inp = sys.stdin.buffer
    ok, bad = [], []
    while True:
        line = inp.readline()
        if not line:
            print("RECV_FAILED: hết stdin trước ALL_DONE", flush=True)
            sys.exit(1)
        head = line.strip().decode("ascii", "replace")
        if not head:
            continue
        if head == "ALL_DONE":
            break
        if not head.startswith("FILE "):
            continue                              # dòng lạc (vd tiếng vọng trước khi stty -echo có hiệu lực)
        _, rel, size, sha = head.split(" ", 3)
        size = int(size)
        dst = (ROOT / rel).resolve()
        if ROOT.resolve() not in dst.parents:
            print(f"RECV_FAILED: đường dẫn ngoài {ROOT}: {rel}", flush=True)
            sys.exit(1)
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        h, n, step = hashlib.sha256(), 0, 0
        print(f"nhận {rel} ({size / 2**20:.0f} MB)", flush=True)
        with open(part, "wb") as f:
            while True:
                b = inp.readline()
                if not b:
                    print("RECV_FAILED: đứt giữa file", flush=True)
                    sys.exit(1)
                b = b.strip()
                if b == b"END_FILE":
                    break
                if not b:
                    continue
                data = binascii.a2b_base64(b)
                f.write(data)
                h.update(data)
                n += len(data)
                if n >= (step + 1) * 100 * 2**20:
                    step = n // (100 * 2**20)
                    print(f"  {n / 2**20:.0f}/{size / 2**20:.0f} MB", flush=True)
        if n == size and h.hexdigest() == sha:
            part.replace(dst)
            ok.append(rel)
            print(f"  OK {rel}", flush=True)
        else:
            bad.append(rel)
            print(f"  SAI {rel}: {n} byte, sha {h.hexdigest()[:16]} (cần {size} byte, {sha[:16]})", flush=True)
    print(("RECV_" "OK " if not bad else "RECV_" "FAILED ") + f"{len(ok)} file đúng, {len(bad)} file sai", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
