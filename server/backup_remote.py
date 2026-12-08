#!/usr/bin/env python3
"""Phía SERVER của backup_server.py (máy bạn gửi script này sang rồi chạy; chỉ dùng thư viện chuẩn, không cần đẩy code trước).

Liệt kê MỌI file dưới ROOT (~/splatad_paper) trừ phần tải lại / cài lại được, gọn checkpoint cuối của mọi run (bỏ optimizer),
so sha256 với danh sách máy bạn đã có, rồi in các phần còn thiếu ra stdout dạng base64 (tar), mỗi phần có sha256.
Không xoá, không sửa gì trong ROOT ngoài việc tạo work/*/ckpt_backup/.
"""
import argparse
import base64
import glob
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time

PART = 200 * 2 ** 20            # gom file nhỏ thành phần ~200 MB (đứt mạng chỉ mất phần đang gửi)
NOZIP = (".ckpt", ".mp4", ".png", ".jpg", ".npz", ".gz", ".zip")
# (nhóm, biểu thức trên đường dẫn tương đối ROOT, lý do bỏ) -- mọi file KHÔNG khớp đều được kéo về
SKIP = [
    ("env", r"^(envs|mamba|bin|\.cache)/", "môi trường: setup_env.sh cài lại"),
    ("src", r"^src/", "mã nguồn gốc: clone lại đúng commit (git diff đã lưu trong _server/meta)"),
    ("data", r"^data/", "dữ liệu PandaSet: pandaset_tools.py tải lại"),
    ("pycache", r"(^|/)__pycache__/|\.pyc$", "bytecode Python"),
    ("fullckpt", r"^work/[^/]+/splatad_outputs/.*/nerfstudio_models/[^/]*\.ckpt$",
     "checkpoint đủ optimizer: đã có bản gọn trong ckpt_backup"),
    ("quickckpt", r"^work/[^/]+_quick/ckpt_backup/", "checkpoint chạy thử 1001 bước"),
    ("eval_tmp", r"^work/[^/]+/eval_tmp/", "ảnh PNG tạm của render eval: số liệu đã ở diag/"),
    ("raw", r"^work/[^/]+/(raw|vis_raw)/", "ảnh/bản đồ trung gian: render lại được từ checkpoint"),
    ("clips_raw", r"^work/[^/]+/clips_raw/", "ảnh render từng frame: render lại được từ checkpoint"),
    ("push", r"^\.push\.", "file tạm của lệnh đẩy"),
]


def say(*a):
    print(*a, flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2 ** 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd):
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        return r.stdout.decode("utf-8", "replace")
    except Exception as e:      # noqa: BLE001
        return f"(không chạy được: {e})\n"


def find_runs(root):
    """{work: {run: (bước, iters yêu cầu, đường dẫn ckpt)}}; bỏ thư mục chạy thử _quick."""
    out = {}
    for w in sorted(glob.glob(f"{root}/work/*")):
        runs = {}
        try:
            iters = json.load(open(f"{w}/run_config.json", encoding="utf-8")).get("iters", 30001)
        except (OSError, ValueError):
            iters = 30001
        for d in sorted(glob.glob(f"{w}/splatad_outputs/pandaset-*")):
            m = re.match(r"pandaset-\d+-(.+?)-paper(-quick)?$", os.path.basename(d))
            if not m:
                continue
            best = None
            for ck in glob.glob(f"{d}/*/*/nerfstudio_models/step-*.ckpt"):
                s = int(re.search(r"step-(\d+)", ck).group(1))
                if best is None or s > best[0]:
                    best = (s, ck)
            runs[m.group(1)] = (best[0] if best else -1, iters, best[1] if best else None)
        if runs:
            out[w] = runs
    return out


class B64Out:
    """File ghi luồng: mã hoá base64 ra stdout, tính sha256 + số byte."""

    def __init__(self):
        self.h, self.n, self.buf = hashlib.sha256(), 0, b""

    def write(self, b):
        b = bytes(b)
        self.h.update(b)
        self.n += len(b)
        self.buf += b
        if len(self.buf) >= 57 * 1024:
            k = len(self.buf) // 57 * 57
            self._out(self.buf[:k])
            self.buf = self.buf[k:]
        return len(b)

    @staticmethod
    def _out(b):
        sys.stdout.write("\n".join(base64.b64encode(b[i:i + 57]).decode() for i in range(0, len(b), 57)) + "\n")

    def close(self):
        if self.buf:
            self._out(self.buf)
            self.buf = b""
        sys.stdout.flush()


def send(files, base, idx, total):
    """files: [(tên trong tar, đường dẫn tuyệt đối)]."""
    z = "w|" if all(f[0].endswith(NOZIP) for f in files) else "w|gz"
    say(f"__PART_BEGIN__ {idx} {total} {len(files)}")
    out = B64Out()
    gone = []
    with tarfile.open(fileobj=out, mode=z, format=tarfile.PAX_FORMAT) as t:
        for name, p in files:
            try:
                with open(p, "rb") as f:            # đọc trọn kích thước lúc mở: file log đang ghi dở không làm hỏng tar
                    ti = t.gettarinfo(name, name, f)
                    if ti.size < 50 * 2 ** 20:
                        b = f.read(ti.size)
                        ti.size = len(b)
                        t.addfile(ti, io.BytesIO(b))
                    else:
                        t.addfile(ti, f)
            except OSError:
                gone.append(name)
    out.close()
    say(f"__PART_END__ {idx} {out.n} {out.h.hexdigest()}")
    for g in gone:
        say(f"!! file biến mất / không đọc được trong lúc gửi: {g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/splatad_paper"))
    ap.add_argument("--have", required=True, help="danh sách file máy bạn đã có: json.gz {đường dẫn: sha256}")
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--include", nargs="*", default=[])
    ap.add_argument("--check", action="store_true", help="chỉ báo thiếu gì, không gửi, không tạo ckpt_backup")
    a = ap.parse_args()
    root, t0 = os.path.abspath(a.root), time.time()
    if not os.path.isdir(root):
        say(f"__FATAL__ không có thư mục {root}")
        return 2
    with gzip.open(a.have, "rt", encoding="utf-8") as f:
        have = json.load(f)

    # 1) trạng thái
    procs = [x for x in run(["ps", "-u", str(os.getuid()) if hasattr(os, "getuid") else "", "-o", "pid=,args="]).splitlines()
             if re.search(r"paper_run\.py run|splatad_e2\.py|render_eval\.py|nvs_check\.py|e3_visuals\.py", x) and "backup_remote" not in x]
    for x in procs:
        say(f"!! ĐANG CHẠY: {x.strip()[:150]}")
    failed = []
    runs = find_runs(root)
    for w, rs in runs.items():
        for r, (s, it, ck) in rs.items():
            ok = s >= it - 1
            say(f"   [{os.path.basename(w)}] {r}: " + ("KHÔNG có checkpoint" if s < 0 else f"bước {s}/{it}" + ("" if ok else "  <-- CHƯA XONG")))

    # 2) gọn checkpoint mọi run (trừ chạy thử)
    backup_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backup_ckpt.py")
    envpy = f"{root}/envs/splatad/bin/python"
    for w, rs in runs.items():
        names = [r for r, v in rs.items() if v[2]]
        if w.endswith("_quick") or not names or a.check:
            continue
        say(f"   Gọn checkpoint {os.path.basename(w)}: {' '.join(names)} (vài phút nếu chưa có)")
        for r in names:             # từng run một: 1 run lỗi (hết đĩa, file hỏng) không chặn các run khác
            p = subprocess.run([envpy if os.path.exists(envpy) else sys.executable, backup_py, "--work", w, "--runs", r],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            txt = p.stdout.decode("utf-8", "replace")
            if p.returncode:
                say(f"!! LỖI gọn checkpoint {r}: " + (txt.strip().splitlines() or ["?"])[-1])
            else:
                for line in txt.splitlines():
                    if line.startswith(f"[{r}]"):
                        say("   " + line)
    for w, rs in runs.items():      # bước trong bản gọn phải đúng bước checkpoint mới nhất
        if w.endswith("_quick"):
            continue
        for r, (s, _, ck) in rs.items():
            if ck and not os.path.exists(f"{w}/ckpt_backup/{r}/{os.path.basename(ck)}"):
                failed.append(f"{os.path.basename(w)}/{r}: chưa có checkpoint gọn"
                              + (" (chạy không --check sẽ tự tạo)" if a.check else ""))

    # 3) thông tin môi trường
    meta = os.path.join(a.tmp, "meta")
    os.makedirs(meta, exist_ok=True)
    M = {"run_status.json": json.dumps({os.path.basename(w): {r: {"step": v[0], "iters": v[1]} for r, v in rs.items()}
                                        for w, rs in runs.items()}, indent=1),
         "nvidia-smi.txt": run(["nvidia-smi"]), "uname.txt": run(["uname", "-a"]), "home_ls.txt": run(["ls", "-la", os.path.expanduser("~")]),
         "du.txt": run(["du", "-h", "--max-depth=3", "--exclude=envs", "--exclude=mamba", root])}
    for e in ("splatad", "tools"):
        M[f"pip_freeze_{e}.txt"] = run([f"{root}/envs/{e}/bin/python", "-m", "pip", "freeze"])
    for s in ("neurad-studio", "splatad"):
        d = f"{root}/src/{s}"
        M[f"git_{s}.txt"] = run(["git", "-C", d, "rev-parse", "HEAD"]) + run(["git", "-C", d, "status", "--short"]) + \
            run(["git", "-C", d, "diff"])
    for k, v in M.items():
        with open(os.path.join(meta, k), "w", encoding="utf-8", newline="\n") as f:
            f.write(v)

    # 4) kiểm kê
    inv, skipped = [], {}           # inv: [(tên phía máy bạn, đường dẫn)]
    for dp, dn, fn in os.walk(root):
        for x in list(dn):          # liên kết tới thư mục: os.walk không đi vào -> báo để không âm thầm bỏ sót
            if os.path.islink(os.path.join(dp, x)):
                rel = os.path.relpath(os.path.join(dp, x), root).replace(os.sep, "/")
                if not any(re.search(rx, rel + "/") for g, rx, _ in SKIP if g not in a.include):
                    say(f"!! thư mục liên kết, KHÔNG kéo: {rel} -> {os.readlink(os.path.join(dp, x))}")
        relp = os.path.relpath(dp, root).replace(os.sep, "/")
        dn[:] = [x for x in dn if not (relp == "." and x in ("envs", "mamba", "bin"))]     # quá nhiều file, chắc chắn cài lại được
        for x in fn:
            p = os.path.join(dp, x)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            if os.path.islink(p) and not os.path.exists(p):
                continue
            g = next((g for g, rx, _ in SKIP if g not in a.include and re.search(rx, rel)), None)
            if g:
                k = skipped.setdefault(g, [0, 0])
                k[0] += 1
                k[1] += os.path.getsize(p)
                continue
            inv.append((rel[5:] if rel.startswith("work/") and rel.count("/") >= 2 else "_server/" + rel, p))
    inv += [(f"_server/meta/{k}", os.path.join(meta, k)) for k in sorted(M)]
    say(f"   Kiểm kê {len(inv)} file, {sum(os.path.getsize(p) for _, p in inv) / 2**20:,.0f} MB; đang tính sha256 ...")
    table, need = {}, []
    for name, p in inv:
        try:
            h = sha(p)
        except OSError as e:
            failed.append(f"{name} (không đọc được: {e})")
            continue
        table[name] = h
        if have.get(name) != h:
            need.append((name, p, os.path.getsize(p)))
    for g, rx, why in SKIP:
        if g in skipped:
            n, b = skipped[g]
            say(f"   Không kéo {g}: {n} file, {b / 2**20:,.0f} MB ({why})")
    say("   Không kéo envs/, mamba/, bin/ (setup_env.sh cài lại)")

    # 5) gửi
    blob = gzip.compress(json.dumps({"files": table, "failed": failed, "running": len(procs),
                                     "unfinished": [f"{os.path.basename(w)}/{r} (bước {s}/{it})" for w, rs in runs.items()
                                                    for r, (s, it, _) in rs.items()
                                                    if s < it - 1 and not w.endswith("_quick")]}).encode())
    say(f"__INV_BEGIN__\n{base64.encodebytes(blob).decode().strip()}\n__INV_END__ {hashlib.sha256(blob).hexdigest()}")
    total = sum(n for _, _, n in need)
    say(f"__NEED__ {len(need)} {total}")
    if not a.check:
        need.sort(key=lambda x: (x[0].endswith(".ckpt"), x[0].endswith(".mp4"), x[0]))      # quan trọng + nhỏ trước
        parts, cur, sz = [], [], 0
        for name, p, n in need:
            if cur and (sz + n > PART or name.endswith(NOZIP) != cur[-1][0].endswith(NOZIP)):
                parts.append(cur)
                cur, sz = [], 0
            cur.append((name, p))
            sz += n
        if cur:
            parts.append(cur)
        for i, part in enumerate(parts):
            send(part, root, i + 1, len(parts))
    say(f"__ALL_DONE__ {time.time() - t0:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
