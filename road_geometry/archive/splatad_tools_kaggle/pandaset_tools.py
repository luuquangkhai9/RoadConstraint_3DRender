"""Công cụ PandaSet: tải chọn lọc từ file zip trên HuggingFace và thống kê người / đường cho từng sequence.

PandaSet trên HuggingFace là MỘT file zip 44.5 GB. Script dùng `remotezip` (HTTP range request)
để chỉ tải những file cần, không phải tải cả file zip.

Cách dùng:
  # Bước A: thống kê 103 sequence từ nhãn (chỉ tải ~0.3 GB annotation), không cần GPU
  python pandaset_tools.py stats --cache /tmp/pandaset_ann --out pandaset_scene_stats.csv

  # Tải đầy đủ vài sequence để train SplatAD (mỗi sequence ~0.4-0.5 GB)
  python pandaset_tools.py download --seqs 001 011 --out /tmp/data
  # -> /tmp/data/pandaset/001/{camera,lidar,annotations,meta}

Cần: pip install remotezip pandas numpy

LƯU Ý BẢO MẬT: nhãn PandaSet lưu dạng pickle (.pkl.gz). Đọc pickle có thể chạy code tuỳ ý,
nên chỉ chạy script này với dữ liệu tải từ nguồn chính thức, tốt nhất trong môi trường tách biệt (Kaggle/Colab).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

URL = "https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip"
PED_LABELS = {"Pedestrian", "Pedestrian with Object"}
VEHICLE_LABELS = {
    "Car", "Pickup Truck", "Medium-sized Truck", "Semi-truck", "Towed Object", "Motorcycle",
    "Other Vehicle - Construction Vehicle", "Other Vehicle - Uncommon", "Other Vehicle - Pedicab",
    "Emergency Vehicle", "Bus", "Personal Mobility Device", "Motorized Scooter", "Bicycle",
    "Train", "Trolley", "Tram / Subway",
}
# Lớp semseg (lidar) liên quan tới mặt đường
ROAD_CLASSES = ["Road", "Lane Line Marking", "Stop Line Marking", "Other Road Marking", "Driveway"]
MARKING_CLASSES = ["Lane Line Marking", "Stop Line Marking", "Other Road Marking"]
SEMSEG_FRAMES = range(0, 80, 10)  # semseg: lấy mẫu 8/80 frame là đủ để ước lượng tỉ lệ


# ---------------------------------------------------------------------------
# Tương thích pickle: nhãn PandaSet được pickle bằng pandas 1.x. pandas 2.x đã bỏ
# module pandas.core.indexes.numeric (Int64Index...). Tạo module giả để đọc được.
def _patch_pandas_pickle_compat():
    try:
        import pandas.core.indexes.numeric  # noqa: F401
        return
    except ImportError:
        pass

    class _CompatIndex(pd.Index):
        def __new__(cls, data=None, dtype=None, copy=False, name=None, **kw):
            return pd.Index(data, dtype=dtype, copy=copy, name=name)

    m = types.ModuleType("pandas.core.indexes.numeric")
    m.Int64Index = m.UInt64Index = m.Float64Index = m.NumericIndex = _CompatIndex
    sys.modules["pandas.core.indexes.numeric"] = m


_patch_pandas_pickle_compat()


def read_pkl_gz(data: bytes) -> pd.DataFrame:
    return pd.read_pickle(io.BytesIO(data), compression="gzip")


# ---------------------------------------------------------------------------
# Truy cập zip từ xa.
# - Mục lục zip (central directory, ~7 MB, 75k file) chỉ đọc MỘT lần bằng remotezip.
# - Từng file được tải bằng 1 HTTP Range request tới URL CDN đã resolve (bỏ bước redirect của HF).
_tls = threading.local()
_lock = threading.Lock()
_state = {"url": None, "index": None}


def _resolve_url(force=False) -> str:
    import requests
    with _lock:
        if force or _state["url"] is None:
            r = requests.get(URL, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60)
            r.raise_for_status()
            _state["url"] = r.url  # URL CDN có chữ ký (hết hạn sau một thời gian -> resolve lại)
        return _state["url"]


def zip_index() -> dict:
    """{tên file: (offset local header, kích thước nén, kiểu nén, kích thước gốc)}"""
    if _state["index"] is None:
        from remotezip import RemoteZip
        print("Đọc mục lục zip (~7 MB)...", flush=True)
        with RemoteZip(_resolve_url()) as z:
            _state["index"] = {i.filename: (i.header_offset, i.compress_size, i.compress_type, i.file_size)
                               for i in z.infolist()}
    return _state["index"]


def _get_range(start: int, end: int) -> bytes:
    import requests
    if not hasattr(_tls, "s"):
        _tls.s = requests.Session()
    for attempt in range(6):
        try:
            r = _tls.s.get(_resolve_url(force=attempt > 0 and attempt % 2 == 0),
                           headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            if r.status_code == 206:
                return r.content
            raise RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:  # mạng chập chờn / URL hết hạn
            if attempt == 5:
                raise
            time.sleep(1 + 2 * attempt)
            last = e  # noqa: F841


def _read_remote(name: str) -> bytes:
    import struct
    import zlib
    off, csize, ctype, _ = zip_index()[name]
    nlen = len(name.encode())
    buf = _get_range(off, off + 30 + nlen + 256 + csize)  # local header + extra field (thường ngắn) + dữ liệu
    n, e = struct.unpack("<HH", buf[26:30])
    start = 30 + n + e
    if start + csize > len(buf):  # extra field dài hơn dự kiến
        buf += _get_range(off + len(buf), off + start + csize - 1)
    data = buf[start:start + csize]
    if ctype == 8:
        data = zlib.decompress(data, -15)
    elif ctype != 0:
        raise RuntimeError(f"Kiểu nén {ctype} chưa hỗ trợ: {name}")
    return data


def fetch(name: str, cache_dir: str | None) -> bytes:
    """Đọc 1 file trong zip (có cache ra đĩa)."""
    if cache_dir:
        local = os.path.join(cache_dir, name)
        if os.path.exists(local):
            with open(local, "rb") as f:
                return f.read()
    data = _read_remote(name)
    if cache_dir:
        os.makedirs(os.path.dirname(local), exist_ok=True)
        with open(local, "wb") as f:
            f.write(data)
    return data


def list_members():
    return [(n, v[3]) for n, v in zip_index().items()]


# ---------------------------------------------------------------------------
# Bước A: thống kê
def yaw_from_quat(h):
    w, x, y, z = h["w"], h["x"], h["y"], h["z"]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def seq_stats(seq: str, names: set, cache: str | None, near_m: float) -> dict:
    root = f"pandaset/{seq}"
    poses = json.loads(fetch(f"{root}/lidar/poses.json", cache))
    gps = json.loads(fetch(f"{root}/meta/gps.json", cache))
    ego = np.array([[p["position"]["x"], p["position"]["y"], p["position"]["z"]] for p in poses])
    yaws = np.unwrap([yaw_from_quat(p["heading"]) for p in poses])
    speed = np.array([math.hypot(g["xvel"], g["yvel"]) for g in gps])

    r = {
        "seq": seq,
        "ego_dist_m": float(np.linalg.norm(np.diff(ego, axis=0), axis=1).sum()),
        "ego_speed_mean_ms": float(speed.mean()),
        "ego_speed_max_ms": float(speed.max()),
        "ego_turn_deg": float(np.degrees(abs(yaws[-1] - yaws[0]))),
        "lat": gps[0]["lat"], "long": gps[0]["long"],
    }

    # --- cuboid: người và xe ---
    ped_min_d, ped_moving, ped_obs, ped_near_obs = {}, set(), 0, 0
    veh_moving = set()
    for f in range(80):
        name = f"{root}/annotations/cuboids/{f:02d}.pkl.gz"
        if name not in names:
            continue
        c = read_pkl_gz(fetch(name, cache))
        if "cuboids.sensor_id" in c.columns:  # bỏ bản sao từ lidar phía trước (giống dataparser neurad)
            c = c[c["cuboids.sensor_id"] != 1]
        pos = c[["position.x", "position.y", "position.z"]].to_numpy()
        d = np.linalg.norm(pos[:, :2] - ego[f, :2], axis=1)
        is_ped = c["label"].isin(PED_LABELS).to_numpy()
        moving = ~c["stationary"].astype(bool).to_numpy()
        for uid, dist, mv in zip(c["uuid"].to_numpy()[is_ped], d[is_ped], moving[is_ped]):
            ped_min_d[uid] = min(ped_min_d.get(uid, 1e9), float(dist))
            if mv:
                ped_moving.add(uid)
        ped_obs += int(is_ped.sum())
        ped_near_obs += int((is_ped & (d < near_m)).sum())
        is_veh = c["label"].isin(VEHICLE_LABELS).to_numpy()
        veh_moving.update(c["uuid"].to_numpy()[is_veh & moving])

    near = {u for u, dd in ped_min_d.items() if dd < near_m}
    r.update({
        "ped_tracks": len(ped_min_d),
        "ped_moving": len(ped_moving),
        f"ped_near{int(near_m)}m": len(near),
        f"ped_moving_near{int(near_m)}m": len(near & ped_moving),
        "ped_obs": ped_obs,
        f"ped_obs_near{int(near_m)}m": ped_near_obs,
        "ped_min_dist_m": round(min(ped_min_d.values()), 2) if ped_min_d else np.nan,
        "veh_moving": len(veh_moving),
    })

    # --- semseg lidar: tỉ lệ điểm mặt đường / vạch kẻ ---
    cls_name = f"{root}/annotations/semseg/classes.json"
    if cls_name in names:
        classes = {int(k): v for k, v in json.loads(fetch(cls_name, cache)).items()}
        inv = {v: k for k, v in classes.items()}
        road_ids = [inv[n] for n in ROAD_CLASSES if n in inv]
        mark_ids = [inv[n] for n in MARKING_CLASSES if n in inv]
        side_ids = [inv[n] for n in ["Sidewalk"] if n in inv]
        ped_ids = [inv[n] for n in PED_LABELS if n in inv]
        tot = road = mark = side = ped = 0
        for f in SEMSEG_FRAMES:
            name = f"{root}/annotations/semseg/{f:02d}.pkl.gz"
            if name not in names:
                continue
            s = read_pkl_gz(fetch(name, cache))["class"].to_numpy()
            tot += len(s)
            road += np.isin(s, road_ids).sum()
            mark += np.isin(s, mark_ids).sum()
            side += np.isin(s, side_ids).sum()
            ped += np.isin(s, ped_ids).sum()
        if tot:
            r.update({
                "has_semseg": True,
                "road_frac": road / tot,
                "marking_frac": mark / tot,
                "marking_per_road": mark / max(road, 1),
                "sidewalk_frac": side / tot,
                "ped_pts_frac": ped / tot,
            })
    r.setdefault("has_semseg", False)
    return r


def zscore(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    sd = s.std()
    return (s - s.mean()) / sd if sd and not np.isnan(sd) else s * 0


def cmd_stats(a):
    t0 = time.time()
    members = list_members()
    names = {n for n, _ in members}
    seqs = sorted({n.split("/")[1] for n in names if n.count("/") >= 2})
    if a.seqs:
        seqs = [s for s in seqs if s in set(a.seqs)]
    print(f"{len(seqs)} sequence. Tải nhãn vào cache {a.cache} ...", flush=True)

    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(seq_stats, s, names, a.cache, a.near): s for s in seqs}
        for i, fu in enumerate(as_completed(futs), 1):
            s = futs[fu]
            try:
                rows.append(fu.result())
            except Exception as e:
                print(f"  [{s}] lỗi: {e!r}", flush=True)
            if i % 10 == 0 or i == len(seqs):
                print(f"  {i}/{len(seqs)} sequence xong ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows).sort_values("seq").reset_index(drop=True)
    nm = int(a.near)

    # Điểm "khó về người": nhiều người di chuyển, nhiều người ở gần xe, nhiều lần xuất hiện gần
    df["person_score"] = (zscore(df[f"ped_moving_near{nm}m"]) + zscore(df["ped_moving"])
                          + zscore(df[f"ped_obs_near{nm}m"])) / 3
    # Điểm "khó về đường": nhiều mặt đường/vạch kẻ trong lidar, xe chạy nhanh, rẽ nhiều
    road_parts = [zscore(df["ego_speed_mean_ms"]), zscore(df["ego_turn_deg"])]
    if "road_frac" in df:
        road_parts += [zscore(df["road_frac"].fillna(df["road_frac"].median())),
                       zscore(df["marking_frac"].fillna(df["marking_frac"].median()))]
    df["road_score"] = sum(road_parts) / len(road_parts)
    df["combined_score"] = (df["person_score"] + df["road_score"]) / 2

    df.round(4).to_csv(a.out, index=False)
    print(f"\nĐã lưu {a.out} ({len(df)} dòng, {time.time() - t0:.0f}s)")

    cols_p = ["seq", "ped_tracks", "ped_moving", f"ped_moving_near{nm}m", "ped_min_dist_m", "person_score"]
    cols_r = ["seq", "ego_speed_mean_ms", "ego_turn_deg"] + (["road_frac", "marking_frac"] if "road_frac" in df else []) + ["road_score"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\nTop {a.top} sequence khó về NGƯỜI:\n", df.nlargest(a.top, "person_score")[cols_p].round(3).to_string(index=False))
        print(f"\nTop {a.top} sequence khó về ĐƯỜNG:\n", df.nlargest(a.top, "road_score")[cols_r].round(3).to_string(index=False))
        print(f"\nTop {a.top} sequence khó cả hai:\n", df.nlargest(a.top, "combined_score")[["seq", "person_score", "road_score", "combined_score"]].round(3).to_string(index=False))
        easy = df.nsmallest(3, "combined_score")["seq"].tolist()
        print("\nGợi ý sequence 'dễ' để đối chứng:", easy)


# ---------------------------------------------------------------------------
# Tải sequence đầy đủ
def cmd_download(a):
    members = list_members()
    cams = set(a.cameras) if a.cameras else None
    todo = []
    for n, size in members:
        p = n.split("/")
        if len(p) < 3 or p[1] not in a.seqs or n.endswith("/"):
            continue
        if cams and p[2] == "camera" and len(p) > 3 and p[3] not in cams:
            continue
        if a.no_lidar and p[2] == "lidar":
            continue
        dst = os.path.join(a.out, n)
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            continue
        todo.append((n, size, dst))
    total = sum(s for _, s, _ in todo)
    print(f"Tải {len(todo)} file, {total / 1e9:.2f} GB -> {a.out}/pandaset/", flush=True)

    t0, done = time.time(), [0, 0]
    lock = threading.Lock()

    def job(item):
        n, size, dst = item
        data = fetch(n, None)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(data)
        with lock:
            done[0] += 1
            done[1] += size
            if done[0] % 100 == 0 or done[0] == len(todo):
                mb = done[1] / 1e6
                print(f"  {done[0]}/{len(todo)} file, {mb:.0f} MB, {mb / max(time.time() - t0, 1):.1f} MB/s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        for fu in as_completed([ex.submit(job, it) for it in todo]):
            fu.result()
    print(f"Xong sau {time.time() - t0:.0f}s")


def main():
    try:  # console Windows mặc định không in được tiếng Việt
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stats", help="Thống kê người/đường cho các sequence (bước A)")
    s.add_argument("--cache", default="/tmp/pandaset_ann", help="Thư mục cache nhãn đã tải")
    s.add_argument("--out", default="pandaset_scene_stats.csv")
    s.add_argument("--seqs", nargs="*", help="Chỉ xét các sequence này (mặc định: tất cả)")
    s.add_argument("--near", type=float, default=20.0, help="Ngưỡng 'gần xe' (m)")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--workers", type=int, default=16)
    s.set_defaults(fn=cmd_stats)

    d = sub.add_parser("download", help="Tải đầy đủ một số sequence")
    d.add_argument("--seqs", nargs="+", required=True)
    d.add_argument("--out", default="/tmp/data")
    d.add_argument("--cameras", nargs="*", help="VD: front_camera front_left_camera (mặc định: cả 6)")
    d.add_argument("--no_lidar", action="store_true", help="Bỏ lidar (SplatAD CẦN lidar, chỉ dùng khi xem ảnh)")
    d.add_argument("--workers", type=int, default=16)
    d.set_defaults(fn=cmd_download)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
