"""Trên tia nhìn lỗi (camera dịch làn, dải sát xe), trọng số render đến từ những Gaussian nào? (không train lại)

Kết quả trước (lane_depth_check.py): khi nhìn ngang từ gần, dải đường 0-3,4 m sát xe bị render GẦN hơn thật (~-5%),
trong khi từ camera trước (góc đã train) vẫn đúng. Câu hỏi: trên tia mới, phần trọng số lấy từ hạt ở độ cao nào?

Mỗi Gaussian TĨNH được gán "màu" one-hot theo độ cao tâm so với mặt đất thật h = z - H_eval(x, y) (bản đồ lidar EVAL):
    ngoai   ngoài bản đồ (không tra được độ cao)
    duoi    h < -3 cm
    sat     |h| <= 3 cm
    3-10    3 cm < h <= 10 cm
    10-30   10 cm < h <= 30 cm      (vẫn trong dải 0,3 m mà loss dẹt / pháp tuyến / neo tác động)
    30-100  30 cm < h <= 1 m        (ngoài dải đó: không loss mặt đường nào chạm tới)
    >1m     h > 1 m
Render ra 7 kênh = tổng trọng số alpha-blending của từng nhóm ở mỗi pixel; chia cho độ đục tích luỹ -> tỉ lệ.
Pixel đường được chia SAI / ĐÚNG theo ED (|ED - D*| / D* > 15%) như road_flatness.py, theo dải ngang so với quỹ đạo xe.

Thêm: thống kê chính các Gaussian tĩnh theo dải ngang x nhóm độ cao (số hạt, tổng độ đục, tổng độ đục x diện tích),
để biết trên dải sát xe có "lớp mờ lơ lửng" hay không, và bên phải khác bên trái thế nào.

    python lane_weight_check.py --load-config <config.yml> --prior road_prior.npz --label r1 --out out/w_r1
Ra: groups.csv, gauss_bands.csv, summary.txt
"""
import argparse
import csv
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HB = ["ngoai", "duoi", "sat", "3-10", "10-30", "30-100", ">1m"]
EDGES = [-0.03, 0.03, 0.10, 0.30, 1.00]
BANDS = [("trai>3.4", -99.0, -3.4), ("trai0-3.4", -3.4, 0.0), ("phai0-3.4", 0.0, 3.4), ("phai3.4-7", 3.4, 7.0),
         ("phai>7", 7.0, 99.0)]


def height_bin(h, torch):
    """h [N] (NaN = ngoài bản đồ) -> chỉ số nhóm 0..6."""
    b = torch.bucketize(torch.nan_to_num(h), torch.tensor(EDGES, device=h.device, dtype=h.dtype)) + 1
    return torch.where(torch.isfinite(h), b, torch.zeros_like(b))


def render_bins(probe, cam, keep, hm, torch):
    """7 kênh: tổng trọng số theo nhóm độ cao tâm Gaussian (chỉ Gaussian tĩnh)."""
    orig, box = probe.orig, {}

    def hooked(*args, **kw):
        if args or "means" not in kw:
            return orig(*args, **kw)
        m = kw["means"]
        b = height_bin(m[:, 2] - hm(m[:, 0], m[:, 1]), torch)
        cols = torch.nn.functional.one_hot(b, len(HB)).float()
        kw2 = dict(kw, colors=cols, render_mode="RGB", opacities=kw["opacities"] * keep)
        render, alpha, _ = orig(**kw2)
        box.update(render=render[0], alpha=alpha[0, ..., 0])
        raise type(probe)._Done()

    probe._run(cam, hooked)
    return box["render"], box["alpha"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True, type=Path)
    ap.add_argument("--prior", required=True, type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--camera", nargs="+", default=["right_camera", "left_camera", "front_camera"])
    ap.add_argument("--shifts", type=float, nargs="+", default=[0, 3, -3], help="dương = hướng dịch làn của bộ eval")
    ap.add_argument("--split", choices=["all", "train", "eval"], default="eval")
    ap.add_argument("--ds", type=int, default=2)
    ap.add_argument("--dmin", type=float, default=1.0)
    ap.add_argument("--dmax", type=float, default=30.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--dstar-pose", choices=["viewmat", "c2w"], default="viewmat",
                    help="Pose tính D*: viewmat gsplat đã render (mặc định) / c2w dataset (cách đo trước 12/2026)")
    a = ap.parse_args()

    import torch
    from scipy.spatial import cKDTree
    from ground_probe import HeightMap, Probe, build_ground_map, ground_depth, pixel_rays, scan_points
    from render_depth import camera_frames, load_pipeline
    from splatad_e2 import load_road_prior

    pipeline = load_pipeline(a.load_config, None)
    model, dm = pipeline.model, pipeline.datamanager
    model.eval()
    dev = model.device
    a.out.mkdir(parents=True, exist_ok=True)
    rp = load_road_prior(a.prior, dev)

    train_scans, eval_scans = scan_points(dm.train_lidar_dataset), scan_points(dm.eval_lidar_dataset)
    traj = np.stack([s[2] for s in sorted(train_scans + eval_scans, key=lambda s: s[0])])
    cam_xy = [ds_.cameras.camera_to_worlds[:, :2, 3].numpy() for ds_ in (dm.train_dataset, dm.eval_dataset)]
    Hm, x0, y0, _ = build_ground_map(np.concatenate([s[1] for s in eval_scans]), np.concatenate([traj[:, :2]] + cam_xy),
                                     cell=0.5)
    hm = HeightMap(Hm, x0, y0, 0.5, dev)
    txy = traj[:, :2]
    tan = np.gradient(txy, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True).clip(1e-9)
    tree = cKDTree(txy)

    def lateral(gx, gy):
        p = np.stack([gx, gy], -1)
        _, i = tree.query(p)
        return ((p - txy[i]) * np.stack([tan[i, 1], -tan[i, 0]], -1)).sum(-1)

    ids = model.gauss_params["id"].detach().reshape(-1)
    keep = (ids > int(model.dynamic_actors.n_actors) - 0.5).float()
    probe = Probe(model)
    shift_sign = dm.eval_lidar_dataset.metadata.get("lane_shift_sign", 1)
    print(f"lane_shift_sign = {shift_sign}: s > 0 là dịch sang {'TRÁI' if shift_sign < 0 else 'PHẢI'}", flush=True)

    # ---- 1) thống kê chính các Gaussian tĩnh (dải ngang x nhóm độ cao), trong đoạn đường có quỹ đạo
    with torch.no_grad():
        st = keep > 0.5
        mu = model.gauss_params["means"].detach()[st]
        op = torch.sigmoid(model.gauss_params["opacities"].detach()[st]).reshape(-1)
        sc = torch.exp(model.gauss_params["scales"].detach()[st]).sort(-1).values
        area = np.pi * (sc[:, 1] * sc[:, 2]).cpu().numpy()          # diện tích elip theo 2 trục lớn (m2)
        hb = height_bin(mu[:, 2] - hm(mu[:, 0], mu[:, 1]), torch).cpu().numpy()
        mu, op = mu.cpu().numpy(), op.cpu().numpy()
    lat_g = lateral(mu[:, 0], mu[:, 1])
    _, ti = tree.query(mu[:, :2])
    inside = (ti > 0) & (ti < len(txy) - 1)                          # bỏ phần trước điểm đầu / sau điểm cuối quỹ đạo
    path_len = float(np.linalg.norm(np.diff(txy, axis=0), axis=1).sum())
    grows = []
    for bn, lo, hi in BANDS:
        mb = inside & (lat_g >= lo) & (lat_g < hi)
        for k, name in enumerate(HB):
            s = mb & (hb == k)
            grows.append({"band": bn, "hbin": name, "count": int(s.sum()), "sum_op": float(op[s].sum()),
                          "sum_op_area": float((op[s] * area[s]).sum())})
    with open(a.out / "gauss_bands.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grows[0]))
        w.writeheader()
        w.writerows(grows)

    # ---- 2) trọng số render theo nhóm độ cao, pixel đường SAI / ĐÚNG
    acc_g = {}

    def add(key, frac, rel):
        g = acc_g.setdefault(key, {"n": 0, "frac": np.zeros(len(HB)), "rel": 0.0})
        g["n"] += len(rel)
        g["frac"] += frac.sum(0)
        g["rel"] += float(rel.sum())

    for cam_name in a.camera:
        frames = [f for f in camera_frames(dm, cam_name) if a.split in ("all", f["split"])]
        if a.max_frames:
            frames = frames[:a.max_frames]
        t0 = time.time()
        print(f"\n=== [{a.label}] {cam_name}: {len(frames)} frame x dịch {a.shifts}", flush=True)
        for k, f in enumerate(frames):
            dset, i = f["_ds"], f["idx"]
            cam = deepcopy(dset.cameras[i:i + 1]).to(dev)
            vel = cam.metadata["velocities"][0] if cam.metadata and "velocities" in cam.metadata else None
            if vel is None or float(vel.norm()) < 1e-3:
                vel = torch.tensor([1.0, 0.0, 0.0], device=dev)
            right = torch.cross(vel / vel.norm(), torch.tensor([0.0, 0.0, 1.0], device=dev), dim=0)
            for s in a.shifts:
                c = deepcopy(cam)
                if s:
                    c.camera_to_worlds[..., :2, 3] += s * shift_sign * right[:2]
                with torch.no_grad():
                    G = probe.geom(c, keep, None)
                    Bw, _ = render_bins(probe, c, keep, hm, torch)
                    H, W = G["acc"].shape
                    scale = W / float(c.width.item())
                    K = torch.tensor([[float(c.fx) * scale, 0, float(c.cx) * scale],
                                      [0, float(c.fy) * scale, float(c.cy) * scale], [0, 0, 1]], device=dev)
                    c2w = probe.dstar_c2w(c, a.dstar_pose, G["vm"])
                    rays = pixel_rays(K, H, W, a.ds, dev)
                    dstar = ground_depth(hm, c2w, rays)
                    d = torch.stack([rays[..., 0], -rays[..., 1], -rays[..., 2]], -1) @ c2w[:3, :3].T
                    g = c2w[:3, 3] + torch.nan_to_num(dstar)[..., None] * d
                    sl = (slice(None, None, a.ds), slice(None, None, a.ds))
                    ed, acc, Bw = G["ed"][sl], G["acc"][sl], Bw[sl]
                    road = torch.isfinite(dstar) & (dstar >= a.dmin) & (dstar <= a.dmax)
                    road &= torch.nan_to_num(rp.road_map(g[..., 0], g[..., 1])) > 0.5
                    road &= torch.isfinite(ed) & (acc >= 0.5)
                    rm = road.cpu().numpy()
                    rel = ((ed - dstar) / dstar.clamp_min(1e-3)).cpu().numpy()[rm]
                    frac = (Bw / acc[..., None].clamp_min(1e-6)).cpu().numpy()[rm]
                    gg = g.cpu().numpy()[rm]
                    del G
                lat = lateral(gg[:, 0], gg[:, 1])
                bad = np.abs(rel) > 0.15
                part = "dau" if k < 4 else "sau"
                for bn, lo, hi in BANDS:
                    mb = (lat >= lo) & (lat < hi)
                    for cls, mc in (("SAI", bad), ("DUNG", ~bad)):
                        s_ = mb & mc
                        if s_.any():
                            add((cam_name, s, bn, part, cls), frac[s_], rel[s_])
            if k % 10 == 0 or k == len(frames) - 1:
                print(f"  {k + 1}/{len(frames)} frame, {time.time() - t0:.0f}s", flush=True)

    rows = []
    for (cam_name, s, bn, part, cls), g in sorted(acc_g.items(), key=lambda kv: str(kv[0])):
        r = {"camera": cam_name, "shift": s, "band": bn, "part": part, "cls": cls, "n": g["n"],
             "rel_mean": g["rel"] / g["n"]}
        r.update({f"w_{h}": g["frac"][j] / g["n"] for j, h in enumerate(HB)})
        rows.append(r)
    with open(a.out / "groups.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- tóm tắt
    L = [f"[{a.label}] A) Pixel đường, frame 4+: tỉ lệ trọng số render theo độ cao tâm Gaussian so với mặt đất thật (%).",
         "   SAI = |ED - D*|/D* > 15%. rel = sai số tương đối trung bình (âm = gần hơn thật). n = số pixel.",
         f"   {'camera':12s} {'dịch':>4s} {'dải':10s} {'lớp':4s} {'n':>8s} {'rel':>6s} | " + " ".join(f"{h:>6s}" for h in HB)]
    for r in rows:
        if r["part"] != "sau" or r["n"] < 200:
            continue
        L.append(f"   {r['camera']:12s} {r['shift']:+4g} {r['band']:10s} {r['cls']:4s} {r['n']:8d} {100 * r['rel_mean']:+5.1f}% | "
                 + " ".join(f"{100 * r['w_' + h]:6.1f}" for h in HB))
    L += ["", f"[{a.label}] B) Gaussian tĩnh theo dải ngang (đoạn có quỹ đạo, dài {path_len:.0f} m): "
          "tổng độ đục x diện tích (m2) trên mỗi mét đường — 'độ che phủ' của từng nhóm độ cao",
          f"   {'dải':10s} | " + " ".join(f"{h:>7s}" for h in HB) + " | số hạt 10-30 / 30-100 / >1m"]
    for bn, _, _ in BANDS:
        R = {r["hbin"]: r for r in grows if r["band"] == bn}
        L.append(f"   {bn:10s} | " + " ".join(f"{R[h]['sum_op_area'] / path_len:7.3f}" for h in HB)
                 + f" | {R['10-30']['count']} / {R['30-100']['count']} / {R['>1m']['count']}")
    txt = "\n".join(L)
    print("\n" + txt, flush=True)
    (a.out / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"Xong: {a.out}")


if __name__ == "__main__":
    main()
