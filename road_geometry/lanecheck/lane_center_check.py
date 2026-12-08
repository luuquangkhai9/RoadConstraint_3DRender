"""Tâm Gaussian "trung bình" mà mỗi pixel đường đang dùng nằm ở đâu so với điểm tia chạm đất? (không train lại)

ED = sum w z_tâm / sum w là hàm TUYẾN TÍNH của vị trí tâm, nên ED = độ sâu của điểm P = sum w X_tâm / sum w
(tâm trung bình theo trọng số render). Render thêm các kênh sum w X, sum w Y, sum w Z (chỉ Gaussian tĩnh) -> có P ở mỗi
pixel. So P với g = điểm tia camera cắt mặt đất thật (bản đồ lidar EVAL), tách sai số độ sâu (ED - D*) / D* thành:
    ngang   phần do P lệch theo phương NẰM NGANG (f_xy . (P - g)_xy / D*)
    doc     phần do P lệch theo phương THẲNG ĐỨNG (f_z (P_z - g_z) / D*)        (ngang + doc = sai số tổng)
với f = trục nhìn của camera (world). Kèm số đo hình học dễ hiểu:
    toi_cam   P lệch về PHÍA CAMERA bao nhiêu mét theo phương ngang (dương = gần camera hơn điểm chạm đất)
    dz_cm     P cao hơn điểm chạm đất bao nhiêu cm;  h_cm = độ cao TB của chính các tâm so với mặt đất ngay dưới chúng
    smax_cm   trục lớn nhất trung bình (theo trọng số) của các Gaussian góp vào pixel
    chk       |độ sâu của P - ED| / ED (phải ~0: kiểm tra phép tách đúng)
Nhóm pixel: camera x dịch x dải ngang x (4 frame đầu / sau) x SAI|ĐÚNG (|ED - D*| / D* > 15%). In TRUNG VỊ.

    python lane_center_check.py --load-config <config.yml> --prior road_prior.npz --label r1 --out out/c_r1
Ra: groups.csv, summary.txt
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

BANDS = [("trai>3.4", -99.0, -3.4), ("trai0-3.4", -3.4, 0.0), ("phai0-3.4", 0.0, 3.4), ("phai3.4-7", 3.4, 7.0),
         ("phai>7", 7.0, 99.0)]
KEYS = ["rel", "ngang", "doc", "toi_cam", "dz_cm", "h_cm", "smax_cm", "chk"]


def render_centers(probe, cam, keep, hm, torch):
    """7 kênh: sum w [X, Y, Z, h, s_max, s_mid, 1] (Gaussian tĩnh), X/Y/Z = tâm trong toạ độ world.
    Trả thêm viewmat (world -> camera OpenCV) mà gsplat thật sự dùng (có thể khác c2w nếu model chỉnh pose camera)."""
    orig, box = probe.orig, {}

    def hooked(*args, **kw):
        if args or "means" not in kw:
            return orig(*args, **kw)
        m = kw["means"]
        h = torch.nan_to_num(m[:, 2] - hm(m[:, 0], m[:, 1]))
        s = kw["scales"].sort(-1).values
        cols = torch.cat([m, h[:, None], s[:, 2:3], s[:, 1:2], torch.ones_like(h)[:, None]], -1).float()
        kw2 = dict(kw, colors=cols, render_mode="RGB", opacities=kw["opacities"] * keep)
        render, alpha, _ = orig(**kw2)
        box.update(render=render[0], alpha=alpha[0, ..., 0], vm=kw["viewmats"].reshape(-1, 4, 4)[0])
        raise type(probe)._Done()

    probe._run(cam, hooked)
    return box["render"], box["alpha"], box["vm"]


def decompose(P, g, f, dstar):
    """P, g [n,3] (world), f [3] trục nhìn (đơn vị), dstar [n] -> dict các mảng (xem docstring)."""
    D = P - g
    fxy = f.copy()
    fxy[2] = 0.0
    ngang = (D @ fxy) / dstar
    doc = D[:, 2] * f[2] / dstar
    hdir = fxy / max(np.linalg.norm(fxy), 1e-9)
    return {"ngang": ngang, "doc": doc, "toi_cam": -(D @ hdir), "dz_cm": 100 * D[:, 2]}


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
    ap.add_argument("--px-per-group", type=int, default=3000, help="số pixel giữ lại mỗi frame x nhóm để lấy trung vị")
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
    rng = np.random.default_rng(0)
    pools = {}

    for cam_name in a.camera:
        frames = [f for f in camera_frames(dm, cam_name) if a.split in ("all", f["split"])]
        if a.max_frames:
            frames = frames[:a.max_frames]
        t0 = time.time()
        print(f"\n=== [{a.label}] {cam_name}: {len(frames)} frame x dịch {a.shifts}", flush=True)
        for k, fr in enumerate(frames):
            dset, i = fr["_ds"], fr["idx"]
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
                    Cw, alpha, vm = render_centers(probe, c, keep, hm, torch)
                    H, W = G["acc"].shape
                    scale = W / float(c.width.item())
                    K = torch.tensor([[float(c.fx) * scale, 0, float(c.cx) * scale],
                                      [0, float(c.fy) * scale, float(c.cy) * scale], [0, 0, 1]], device=dev)
                    c2w = probe.dstar_c2w(c, a.dstar_pose, G["vm"])
                    rays = pixel_rays(K, H, W, a.ds, dev)
                    dstar = ground_depth(hm, c2w, rays)
                    d = torch.stack([rays[..., 0], -rays[..., 1], -rays[..., 2]], -1) @ c2w[:3, :3].T
                    o = c2w[:3, 3]
                    g = o + torch.nan_to_num(dstar)[..., None] * d
                    sl = (slice(None, None, a.ds), slice(None, None, a.ds))
                    ed, acc, Cw = G["ed"][sl], G["acc"][sl], Cw[sl]
                    road = torch.isfinite(dstar) & (dstar >= a.dmin) & (dstar <= a.dmax)
                    road &= torch.nan_to_num(rp.road_map(g[..., 0], g[..., 1])) > 0.5
                    road &= torch.isfinite(ed) & (acc >= 0.5)
                    rm = road.cpu().numpy()
                    C = (Cw / Cw[..., 6:7].clamp_min(1e-6)).cpu().numpy()[rm]      # chia cho sum w (kênh hằng 1)
                    ds_ = dstar.cpu().numpy()[rm]
                    ed_ = ed.cpu().numpy()[rm]
                    gg = g.cpu().numpy()[rm]
                    # trục nhìn + tâm camera theo viewmat gsplat dùng (khớp đúng ED); c2w chỉ dùng cho tia / D*
                    Rv, tv = vm[:3, :3].double().cpu().numpy(), vm[:3, 3].double().cpu().numpy()
                    f = Rv[2].copy()
                    o_ = -Rv.T @ tv
                    pose_gap = float(np.linalg.norm(o_ - c.camera_to_worlds[0, :3, 3].double().cpu().numpy()))
                    del G
                P = C[:, :3].astype(np.float64)
                v = decompose(P, gg.astype(np.float64), f, ds_.astype(np.float64))
                v["rel"] = (ed_ - ds_) / ds_
                v["h_cm"] = 100 * C[:, 3]
                v["smax_cm"] = 100 * C[:, 4]
                v["chk"] = np.abs((P - o_) @ f - ed_) / ed_
                if k == 0:
                    print(f"  [{cam_name} dịch {s:+g}] lệch tâm camera viewmat vs c2w: {100 * pose_gap:.1f} cm, "
                          f"chk trung vị {100 * np.median(v['chk']):.3f}%", flush=True)
                lat = lateral(gg[:, 0], gg[:, 1])
                bad = np.abs(v["rel"]) > 0.15
                part = "dau" if k < 4 else "sau"
                for bn, lo, hi in BANDS:
                    mb = (lat >= lo) & (lat < hi)
                    for cls, mc in (("SAI", bad), ("DUNG", ~bad)):
                        idx = np.where(mb & mc)[0]
                        if not len(idx):
                            continue
                        if len(idx) > a.px_per_group:
                            idx = rng.choice(idx, a.px_per_group, replace=False)
                        p_ = pools.setdefault((cam_name, s, bn, part, cls), {kk: [] for kk in KEYS} | {"n": 0})
                        p_["n"] += int((mb & mc).sum())
                        for kk in KEYS:
                            p_[kk].append(v[kk][idx].astype(np.float32))
            if k % 10 == 0 or k == len(frames) - 1:
                print(f"  {k + 1}/{len(frames)} frame, {time.time() - t0:.0f}s", flush=True)

    rows = []
    for key, p_ in sorted(pools.items(), key=lambda kv: str(kv[0])):
        r = dict(zip(["camera", "shift", "band", "part", "cls"], key))
        r["n"] = p_["n"]
        for kk in KEYS:
            x = np.concatenate(p_[kk])
            r[kk + "_p50"] = float(np.median(x))
            if kk in ("toi_cam", "dz_cm", "smax_cm"):
                r[kk + "_p10"], r[kk + "_p90"] = float(np.percentile(x, 10)), float(np.percentile(x, 90))
        rows.append(r)
    with open(a.out / "groups.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({kk for r in rows for kk in r}, key=lambda s: (s not in
                                                  ("camera", "shift", "band", "part", "cls", "n"), s)))
        w.writeheader()
        w.writerows(rows)

    L = [f"[{a.label}] Tâm Gaussian trung bình P (theo trọng số render) so với điểm tia chạm đất g. TRUNG VỊ theo nhóm pixel.",
         "   rel = sai số độ sâu = ngang + doc (%, âm = gần hơn thật). toi_cam = P lệch về phía camera theo phương ngang (m).",
         "   dz = P cao hơn g (cm). h = tâm cao hơn mặt đất ngay dưới nó (cm). smax = trục lớn nhất TB (cm). chk = kiểm tra (~0).",
         f"   {'camera':12s} {'dịch':>4s} {'dải':10s} {'phần':4s} {'lớp':4s} {'n':>8s} | {'rel':>6s} {'ngang':>6s} {'doc':>6s} | "
         f"{'toi_cam':>7s} {'dz':>6s} {'h':>6s} {'smax':>6s} {'chk':>6s}"]
    for r in rows:
        if r["n"] < 200:
            continue
        L.append(f"   {r['camera']:12s} {r['shift']:+4g} {r['band']:10s} {r['part']:4s} {r['cls']:4s} {r['n']:8d} | "
                 f"{100 * r['rel_p50']:+5.1f}% {100 * r['ngang_p50']:+5.1f}% {100 * r['doc_p50']:+5.1f}% | "
                 f"{r['toi_cam_p50']:+6.2f}m {r['dz_cm_p50']:+5.1f} {r['h_cm_p50']:+5.1f} {r['smax_cm_p50']:6.1f} "
                 f"{100 * r['chk_p50']:5.2f}%")
    txt = "\n".join(L)
    print("\n" + txt, flush=True)
    (a.out / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"Xong: {a.out}")


if __name__ == "__main__":
    main()
