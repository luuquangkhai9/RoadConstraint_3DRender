"""Bước 0 (không train lại): kiểm chứng nguyên nhân lỗi độ sâu mặt đường của camera phải khi dịch làn trái 3 m.

Giả thuyết: ở dải 0-3,4 m sát xe, Gaussian mặt đường bị kéo dài ngang đường (lúc train chỉ được nhìn dọc đường nên
không loss nào phạt). Camera dịch làn nhìn ngang vào dải này; độ sâu SplatAD (ED = sum w z_tâm / sum w) lấy độ sâu TÂM
hạt nên hạt dài cho độ sâu sai (bề mặt như bị nâng lên).

Với mỗi camera x độ dịch, render hình học Gaussian TĨNH (như road_flatness.py) và so với D* (tia cắt bản đồ độ cao
dựng từ lidar EVAL) theo 4 cách lấy độ sâu:
    ed        độ sâu SplatAD (tâm hạt)                     -> phải tái tạo đúng số cũ (r1, phải, 3 m: 85,7% / 12,6%)
    unb       độ sâu không lệch (giao tia với mặt phẳng hạt, kiểu PGSR), cùng bộ Gaussian
    ed_cap10  ED sau khi kẹp 2 trục lớn của Gaussian mặt đường (tâm cách đất <= 0,3 m) về <= 10 cm
    ed_cap05  như trên, <= 5 cm
Dự đoán nếu giả thuyết đúng: unb và ed_cap* giảm mạnh tỉ lệ sai > 15%, tập trung ở dải hành lang 0-3,4 m.
Kẹp kích thước có thể làm thủng (độ đục < 0,5): báo riêng tỉ lệ có bề mặt (cov) để không nhầm.

    python lane_depth_check.py --load-config <config.yml> --prior road_prior.npz --label r1 --out out/r1
Ra: rows.csv (camera, k, shift, variant, band, n, n_cov, n_bad, med_rel), summary.txt.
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
         ("phai>7", 7.0, 99.0), ("all", -99.0, 99.0)]


def geom_variant(probe, cam, keep, cap, hm, band, split_geom, gaussian_geometry, torch):
    """Như Probe.geom nhưng (tuỳ chọn) kẹp 2 trục lớn của Gaussian tĩnh sát đất về <= cap (m)."""
    orig, box = probe.orig, {}

    def hooked(*args, **kw):
        if args or "means" not in kw:
            return orig(*args, **kw)
        sc = kw["scales"]
        if cap:
            m = kw["means"]
            h = hm(m[:, 0], m[:, 1])
            near = torch.isfinite(h) & ((m[:, 2] - torch.nan_to_num(h)).abs() <= band) & (keep > 0.5)
            amin = sc.argmin(-1, keepdim=True)
            capped = sc.clamp(max=cap).scatter(-1, amin, sc.gather(-1, amin))
            sc = torch.where(near[:, None], capped, sc)
        vm = kw["viewmats"].reshape(-1, 4, 4)[0]
        n_c, dist, z, flat = gaussian_geometry(kw["means"], kw["quats"], sc, vm)
        cols = torch.cat([n_c, dist[:, None], z[:, None], flat[:, None], torch.zeros_like(z)[:, None]], -1)
        kw2 = dict(kw, scales=sc, colors=cols, render_mode="RGB", opacities=kw["opacities"] * keep)
        render, alpha, _ = orig(**kw2)
        box.update(render=render[0], alpha=alpha[0, ..., 0], K=kw["Ks"].reshape(-1, 3, 3)[0])
        raise type(probe)._Done()

    probe._run(cam, hooked)
    return split_geom(box["render"], box["alpha"], box["K"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True, type=Path)
    ap.add_argument("--prior", required=True, type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--camera", nargs="+", default=["right_camera", "left_camera"])
    ap.add_argument("--shifts", type=float, nargs="+", default=[0, 3, -3], help="dương = hướng dịch làn của bộ eval")
    ap.add_argument("--caps", type=float, nargs="*", default=[0.10, 0.05])
    ap.add_argument("--band", type=float, default=0.3)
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
    from ground_probe import (HeightMap, Probe, build_ground_map, gaussian_geometry, ground_depth, pixel_rays,
                              scan_points, split_geom)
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
    # độ lệch ngang so với quỹ đạo xe (dương = bên phải xe), như hướng "right" của road_flatness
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
    print(f"lane_shift_sign = {shift_sign} (dịch = s * sign * phải): s > 0 là dịch sang "
          f"{'TRÁI' if shift_sign < 0 else 'PHẢI'}", flush=True)
    variants = ["ed", "unb"] + [f"ed_cap{int(round(c * 100)):02d}" for c in a.caps]
    rows = []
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
                    outs = {"ed": None}
                    G = probe.geom(c, keep, None)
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
                    road = torch.isfinite(dstar) & (dstar >= a.dmin) & (dstar <= a.dmax)
                    road &= torch.nan_to_num(rp.road_map(g[..., 0], g[..., 1])) > 0.5
                    sl = (slice(None, None, a.ds), slice(None, None, a.ds))
                    outs["ed"] = (G["ed"][sl], G["acc"][sl])
                    outs["unb"] = (G["dunb"][sl], G["acc"][sl])
                    del G
                    for cap, vname in zip(a.caps, variants[2:]):
                        Gc = geom_variant(probe, c, keep, cap, hm, a.band, split_geom, gaussian_geometry, torch)
                        outs[vname] = (Gc["ed"][sl], Gc["acc"][sl])
                        del Gc
                    rm = road.cpu().numpy()
                    ds_ = dstar.cpu().numpy()[rm]
                    gg = g.cpu().numpy()[rm]
                    lat = lateral(gg[:, 0], gg[:, 1])
                    for vname in variants:
                        dep, acc = outs[vname]
                        dep, acc = dep.cpu().numpy()[rm], acc.cpu().numpy()[rm]
                        cov = np.isfinite(dep) & (acc >= 0.5)
                        rel = np.where(cov, (np.nan_to_num(dep) - ds_) / np.maximum(ds_, 1e-3), np.nan)
                        bad = ~cov | (np.abs(np.nan_to_num(rel)) > 0.15)
                        for bname, lo, hi in BANDS:
                            mb = (lat >= lo) & (lat < hi)
                            if not mb.any():
                                continue
                            rc = rel[mb & cov]
                            rows.append({"camera": cam_name, "k": k, "shift": s, "variant": vname, "band": bname,
                                         "n": int(mb.sum()), "n_cov": int((mb & cov).sum()),
                                         "n_bad": int((mb & bad).sum()),
                                         "med_rel": float(np.median(rc)) if len(rc) else float("nan")})
            if k % 10 == 0 or k == len(frames) - 1:
                print(f"  {k + 1}/{len(frames)} frame, {time.time() - t0:.0f}s", flush=True)

    with open(a.out / "rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"[{a.label}] sai > 15% (pixel không có bề mặt tính là sai); cov = tỉ lệ pixel có bề mặt; "
             f"med = sai số tương đối có dấu trung vị (âm = gần hơn thật); D* theo pose {a.dstar_pose}"]
    for cam_name in a.camera:
        for s in a.shifts:
            for vname in variants:
                def agg(sel):
                    R = [r for r in rows if r["camera"] == cam_name and r["shift"] == s and r["variant"] == vname
                         and sel(r)]
                    n = sum(r["n"] for r in R)
                    return (100 * sum(r["n_bad"] for r in R) / n, 100 * sum(r["n_cov"] for r in R) / n) if n else \
                        (float("nan"), float("nan"))
                b03, _ = agg(lambda r: r["band"] == "all" and r["k"] < 4)
                b4, c4 = agg(lambda r: r["band"] == "all" and r["k"] >= 4)
                bands = "  ".join(f"{bn} {agg(lambda r, bn=bn: r['band'] == bn and r['k'] >= 4)[0]:5.1f}"
                                  for bn, _, _ in BANDS[:-1])
                lines.append(f"{cam_name:12s} dịch {s:+g} {vname:9s} | frame 0-3: {b03:5.1f}% | frame 4+: {b4:5.1f}% "
                             f"(cov {c4:5.1f}%) | theo dải (frame 4+): {bands}")
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    (a.out / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"Xong: {a.out}")


if __name__ == "__main__":
    main()
