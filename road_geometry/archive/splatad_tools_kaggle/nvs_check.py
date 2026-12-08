"""Phép đo bổ sung KHÔNG cần train (vòng cuối, docs/03): chạy trên frame EVAL của model đã train.

  A. Độ sâu render (ED) so với ĐIỂM LIDAR THẬT, không qua bản đồ độ cao (giả thuyết H7 của docs/02):
       - pandar64: lần quét EVAL cùng thời điểm (model không thấy khi train);
       - pandargt: lidar PandarGT hướng trước (không bao giờ dùng khi train).
     Chia lớp điểm: road (ô đường, cách mặt đất ≤ 0,15 m) | off (mặt đất ngoài đường) | above (cao hơn mặt đất > 0,3 m).
  B. PSNR vùng đường / ngoài đường (mask SegFormer trên ảnh thật); LPIPS, SSIM "đóng góp": vùng đó lấy từ ảnh render,
     phần còn lại lấy ảnh thật -> cho biết phần mất mát nằm ở đâu.
  C. Trọng số (độ đục x truyền qua) của tia đường rơi SAU mặt đường: tâm Gaussian xa hơn 1,15 D*  (và TRƯỚC: < 0,85 D*).
  D. Dịch làn 0-3 m, chỉ Gaussian tĩnh: PSNR vùng đường so với ẢNH THẬT warp theo mặt đường (D* từ lidar EVAL).
     `floor` = warp ảnh thật frame eval kế tiếp sang frame này rồi so với ảnh thật (trần của phép đo).
     psnr_lp = sau khi trung bình khối 8 px (ít nhạy với lệch dưới pixel của warp). Warp có rolling shutter (rs_warp.py), chỉ
     lấy điểm mà ảnh thật đủ nét (mật độ pixel ≥ 0,5 lần camera dịch). Thêm: psnr_mark (chỉ vạch kẻ đường: sáng hơn nền quanh
     nó), tex (sai lệch |∂x|, |∂y| khối 16 px, %: vệt kéo, kim, mờ), dlpips (LPIPS của ảnh ghép: pixel đo được lấy từ render,
     phần còn lại đen ở cả hai ảnh).
  E. Rolling shutter: ED − z dọc tia của hàng (chỉ pixel lệch < 15%) so với v_z · t(hàng), camera trước/sau. Hệ số 1 = mặt đường
     nằm đúng chỗ (ED là z ở tư thế giữa ảnh nên lệch đúng bằng đó); 0 = mặt đường bị kéo theo D* không có rolling shutter.

1) render (môi trường neurad-studio, GPU):
    python nvs_check.py render --load-config <config.yml> --label r2 --prior <logs/e3/road_prior.npz> --masks <masks.npz> --out <diag/r2/nvs>
2) table (numpy):
    python nvs_check.py table --run base=<diag/base> --run r2=<diag/r2> --out <compare/nvs_check.md>

Giới hạn: điểm lidar trên vật chuyển động không bị loại (lệch thời gian camera-lidar tới ~50 ms), như nhau cho mọi model. Run có
--e4-rgb học từ cùng kiểu warp (trên ảnh TRAIN), nên phép đo D không hoàn toàn độc lập với nó: luôn xem kèm FID dịch làn.
"""
import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BINS = {"1-10m": (1.0, 10.0), "10-30m": (10.0, 30.0), "30-60m": (30.0, 60.0)}
CLASSES = ("road", "off", "above")
CAMS = ["front_camera", "front_left_camera", "front_right_camera", "back_camera", "left_camera", "right_camera"]
VERSION = 2            # đổi phép đo -> tăng, để paper_run.py biết kết quả cũ cần đo lại
GT_CAMS = ("front_camera", "front_left_camera", "front_right_camera")


# ---------------------------------------------------------------------------
# Phần lõi (kiểm thử được không cần GPU / nerfstudio)
def visible(u, v, d, win=16, tol=1.1, pad=0.3):
    """Bỏ điểm lidar bị che từ góc camera (lidar đặt cao hơn camera): xa hơn tol x điểm gần nhất trong ô win px + 2 ô bên."""
    from scipy.ndimage import minimum_filter
    u, v, d = np.asarray(u, np.int64), np.asarray(v, np.int64), np.asarray(d, np.float64)
    if not len(d):
        return np.zeros(0, bool)
    gu, gv = u // win, v // win
    grid = np.full((gv.max() + 1, gu.max() + 1), np.inf)
    np.minimum.at(grid, (gv, gu), d)
    near = minimum_filter(grid, size=(1, 3), mode="nearest")     # chỉ lân cận ngang: mặt đất đổi độ sâu nhanh theo chiều dọc
    return d <= tol * near[gv, gu] + pad


def lidar_stats(E):
    """E: list (class id, d lidar, ED) -> {class: {bin: n, medrel, bad15, bias}} (bias = trung vị (ED - d) / d)."""
    out = {}
    c, d, ed = (np.concatenate([e[k] for e in E]) if E else np.zeros(0) for k in range(3))
    for ci, name in enumerate(CLASSES):
        out[name] = {}
        for b, (lo, hi) in BINS.items():
            m = (c == ci) & (d >= lo) & (d < hi)
            n = int(m.sum())
            if not n:
                out[name][b] = {"n": 0}
                continue
            rel = np.where(np.isfinite(ed[m]), (ed[m] - d[m]) / d[m], np.inf)     # không có bề mặt = sai
            out[name][b] = {"n": n, "medrel": float(np.median(np.abs(rel))), "bad15": float((np.abs(rel) > 0.15).mean()),
                            "bias": float(np.median(rel))}
    return out


def psnr_mse(mse):
    return float(-10 * np.log10(max(float(mse), 1e-10)))


def project_t(p, c2w, K):
    """Điểm world [..., 3] (torch) -> (u, v, z); u, v toạ độ liên tục (tâm pixel j ở j + 0,5)."""
    import torch
    pc = (p - c2w[:3, 3]) @ c2w[:3, :3]
    x, y, z = pc[..., 0], -pc[..., 1], -pc[..., 2]
    zs = torch.where(z.abs() < 1e-6, torch.full_like(z, 1e-6), z)
    return K[0, 0] * x / zs + K[0, 2], K[1, 1] * y / zs + K[1, 2], z


def warp_sample(img, mask, u, v, z):
    """Màu song tuyến của img [H, W, 3] tại (u, v); hợp lệ khi trước camera, trong ảnh, mọi mẫu lân cận thuộc mask."""
    import torch
    H, W = mask.shape
    g = torch.stack([2 * u / W - 1, 2 * v / H - 1], -1)[None]
    x = torch.cat([img.permute(2, 0, 1), mask[None].float()], 0)[None]
    s = torch.nn.functional.grid_sample(x, g, mode="bilinear", align_corners=False, padding_mode="zeros")[0]
    ok = (z > 0.3) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & (s[3] > 0.999)
    return s[:3].permute(1, 2, 0), ok


def warp_psnr(pred, ref, ok, k=4, min_px=2000):
    """(PSNR, PSNR sau trung bình khối k, số pixel) trên pixel ok; None nếu quá ít pixel."""
    import torch
    n = int(ok.sum())
    if n < min_px:
        return None
    diff = (pred - ref) * ok[..., None]
    m = psnr_mse((diff ** 2).sum() / (3 * n))
    w = torch.nn.functional.avg_pool2d(ok[None, None].float(), k)[0, 0]
    full = w > 0.75
    if not bool(full.any()):
        return m, None, n
    dl = torch.nn.functional.avg_pool2d(diff.permute(2, 0, 1)[None], k)[0] / w.clamp_min(1e-6)
    return m, psnr_mse((dl[:, full] ** 2).mean()), n


def mark_mask(ref, ok, k=65, thr=0.08):
    """Pixel vạch kẻ: sáng hơn nền quanh nó (trung bình cửa sổ k px trên pixel ok) ít nhất thr."""
    import torch.nn.functional as F
    g, o = ref.mean(-1), ok.float()
    num = F.avg_pool2d((g * o)[None, None], k, 1, k // 2)[0, 0]
    den = F.avg_pool2d(o[None, None], k, 1, k // 2)[0, 0]
    return ok & (g - num / den.clamp_min(1e-3) > thr)


def shift_extra(pred, ref, ok, lpips=None, min_mark=200):
    """Chỉ số phụ khi dịch làn: {psnr_mark, tex, dlpips} (thiếu khoá nào = không đo được)."""
    import torch
    from rs_warp import block_gradients
    out = {}
    m = mark_mask(ref, ok)
    if int(m.sum()) >= min_mark:
        out["psnr_mark"] = psnr_mse(((pred - ref) ** 2).mean(-1)[m].mean())
    a, f = block_gradients(pred.permute(2, 0, 1), ok, 16)
    b, _ = block_gradients(ref.permute(2, 0, 1), ok, 16)
    if bool(f.any()):
        out["tex"] = float((a - b).abs()[:, f].mean() / b[:, f].mean().clamp_min(1e-4))
    if lpips is not None:
        o = ok[..., None].float()
        with torch.no_grad():
            out["dlpips"] = float(lpips((ref * o).permute(2, 0, 1)[None], (pred * o).permute(2, 0, 1)[None])) / max(
                float(ok.float().mean()), 1e-3)
    return out


def curve_weights(Wp, acc, dstar):
    """Wp [N, K] độ đục tích luỹ tới các mốc OPACITY_Z, acc [N], D* [N] -> (phần sau 1,15 D*, phần trước 0,85 D*)."""
    from render_depth import curve_at
    w = curve_at(Wp, np.stack([0.85 * dstar, 1.15 * dstar], 1))
    a = np.maximum(acc, 1e-4)
    return np.clip((acc - w[:, 1]) / a, 0, 1), np.clip(w[:, 0] / a, 0, 1)


# ---------------------------------------------------------------------------
def load_pandargt(image_file, T, ref=None):
    """(điểm PandarGT của cùng frame trong toạ độ model, None) hoặc (None, lý do). ref: điểm Pandar64 để kiểm tra T."""
    import pandas as pd
    p = Path(image_file)
    pkl = p.parents[2] / "lidar" / f"{p.stem}.pkl.gz"
    if not pkl.exists():
        return None, f"thiếu {pkl}"
    a = np.asarray(pd.read_pickle(pkl).values, np.float64)

    def to_m(x):
        return x[:, :3] @ T[:3, :3].T + T[:3, 3]
    if ref is not None:
        from scipy.spatial import cKDTree
        q = to_m(a[a[:, -1] == 0])
        q = q[np.random.default_rng(0).choice(len(q), min(3000, len(q)), replace=False)]
        d, _ = cKDTree(ref).query(q)
        if np.median(d) > 0.05:
            return None, f"phép biến đổi toạ độ sai (Pandar64 lệch trung vị {np.median(d):.2f} m)"
    g = a[a[:, -1] == 1]
    return (to_m(g).astype(np.float32), None) if len(g) else (None, "không có điểm PandarGT")


def cmd_render(a):
    import torch
    from e3_visuals import align_mask
    from ground_probe import HeightMap, Probe, build_ground_map, ground_depth, pixel_rays, scan_points
    from render_depth import OpacityProbe, camera_frames, load_pipeline, project_lidar
    from rs_warp import RSCam, grid_uv, ground_hit
    from splatad_e2 import load_road_prior

    pipeline = load_pipeline(a.load_config, a.data_root)
    model, dm = pipeline.model, pipeline.datamanager
    model.eval()
    dev = model.device
    a.out.mkdir(parents=True, exist_ok=True)
    rp = load_road_prior(a.prior, dev)
    zm = np.load(a.masks)
    masks = {k: zm[k] for k in zm.files}

    train_scans, eval_scans = scan_points(dm.train_lidar_dataset), scan_points(dm.eval_lidar_dataset)
    traj = np.stack([s[2] for s in sorted(train_scans + eval_scans, key=lambda s: s[0])])
    cam_xy = [ds_.cameras.camera_to_worlds[:, :2, 3].numpy() for ds_ in (dm.train_dataset, dm.eval_dataset)]
    Hm, x0, y0, _ = build_ground_map(np.concatenate([s[1] for s in eval_scans]), np.concatenate([traj[:, :2]] + cam_xy),
                                     cell=0.5)
    hm = HeightMap(Hm, x0, y0, 0.5, dev)
    scan_t = np.array([s[0] for s in eval_scans])
    T = np.asarray(dm.eval_dataset._dataparser_outputs.dataparser_transform, np.float64)
    ids = model.gauss_params["id"].detach().reshape(-1)
    keep = (ids > int(model.dynamic_actors.n_actors) - 0.5).float()
    probe, oprobe = Probe(model), OpacityProbe(model)
    shift_sign = dm.eval_lidar_dataset.metadata.get("lane_shift_sign", 1)

    def classify(P):
        with torch.no_grad():
            t = torch.as_tensor(P, dtype=torch.float32, device=dev)
            dz = (t[:, 2] - hm(t[:, 0], t[:, 1])).cpu().numpy()
            road = (torch.nan_to_num(rp.road_map(t[:, 0], t[:, 1])) > 0.5).cpu().numpy()
        c = np.full(len(P), -1, np.int8)
        c[np.abs(dz) <= 0.15] = 1
        c[(np.abs(dz) <= 0.15) & road] = 0
        c[dz > 0.3] = 2
        return c

    def chw(x):
        return x.permute(2, 0, 1)[None]

    vopt = getattr(model, "camera_velocity_optimizer", None)
    adj = None
    if vopt is not None and getattr(vopt.config, "enabled", False) and hasattr(vopt, "time_to_center_pixel_adjustment"):
        adj = vopt.time_to_center_pixel_adjustment.detach().reshape(-1).cpu()

    def rs_cam(c, scale):
        k_ = (c.metadata or {}).get("sensor_idxs")
        return RSCam.from_cameras(c, dev, scale, 0.0 if adj is None or k_ is None else float(adj[int(k_.reshape(-1)[0])]))

    res = {"version": VERSION, "label": a.label, "n_gaussians": int(len(ids)), "cameras": {}, "shifts": a.shifts, "notes": []}
    pool = {k: [] for k in ("pandar64", "pandargt", "img", "w", "rs")}
    sh = {s: [] for s in a.shifts}
    floor = []
    gt_ok, gt_checked = True, False
    for cam_name in a.camera:
        frames = [f for f in camera_frames(dm, cam_name) if f["split"] == "eval"]
        if a.max_frames:
            frames = frames[:a.max_frames]
        if not frames:
            print(f"BỎ QUA {cam_name}: không có frame")
            continue
        C = {k: [] for k in pool}
        sc = {s: [] for s in a.shifts}
        fl, t0 = [], time.time()
        print(f"\n=== [{a.label}] {cam_name}: {len(frames)} frame eval", flush=True)

        def load_gt(f, H, W):
            g = np.ascontiguousarray(f["_ds"].get_numpy_image(f["idx"])[:H, :W, :3])
            mm = masks.get(f"{cam_name}__{Path(f['file']).stem}")
            mk_ = align_mask(mm, H, W, H, W) if mm is not None else np.zeros((H, W), bool)
            return (torch.as_tensor(g, device=dev).float() / 255,
                    torch.as_tensor(np.ascontiguousarray(mk_), device=dev))

        for k, f in enumerate(frames):
            cam = deepcopy(f["_ds"].cameras[f["idx"]:f["idx"] + 1]).to(dev)
            with torch.no_grad():
                o = model.get_outputs_for_camera(deepcopy(cam))
            rgb, dep, acc = o["rgb"].clamp(0, 1), o["depth"][..., 0], o["accumulation"][..., 0]
            H, W = rgb.shape[:2]
            scale = W / float(cam.width.item())
            K = torch.tensor([[float(cam.fx) * scale, 0, float(cam.cx) * scale],
                              [0, float(cam.fy) * scale, float(cam.cy) * scale], [0, 0, 1]], device=dev)
            c2w = cam.camera_to_worlds[0].float()
            gt, mk = load_gt(f, H, W)

            # A. điểm lidar thật
            edn = torch.where(acc > 1e-3, dep, torch.full_like(dep, float("nan"))).float().cpu().numpy()
            j = int(np.argmin(np.abs(scan_t - f["time"])))
            sets = []
            if abs(scan_t[j] - f["time"]) <= 0.06:
                sets.append(("pandar64", eval_scans[j][1]))
            if cam_name in GT_CAMS and gt_ok:
                P, err = load_pandargt(f["file"], T, eval_scans[j][1] if (sets and not gt_checked) else None)
                gt_checked = gt_checked or bool(sets)
                if P is None:
                    gt_ok = False
                    res["notes"].append("PandarGT bỏ qua: " + err)
                    print("  CẢNH BÁO PandarGT:", err, flush=True)
                else:
                    sets.append(("pandargt", P))
            for name, P in sets:
                lu, lv, ld, li = project_lidar(P, c2w.cpu().numpy().astype(np.float64), K.cpu().numpy(), W, H)
                m = ld < 60
                lu, lv, ld, li = lu[m], lv[m], ld[m], li[m]
                m = visible(lu, lv, ld)
                lu, lv, ld, li = lu[m], lv[m], ld[m], li[m]
                c = classify(P[li])
                q = c >= 0
                C[name].append((c[q], ld[q], edn[lv[q].astype(int), lu[q].astype(int)]))

            # B. ảnh theo vùng
            with torch.no_grad():
                se = ((rgb - gt) ** 2).mean(-1)
                row = {"psnr": psnr_mse(se.mean()), "lpips": float(model.lpips(chw(gt), chw(rgb))),
                       "ssim": float(model.ssim(chw(gt), chw(rgb)))}
                for name, m in (("road", mk), ("rest", ~mk)):
                    if int(m.sum()) < 2000:
                        continue
                    row[f"psnr_{name}"] = psnr_mse(se[m].mean())
                    comp = torch.where(m[..., None], rgb, gt)
                    row[f"dlpips_{name}"] = float(model.lpips(chw(gt), chw(comp)))
                    row[f"dssim_{name}"] = 1 - float(model.ssim(chw(gt), chw(comp)))
                for met in (model.lpips, model.ssim):       # torchmetrics tích luỹ trạng thái qua các lần gọi
                    if hasattr(met, "reset"):
                        met.reset()
            C["img"].append(row)

            # C. trọng số rơi sau / trước mặt đường
            ds = a.ds
            rays = pixel_rays(K, H, W, ds, dev)
            with torch.no_grad():
                dstar = ground_depth(hm, c2w, rays)
                sel = mk[::ds, ::ds] & torch.isfinite(dstar) & (dstar >= 1) & (dstar <= 30)
                idx = torch.nonzero(sel)
                if len(idx) >= 500:
                    idx = idx[torch.randperm(len(idx), device=dev)[:20000]]
                    Wc = oprobe(model, cam)
                    Wp = Wc[idx[:, 0] * ds, idx[:, 1] * ds].float().cpu().numpy()
                    ac = acc[idx[:, 0] * ds, idx[:, 1] * ds].float().cpu().numpy()
                    dd = dstar[idx[:, 0], idx[:, 1]].cpu().numpy()
                    del Wc
                    C["w"].append((dd, *curve_weights(Wp, ac, dd)))

            # D. dịch làn so với ảnh thật warp theo mặt đường (có rolling shutter)
            rsrc = rs_cam(cam, scale)
            uu, vv = grid_uv(H, W, ds, dev)
            vel = cam.metadata["velocities"][0] if cam.metadata and "velocities" in cam.metadata else None
            if vel is None or float(vel.norm()) < 1e-3:
                vel = torch.tensor([1.0, 0.0, 0.0], device=dev)
            right = torch.cross(vel / vel.norm(), torch.tensor([0.0, 0.0, 1.0], device=dev), dim=0)
            gtd, mkd = gt[::ds, ::ds], mk[::ds, ::ds]
            for s in a.shifts:
                c = deepcopy(cam)
                if s:
                    c.camera_to_worlds[..., :2, 3] += s * shift_sign * right[:2]
                with torch.no_grad():
                    rv = rs_cam(c, scale)
                    pr = probe.forward(c, keep)["rgb"].clamp(0, 1)[::ds, ::ds]
                    z_row, zc, g = ground_hit(hm, rv, uu, vv, ground_depth)
                    ok = torch.isfinite(z_row) & (z_row >= 1) & (z_row <= 30)
                    ok &= torch.nan_to_num(rp.road_map(g[..., 0], g[..., 1])) > 0.5
                    su, sv, sz, _ = rsrc.project(g)
                    ok &= rsrc.density(g, sz) >= 0.5 * rv.density(g, torch.nan_to_num(z_row, nan=1.0))
                    ref, vis = warp_sample(gt, mk, su, sv, sz)
                    r = warp_psnr(pr, ref, ok & vis)
                    if r is not None:
                        sc[s].append((*r, shift_extra(pr, ref, ok & vis, model.lpips)))
                    if s == 0:
                        # E. rolling shutter: chỉ camera trước/sau (vận tốc dọc trục nhìn)
                        if abs(rv.v_fwd) > 0.8 * float(rv.v_w.norm()) > 0.8:
                            x = rv.roll(vv) * rv.v_fwd
                            y = dep[::ds, ::ds] - z_row
                            m = ok & mkd & (y.abs() < 0.15 * z_row) & (x.abs() > 0.05)
                            if int(m.sum()) > 500:
                                idx = torch.nonzero(m.reshape(-1)).reshape(-1)
                                idx = idx[torch.randperm(len(idx), device=dev)[:5000]]
                                C["rs"].append((x.reshape(-1)[idx].cpu().numpy(), y.reshape(-1)[idx].cpu().numpy()))
                        if k + 1 < len(frames):
                            f2 = frames[k + 1]
                            gt2, mk2 = load_gt(f2, H, W)
                            r2 = rs_cam(f2["_ds"].cameras[f2["idx"]:f2["idx"] + 1].to(dev), scale)
                            su2, sv2, sz2, _ = r2.project(g)
                            ref2, vis2 = warp_sample(gt2, mk2, su2, sv2, sz2)
                            # đo như khi dịch làn: điểm mà ảnh kế tiếp đủ nét so với ảnh này
                            okf = ok & vis2 & mkd & (r2.density(g, sz2) >= 0.5 * rv.density(g, torch.nan_to_num(z_row, nan=1.0)))
                            r = warp_psnr(ref2, gtd, okf)
                            if r is not None:
                                fl.append((*r, shift_extra(ref2, gtd, okf, model.lpips)))
                    if hasattr(model.lpips, "reset"):
                        model.lpips.reset()
            del o
            if k % 10 == 0 or k == len(frames) - 1:
                print(f"  {k + 1}/{len(frames)} frame, {time.time() - t0:.0f}s", flush=True)
        for key in pool:
            pool[key] += C[key]
        for s in a.shifts:
            sh[s] += sc[s]
        floor += fl
        res["cameras"][cam_name] = finish(C, sc, fl)
    res["all"] = finish(pool, sh, floor)
    (a.out / "nvs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["all"], indent=1))
    print(f"Xong: {a.out / 'nvs.json'}")


def finish(C, sc, fl):
    """Gộp số liệu thô của các frame -> dict chỉ số."""
    out = {"lidar": {n: lidar_stats(C[n]) for n in ("pandar64", "pandargt")}}
    keys = sorted({k for r in C["img"] for k in r})
    out["img"] = {k: float(np.mean([r[k] for r in C["img"] if k in r])) for k in keys}
    out["weight"] = {}
    if C["w"]:
        dd, bh, fr = (np.concatenate([w[k] for w in C["w"]]) for k in range(3))
        for b, (lo, hi) in (("1-10m", (1, 10)), ("10-30m", (10, 31)), ("1-30m", (1, 31))):
            m = (dd >= lo) & (dd < hi)
            if m.any():
                out["weight"][b] = {"behind": float(bh[m].mean()), "front": float(fr[m].mean()), "n": int(m.sum())}

    def avg(L):
        if not L:
            return {"frames": 0}
        lp = [x[1] for x in L if x[1] is not None]
        r = {"frames": len(L), "psnr": float(np.mean([x[0] for x in L])),
             "psnr_lp": float(np.mean(lp)) if lp else None, "px": float(np.mean([x[2] for x in L]))}
        for key in ("psnr_mark", "tex", "dlpips"):
            q = [x[3][key] for x in L if key in x[3]]
            r[key] = float(np.mean(q)) if q else None
        return r
    out["shift"] = {f"{s:g}": avg(L) for s, L in sc.items()}
    out["floor"] = avg(fl)
    out["rs"] = None
    if C["rs"]:
        x, y = (np.concatenate([r[k] for r in C["rs"]]) for k in range(2))
        out["rs"] = {"slope": rs_slope(x, y), "n": int(len(x))}
    return out


def rs_slope(x, y):
    """Hệ số của y theo x (có hệ số chặn), ít nhạy với ngoại lệ: trung vị y trong 12 ô x rồi bình phương tối thiểu."""
    e = np.quantile(x, np.linspace(0, 1, 13))
    P = [(np.median(x[m]), np.median(y[m])) for m in ((x >= e[i]) & (x <= e[i + 1]) for i in range(12)) if m.sum() > 20]
    if len(P) < 3:
        return None
    P = np.array(P)
    return float(np.polyfit(P[:, 0], P[:, 1], 1)[0])


# ---------------------------------------------------------------------------
def get(d, *ks):
    for k in ks:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def cmd_table(a):
    R, L = {}, {}
    for spec in a.run:
        name, p = spec.split("=", 1)
        fj = Path(p) / "nvs" / "nvs.json"
        if fj.exists():
            R[name] = json.loads(fj.read_text(encoding="utf-8"))
        lj = Path(p) / "metrics_lidar.json"
        if lj.exists():
            L[name] = json.loads(lj.read_text(encoding="utf-8"))["metrics"]
    assert R, "Không có nvs.json nào"
    names = list(R)

    def row(title, vals, fmt, scale=1.0, better=None):
        v = [None if x is None or not np.isfinite(x) else x * scale for x in vals]
        fin = [x for x in v if x is not None]
        best = (max if better == "max" else min)(fin) if better and len(fin) > 1 else None
        cells = ["—" if x is None else (f"**{x:{fmt}}**" if best is not None and x == best else f"{x:{fmt}}") for x in v]
        return f"| {title} | " + " | ".join(cells) + " |"

    def head(title, note=""):
        return ["", f"## {title}", ""] + ([note, ""] if note else []) + \
            ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]

    def vals(*ks):
        return [get(R[n], "all", *ks) for n in names]

    S = ["# Phép đo bổ sung (frame eval, không cần train)", "", "Sinh bởi `nvs_check.py`. **In đậm** = tốt nhất."]
    S += head("1. Ảnh theo vùng (trung bình theo ảnh, 6 camera)",
              "dLPIPS / dSSIM vùng X = LPIPS / (1 − SSIM) của ảnh ghép: vùng X lấy từ render, phần còn lại lấy ảnh thật.")
    for k, t, f, b in (("psnr", "PSNR toàn ảnh", ".2f", "max"), ("psnr_road", "PSNR vùng đường", ".2f", "max"),
                       ("psnr_rest", "PSNR ngoài đường", ".2f", "max"), ("lpips", "LPIPS toàn ảnh", ".4f", "min"),
                       ("dlpips_road", "dLPIPS vùng đường", ".4f", "min"), ("dlpips_rest", "dLPIPS ngoài đường", ".4f", "min"),
                       ("ssim", "SSIM toàn ảnh", ".4f", "max"), ("dssim_road", "dSSIM vùng đường", ".4f", "min"),
                       ("dssim_rest", "dSSIM ngoài đường", ".4f", "min")):
        S.append(row(t, vals("img", k), f, better=b))
    S += head("2. Dịch làn: PSNR vùng đường so với ảnh thật warp theo mặt đường (Gaussian tĩnh, D* 1–30 m)",
              "`trần` = warp ảnh thật frame kế tiếp về frame này; PSNR cao hơn mức đó không còn ý nghĩa.")
    for k, t in (("psnr", "PSNR"), ("psnr_lp", "PSNR khối 8 px")):
        for s in R[names[0]]["shifts"]:
            S.append(row(f"{t}, dịch {s:g} m", vals("shift", f"{s:g}", k), ".2f", better="max"))
        S.append(row(f"{t}, trần (warp ảnh thật)", vals("floor", k), ".2f"))
    for k, t, f, sc_, b in (("psnr_mark", "PSNR vạch kẻ", ".2f", 1, "max"), ("tex", "sai lệch kết cấu (%)", ".1f", 100, "min"),
                            ("dlpips", "dLPIPS / phần ảnh đo được", ".4f", 1, "min")):
        for s in R[names[0]]["shifts"]:
            S.append(row(f"{t}, dịch {s:g} m", vals("shift", f"{s:g}", k), f, sc_, b))
        S.append(row(f"{t}, trần (warp ảnh thật)", vals("floor", k), f, sc_))
    S.append(row("rolling shutter: hệ số ED − z_hàng theo v_z·t (1 = đúng)", [get(R[x], "cameras", "front_camera", "rs", "slope")
                                                                        for x in names], ".2f"))
    S += head("3. Trọng số tia đường rơi sai chỗ (%)", "Sau = tâm Gaussian xa hơn 1,15 D\\*; trước = gần hơn 0,85 D\\*. "
              "Tiêu chí kín: sau ≤ 3%.")
    for b in ("1-10m", "10-30m", "1-30m"):
        for k, t in (("behind", "sau"), ("front", "trước")):
            S.append(row(f"{t}, {b}", vals("weight", b, k), ".1f", 100, "min"))
    n = 3
    for src, st in (("pandar64", "Pandar64, lần quét eval"), ("pandargt", "PandarGT (không dùng khi train)")):
        for c, ct in (("road", "đường"), ("off", "mặt đất ngoài đường"), ("above", "trên mặt đất")):
            n += 1
            S += head(f"{n}. Độ sâu ED so với điểm lidar thật: {st}, {ct}")
            for b in BINS:
                S.append(row(f"{b}: sai > 15% (%)", vals("lidar", src, c, b, "bad15"), ".1f", 100, "min"))
                S.append(row(f"{b}: sai số tương đối trung vị (%)", vals("lidar", src, c, b, "medrel"), ".2f", 100, "min"))
                S.append(row(f"{b}: lệch trung vị, + = xa hơn thật (%)", vals("lidar", src, c, b, "bias"), ".2f", 100))
                S.append(row(f"{b}: số điểm (nghìn)", vals("lidar", src, c, b, "n"), ".0f", 1e-3))
    if L:
        S += head(f"{n + 1}. Lidar do model render (eval)")
        for k, t, b in (("depth_median_l2", "độ sâu kỳ vọng, median L2", "min"),
                        ("median_depth_median_l2", "độ sâu trung vị, median L2", "min"),
                        ("median_depth_mean_rel_l2", "độ sâu trung vị, mean rel L2", "min"),
                        ("chamfer_distance", "Chamfer (kỳ vọng)", "min"), ("median_chamfer_distance", "Chamfer (trung vị)", "min"),
                        ("intensity_rmse", "RMSE cường độ", "min"), ("ray_drop_accuracy", "độ chính xác ray drop", "max")):
            S.append(row(t, [get(L, x, k) for x in names], ".4f", better=b))
    notes = sorted({x for m in names for x in R[m].get("notes", [])})
    S += ["", "Số Gaussian: " + ", ".join(f"{m} {R[m]['n_gaussians']:,}" for m in names)] + [f"- {x}" for x in notes]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(S) + "\n", encoding="utf-8")
    print("\n".join(S))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--load-config", required=True, type=Path)
    r.add_argument("--label", required=True)
    r.add_argument("--prior", required=True, type=Path, help="road_prior.npz của E3 (ô đường dùng chung cho mọi model)")
    r.add_argument("--masks", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--camera", nargs="+", default=CAMS)
    r.add_argument("--shifts", type=float, nargs="+", default=[0, 1, 2, 3])
    r.add_argument("--ds", type=int, default=2)
    r.add_argument("--max-frames", type=int, default=0)
    r.add_argument("--data-root", type=Path, default=None)
    t = sub.add_parser("table")
    t.add_argument("--run", action="append", required=True, help="tên=thư mục diag/<model>")
    t.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    cmd_render(a) if a.cmd == "render" else cmd_table(a)


if __name__ == "__main__":
    main()
