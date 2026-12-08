"""Hình minh hoạ + video cho thí nghiệm E3 (mặt đường hình học), so sánh SplatAD gốc / E2 / E3.

Hai bước:

1) render  (Python của môi trường neurad-studio, cần GPU; mỗi model 1 tiến trình, chạy song song được):
    python e3_visuals.py render --load-config <config.yml> --label e3 --out /tmp/vis_raw/e3 \\
        --prior <logs/e3/road_prior.npz> --masks /tmp/road_masks_084.npz --camera front_camera --common
   Ghi: ảnh render (đúng vị trí + dịch làn), độ sâu, thống kê Gaussian mặt đường. `--common` (chỉ cần 1 model) ghi
   thêm phần chung: ảnh thật, mask đường, D* (bản đồ lidar EVAL: độc lập; và bản đồ lidar TRAIN: đúng thứ loss dùng),
   lidar thật chiếu vào ảnh + nhãn "thuộc mặt đường", mẫu lidar để vẽ từ trên xuống.

2) compose (Python bất kỳ có numpy/matplotlib/Pillow/imageio-ffmpeg, không cần GPU):
    python e3_visuals.py compose --raw /tmp/vis_raw --models base e2 e3 --prior <road_prior.npz> \\
        --e3log e3=<logs/e3/e2_log.jsonl> --out /kaggle/working/e3_084/visuals
   Ra:
    02_lidar_road/   lidar chiếu lên ảnh: điểm thuộc mặt đường / không; nhìn từ trên xuống: lidar đường + điểm giả
    03_road_surface/ bản đồ độ cao, ô đường + vùng lidar phủ + điểm giả, độ nghiêng, sai lệch nếu coi là 1 mặt phẳng;
                     lưới mặt đường (1 m) chiếu lên ảnh camera
    04_loss/         cách tính loss: D* (đích), ED từng model, bản đồ |log ED − log D*|; Gaussian mặt đường (độ dày,
                     lệch pháp tuyến, khoảng cách tới mặt đường) theo từng model; đường học của loss E3
    05_depth/        D* (dày, cả vùng mù) | lidar thật (thưa) | độ sâu render của từng model | sai số trên mặt đường
    06_compare/      ảnh thật | render từng model (RGB, độ sâu, dịch làn 2 m), PSNR vùng đường
    07_video/        video: mỗi hàng 1 model; cột = ảnh thật | render | dịch 1 m | dịch 2 m | độ sâu; PSNR đường
    summary.md       bảng số liệu

3) clips (như compose): mỗi (model, camera) 1 video 2x2, cần render với --split all --shifts 0 cho đủ camera:
    python e3_visuals.py clips --raw /tmp/clips_raw --models base e2 e3 --out <thư mục clip>
   Ô: ảnh thật | ảnh thật + mask đường SegFormer / render RGB + PSNR vùng đường | độ sâu render + sai số độ sâu vùng
   đường (D* từ lidar eval; đỏ = pixel sai >15%). Ra <scene>_<model>_<camera>.mp4, per_frame_metrics.csv,
   clips_summary.csv, README.md.
"""
import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DMIN, DMAX = 1.0, 100.0           # thang màu độ sâu (log)


# ---------------------------------------------------------------------------
# tiện ích chung (numpy)
def project(pts, c2w, K):
    """Điểm world -> (u, v, z) với c2w theo quy ước nerfstudio/OpenGL [3,4], K ở độ phân giải ảnh đích."""
    R, t = c2w[:3, :3], c2w[:3, 3]
    pc = (pts - t) @ R
    x, y, z = pc[:, 0], -pc[:, 1], -pc[:, 2]
    zz = np.where(z > 1e-3, z, np.nan)
    return K[0, 0] * x / zz + K[0, 2], K[1, 1] * y / zz + K[1, 2], z


class Grid:
    """Tra ô bản đồ (numpy) của road_prior.npz."""

    def __init__(self, z):
        self.Hm, self.x0, self.y0, self.cell = z["Hm"], float(z["x0"]), float(z["y0"]), float(z["cell"])
        self.road = z["road"].astype(bool)
        self.ny, self.nx = self.Hm.shape

    def idx(self, x, y):
        ix = np.floor((x - self.x0) / self.cell).astype(np.int64)
        iy = np.floor((y - self.y0) / self.cell).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return np.clip(iy, 0, self.ny - 1), np.clip(ix, 0, self.nx - 1), ok

    def h(self, x, y):
        iy, ix, ok = self.idx(x, y)
        return np.where(ok, self.Hm[iy, ix], np.nan)

    def is_road(self, x, y):
        iy, ix, ok = self.idx(x, y)
        return ok & self.road[iy, ix]

    def extent(self):
        return [self.x0, self.x0 + self.nx * self.cell, self.y0, self.y0 + self.ny * self.cell]


def psnr_masked(a, b, m):
    if m is None or m.sum() < 50:
        return float("nan")
    d = (a.astype(np.float32) - b.astype(np.float32))[m] / 255.0
    mse = float((d ** 2).mean())
    return 10 * np.log10(1.0 / max(mse, 1e-10))


# ---------------------------------------------------------------------------
# 1) render
def cmd_render(a):
    import torch
    from ground_probe import HeightMap, Probe, build_ground_map, ground_depth, quat_to_rotmat, scan_points
    from render_depth import camera_frames, load_pipeline, project_lidar
    from splatad_e2 import block_rays, load_road_prior

    pipeline = load_pipeline(a.load_config, a.data_root)
    model, dm = pipeline.model, pipeline.datamanager
    model.eval()
    dev = model.device
    vprobe = Probe(model)       # lấy viewmat gsplat dùng -> pose tính D*
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    rp = load_road_prior(a.prior, dev) if a.prior else None

    # ---- Gaussian mặt đường của model này (dùng chung ô đường / bản đồ của E3 cho mọi model -> so sánh được)
    if rp is not None:
        with torch.no_grad():
            p = model.gauss_params
            means, ls, q = p["means"].detach(), p["scales"].detach(), p["quats"].detach()
            op = torch.sigmoid(p["opacities"].detach()).reshape(-1)
            sel = rp.select(means, p["id"].detach(), int(model.dynamic_actors.n_actors), a.band)
            m = means[sel]
            thick = torch.exp(ls[sel].min(-1).values)
            smax = torch.exp(ls[sel].max(-1).values)
            R = quat_to_rotmat(q[sel])
            n_g = R[torch.arange(R.shape[0], device=dev), :, ls[sel].argmin(-1)]
            n_r = rp.normals(m[:, 0], m[:, 1])
            err = torch.rad2deg(torch.acos((n_g * n_r).sum(-1).abs().clamp(0, 1)))
            dist = (m[:, 2] - rp.hm(m[:, 0], m[:, 1])) * n_r[:, 2]
            o_ = op[sel]

            def qq(x, s=1.0):
                x = x.float().cpu().numpy() * s
                return {f"p{k}": float(np.percentile(x, k)) for k in (10, 50, 90)} if len(x) else {}
            st = {"label": a.label, "n_gaussians": int(means.shape[0]), "n_road": int(sel.sum()),
                  "road_frac": float(sel.float().mean()), "thick_mm": qq(thick, 1000), "s_max_m": qq(smax),
                  "normal_err_deg": qq(err), "dist_abs_cm": qq(dist.abs(), 100), "opacity": qq(o_)}
            (out / "road_gaussians.json").write_text(json.dumps(st, indent=1))
            n = int(sel.sum())
            pick = torch.randperm(n, device=dev)[:400_000]
            np.savez_compressed(out / "road_gaussians_sample.npz", xy=m[pick, :2].cpu().numpy().astype(np.float32),
                                thick=thick[pick].cpu().numpy().astype(np.float32),
                                err=err[pick].cpu().numpy().astype(np.float16),
                                dist=dist[pick].cpu().numpy().astype(np.float32),
                                opacity=o_[pick].cpu().numpy().astype(np.float16))
            print(f"[{a.label}] Gaussian mặt đường: {n:,} / {means.shape[0]:,}; độ dày trung vị "
                  f"{st['thick_mm'].get('p50', float('nan')):.1f} mm; lệch pháp tuyến trung vị "
                  f"{st['normal_err_deg'].get('p50', float('nan')):.1f}°", flush=True)

    # ---- phần chung: bản đồ lidar EVAL (độc lập) + TRAIN (đích của loss), lidar thật, mask
    if a.common:
        train_scans = scan_points(dm.train_lidar_dataset)
        eval_scans = scan_points(dm.eval_lidar_dataset)
        all_scans = sorted(train_scans + eval_scans, key=lambda s: s[0])
        traj = np.stack([s[2] for s in all_scans])
        Hm_e, x0e, y0e, _ = build_ground_map(np.concatenate([s[1] for s in eval_scans]), traj[:, :2], cell=0.5)
        hm_eval = HeightMap(Hm_e, x0e, y0e, 0.5, dev)
        hm_train = None
        if rp is not None:
            off = rp.info.get("map_offset_cm", 0.0) / 100
            hm_train = HeightMap(rp.Hm - np.float32(off), rp.x0, rp.y0, rp.cell, dev)
        pts = np.concatenate([s[1] for s in train_scans])
        rng = np.random.default_rng(0)
        pts = pts[rng.choice(len(pts), min(len(pts), 800_000), replace=False)]
        np.savez_compressed(out / "lidar_bev_sample.npz", xyz=pts.astype(np.float32), traj=traj.astype(np.float32))
        scan_t = np.array([s[0] for s in all_scans])
        masks = None
        if a.masks and Path(a.masks).exists():
            z = np.load(a.masks)
            masks = {k: z[k] for k in z.files}

    shift_sign = dm.eval_lidar_dataset.metadata.get("lane_shift_sign", 1)
    for cam_name in a.camera:
        frames = [f for f in camera_frames(dm, cam_name) if a.split in ("all", f["split"])][::a.frame_step]
        if a.max_frames:
            frames = frames[:a.max_frames]
        co = out / cam_name
        for s in a.shifts:
            (co / f"rgb_s{s:g}").mkdir(parents=True, exist_ok=True)
        (co / "depth").mkdir(parents=True, exist_ok=True)
        if a.common:
            (co / "gt").mkdir(parents=True, exist_ok=True)
            (co / "common").mkdir(parents=True, exist_ok=True)
        meta, t0 = [], time.time()
        print(f"\n=== [{a.label}] {cam_name}: {len(frames)} frame", flush=True)
        for k, f in enumerate(frames):
            dset, i = f["_ds"], f["idx"]
            cam = deepcopy(dset.cameras[i:i + 1]).to(dev)
            vel = cam.metadata["velocities"][0] if cam.metadata and "velocities" in cam.metadata else None
            if vel is None or float(vel.norm()) < 1e-3:
                vel = torch.tensor([1.0, 0.0, 0.0], device=dev)
            right = torch.cross(vel / vel.norm(), torch.tensor([0.0, 0.0, 1.0], device=dev), dim=0)
            Hr = Wr = None
            for s in a.shifts:
                c = deepcopy(cam)
                if s:
                    c.camera_to_worlds[..., :2, 3] += s * shift_sign * right[:2]
                with torch.no_grad():
                    res = model.get_outputs_for_camera(c)
                rgb = (res["rgb"].clamp(0, 1) * 255).byte().cpu().numpy()
                Hr, Wr = rgb.shape[:2]
                Image.fromarray(rgb).reduce(a.ds).save(co / f"rgb_s{s:g}" / f"{k:03d}.png")
                if not s:           # trung bình khối ds x ds: cùng tâm với ảnh .reduce(ds) và tia D* (block_rays)
                    hb, wb = Hr // a.ds * a.ds, Wr // a.ds * a.ds
                    dep = res["depth"][:hb, :wb, 0].float().cpu().numpy()
                    acc = res["accumulation"][:hb, :wb, 0].float().cpu().numpy()
                    dep = np.where(acc > 1e-3, dep, np.nan).reshape(hb // a.ds, a.ds, wb // a.ds, a.ds)
                    with np.errstate(all="ignore"):
                        import warnings
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            dep = np.nanmean(dep, (1, 3))
                    np.save(co / "depth" / f"{k:03d}.npy", dep.astype(np.float16))
                del res
            scale = Wr / float(cam.width.item())
            K = np.array([[float(cam.fx) * scale, 0, float(cam.cx) * scale],
                          [0, float(cam.fy) * scale, float(cam.cy) * scale], [0, 0, 1]])
            Kd = K.copy()
            Kd[:2] /= a.ds
            hd, wd = Hr // a.ds, Wr // a.ds
            c2w = cam.camera_to_worlds[0].detach().cpu().numpy().astype(np.float64)
            rec = {"k": k, "split": f["split"], "idx": i, "file": f["file"], "time": f["time"], "K": Kd.tolist(),
                   "c2w": c2w.tolist(), "H": hd, "W": wd}
            if a.common:
                gt = dset.get_numpy_image(i)[:Hr, :Wr, :3]
                if gt.shape[:2] != (Hr, Wr):
                    gt = np.asarray(Image.fromarray(gt).resize((Wr, Hr)))
                Image.fromarray(gt).reduce(a.ds).save(co / "gt" / f"{k:03d}.png")
                Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)
                c2w_t = vprobe.dstar_c2w(cam, a.dstar_pose).to(dev)
                rays = block_rays(Kt, Hr, Wr, a.ds, dev)
                with torch.no_grad():
                    d_eval = ground_depth(hm_eval, c2w_t, rays).cpu().numpy()
                    d_train = (ground_depth(hm_train, c2w_t, rays).cpu().numpy() if hm_train is not None
                               else np.full_like(d_eval, np.nan))
                j = int(np.argmin(np.abs(scan_t - f["time"])))
                lu, lv, ld, lidx = project_lidar(all_scans[j][1], c2w, Kd, wd, hd)
                P = all_scans[j][1][lidx]
                lroad = np.zeros(len(P), bool)
                if rp is not None:
                    g = Grid({"Hm": rp.Hm, "x0": rp.x0, "y0": rp.y0, "cell": rp.cell, "road": rp.road})
                    lroad = g.is_road(P[:, 0], P[:, 1]) & (np.abs(P[:, 2] - g.h(P[:, 0], P[:, 1])) <= 0.15)
                mk = None
                if masks is not None:
                    mm = masks.get(f"{cam_name}__{Path(f['file']).stem}")
                    if mm is not None:
                        mk = align_mask(mm, Hr, Wr, hd, wd)
                np.savez_compressed(co / "common" / f"{k:03d}.npz", dstar_eval=d_eval.astype(np.float16),
                                    dstar_train=d_train.astype(np.float16), lu=lu, lv=lv, ld=ld, lroad=lroad,
                                    mask=mk if mk is not None else np.zeros((hd, wd), bool), has_mask=mk is not None)
                rec["lidar_dt"] = float(scan_t[j] - f["time"])
            meta.append(rec)
            if k % 10 == 0 or k == len(frames) - 1:
                print(f"  {k + 1}/{len(frames)} frame, {time.time() - t0:.0f}s", flush=True)
        (co / "frames.json").write_text(json.dumps({"camera": cam_name, "shifts": a.shifts, "ds": a.ds,
                                                    "frames": meta}, indent=1))
    print(f"Xong: {out}")


def align_mask(mm, Hf, Wf, hd, wd):
    """Mask road_masks.py (tính trên ảnh GỐC, lấy mẫu mỗi mds px) -> mask [hd, wd] khớp ảnh render cỡ Hf x Wf.
    Ảnh model có thể bị CẮT ĐÁY (PandaSet back_camera: bỏ 260 px đuôi xe), nên CẮT mask theo cùng tỉ lệ rồi mới phóng,
    không kéo giãn (kéo giãn làm mask lệch lên trên + lẫn đuôi xe). Cùng cách splatad_e2.py (m[:h, :w]) dùng khi train."""
    mds = Wf / mm.shape[1]                      # ảnh không bị cắt ngang -> bước lấy mẫu của mask
    kh = min(mm.shape[0], max(1, int(round(Hf / mds))))
    kw = min(mm.shape[1], max(1, int(round(Wf / mds))))
    m = mm[:kh, :kw].astype(np.uint8) * 255
    return np.asarray(Image.fromarray(m).resize((wd, hd), Image.NEAREST)) > 127


def cmd_remask(a):
    """Ghi lại mask trong <raw>/<camera>/common/*.npz bằng align_mask (sửa bản render cũ, không cần GPU / render lại)."""
    z = np.load(a.masks)
    masks = {k: z[k] for k in z.files}
    for fj in sorted(a.raw.glob("*/frames.json")):
        cam_dir = fj.parent
        if not (cam_dir / "common").exists():
            continue
        J = json.loads(fj.read_text())
        ds, cam, n_fix = J["ds"], J["camera"], 0
        for rec in J["frames"]:
            p = cam_dir / "common" / f"{rec['k']:03d}.npz"
            if not p.exists():
                continue
            hd, wd = rec["H"], rec["W"]
            mm = masks.get(f"{cam}__{Path(rec['file']).stem}")
            d = dict(np.load(p))
            old = d["mask"].astype(bool)
            mk = align_mask(mm, hd * ds, wd * ds, hd, wd) if mm is not None else np.zeros((hd, wd), bool)
            d["mask"], d["has_mask"] = mk, np.asarray(mm is not None)
            np.savez_compressed(p, **d)
            n_fix += int((old != mk).any())
        print(f"{cam}: {len(J['frames'])} frame, {n_fix} frame đổi mask", flush=True)


# ---------------------------------------------------------------------------
# 2) compose
def font(size):
    import matplotlib
    p = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(p), size)
    except Exception:       # noqa: BLE001
        return ImageFont.load_default()


def depth_rgb(d, cmap="inferno"):
    import matplotlib
    cm = matplotlib.colormaps[cmap]
    d = np.asarray(d, np.float32)
    t = (np.log(np.clip(d, DMIN, DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN))
    rgb = (cm(np.nan_to_num(t, nan=0.0))[..., :3] * 255).astype(np.uint8)
    rgb[~np.isfinite(d)] = (40, 40, 40)
    return rgb


def label_tile(img, text, f, color=(255, 255, 0)):
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img.copy()
    dr = ImageDraw.Draw(im)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        dr.text((6 + dx, 4 + dy), text, font=f, fill=(0, 0, 0))
    dr.text((6, 4), text, font=f, fill=color)
    return np.asarray(im)


def load_img(p, size=None):
    im = Image.open(p).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size)
    return np.asarray(im)


def cmd_compose(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    raw, out = a.raw, a.out
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in a.models if (raw / m).exists()]
    common_lb = next((m for m in models if any((raw / m).glob("*/common"))), None)
    assert common_lb, "Không model nào được render với --common"
    C = raw / common_lb
    cams = [d.name for d in sorted(C.iterdir()) if (d / "common").exists()]
    Z = np.load(a.prior) if a.prior else None
    grid = Grid(Z) if Z is not None else None
    info = json.loads(str(Z["info"])) if Z is not None else {}
    S = ["# E3: hình minh hoạ", "", f"Model: {', '.join(models)}. Camera: {', '.join(cams)}.", ""]
    F14, F18 = font(14), font(18)
    pal = {"base": "#7f7f7f", "e2": "#1f77b4", "e3": "#d62728", "e3_nd": "#ff7f0e"}

    def col(m):
        return pal.get(m, "#2ca02c")

    # ---------- 02 lidar thuộc đường + 03 mặt đường
    d2, d3 = out / "02_lidar_road", out / "03_road_surface"
    d2.mkdir(exist_ok=True)
    d3.mkdir(exist_ok=True)
    L = np.load(C / "lidar_bev_sample.npz")
    xyz, traj = L["xyz"], L["traj"]
    pseudo = Z["pseudo_xyz"] if Z is not None else np.zeros((0, 3))
    if grid is not None:
        hz = grid.h(xyz[:, 0], xyz[:, 1])
        is_rd = grid.is_road(xyz[:, 0], xyz[:, 1]) & (np.abs(xyz[:, 2] - hz) <= 0.15)
        fig, ax = plt.subplots(1, 2, figsize=(18, 8))
        for k_, (title, show_ps) in enumerate((("Lidar train (mẫu): xám = không thuộc mặt đường, xanh = thuộc mặt đường", False),
                                                ("Thêm điểm GIẢ (tím): ô đường camera thấy nhưng chưa có điểm lidar", True))):
            ax[k_].scatter(xyz[~is_rd, 0], xyz[~is_rd, 1], s=0.05, c="0.75", rasterized=True)
            ax[k_].scatter(xyz[is_rd, 0], xyz[is_rd, 1], s=0.05, c="tab:green", rasterized=True)
            if show_ps and len(pseudo):
                ax[k_].scatter(pseudo[:, 0], pseudo[:, 1], s=0.4, c="m", rasterized=True)
            ax[k_].plot(traj[:, 0], traj[:, 1], "k-", lw=1)
            ax[k_].set_aspect("equal")
            ax[k_].set_title(title, fontsize=10)
            ax[k_].set_xlabel("x (m)")
        fig.suptitle(f"Lọc điểm lidar thuộc mặt đường: {100 * is_rd.mean():.1f}% điểm mẫu; "
                     f"{info.get('n_pseudo_points', len(pseudo)):,} điểm giả trên {info.get('n_pseudo_cells', 0):,} ô "
                     f"({100 * (1 - info.get('road_cells_with_lidar_frac', 1)):.1f}% ô đường)")
        fig.tight_layout()
        fig.savefig(d2 / "bev_lidar_road.png", dpi=110)
        plt.close(fig)

        # mặt đường: 4 ô
        Hm, road = grid.Hm, grid.road
        nrm = Z["normal"].astype(np.float32)
        tilt = np.degrees(np.arccos(np.clip(nrm[2], -1, 1)))
        coef = info.get("single_plane_coef")
        yy, xx = np.mgrid[0:grid.ny, 0:grid.nx]
        cx, cy = grid.x0 + (xx + 0.5) * grid.cell, grid.y0 + (yy + 0.5) * grid.cell
        res = (Hm - (coef[0] * cx + coef[1] * cy + coef[2])) * 100 if coef else np.full_like(Hm, np.nan)
        ext = grid.extent()
        fig, ax = plt.subplots(2, 2, figsize=(16, 13))
        med = np.nanmedian(Hm[road]) if road.any() else np.nanmedian(Hm)
        im = ax[0, 0].imshow((Hm - med) * 100, origin="lower", extent=ext, cmap="terrain", vmin=-100, vmax=100)
        ax[0, 0].contour(cx, cy, road.astype(float), [0.5], colors="k", linewidths=0.5)
        ax[0, 0].set_title("Bản đồ độ cao mặt đất (cm, so với trung vị mặt đường); viền đen = ô đường")
        fig.colorbar(im, ax=ax[0, 0], shrink=0.8)
        cov = np.zeros(Hm.shape + (3,))
        cov[np.isfinite(Hm)] = (0.85, 0.85, 0.85)
        cov[road & (Z["lidar_cnt"] > 0)] = (0.3, 0.7, 0.3)
        cov[road & (Z["lidar_cnt"] == 0)] = (0.8, 0.2, 0.8)
        ax[0, 1].imshow(cov, origin="lower", extent=ext)
        ax[0, 1].plot(traj[:, 0], traj[:, 1], "k-", lw=1)
        ax[0, 1].set_title("Ô đường có lidar (xanh) / chỉ camera thấy -> điểm giả (tím); xám = mặt đất khác")
        t_ = np.where(road, tilt, np.nan)
        im = ax[1, 0].imshow(t_, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=6)
        ax[1, 0].set_title(f"Độ nghiêng mặt đường theo bản đồ (°): p50 {info.get('road_tilt_deg', {}).get('p50', np.nan):.1f}°, "
                           f"p90 {info.get('road_tilt_deg', {}).get('p90', np.nan):.1f}°")
        fig.colorbar(im, ax=ax[1, 0], shrink=0.8)
        im = ax[1, 1].imshow(np.where(road, res, np.nan), origin="lower", extent=ext, cmap="RdBu_r", vmin=-30, vmax=30)
        r_ = info.get("single_plane_abs_residual_cm", {})
        ax[1, 1].set_title(f"Nếu coi cả đường là 1 mặt phẳng: lệch (cm), |lệch| p50 {r_.get('p50', np.nan):.1f}, "
                           f"p90 {r_.get('p90', np.nan):.1f}")
        fig.colorbar(im, ax=ax[1, 1], shrink=0.8)
        for x_ in ax.ravel():
            x_.set_aspect("equal")
            x_.set_xlabel("x (m)")
        fig.tight_layout()
        fig.savefig(d3 / "bev_road_surface.png", dpi=100)
        plt.close(fig)
        S += ["## Mặt đường (E3)", "",
              f"- Ô đường: {info.get('n_road_cells', 0):,} ({info.get('road_area_m2', 0):.0f} m²); có lidar thật: "
              f"{100 * info.get('road_cells_with_lidar_frac', 0):.1f}%; điểm giả: {info.get('n_pseudo_points', 0):,}",
              f"- Bản đồ nâng {info.get('map_offset_cm', 0):.1f} cm cho khớp lidar mặt đường",
              f"- Coi cả đường là 1 mặt phẳng: |lệch| p50 {r_.get('p50', np.nan):.1f} cm, p90 {r_.get('p90', np.nan):.1f} cm",
              ""]

    # ---------- khung chọn để vẽ
    def frames_of(m, cam):
        p = raw / m / cam / "frames.json"
        return json.loads(p.read_text())["frames"] if p.exists() else []

    rows_psnr = []
    for cam in cams:
        FR = frames_of(common_lb, cam)
        n = len(FR)
        if not n:
            continue
        picks = sorted({int(round(x * (n - 1))) for x in (0.25, 0.5, 0.75)})
        size = (FR[0]["W"], FR[0]["H"])
        F14, F18 = font(max(11, size[0] // 70)), font(max(12, size[0] // 55))      # chữ theo bề rộng ảnh

        def common(k):
            return np.load(C / cam / "common" / f"{k:03d}.npz")

        def rgb(m, k, s=0):
            p = raw / m / cam / f"rgb_s{s:g}" / f"{k:03d}.png"
            return load_img(p, size) if p.exists() else np.zeros((size[1], size[0], 3), np.uint8)

        def dep(m, k):
            p = raw / m / cam / "depth" / f"{k:03d}.npy"
            return np.load(p).astype(np.float32) if p.exists() else np.full((size[1], size[0]), np.nan)

        gt = lambda k: load_img(C / cam / "gt" / f"{k:03d}.png", size)  # noqa: E731

        # PSNR mặt đường mọi frame
        for k in range(n):
            cz = common(k)
            mk = cz["mask"] if bool(cz["has_mask"]) else None
            g = gt(k)
            row = {"camera": cam, "k": k}
            for m in models:
                r_ = rgb(m, k)
                row[f"psnr_road_{m}"] = psnr_masked(r_, g, mk)
                row[f"psnr_full_{m}"] = psnr_masked(r_, g, np.ones(g.shape[:2], bool))
                d_ = dep(m, k)
                if mk is not None:
                    ds_ = cz["dstar_eval"].astype(np.float32)
                    v = mk & np.isfinite(ds_) & np.isfinite(d_) & (ds_ <= 10)
                    row[f"bad10_{m}"] = float(np.mean(np.abs(d_[v] - ds_[v]) / ds_[v] > 0.15)) if v.sum() > 20 else np.nan
            rows_psnr.append(row)

        # ---------- 02: lidar chiếu lên ảnh
        for k in picks:
            cz = common(k)
            im = gt(k).copy()
            u, v, lr = cz["lu"].astype(int), cz["lv"].astype(int), cz["lroad"]
            pim = Image.fromarray(im)
            dr = ImageDraw.Draw(pim)
            for uu, vv, rr in zip(u, v, lr):
                dr.ellipse((uu - 1, vv - 1, uu + 1, vv + 1), fill=(40, 220, 40) if rr else (230, 40, 40))
            fr = FR[k]
            if len(pseudo):
                pu, pv, pz = project(pseudo, np.array(fr["c2w"]), np.array(fr["K"]))
                ok = np.isfinite(pu) & (pz > 0.5) & (pu >= 0) & (pu < size[0]) & (pv >= 0) & (pv < size[1])
                for uu, vv in zip(pu[ok], pv[ok]):
                    dr.point((uu, vv), fill=(220, 0, 220))
            a_ = label_tile(np.asarray(pim), f"{cam} frame {k}: lidar xanh = thuộc mặt đường, đỏ = không; tím = điểm giả", F14)
            seg = gt(k).copy()
            if bool(cz["has_mask"]):
                mk = cz["mask"]
                seg[mk] = (0.5 * seg[mk] + 0.5 * np.array([30, 80, 255])).astype(np.uint8)
            b_ = label_tile(seg, "mask đường SegFormer (dùng để bỏ phiếu ô đường + chọn pixel loss)", F14)
            Image.fromarray(np.concatenate([b_, a_], 1)).save(d2 / f"{cam}_frame{k:03d}.png")

        # ---------- 03: lưới mặt đường chiếu lên ảnh
        if grid is not None:
            for k in picks:
                fr = FR[k]
                c2w, K = np.array(fr["c2w"]), np.array(fr["K"])
                o = c2w[:3, 3]
                pim = Image.fromarray(gt(k))
                dr = ImageDraw.Draw(pim)
                for axis in (0, 1):
                    for c in np.arange(-30, 31, 1.0):
                        tt = np.arange(-30, 30, 0.1)
                        X = o[0] + (c if axis == 0 else tt)
                        Y = o[1] + (tt if axis == 0 else c)
                        X, Y = np.broadcast_to(X, tt.shape), np.broadcast_to(Y, tt.shape)
                        Hh = grid.h(X, Y)
                        rd = grid.is_road(X, Y) & np.isfinite(Hh)
                        pu, pv, pz = project(np.c_[X, Y, Hh], c2w, K)
                        ok = rd & np.isfinite(pu) & (pz > 0.8)
                        seg_pts = []
                        for j in range(len(tt)):
                            if ok[j]:
                                seg_pts.append((float(pu[j]), float(pv[j])))
                            elif len(seg_pts) > 1:
                                dr.line(seg_pts, fill=(0, 255, 255), width=1)
                                seg_pts = []
                            else:
                                seg_pts = []
                        if len(seg_pts) > 1:
                            dr.line(seg_pts, fill=(0, 255, 255), width=1)
                Image.fromarray(label_tile(np.asarray(pim), f"{cam} frame {k}: lưới 1 m trên mặt đường (bản đồ độ cao, chỉ ô đường)",
                                           F14)).save(d3 / f"{cam}_grid_frame{k:03d}.png")

        # ---------- 04: cách tính loss + 05: độ sâu + 06: so sánh
        d4, d5, d6 = out / "04_loss", out / "05_depth", out / "06_compare"
        for d_ in (d4, d5, d6):
            d_.mkdir(exist_ok=True)
        for k in picks:
            cz = common(k)
            mk = cz["mask"] if bool(cz["has_mask"]) else np.zeros((size[1], size[0]), bool)
            dt = cz["dstar_train"].astype(np.float32)
            de = cz["dstar_eval"].astype(np.float32)
            valid = mk & np.isfinite(dt) & (dt > 0.5) & (dt <= 40)
            fig, ax = plt.subplots(1 + len(models), 3, figsize=(18, 3.3 * (1 + len(models))))
            seg = gt(k).copy()
            seg[valid] = (0.5 * seg[valid] + 0.5 * np.array([30, 80, 255])).astype(np.uint8)
            ax[0, 0].imshow(seg)
            ax[0, 0].set_title("Pixel được tính loss: mask đường ∩ có D* ∩ 0,5 < D* ≤ 40 m")
            ax[0, 1].imshow(np.where(valid, dt, np.nan), norm=LogNorm(DMIN, DMAX), cmap="inferno")
            ax[0, 1].set_title("D* (đích) = tia camera cắt bản đồ độ cao lidar TRAIN")
            ax[0, 2].axis("off")
            ax[0, 2].text(0, 0.95, "Loss E3 (cộng vào loss SplatAD):\n\n"
                          "λ_d · mean_pixel |log ED − log D*|   (độ sâu, E2)\n"
                          "λ_f · mean_G relu(log s_min − log 3 mm)   (dẹt)\n"
                          "λ_n · mean_G (1 − |n_G · n_đường|)   (pháp tuyến)\n"
                          "λ_a · mean_G Huber((z_G − h(x,y))·n_z / 3 cm)   (neo)\n\n"
                          "G = Gaussian tĩnh trên ô đường, cách mặt đất ≤ 0,3 m\n"
                          "λ tăng dần từ bước 1000 đến 2000", va="top", fontsize=11)
            for r, m in enumerate(models, 1):
                ed = dep(m, k)
                e = np.where(valid & np.isfinite(ed), np.abs(np.log(np.clip(ed, 0.05, None)) - np.log(np.clip(dt, 0.05, None))), np.nan)
                Ld = float(np.nanmean(e)) if np.isfinite(e).any() else np.nan
                ax[r, 0].imshow(ed, norm=LogNorm(DMIN, DMAX), cmap="inferno")
                ax[r, 0].set_title(f"{m}: ED (độ sâu render)")
                im = ax[r, 1].imshow(e, cmap="magma", vmin=0, vmax=1)
                ax[r, 1].set_title(f"{m}: |log ED − log D*|, trung bình = {Ld:.3f}")
                fig.colorbar(im, ax=ax[r, 1], shrink=0.8)
                ev = e[np.isfinite(e)]
                ax[r, 2].hist(np.clip(ev, 0, 2), bins=60, color=col(m))
                ax[r, 2].set_title(f"{m}: phân bố |log ED − log D*| (>0,14 ≈ sai >15%: {100 * np.mean(ev > 0.14) if len(ev) else np.nan:.0f}%)")
            for x_ in ax[:, :2].ravel():
                x_.axis("off")
            fig.tight_layout()
            fig.savefig(d4 / f"{cam}_loss_frame{k:03d}.png", dpi=90)
            plt.close(fig)

            # 05 độ sâu
            fig, ax = plt.subplots(2, 2 + len(models), figsize=(4.6 * (2 + len(models)), 7.6))
            imd = ax[0, 0].imshow(np.where(mk, de, np.nan), norm=LogNorm(DMIN, DMAX), cmap="inferno")
            fig.colorbar(imd, ax=ax[1, 1], fraction=0.5, label="Depth (m), thang log, dùng chung hàng trên")
            ax[0, 0].set_title("Depth chiếu: D* (bản đồ lidar EVAL)\ntrên mask đường, cả vùng mù")
            ax[0, 1].set_facecolor("k")
            ax[0, 1].scatter(cz["lu"], cz["lv"], c=cz["ld"], s=1.5, norm=LogNorm(DMIN, DMAX), cmap="inferno")
            ax[0, 1].set_xlim(0, size[0])
            ax[0, 1].set_ylim(size[1], 0)
            ax[0, 1].set_title("Depth GT: lidar thật chiếu lên ảnh (thưa)")
            for j, m in enumerate(models):
                ed = dep(m, k)
                ax[0, 2 + j].imshow(ed, norm=LogNorm(DMIN, DMAX), cmap="inferno")
                ax[0, 2 + j].set_title(f"Depth render: {m}")
                v = mk & np.isfinite(de) & np.isfinite(ed)
                rel = np.where(v, np.abs(ed - de) / de, np.nan)
                ax[1, 2 + j].imshow(rel, cmap="RdYlGn_r", vmin=0, vmax=0.5)
                near = v & (de <= 10)
                bad = 100 * np.mean(rel[near] > 0.15) if near.sum() > 20 else np.nan
                ax[1, 2 + j].set_title(f"{m}: |ED − D*|/D* trên đường\n0–10 m sai >15%: {bad:.0f}%")
            # lidar vs D*
            lu, lv, ldd = cz["lu"].astype(int), cz["lv"].astype(int), cz["ld"]
            dd = de[np.clip(lv, 0, size[1] - 1), np.clip(lu, 0, size[0] - 1)]
            okl = mk[np.clip(lv, 0, size[1] - 1), np.clip(lu, 0, size[0] - 1)] & np.isfinite(dd)
            ax[1, 0].scatter(ldd[okl], dd[okl], s=2)
            mx = float(np.nanmax(ldd[okl])) if okl.any() else 40
            ax[1, 0].plot([0, mx], [0, mx], "k--", lw=0.8)
            relD = np.median(np.abs(dd[okl] - ldd[okl]) / ldd[okl]) if okl.any() else np.nan
            ax[1, 0].set_title(f"Kiểm tra D* bằng lidar thật (điểm trên đường)\nsai lệch tương đối trung vị {100 * relD:.1f}%")
            ax[1, 0].set_xlabel("lidar (m)")
            ax[1, 0].set_ylabel("D* (m)")
            ax[1, 1].axis("off")
            for x_ in list(ax[0]) + list(ax[1, 2:]):
                x_.axis("off")
            fig.tight_layout()
            fig.savefig(d5 / f"{cam}_depth_frame{k:03d}.png", dpi=90)
            plt.close(fig)

            # 06 so sánh
            row = next(r for r in rows_psnr if r["camera"] == cam and r["k"] == k)
            tiles = [[label_tile(gt(k), "Ảnh thật (GT)", F18)]
                     + [label_tile(rgb(m, k), f"{m}: render | PSNR đường {row[f'psnr_road_{m}']:.2f} dB", F18) for m in models],
                     [label_tile(depth_rgb(np.where(mk, de, np.nan)), "D* trên đường (bản đồ lidar eval)", F18)]
                     + [label_tile(depth_rgb(dep(m, k)), f"{m}: độ sâu render", F18) for m in models]]
            s_max = max(a.shifts) if a.shifts else 0
            if s_max:
                tiles.append([label_tile(np.zeros_like(tiles[0][0]), "dịch làn: không có ảnh thật", F18)]
                             + [label_tile(rgb(m, k, s_max), f"{m}: dịch làn {s_max:g} m (không có GT)", F18) for m in models])
            Image.fromarray(np.concatenate([np.concatenate(r_, 1) for r_ in tiles], 0)).save(d6 / f"{cam}_compare_frame{k:03d}.png")

        # ---------- 07 video
        d7 = out / "07_video"
        d7.mkdir(exist_ok=True)
        try:
            import imageio.v2 as iio
            tw, th = size[0] // 2, size[1] // 2
            F12 = font(13)
            wr = iio.get_writer(d7 / f"{cam}_video.mp4", fps=a.fps, codec="libx264", quality=7, macro_block_size=1)
            for k in range(n):
                row = next(r for r in rows_psnr if r["camera"] == cam and r["k"] == k)
                g = np.asarray(Image.fromarray(gt(k)).resize((tw, th)))
                lines = []
                for m in models:
                    cells = [label_tile(g, "GT (ảnh thật)", F12)]
                    cells.append(label_tile(np.asarray(Image.fromarray(rgb(m, k)).resize((tw, th))),
                                            f"{m}: render | PSNR đường {row[f'psnr_road_{m}']:.2f} dB", F12))
                    for s in [x for x in a.shifts if x]:
                        cells.append(label_tile(np.asarray(Image.fromarray(rgb(m, k, s)).resize((tw, th))),
                                                f"{m}: dịch {s:g} m", F12))
                    cells.append(label_tile(np.asarray(Image.fromarray(depth_rgb(dep(m, k))).resize((tw, th))),
                                            f"{m}: độ sâu", F12))
                    lines.append(np.concatenate(cells, 1))
                fr_ = np.concatenate(lines, 0)
                H_, W_ = fr_.shape[:2]
                fr_ = np.pad(fr_, ((0, (-H_) % 2), (0, (-W_) % 2), (0, 0)))
                wr.append_data(fr_)
            wr.close()
        except Exception as ex:      # noqa: BLE001
            print(f"Không ghi được video ({ex}); cài imageio-ffmpeg")

    # ---------- 04: Gaussian mặt đường theo model
    d4 = out / "04_loss"
    d4.mkdir(exist_ok=True)
    G = {m: np.load(raw / m / "road_gaussians_sample.npz") for m in models if (raw / m / "road_gaussians_sample.npz").exists()}
    GJ = {m: json.loads((raw / m / "road_gaussians.json").read_text()) for m in models if (raw / m / "road_gaussians.json").exists()}
    if G:
        fig, ax = plt.subplots(len(G) + 1, 3, figsize=(18, 4.6 * (len(G) + 1)))
        for r, (m, g) in enumerate(G.items()):
            for c_, (key, title, kw) in enumerate((("thick", "độ dày (trục mỏng nhất, mm)", dict(norm=LogNorm(1, 200), cmap="viridis")),
                                                    ("err", "lệch pháp tuyến so với mặt đường (°)", dict(vmin=0, vmax=90, cmap="magma")),
                                                    ("dist", "khoảng cách tới mặt đường (cm)", dict(vmin=-30, vmax=30, cmap="RdBu_r")))):
                v = g[key].astype(np.float32) * (1000 if key == "thick" else 100 if key == "dist" else 1)
                sc = ax[r, c_].scatter(g["xy"][:, 0], g["xy"][:, 1], c=v, s=0.05, rasterized=True, **kw)
                ax[r, c_].set_aspect("equal")
                ax[r, c_].set_title(f"{m}: {title}")
                fig.colorbar(sc, ax=ax[r, c_], shrink=0.7)
        for c_, (key, xl, s_, rng_) in enumerate((("thick", "độ dày (mm, log)", 1000, None), ("err", "lệch pháp tuyến (°)", 1, (0, 90)),
                                                   ("dist", "khoảng cách tới mặt đường (cm)", 100, (-30, 30)))):
            for m, g in G.items():
                v = g[key].astype(np.float32) * s_
                if key == "thick":
                    v = np.log10(np.clip(v, 0.1, None))
                ax[-1, c_].hist(v, bins=80, range=rng_, histtype="step", density=True, label=m, color=col(m), lw=1.5)
            ax[-1, c_].set_xlabel(xl)
            ax[-1, c_].legend()
        fig.tight_layout()
        fig.savefig(d4 / "road_gaussians.png", dpi=80)
        plt.close(fig)
        S += ["## Gaussian mặt đường (dùng chung ô đường của E3 cho mọi model)", "",
              "| model | số Gaussian mặt đường | % tổng | độ dày p50 (mm) | cạnh dài p50 (m) | lệch pháp tuyến p50 (°) | "
              "cách mặt đường p50 (cm) | độ đục p50 |", "|---|---|---|---|---|---|---|---|"]
        for m, j in GJ.items():
            S.append(f"| {m} | {j['n_road']:,} | {100 * j['road_frac']:.0f}% | {j['thick_mm'].get('p50', np.nan):.1f} | "
                     f"{j['s_max_m'].get('p50', np.nan):.3f} | {j['normal_err_deg'].get('p50', np.nan):.1f} | "
                     f"{j['dist_abs_cm'].get('p50', np.nan):.1f} | {j['opacity'].get('p50', np.nan):.2f} |")
        S.append("")

    # ---------- 04: đường học E3
    logs = dict(x.split("=", 1) for x in a.e3log)
    rows = {m: [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] for m, p in logs.items() if Path(p).exists()}
    if rows:
        keys = [("medrel", "ảnh train: sai số tương đối trung vị ED vs D*", 100, "%"),
                ("e3_thick_p50_m", "độ dày trung vị Gaussian mặt đường", 1000, "mm"),
                ("e3_normal_err_p50_deg", "lệch pháp tuyến trung vị", 1, "°"),
                ("e3_dist_abs_p50_m", "cách mặt đường trung vị", 100, "cm"),
                ("e3_n_road", "số Gaussian mặt đường", 1e-6, "triệu"),
                ("e3_flat", "loss dẹt (chưa nhân λ)", 1, ""), ("e3_normal", "loss pháp tuyến (chưa nhân λ)", 1, ""),
                ("e3_anchor", "loss neo (chưa nhân λ)", 1, "")]
        fig, ax = plt.subplots(2, 4, figsize=(20, 8))
        for x_, (key, title, s_, unit) in zip(ax.ravel(), keys):
            for m, rr in rows.items():
                pts = [(r["step"], r[key] * s_) for r in rr if key in r]
                if pts:
                    x_.plot(*zip(*pts), "-o", ms=3, label=m, color=col(m))
            x_.set_title(f"{title} ({unit})" if unit else title)
            x_.set_xlabel("bước")
            x_.grid(alpha=0.3)
            x_.legend()
        fig.tight_layout()
        fig.savefig(d4 / "e3_training.png", dpi=90)
        plt.close(fig)

    # ---------- bảng PSNR
    if rows_psnr:
        import csv
        with open(out / "per_frame.csv", "w", newline="") as fcsv:
            w = csv.DictWriter(fcsv, fieldnames=list(rows_psnr[0].keys()))
            w.writeheader()
            w.writerows(rows_psnr)
        S += ["## Frame eval (trung bình)", "", "| camera | model | PSNR vùng đường (dB) | PSNR toàn ảnh (dB) | "
              "0–10 m sai >15% |", "|---|---|---|---|---|"]
        for cam in cams:
            rr = [r for r in rows_psnr if r["camera"] == cam]
            for m in models:
                S.append(f"| {cam} | {m} | {np.nanmean([r[f'psnr_road_{m}'] for r in rr]):.2f} | "
                         f"{np.nanmean([r[f'psnr_full_{m}'] for r in rr]):.2f} | "
                         f"{100 * np.nanmean([r.get(f'bad10_{m}', np.nan) for r in rr]):.1f}% |")
        S.append("")
    (out / "summary.md").write_text("\n".join(S), encoding="utf-8")
    print("\n".join(S))
    print(f"Đã ghi {out}")


# ---------------------------------------------------------------------------
# 3) clips: mỗi (model, camera) 1 video 2x2 + số liệu từng frame
NAMES = {"base": "Baseline (SplatAD)", "e2": "E2 (road depth loss)", "e3": "E3 (depth loss + road geometry)",
         "e3_nd": "E3 without depth loss"}
SEG_COLOR = np.array([40, 120, 255], np.float32)      # màu phủ mask đường
BAD_COLOR = np.array([255, 30, 30], np.float32)       # pixel đường sai >15%


def road_depth_err(dep, dstar, mask, dmin=0.5, dmax=40.0):
    """Sai số độ sâu chỉ trên pixel đường có D* (ground truth độc lập từ lidar eval) trong [dmin, dmax]."""
    ok = mask & np.isfinite(dstar) & (dstar >= dmin) & (dstar <= dmax) & np.isfinite(dep)
    rel = np.full(dstar.shape, np.nan, np.float32)
    rel[ok] = np.abs(dep[ok] - dstar[ok]) / dstar[ok]
    near = ok & (dstar <= 10)
    return rel, {"n_px": int(ok.sum()), "absrel": float(np.nanmean(rel[ok])) if ok.any() else float("nan"),
                 "bad15": float((rel[ok] > 0.15).mean()) if ok.any() else float("nan"),
                 "n_px_0_10": int(near.sum()),
                 "bad15_0_10": float((rel[near] > 0.15).mean()) if near.any() else float("nan")}


def colorbar_strip(w, h, f):
    import matplotlib
    t = np.linspace(0, 1, w)[None, :].repeat(h, 0)
    bar = (matplotlib.colormaps["inferno"](t)[..., :3] * 255).astype(np.uint8)
    im = Image.new("RGB", (w + 120, h + 4), (0, 0, 0))
    im.paste(Image.fromarray(bar), (40, 2))
    dr = ImageDraw.Draw(im)
    dr.text((2, 0), f"{DMIN:g} m", font=f, fill=(255, 255, 255))
    dr.text((w + 46, 0), f"{DMAX:g} m (log)", font=f, fill=(255, 255, 255))
    return np.asarray(im)


def put_text(img, lines, f, xy=(8, 6), color=(255, 255, 0), dy=None):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    x, y = xy
    dy = dy or int(f.size * 1.3)
    for ln in lines:
        for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1)):
            dr.text((x + ox, y + oy), ln, font=f, fill=(0, 0, 0))
        dr.text((x, y), ln, font=f, fill=color)
        y += dy
    return np.asarray(im)


def fmt(v, spec, unit=""):
    return "n/a" if v is None or not np.isfinite(v) else f"{v:{spec}}{unit}"


def cmd_clips(a):
    import csv
    import imageio.v2 as iio

    raw, out = a.raw, a.out
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in a.models if (raw / m).exists()]
    common_lb = next((m for m in models if any((raw / m).glob("*/common"))), None)
    assert common_lb, "Không model nào được render với --common"
    C = raw / common_lb
    cams = [c for c in a.cameras if (C / c / "frames.json").exists()] if a.cameras else \
        [d.name for d in sorted(C.iterdir()) if (d / "common").exists()]
    rows, summ = [], []
    for cam in cams:
        FC = json.loads((C / cam / "frames.json").read_text())["frames"]
        for m in models:
            fj = raw / m / cam / "frames.json"
            if not fj.exists():
                print(f"[bỏ qua] {m}/{cam}: chưa render")
                continue
            FM = json.loads(fj.read_text())["frames"]
            assert [x["file"] for x in FM] == [x["file"] for x in FC], f"{m}/{cam}: frame không khớp với {common_lb}"
            n = len(FM)
            # lượt 1: số liệu từng frame
            per = []
            for k in range(n):
                g = load_img(C / cam / "gt" / f"{k:03d}.png")
                r = load_img(raw / m / cam / "rgb_s0" / f"{k:03d}.png", (g.shape[1], g.shape[0]))
                cm = np.load(C / cam / "common" / f"{k:03d}.npz")
                mk = cm["mask"].astype(bool) if bool(cm["has_mask"]) else None
                dep = np.load(raw / m / cam / "depth" / f"{k:03d}.npy").astype(np.float32)
                ds_ = cm["dstar_eval"].astype(np.float32)
                hh, ww = min(dep.shape[0], ds_.shape[0]), min(dep.shape[1], ds_.shape[1])
                rel, st = road_depth_err(dep[:hh, :ww], ds_[:hh, :ww],
                                         mk[:hh, :ww] if mk is not None else np.zeros((hh, ww), bool), a.dmin, a.dmax)
                mk_img = None
                if mk is not None:
                    mk_img = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255).resize((g.shape[1], g.shape[0]),
                                                                                            Image.NEAREST)) > 127
                rec = {"model": m, "camera": cam, "k": k, "split": FM[k]["split"], "file": Path(FM[k]["file"]).name,
                       "psnr_road": psnr_masked(r, g, mk_img), "psnr_full": psnr_masked(r, g, np.ones(g.shape[:2], bool)),
                       **{f"depth_{kk}": v for kk, v in st.items()}}
                per.append(rec)
            rows += per

            def agg(rr):
                npx = sum(x["depth_n_px"] for x in rr)
                w = [x["depth_n_px"] for x in rr if np.isfinite(x["depth_absrel"])]
                return {"frames": len(rr),
                        "psnr_road": float(np.nanmean([x["psnr_road"] for x in rr])) if rr else float("nan"),
                        "psnr_full": float(np.nanmean([x["psnr_full"] for x in rr])) if rr else float("nan"),
                        # theo pixel: frame nhiều pixel đường có trọng số lớn hơn
                        "absrel": float(np.average([x["depth_absrel"] for x in rr if np.isfinite(x["depth_absrel"])],
                                                   weights=w)) if sum(w) else float("nan"),
                        "bad15": float(sum(x["depth_bad15"] * x["depth_n_px"] for x in rr if x["depth_n_px"]) / npx)
                        if npx else float("nan")}
            se = agg([x for x in per if x["split"] == "eval"])
            sa = agg(per)
            summ.append({"model": m, "camera": cam, **{f"eval_{k}": v for k, v in se.items()},
                         **{f"all_{k}": v for k, v in sa.items()}})

            # lượt 2: video
            name = f"{a.scene}_{m}_{cam}.mp4"
            F, Fs, Fh = font(a.font), font(max(12, a.font - 6)), font(a.font + 2)
            wr = iio.get_writer(out / name, fps=a.fps, codec="libx264", quality=a.quality, macro_block_size=1)
            for k in range(n):
                rec = per[k]
                g = load_img(C / cam / "gt" / f"{k:03d}.png")
                H, W = g.shape[:2]
                r = load_img(raw / m / cam / "rgb_s0" / f"{k:03d}.png", (W, H))
                cm = np.load(C / cam / "common" / f"{k:03d}.npz")
                has = bool(cm["has_mask"])
                mk = cm["mask"].astype(bool)
                dep = np.load(raw / m / cam / "depth" / f"{k:03d}.npy").astype(np.float32)
                ds_ = cm["dstar_eval"].astype(np.float32)
                hh, ww = min(dep.shape[0], ds_.shape[0], mk.shape[0]), min(dep.shape[1], ds_.shape[1], mk.shape[1])
                rel, _ = road_depth_err(dep[:hh, :ww], ds_[:hh, :ww], mk[:hh, :ww], a.dmin, a.dmax)
                # ô 1: ảnh thật
                t1 = put_text(g, ["Ground-truth RGB"], F)
                # ô 2: ảnh thật + mask đường
                seg = g.astype(np.float32)
                if has:
                    mki = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
                    seg[mki] = 0.5 * seg[mki] + 0.5 * SEG_COLOR
                t2 = put_text(seg.clip(0, 255).astype(np.uint8),
                              ["Ground-truth RGB + road segmentation (SegFormer)" if has else
                               "Ground-truth RGB (no road mask for this frame)"], F)
                # ô 3: render + PSNR đường
                t3 = put_text(r, [f"Render RGB  |  road PSNR {fmt(rec['psnr_road'], '.2f', ' dB')}",
                                  f"full-image PSNR {fmt(rec['psnr_full'], '.2f', ' dB')}"], F)
                # ô 4: độ sâu + sai số độ sâu vùng đường
                drgb = depth_rgb(dep).astype(np.float32)
                bad = np.zeros(dep.shape, bool)
                bad[:hh, :ww] = np.nan_to_num(rel, nan=0) > 0.15
                drgb[bad] = 0.45 * drgb[bad] + 0.55 * BAD_COLOR
                drgb = np.asarray(Image.fromarray(drgb.clip(0, 255).astype(np.uint8)).resize((W, H), Image.NEAREST))
                t4 = put_text(drgb, [
                    "Render depth map  (red = road pixel with error >15%)",
                    f"road depth error ({a.dmin:g}-{a.dmax:g} m): AbsRel {fmt(100 * rec['depth_absrel'], '.1f', '%')}"
                    f"  |  >15%: {fmt(100 * rec['depth_bad15'], '.1f', '%')}",
                    f"0-10 m road: >15%: {fmt(100 * rec['depth_bad15_0_10'], '.1f', '%')}"], F)
                cb = colorbar_strip(min(260, W // 3), 14, Fs)
                y0, x0 = H - cb.shape[0] - 6, W - cb.shape[1] - 6
                t4 = t4.copy()
                t4[y0:y0 + cb.shape[0], x0:x0 + cb.shape[1]] = cb
                grid = np.concatenate([np.concatenate([t1, t2], 1), np.concatenate([t3, t4], 1)], 0)
                # thanh tiêu đề
                bar = np.zeros((a.font * 2 + 14, grid.shape[1], 3), np.uint8)
                bar = put_text(bar, [f"Scene {a.scene}  |  {NAMES.get(m, m)}  |  {cam}  |  frame {k + 1}/{n} "
                                     f"({rec['split']}{'' if rec['split'] == 'eval' else ', seen in training'})",
                                     f"mean over eval frames:  road PSNR {fmt(se['psnr_road'], '.2f', ' dB')}  |  "
                                     f"road depth AbsRel {fmt(100 * se['absrel'], '.1f', '%')}  |  "
                                     f">15% error {fmt(100 * se['bad15'], '.1f', '%')}"],
                              Fh if a.font >= 16 else F, xy=(10, 4), color=(255, 255, 255), dy=a.font + 6)
                fr = np.concatenate([bar, grid], 0)
                fr = np.pad(fr, ((0, (-fr.shape[0]) % 2), (0, (-fr.shape[1]) % 2), (0, 0)))
                wr.append_data(fr)
                if k == a.still:
                    Image.fromarray(fr).save(out / name.replace(".mp4", f"_frame{k:03d}.jpg"), quality=90)
            wr.close()
            print(f"[{m}/{cam}] {n} frame -> {out / name}  (eval: PSNR đường {se['psnr_road']:.2f} dB, "
                  f"AbsRel {100 * se['absrel']:.1f}%, sai >15% {100 * se['bad15']:.1f}%)", flush=True)

    if rows:
        with open(out / "per_frame_metrics.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with open(out / "clips_summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summ[0].keys()))
            w.writeheader()
            w.writerows(summ)
        S = [f"# Clip scene {a.scene}: {len(summ)} video ({len(models)} model x {len(cams)} camera)", "",
             "Bố cục: ảnh thật | ảnh thật + mask đường (SegFormer) / render RGB + PSNR vùng đường | độ sâu render + sai "
             "số độ sâu vùng đường (đỏ = pixel đường sai >15%).",
             f"Sai số độ sâu chỉ tính trên pixel đường có D* trong {a.dmin:g}–{a.dmax:g} m; D* = tia camera cắt bản đồ độ "
             "cao dựng từ lidar **eval** (độc lập với dữ liệu train). Frame `train` là frame model đã thấy khi train; "
             "số liệu đánh giá (NVS) lấy trung bình trên frame `eval`.", "",
             "| camera | model | video | PSNR đường (dB) | PSNR toàn ảnh (dB) | AbsRel độ sâu đường | sai >15% |",
             "|---|---|---|---|---|---|---|"]
        for s in summ:
            S.append(f"| {s['camera']} | {s['model']} | [{a.scene}_{s['model']}_{s['camera']}.mp4]"
                     f"({a.scene}_{s['model']}_{s['camera']}.mp4) | {fmt(s['eval_psnr_road'], '.2f')} | "
                     f"{fmt(s['eval_psnr_full'], '.2f')} | {fmt(100 * s['eval_absrel'], '.1f', '%')} | "
                     f"{fmt(100 * s['eval_bad15'], '.1f', '%')} |")
        S += ["", "Trung bình trên frame eval. Số liệu từng frame: `per_frame_metrics.csv`; cả frame train: "
              "`clips_summary.csv` (cột `all_*`)."]
        (out / "README.md").write_text("\n".join(S) + "\n", encoding="utf-8")
        print("\n".join(S))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--load-config", required=True, type=Path)
    r.add_argument("--label", required=True)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--prior", type=Path, default=None, help="road_prior.npz của lần train E3")
    r.add_argument("--masks", type=Path, default=None)
    r.add_argument("--camera", nargs="+", default=["front_camera"])
    r.add_argument("--split", choices=["all", "train", "eval"], default="eval")
    r.add_argument("--shifts", type=float, nargs="+", default=[0, 1, 2])
    r.add_argument("--ds", type=int, default=2)
    r.add_argument("--band", type=float, default=0.3)
    r.add_argument("--max-frames", type=int, default=0)
    r.add_argument("--dstar-pose", choices=["viewmat", "c2w"], default="viewmat",
                    help="Pose tính D*: viewmat gsplat đã render (mặc định) / c2w dataset (cách đo trước 12/2026)")
    r.add_argument("--frame-step", type=int, default=1)
    r.add_argument("--data-root", type=Path, default=None)
    r.add_argument("--common", action="store_true", help="Ghi thêm ảnh thật, D*, lidar, mask (chỉ cần cho 1 model)")
    c = sub.add_parser("compose")
    c.add_argument("--raw", required=True, type=Path)
    c.add_argument("--models", nargs="+", required=True)
    c.add_argument("--prior", type=Path, default=None)
    c.add_argument("--e3log", action="append", default=[], help="nhãn=e2_log.jsonl")
    c.add_argument("--shifts", type=float, nargs="+", default=[0, 1, 2])
    c.add_argument("--fps", type=int, default=4)
    c.add_argument("--out", required=True, type=Path)
    v = sub.add_parser("clips", help="Mỗi (model, camera) 1 video 2x2 + PSNR / sai số độ sâu vùng đường từng frame")
    v.add_argument("--raw", required=True, type=Path, help="Thư mục render (render --split all --shifts 0)")
    v.add_argument("--models", nargs="+", required=True)
    v.add_argument("--cameras", nargs="*", default=None, help="Mặc định: mọi camera đã render")
    v.add_argument("--scene", default="084")
    v.add_argument("--dmin", type=float, default=0.5)
    v.add_argument("--dmax", type=float, default=40.0, help="Chỉ tính sai số độ sâu với D* trong [dmin, dmax] m")
    v.add_argument("--fps", type=int, default=5)
    v.add_argument("--quality", type=int, default=7)
    v.add_argument("--font", type=int, default=20)
    v.add_argument("--still", type=int, default=20, help="Lưu thêm 1 ảnh jpg ở frame này (-1: không)")
    v.add_argument("--out", required=True, type=Path)
    rm = sub.add_parser("remask", help="Ghi lại mask đường trong common/*.npz (cắt, không kéo giãn) cho bản render cũ")
    rm.add_argument("--raw", required=True, type=Path, help="Thư mục render --common của 1 model, vd clips_raw/base")
    rm.add_argument("--masks", required=True, type=Path)
    a = ap.parse_args()
    if a.cmd == "render":
        if 0 not in a.shifts:
            a.shifts = [0.0] + a.shifts
        cmd_render(a)
    elif a.cmd == "clips":
        cmd_clips(a)
    elif a.cmd == "remask":
        cmd_remask(a)
    else:
        cmd_compose(a)


if __name__ == "__main__":
    main()
