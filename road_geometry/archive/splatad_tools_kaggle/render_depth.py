"""Render ảnh RGB + bản đồ ĐỘ SÂU của SplatAD cho một hoặc nhiều camera, theo thứ tự thời gian (cả frame train lẫn eval),
kèm độ sâu lidar thật chiếu vào ảnh để đo độ chính xác.

Chạy BẰNG PYTHON CỦA MÔI TRƯỜNG neurad-studio (cần GPU):
    python render_depth.py --load-config .../pandaset-084/splatad/<thời gian>/config.yml --out /tmp/depth_084 \\
        --camera front_camera left_camera right_camera

Kết quả: mỗi camera một thư mục <out>/<camera>/ gồm:
    frames.json                      thông tin từng frame: train/eval, thời gian, nội tham số K, file ảnh gốc
    gt/000.png                       ảnh thật của camera
    shift0/rgb/000.png               ảnh SplatAD render đúng vị trí xe
    shift0/depth/000.npy             độ sâu SplatAD (mét, float16, H×W) = khoảng cách dọc trục nhìn của camera
    shift3/rgb|depth/...             như trên nhưng camera dịch ngang 3 m (dịch làn, không có ảnh/lidar thật)
    shift0/acc/000.png               độ đục tích luỹ của tia camera (0..255 = 0..1)
    shift0/depth_median/000.npy      độ sâu TRUNG VỊ camera: nơi độ đục tích luỹ chạm 0.5 (NaN nếu không chạm)
    lidar/000.npz                    điểm lidar thật chiếu vào ảnh: u, v (pixel), d (độ sâu, mét), và cho CHẨN ĐOÁN:
        lr_gt, lr_raw, lr_acc, lr_med   tia lidar thật đi qua điểm đó, model render lại: khoảng cách thật,
                                        sum(w_i r_i) (đúng đại lượng loss lidar dùng khi train), độ đục, khoảng cách trung vị
        cw                              độ đục tích luỹ của tia CAMERA tới độ sâu f*d, f = SURF_FACTORS
        cmed                            độ sâu trung vị camera tại pixel đó

Độ sâu SplatAD: gsplat render "ED" = độ sâu kỳ vọng sum(w_i z_i)/sum(w_i), z = toạ độ theo trục nhìn camera.
Vùng không có Gaussian (bầu trời) được gán độ sâu lớn nhất của ảnh.

Đường cong độ đục W(Z) của tia camera = tổng trọng số alpha-blending của các Gaussian có độ sâu < Z
(render thêm 1 lần với "màu" của Gaussian = [z_i < Z_1, ..., z_i < Z_K]). Từ đó biết tại điểm lidar thật:
    W(0.85 d) >= 0.5  -> có vật/Gaussian thừa chắn PHÍA TRƯỚC mặt đường
    W(1.15 d) <  0.5  -> mặt đường gần như TRONG SUỐT với camera (tia đi xuyên qua)
"""
import argparse
import json
import os
import sys
import time
import traceback
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

import numpy as np
import torch
import yaml
from PIL import Image

OPACITY_Z = np.geomspace(0.8, 200.0, 64)          # các mốc độ sâu (m) của đường cong độ đục, cách nhau ~9%
SURF_FACTORS = (0.7, 0.85, 1.0, 1.15, 1.3)         # đo độ đục tích luỹ của tia camera tới f * d_lidar


def load_pipeline(load_config: Path, data_root):
    """Nạp model; sửa đường dẫn checkpoint theo vị trí thật của config.yml (giống render_eval.py)."""
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(load_config.read_text(), Loader=yaml.Loader)
    run_dir = load_config.resolve().parent
    cfg.output_dir = run_dir.parents[2]
    cfg.experiment_name = run_dir.parents[1].name
    cfg.method_name = run_dir.parents[0].name
    cfg.timestamp = run_dir.name
    if data_root is not None:
        cfg.pipeline.datamanager.dataparser.data = data_root
    patched = Path(f"/tmp/_render_depth_config_{os.getpid()}.yml")   # theo PID: chạy song song không ghi đè nhau
    patched.write_text(yaml.dump(cfg), "utf8")
    _, pipeline, ckpt, step = eval_setup(patched)
    print(f"Đã nạp checkpoint {ckpt} (step {step})")
    return pipeline


def camera_frames(dm, camera_name):
    """Mọi ảnh của 1 camera trong tập train + eval, sắp theo thời gian."""
    frames = []
    for split, ds in (("train", dm.train_dataset), ("eval", dm.eval_dataset)):
        files = ds._dataparser_outputs.image_filenames
        for i, fn in enumerate(files):
            if Path(fn).parent.name != camera_name:
                continue
            t = float(ds.cameras.times[i].item()) if ds.cameras.times is not None else float(i)
            frames.append({"split": split, "idx": i, "file": str(fn), "time": t, "_ds": ds})
    frames.sort(key=lambda f: f["time"])
    return frames


def lidar_scans(dm):
    """Toàn bộ lần quét lidar (train + eval): (thời gian, điểm trong toạ độ world của model)."""
    scans = []
    for ds in (dm.train_lidar_dataset, dm.eval_lidar_dataset):
        l2w = ds.lidars.lidar_to_worlds  # [N, 3, 4]
        times = ds.lidars.times.view(-1)
        for i in range(len(ds)):
            pts = ds.point_clouds[i][:, :3].float()
            R, t = l2w[i, :3, :3].float(), l2w[i, :3, 3].float()
            scans.append((float(times[i]), (pts @ R.T + t).numpy(), None))
    scans.sort(key=lambda s: s[0])
    return scans


def model_lidar_scans(model, dm):
    """Cho model render lidar tại ĐÚNG các tia của mỗi lần quét thật (train + eval), giống lúc tính loss/eval lidar.

    Trả về list (thời gian, điểm world [N,3], dict dự đoán theo từng điểm), sắp theo thời gian:
        lr_gt   khoảng cách thật dọc tia lidar (m)
        lr_raw  sum(w_i r_i): đại lượng loss lidar so với lr_gt khi train (KHÔNG chia cho độ đục -> mặt mờ bị phạt)
        lr_acc  độ đục tích luỹ dọc tia lidar
        lr_med  khoảng cách trung vị (nơi độ đục chạm 0.5)
    """
    dev = model.device
    scans = []
    for split, ds, cache_name, n_cam in (("train", dm.train_lidar_dataset, "cached_lidar_train", len(dm.train_dataset)),
                                         ("eval", dm.eval_lidar_dataset, "cached_lidar_eval", len(dm.eval_dataset))):
        cache = getattr(dm, cache_name)
        lidars = deepcopy(ds.lidars).to(dev)
        for i in range(len(ds)):
            data = dict(cache[i])
            data["lidar"] = data["lidar"].to(dev)
            data["is_eval"] = True                      # không xáo trộn, giữ đủ điểm
            lid = lidars[i:i + 1]
            if lid.metadata is None:
                lid.metadata = {}
            lid.metadata["lidar_idx"] = i
            dm._add_metadata(lid, data, n_cam)
            sel = data["raster_pts_valid_depth_and_did_return"].reshape(-1)
            # dựng lại điểm 3D TRƯỚC khi render (model sửa cột thời gian của raster_pts tại chỗ khi bù rolling shutter)
            rp = data["raster_pts"].reshape(-1, data["raster_pts"].shape[-1])[sel].clone()
            az, el = torch.deg2rad(rp[:, 0]), torch.deg2rad(rp[:, 1])
            dirs = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], -1)
            v_local = data["linear_velocities_local"].reshape(-1, 3)[0].to(rp)
            p = dirs * rp[:, 2:3] + v_local[None] * rp[:, 3:4]          # bỏ bước khử chuyển động của xe
            l2w = lid.lidar_to_worlds[0].to(rp)
            pw = p @ l2w[:3, :3].T + l2w[:3, 3]
            with torch.no_grad():
                o = model.get_outputs(lid)
            extra = {"lr_gt": rp[:, 2],
                     "lr_raw": o["depth"].reshape(-1)[sel],
                     "lr_acc": o["accumulation"].reshape(-1)[sel],
                     "lr_med": o["median_depth"].reshape(-1)[sel]}
            extra = {k: v.float().cpu().numpy() for k, v in extra.items()}
            scans.append((float(lid.times.view(-1)[0]), pw.float().cpu().numpy(), extra))
            del o
    scans.sort(key=lambda s: s[0])
    e = np.concatenate([s[2]["lr_gt"] for s in scans]), np.concatenate([s[2]["lr_raw"] for s in scans])
    rel = np.abs(e[1] - e[0]) / np.maximum(e[0], 1e-3)
    print(f"Model render lidar: {len(scans)} lần quét, AbsRel trung vị (sum w r vs thật) = {np.median(rel):.3f}")
    return scans


class OpacityProbe:
    """Đường cong độ đục tích luỹ W(Z) dọc mỗi tia camera, Z = OPACITY_Z.

    Chặn lời gọi gsplat `rasterization` bên trong model SplatAD: thay đặc trưng của Gaussian bằng các kênh
    chỉ thị [z_i < Z_k] (z_i = độ sâu tâm Gaussian theo trục nhìn), render 1 lần rồi dừng (không chạy bộ giải mã CNN).
    Kênh k của ảnh render = sum_i T_i a_i [z_i < Z_k] = độ đục tích luỹ tới độ sâu Z_k.
    """

    class _Done(Exception):
        pass

    def __init__(self, model):
        self.mod = sys.modules[type(model).__module__]
        self.orig = self.mod.rasterization
        self.z = torch.tensor(OPACITY_Z, dtype=torch.float32, device=model.device)

    def __call__(self, model, camera):
        box, orig, z_th = {}, self.orig, self.z

        def hooked(*args, **kw):
            if args or "means" not in kw:
                return orig(*args, **kw)
            vm = kw["viewmats"].reshape(-1, 4, 4)[0]
            zc = kw["means"] @ vm[2, :3] + vm[2, 3]
            kw = dict(kw, colors=(zc[:, None] < z_th[None]).float(), render_mode="RGB")
            render, alpha, _ = orig(**kw)
            box["W"] = render[0]
            raise OpacityProbe._Done()

        self.mod.rasterization = hooked
        try:
            model.get_outputs_for_camera(deepcopy(camera))
        except OpacityProbe._Done:
            pass
        finally:
            self.mod.rasterization = orig
        return box["W"]          # [H, W, K], tăng dần theo k


def median_from_curve(W, z):
    """Độ sâu tại đó W(Z) chạm 0.5 (nội suy theo log Z). NaN nếu tia không bao giờ đủ đục."""
    reach = W >= 0.5
    hit = reach.any(-1)
    k = reach.float().argmax(-1)
    km1 = (k - 1).clamp_min(0)
    w1 = W.gather(-1, k[..., None])[..., 0]
    w0 = torch.where(k > 0, W.gather(-1, km1[..., None])[..., 0], torch.zeros_like(w1))
    lz = torch.log(z)
    lz0 = torch.where(k > 0, lz[km1], torch.full_like(w1, float(np.log(0.5))))
    t = ((0.5 - w0) / (w1 - w0).clamp_min(1e-6)).clamp(0, 1)
    med = torch.exp(lz0 + t * (lz[k] - lz0))
    return torch.where(hit, med, torch.full_like(med, float("nan")))


def curve_at(Wp, depth_targets):
    """Wp [N, K] (đường cong tại N pixel), depth_targets [N, F] -> W tại các độ sâu đó [N, F] (nội suy log Z)."""
    lz = np.log(OPACITY_Z)
    lt = np.log(np.clip(depth_targets, 1e-3, None))
    j = np.clip(np.searchsorted(lz, lt), 1, len(lz) - 1)
    w0 = np.take_along_axis(Wp, j - 1, 1)
    w1 = np.take_along_axis(Wp, j, 1)
    t = np.clip((lt - lz[j - 1]) / (lz[j] - lz[j - 1]), 0, 1)
    out = w0 + t * (w1 - w0)
    out[lt < lz[0]] = 0.0
    return out


def project_lidar(pts_w, c2w, K, W, H):
    """Chiếu điểm world vào ảnh. c2w theo quy ước nerfstudio/OpenGL (camera nhìn theo -z, y hướng lên).
    Trả về u, v, d (độ sâu dọc trục nhìn), chỉ số điểm gốc; giữ điểm gần nhất ở mỗi pixel."""
    R, t = c2w[:3, :3], c2w[:3, 3]
    pc = (pts_w - t) @ R            # = R^T (p - t)
    x, y, z = pc[:, 0], -pc[:, 1], -pc[:, 2]   # đổi sang OpenCV: x phải, y xuống, z tới trước
    idx = np.nonzero(z > 0.5)[0]
    x, y, z = x[idx], y[idx], z[idx]
    u = K[0, 0] * x / z + K[0, 2]
    v = K[1, 1] * y / z + K[1, 2]
    ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    m = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui, vi, z, idx = ui[m], vi[m], z[m], idx[m]
    # z-buffer: mỗi pixel giữ điểm gần nhất (lidar đặt cao hơn camera -> có thể thấy điểm bị che từ góc camera)
    order = np.argsort(z)
    ui, vi, z, idx = ui[order], vi[order], z[order], idx[order]
    _, first = np.unique(vi * W + ui, return_index=True)
    return ui[first].astype(np.int16), vi[first].astype(np.int16), z[first].astype(np.float32), idx[first]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--camera", nargs="+", default=["front_camera"],
                    help="Một hoặc nhiều thư mục camera PandaSet: front_camera front_left_camera front_right_camera "
                         "left_camera right_camera back_camera")
    ap.add_argument("--shifts", type=float, nargs="+", default=[0, 3], help="Các mức dịch làn (m). 0 = đúng vị trí xe")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = tất cả")
    ap.add_argument("--no-diagnose", action="store_true",
                    help="Bỏ phần chẩn đoán (lidar do model render + đường cong độ đục camera)")
    a = ap.parse_args()

    pipeline = load_pipeline(a.load_config, a.data_root)
    model, dm = pipeline.model, pipeline.datamanager
    model.eval()

    scans, probe = None, None
    if not a.no_diagnose:
        try:
            scans = model_lidar_scans(model, dm)
        except Exception:
            traceback.print_exc()
            print("CẢNH BÁO: không render được lidar bằng model -> dùng điểm lidar thô, bỏ chỉ số lidar của model")
        try:
            probe = OpacityProbe(model)
        except Exception:
            traceback.print_exc()
            print("CẢNH BÁO: không gắn được bộ đo độ đục -> bỏ đường cong độ đục camera")
    if scans is None:
        scans = lidar_scans(dm)
    print(f"{len(scans)} lần quét lidar")
    shift_sign = dm.eval_lidar_dataset.metadata.get("lane_shift_sign", 1)
    available = sorted({Path(f).parent.name for f in dm.train_dataset._dataparser_outputs.image_filenames})
    for cam_name in a.camera:
        if cam_name not in available:
            print(f"BỎ QUA camera '{cam_name}': không có trong model. Các camera có: {available}")
            continue
        render_camera(model, dm, cam_name, scans, shift_sign, a.out / cam_name, a.shifts, a.max_frames, probe)


def render_camera(model, dm, camera_name, scans, shift_sign, out, shifts, max_frames, probe=None):
    dev = model.device
    scan_times = np.array([s[0] for s in scans])
    frames = camera_frames(dm, camera_name)
    if max_frames:
        frames = frames[:max_frames]
    n_eval = sum(f["split"] == "eval" for f in frames)
    print(f"\n=== Camera {camera_name}: {len(frames)} frame ({len(frames) - n_eval} train, {n_eval} eval)")

    for sub in ["gt", "lidar", "shift0/acc", "shift0/depth_median"] + [f"shift{s:g}/{k}" for s in shifts for k in ("rgb", "depth")]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    meta, t0 = [], time.time()
    for k, f in enumerate(frames):
        ds, i = f["_ds"], f["idx"]
        cam = deepcopy(ds.cameras[i:i + 1]).to(dev)
        c2w = cam.camera_to_worlds[0].detach().cpu().numpy().astype(np.float64)

        # hướng dịch làn: vuông góc với hướng xe chạy, trên mặt phẳng ngang (giống pipeline eval của neurad-studio)
        vel = cam.metadata["velocities"][0] if cam.metadata and "velocities" in cam.metadata else None
        if vel is None or float(vel.norm()) < 1e-3:
            vel = torch.tensor([1.0, 0.0, 0.0], device=dev)   # xe đứng yên -> lấy trục x
        drive = vel / vel.norm()
        right = torch.cross(drive, torch.tensor([0.0, 0.0, 1.0], device=dev), dim=0)

        W_render = None
        for s in shifts:
            c = deepcopy(cam)
            if s:
                c.camera_to_worlds[..., :2, 3] += s * shift_sign * right[:2]
            with torch.no_grad():
                res = model.get_outputs_for_camera(c)
            rgb = (res["rgb"].clamp(0, 1) * 255).byte().cpu().numpy()
            depth = res["depth"][..., 0].float().cpu().numpy()
            Image.fromarray(rgb).save(out / f"shift{s:g}" / "rgb" / f"{k:03d}.png")
            np.save(out / f"shift{s:g}" / "depth" / f"{k:03d}.npy", depth.astype(np.float16))
            H, W_render = depth.shape
            if not s:
                acc = res["accumulation"][..., 0].clamp(0, 1).float().cpu().numpy()
                Image.fromarray((acc * 255).round().astype(np.uint8)).save(out / "shift0" / "acc" / f"{k:03d}.png")
            del res

        # đường cong độ đục của tia camera (đúng vị trí xe)
        Wc = None
        if probe is not None:
            try:
                Wc = probe(model, cam)
                if Wc.shape[:2] != (H, W_render):
                    raise RuntimeError(f"kích thước đường cong độ đục {tuple(Wc.shape)} khác ảnh {(H, W_render)}")
                dmed = median_from_curve(Wc, probe.z).cpu().numpy()
                np.save(out / "shift0" / "depth_median" / f"{k:03d}.npy", dmed.astype(np.float16))
            except Exception:
                traceback.print_exc()
                print("CẢNH BÁO: đo độ đục camera lỗi -> tắt cho các frame còn lại")
                probe, Wc = None, None

        # nội tham số theo độ phân giải đã render
        scale = W_render / float(cam.width.item())
        K = np.array([[float(cam.fx) * scale, 0, float(cam.cx) * scale],
                      [0, float(cam.fy) * scale, float(cam.cy) * scale],
                      [0, 0, 1]])

        gt = ds.get_numpy_image(i)[:H, :W_render, :3]
        if gt.shape[:2] != (H, W_render):
            gt = np.asarray(Image.fromarray(gt).resize((W_render, H)))
        Image.fromarray(gt).save(out / "gt" / f"{k:03d}.png")

        # lidar thật gần thời điểm chụp nhất
        j = int(np.argmin(np.abs(scan_times - f["time"])))
        u, v, d, pidx = project_lidar(scans[j][1], c2w, K, W_render, H)
        save = {"u": u, "v": v, "d": d}
        if scans[j][2] is not None:          # dự đoán của model theo chính tia lidar đi qua điểm đó
            save.update({kk: vv[pidx].astype(np.float32) for kk, vv in scans[j][2].items()})
        if Wc is not None:
            Wp = Wc[torch.as_tensor(v.astype(np.int64), device=Wc.device),
                    torch.as_tensor(u.astype(np.int64), device=Wc.device)].float().cpu().numpy()
            save["cw"] = curve_at(Wp, d[:, None] * np.array(SURF_FACTORS)[None]).astype(np.float16)
            save["cmed"] = dmed[v.astype(np.int64), u.astype(np.int64)].astype(np.float32)
        np.savez_compressed(out / "lidar" / f"{k:03d}.npz", **save)
        del Wc

        meta.append({"k": k, "split": f["split"], "idx": i, "file": f["file"], "time": f["time"],
                     "lidar_dt": float(scan_times[j] - f["time"]), "K": K.tolist(), "H": H, "W": W_render})
        if k % 10 == 0 or k == len(frames) - 1:
            print(f"  {k + 1}/{len(frames)} frame, {time.time() - t0:.0f}s, {len(d)} điểm lidar trong ảnh", flush=True)

    (out / "frames.json").write_text(json.dumps(
        {"camera": camera_name, "shifts": shifts, "lane_shift_sign": int(shift_sign),
         "surf_factors": list(SURF_FACTORS), "opacity_z": OPACITY_Z.tolist(), "frames": meta}, indent=1))
    print(f"Xong: {out}")


if __name__ == "__main__":
    main()
