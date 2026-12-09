"""Chẩn đoán lỗi độ sâu mặt đường gần xe trên một checkpoint SplatAD đã train, KHÔNG train lại (docs/03 mục 3).
Các hàm bản đồ độ cao / D* ở đây cũng là lõi của splatad_e2.py (train) và các công cụ đo.

Ba câu hỏi:
  1. Có bao nhiêu Gaussian tĩnh nằm DƯỚI mặt đường (nguyên nhân B': 300k `close_points` ngẫu nhiên lúc khởi tạo,
     lidar không phạt vì nằm sau bề mặt)? Tia camera trên mặt đường lấy bao nhiêu phần độ đục từ chúng?
     Tắt chúng đi thì độ sâu (và ảnh) thay đổi thế nào?
  2. Độ sâu KHÔNG LỆCH (giao tia với mặt phẳng của Gaussian, kiểu PGSR) khác ED của SplatAD bao nhiêu (nguyên nhân C)?
  3. Gaussian sát mặt đất dài / dẹt thế nào?

Độ sâu thật cho mặt đường ở MỌI pixel (cả vùng mù lidar) = cắt tia camera với BẢN ĐỒ ĐỘ CAO mặt đất dựng từ lidar gộp
của các lần quét train (mặt đường tĩnh: chỗ sát xe ở frame t đã được quét khi xe còn ở phía sau).

Chạy BẰNG PYTHON CỦA MÔI TRƯỜNG neurad-studio (cần GPU):
    python ground_probe.py --load-config .../config.yml --out /tmp/ground_084 --camera front_camera left_camera right_camera

Kết quả trong <out>/:
    ground_map.npz        bản đồ độ cao mặt đất (lưới cell m), quỹ đạo xe
    gaussians.json        thống kê Gaussian: dưới đất / sát đất / trên cao; độ đục, kích thước
    gaussians_sample.npz  mẫu ngẫu nhiên để vẽ histogram
    <camera>/frames.json
    <camera>/gt|rgb|rgb_ab/000.png   ảnh thật, ảnh render, ảnh render khi TẮT Gaussian dưới đất (độ phân giải / ds)
    <camera>/maps/000.npz  (float16, độ phân giải / ds)
        ed, ed_ab        độ sâu kỳ vọng sum(w z)/sum(w) (= độ sâu SplatAD), đầy đủ / tắt Gaussian dưới đất (NaN nếu alpha=0)
        dunb, dunb_ab    độ sâu không lệch: sum(w d_plane) / (sum(w n) . K^-1 p)
        acc, acc_ab      độ đục tích luỹ
        ug               phần độ đục của pixel do Gaussian dưới đất đóng góp (0..1)
        flat             độ dẹt trung bình theo trọng số: 1 - s_min/s_mid (1 = rất dẹt, pháp tuyến đáng tin)
        dstar            độ sâu mặt đất theo bản đồ độ cao (NaN nếu tia không chạm đất trong 80 m / ngoài bản đồ)
        lu, lv, ld       điểm lidar thật (lần quét gần nhất) chiếu vào ảnh, để kiểm tra dstar
"""
import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_depth import camera_frames, load_pipeline, project_lidar  # noqa: E402


# ---------------------------------------------------------------------------
# Bản đồ độ cao mặt đất
def build_ground_map(points, traj_xy, cell=0.5, pct=10.0, radius=40.0, min_pts=3, fill_m=3.0):
    """points: [N,3] world (z hướng lên). Mỗi ô lưới: phân vị thấp pct% của z (= mặt đất, bỏ xe/cây phía trên;
    lệch xuống ~1.3 sigma nhiễu lidar, vài cm -> sai số độ sâu tương đối ~ dh / chiều cao camera, cỡ 2%).
    Bỏ ô lệch so với lân cận (xe đỗ che hết đất, nhiễu dưới đất), lấp lỗ <= fill_m bằng ô gần nhất, làm mượt nhẹ."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    d, _ = cKDTree(traj_xy).query(points[:, :2], k=1, distance_upper_bound=radius)
    P = points[np.isfinite(d)]
    x0, y0 = P[:, 0].min() - cell, P[:, 1].min() - cell
    nx = int(np.ceil((P[:, 0].max() - x0) / cell)) + 2
    ny = int(np.ceil((P[:, 1].max() - y0) / cell)) + 2
    ix = ((P[:, 0] - x0) / cell).astype(np.int64)
    iy = ((P[:, 1] - y0) / cell).astype(np.int64)
    key = iy * nx + ix
    order = np.lexsort((P[:, 2], key))
    ks, zs = key[order], P[order, 2]
    uk, start, cnt = np.unique(ks, return_index=True, return_counts=True)
    ok = cnt >= min_pts
    zlow = zs[start + np.floor((cnt - 1) * pct / 100).astype(np.int64)]
    Hm = np.full(ny * nx, np.nan, np.float32)
    Hm[uk[ok]] = zlow[ok]
    Hm = Hm.reshape(ny, nx)
    n_raw = int(np.isfinite(Hm).sum())

    # bỏ ô lệch: so với phân vị 30% của vùng 9x9 ô xung quanh
    big = np.where(np.isfinite(Hm), Hm, 1e6)
    ref = ndimage.percentile_filter(big, 30, size=9)
    bad = np.isfinite(Hm) & ((ref > 1e5) | (Hm - ref > 0.3) | (ref - Hm > 0.5))
    Hm[bad] = np.nan

    # lấp lỗ nhỏ bằng ô gần nhất
    miss = ~np.isfinite(Hm)
    dist, (ii, jj) = ndimage.distance_transform_edt(miss, return_indices=True)
    Hf = Hm[ii, jj]
    Hf[dist * cell > fill_m] = np.nan

    # làm mượt có trọng số (bỏ qua NaN)
    w = np.isfinite(Hf).astype(np.float32)
    num = ndimage.gaussian_filter(np.nan_to_num(Hf), 1.0)
    den = ndimage.gaussian_filter(w, 1.0)
    Hs = np.where(w > 0, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    info = {"cell_m": cell, "pct": pct, "radius_m": radius, "nx": nx, "ny": ny, "n_cells_raw": n_raw,
            "n_cells_removed": int(bad.sum()), "n_cells_final": int(np.isfinite(Hs).sum()), "n_points": int(len(P))}
    return Hs, float(x0), float(y0), info


class HeightMap:
    """Tra độ cao mặt đất h(x, y) trên GPU (nội suy song tuyến; NaN ngoài bản đồ / gần ô trống)."""

    def __init__(self, Hm, x0, y0, cell, device):
        self.H = torch.as_tensor(Hm, dtype=torch.float32, device=device)[None, None]
        self.x0, self.y0, self.cell = x0, y0, cell
        self.ny, self.nx = Hm.shape

    def __call__(self, x, y):
        """x, y ở thiết bị bất kỳ (vd. điểm khởi tạo trên CPU khi bản đồ đã lên GPU) -> kết quả cùng thiết bị với x."""
        if x.device != self.H.device:
            return self(x.to(self.H.device), y.to(self.H.device)).to(x.device)
        gx = (x - self.x0) / self.cell - 0.5          # ô i có tâm tại x0 + (i + 0.5) cell
        gy = (y - self.y0) / self.cell - 0.5
        grid = torch.stack([2 * gx / (self.nx - 1) - 1, 2 * gy / (self.ny - 1) - 1], -1).reshape(1, 1, -1, 2)
        h = torch.nn.functional.grid_sample(self.H, grid.float(), mode="bilinear", align_corners=True,
                                            padding_mode="border")[0, 0, 0]
        out = (gx < 0) | (gy < 0) | (gx > self.nx - 1) | (gy > self.ny - 1)
        return torch.where(out.reshape(-1), torch.full_like(h, float("nan")), h).reshape(x.shape)


def pixel_rays(K, H, W, ds, device):
    """Pixel lấy mẫu cách ds (tâm pixel gốc ds*j + 0.5) -> hướng tia trong toạ độ camera OpenCV, thành phần z = 1."""
    u = torch.arange(0, W, ds, device=device, dtype=torch.float32) + 0.5
    v = torch.arange(0, H, ds, device=device, dtype=torch.float32) + 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    return torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)  # [h, w, 3]


def ground_depth(hm, c2w, rays_cv, s_min=0.5, s_max=80.0, n_steps=256, n_bisect=12):
    """Độ sâu (dọc trục nhìn) nơi tia camera cắt mặt đất h(x, y) lần đầu. c2w: nerfstudio/OpenGL [3,4] (torch)."""
    R, o = c2w[:3, :3], c2w[:3, 3]
    d_gl = torch.stack([rays_cv[..., 0], -rays_cv[..., 1], -rays_cv[..., 2]], -1)
    d = (d_gl.reshape(-1, 3) @ R.T)                                    # [M, 3] world, ứng với 1 m độ sâu
    M = d.shape[0]
    s = torch.as_tensor(np.geomspace(s_min, s_max, n_steps), dtype=torch.float32, device=d.device)

    def f(sv, idx=None):
        dd = d if idx is None else d[idx]
        p = o[None] + sv[:, None] * dd
        return p[:, 2] - hm(p[:, 0], p[:, 1])

    found = torch.zeros(M, dtype=torch.bool, device=d.device)
    lo = torch.full((M,), float("nan"), device=d.device)
    hi = lo.clone()
    prev = f(s[0].expand(M))
    for k in range(1, n_steps):
        cur = f(s[k].expand(M))
        cross = (~found) & (prev > 0) & (cur <= 0)
        lo[cross], hi[cross] = s[k - 1], s[k]
        found |= cross
        prev = cur
    idx = torch.nonzero(found).squeeze(-1)
    a, b = lo[idx], hi[idx]
    for _ in range(n_bisect):
        m = 0.5 * (a + b)
        above = f(m, idx) > 0
        a = torch.where(above, m, a)
        b = torch.where(above, b, m)
    out = torch.full((M,), float("nan"), device=d.device)
    out[idx] = 0.5 * (a + b)
    return out.reshape(rays_cv.shape[:2])


# ---------------------------------------------------------------------------
# Hình học Gaussian
def quat_to_rotmat(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def c2w_from_viewmat(vm):
    """viewmat gsplat (world -> camera OpenCV, [4, 4]) -> c2w kiểu nerfstudio/OpenGL [3, 4] (dùng cho ground_depth)."""
    vm = vm.detach().float()
    Rc = vm[:3, :3].T                                               # camera OpenCV -> world
    flip = torch.diag(torch.tensor([1.0, -1.0, -1.0], device=vm.device))
    return torch.cat([Rc @ flip, (-Rc @ vm[:3, 3])[:, None]], 1)


FRAME_TOL_M = 0.01


def world_frame_gap(means_render, means_param, ids, n_actors, n=20000):
    """Lệch lớn nhất (m) giữa tâm Gaussian TĨNH gsplat nhận khi render và tâm lưu trong model. ~0 nghĩa là viewmat là pose
    trong cùng hệ toạ độ world với bản đồ độ cao (D* theo viewmat đúng); lệch lớn nghĩa là SplatAD dời cả cảnh trước khi
    render, viewmat KHÔNG dùng trực tiếp được với bản đồ độ cao."""
    mr = means_render.detach().reshape(-1, 3)
    mp = means_param.detach().reshape(-1, 3)
    if mr.shape != mp.shape:
        return float("inf")
    static = torch.nonzero(ids.detach().reshape(-1) > n_actors - 0.5).reshape(-1)[:n]
    if static.numel() == 0:
        return 0.0
    return float((mr[static] - mp[static]).abs().max())


def check_world_frame(gap, where):
    if gap > FRAME_TOL_M:
        raise RuntimeError(
            f"[{where}] tâm Gaussian tĩnh lúc render lệch tâm lưu trong model {100 * gap:.1f} cm: SplatAD dời hệ toạ độ "
            f"trước khi render, nên viewmat không phải pose world và D* theo viewmat sẽ sai. Chạy lại với "
            f"--dstar-pose c2w (công cụ đo) / --e2-dstar-pose c2w (train) và báo lại để sửa cách lấy pose.")


def gaussian_geometry(means, quats, scales, viewmat):
    """Theo PGSR: pháp tuyến = trục ngắn nhất (quay về phía camera), d = khoảng cách có dấu từ camera tới mặt phẳng.
    Trả (n_cam [N,3], d [N], z [N], độ dẹt [N]). viewmat: world -> camera OpenCV [4,4]."""
    Rv, tv = viewmat[:3, :3], viewmat[:3, 3]
    mc = means @ Rv.T + tv
    R = quat_to_rotmat(quats)
    amin = scales.argmin(-1)
    n_w = R[torch.arange(R.shape[0], device=R.device), :, amin]
    n_c = n_w @ Rv.T
    n_c = torch.where(((n_c * mc).sum(-1) > 0)[:, None], -n_c, n_c)
    dist = (mc * n_c).sum(-1)
    srt = scales.sort(-1).values
    flat = 1 - srt[:, 0] / srt[:, 1].clamp_min(1e-8)
    return n_c, dist, mc[:, 2], flat


class Probe:
    """Chặn lời gọi gsplat `rasterization` (camera) bên trong model SplatAD.

    forward(cam, keep): chạy model bình thường (ra ảnh RGB qua bộ giải mã CNN) nhưng nhân độ đục Gaussian với `keep`.
    geom(cam, keep, ug): render 8 kênh hình học [n_cam(3), d_plane, z, độ dẹt, cờ dưới-đất] rồi dừng (không giải mã).
    """

    class _Done(Exception):
        pass

    def __init__(self, model):
        self.model = model
        self.mod = sys.modules[type(model).__module__]
        self.orig = self.mod.rasterization
        self.frame_gap = None      # world_frame_gap đo ở lần render đầu tiên (xem check_world_frame)

    def _note_frame(self, kw):
        if self.frame_gap is None:
            p = self.model.gauss_params
            self.frame_gap = world_frame_gap(kw["means"], p["means"], p["id"], int(self.model.dynamic_actors.n_actors))
            print(f"[probe] tâm Gaussian tĩnh lúc render lệch tâm lưu trong model: {100 * self.frame_gap:.3f} cm "
                  f"({'cùng hệ world, viewmat dùng được cho D*' if self.frame_gap <= FRAME_TOL_M else 'KHÁC hệ world'})",
                  flush=True)

    def viewmat(self, cam):
        """viewmat gsplat dùng cho `cam` (world -> camera OpenCV), dừng ngay ở lời gọi rasterization (không render)."""
        orig, box = self.orig, {}

        def hooked(*args, **kw):
            if args or "means" not in kw:
                return orig(*args, **kw)
            self._note_frame(kw)
            box["vm"] = kw["viewmats"].reshape(-1, 4, 4)[0].detach()
            raise Probe._Done()

        self._run(cam, hooked)
        return box["vm"]

    def dstar_c2w(self, cam, pose="viewmat", vm=None):
        """c2w [3, 4] (OpenGL) để tính D* cho ảnh render của `cam`: theo viewmat gsplat đã dùng (mặc định: cùng camera đã
        tạo ra ảnh độ sâu) hoặc c2w dataset ("c2w", cách đo của mọi số liệu trước 12/2026; hai cách lệch Bad15 <= 0,4 điểm)."""
        if pose == "c2w":
            return cam.camera_to_worlds[0].float()
        if vm is None:
            vm = self.viewmat(cam)
        check_world_frame(self.frame_gap if self.frame_gap is not None else 0.0, "probe")
        return c2w_from_viewmat(vm).to(cam.camera_to_worlds.device)

    def _run(self, cam, hooked):
        self.mod.rasterization = hooked
        try:
            return self.model.get_outputs_for_camera(deepcopy(cam))
        except Probe._Done:
            return None
        finally:
            self.mod.rasterization = self.orig

    def forward(self, cam, keep=None):
        orig = self.orig

        def hooked(*args, **kw):
            if keep is not None and not args and "opacities" in kw:
                assert kw["opacities"].shape[0] == keep.shape[0], (kw["opacities"].shape, keep.shape)
                kw = dict(kw, opacities=kw["opacities"] * keep)
            return orig(*args, **kw)

        return self._run(cam, hooked)

    def geom(self, cam, keep=None, ug=None):
        orig, box = self.orig, {}

        def hooked(*args, **kw):
            if args or "means" not in kw:
                return orig(*args, **kw)
            vm = kw["viewmats"].reshape(-1, 4, 4)[0]
            self._note_frame(kw)
            n_c, dist, z, flat = gaussian_geometry(kw["means"], kw["quats"], kw["scales"], vm)
            u = ug if ug is not None else torch.zeros_like(z)
            cols = torch.cat([n_c, dist[:, None], z[:, None], flat[:, None], u[:, None]], -1)
            kw2 = dict(kw, colors=cols, render_mode="RGB")
            if keep is not None:
                kw2["opacities"] = kw["opacities"] * keep
            render, alpha, _ = orig(**kw2)
            box.update(render=render[0], alpha=alpha[0, ..., 0], K=kw["Ks"].reshape(-1, 3, 3)[0], vm=vm.detach())
            raise Probe._Done()

        self._run(cam, hooked)
        out = split_geom(box["render"], box["alpha"], box["K"])
        out["vm"] = box["vm"]          # viewmat gsplat đã dùng (world -> camera OpenCV)
        return out


def split_geom(render, alpha, K):
    """Ảnh 8 kênh -> ED, độ sâu không lệch, độ dẹt, phần độ đục dưới đất (mọi thứ đã chia cho alpha khi cần)."""
    H, W = alpha.shape
    rays = pixel_rays(K, H, W, 1, alpha.device)
    a = alpha.clamp_min(1e-8)
    has = alpha > 1e-4
    nan = torch.full_like(alpha, float("nan"))
    ed = torch.where(has, render[..., 4] / a, nan)
    denom = (render[..., :3] * rays).sum(-1)                           # sum(w n) . K^-1 p  (âm: pháp tuyến hướng về camera)
    dunb = render[..., 3] / torch.where(denom.abs() > 1e-6, denom, torch.full_like(denom, -1e-6))
    dunb = torch.where(has & (denom < -1e-3 * a) & (dunb > 0), dunb.clamp(max=1e4), nan)
    return {"ed": ed, "dunb": dunb, "acc": alpha, "flat": torch.where(has, render[..., 5] / a, nan),
            "n_cam": render[..., :3] / a[..., None],          # pháp tuyến trộn theo độ đục (camera OpenCV, chưa chuẩn hoá)
            "ug": torch.where(has, render[..., 6] / a, torch.zeros_like(alpha))}


# ---------------------------------------------------------------------------
def scan_points(ds):
    """(thời gian, điểm world, gốc lidar world) cho mọi lần quét của một lidar dataset."""
    l2w = ds.lidars.lidar_to_worlds
    times = ds.lidars.times.view(-1)
    out = []
    for i in range(len(ds)):
        pts = ds.point_clouds[i][:, :3].float()
        R, t = l2w[i, :3, :3].float(), l2w[i, :3, 3].float()
        out.append((float(times[i]), (pts @ R.T + t).numpy(), t.numpy()))
    return out


def q(x, ps=(5, 25, 50, 75, 95)):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return {f"p{p}": float(np.percentile(x, p)) for p in ps} if len(x) else {}


def gaussian_stats(model, hm, traj_xy, below_thr, near_m=30.0, rng=np.random.default_rng(0)):
    from scipy.spatial import cKDTree
    p = model.gauss_params
    ids = p["id"].detach().reshape(-1)
    n_act = int(model.dynamic_actors.n_actors)
    static = ids > n_act - 0.5
    means = p["means"].detach()
    with torch.no_grad():
        h = hm(means[:, 0], means[:, 1])
    below = (h - means[:, 2]).cpu().numpy()
    st = static.cpu().numpy()
    opac = torch.sigmoid(p["opacities"].detach()).reshape(-1).cpu().numpy()
    sc = torch.exp(p["scales"].detach()).sort(-1).values.cpu().numpy()       # s_min, s_mid, s_max
    xy = means[:, :2].cpu().numpy()
    dtraj, _ = cKDTree(traj_xy).query(xy, k=1)
    near = st & (dtraj < near_m) & np.isfinite(below)
    ug = st & np.isfinite(below) & (below > below_thr)
    ground = near & (np.abs(below) <= 0.3)
    above = near & (below < -0.3)

    def grp(m):
        return {"n": int(m.sum()), "opacity_sum": float(opac[m].sum()), "opacity": q(opac[m]),
                "s_max_m": q(sc[m, 2]), "aspect_max_mid": q(sc[m, 2] / np.maximum(sc[m, 1], 1e-8))}

    S = {"n_gaussians": int(len(ids)), "n_static": int(st.sum()), "n_actors": n_act,
         "n_static_on_map": int((st & np.isfinite(below)).sum()), "below_threshold_m": below_thr, "near_traj_m": near_m,
         "underground_all": grp(ug), "underground_near_traj": grp(ug & near), "ground_layer_near_traj": grp(ground),
         "above_ground_near_traj": grp(above), "depth_below_ground_m_underground": q(below[ug], (5, 25, 50, 75, 95, 99)),
         "ground_layer_frac_smax_gt_1m": float(np.mean(sc[ground, 2] > 1.0)) if ground.any() else None,
         "ground_layer_frac_smax_gt_3m": float(np.mean(sc[ground, 2] > 3.0)) if ground.any() else None}
    S["underground_frac_of_static_on_map"] = S["underground_all"]["n"] / max(S["n_static_on_map"], 1)
    S["underground_opacity_share_near_traj"] = S["underground_near_traj"]["opacity_sum"] / max(
        sum(S[k]["opacity_sum"] for k in ("underground_near_traj", "ground_layer_near_traj", "above_ground_near_traj")), 1e-9)

    idx = np.nonzero(near | ug)[0]
    if len(idx) > 400_000:
        idx = rng.choice(idx, 400_000, replace=False)
    sample = {"below": below[idx].astype(np.float32), "opacity": opac[idx].astype(np.float16),
              "s_max": sc[idx, 2].astype(np.float16), "aspect": (sc[idx, 2] / np.maximum(sc[idx, 1], 1e-8)).astype(np.float16),
              "xy": xy[idx].astype(np.float32), "near": near[idx]}
    return S, sample, torch.as_tensor(ug, device=means.device)


def to16(x):
    return x.float().cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--camera", nargs="+", default=["front_camera", "left_camera", "right_camera"])
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--ds", type=int, default=2, help="Lưu bản đồ/ảnh ở độ phân giải 1/ds (lấy mẫu cách ds pixel)")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = tất cả")
    ap.add_argument("--dstar-pose", choices=["viewmat", "c2w"], default="viewmat",
                    help="Pose tính D*: viewmat gsplat đã render (mặc định) / c2w dataset (cách đo trước 12/2026)")
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--below", type=float, default=0.5, help="Gaussian có tâm thấp hơn mặt đất quá ngưỡng này (m) = dưới đất")
    ap.add_argument("--cell", type=float, default=0.5, help="Kích thước ô bản đồ độ cao (m)")
    ap.add_argument("--map-split", choices=["train", "eval", "all"], default="train",
                    help="Lần quét lidar dùng dựng bản đồ độ cao. 'eval' = độc lập với dữ liệu train (dùng khi model "
                         "được giám sát bằng bản đồ dựng từ lidar train, ví dụ E2)")
    ap.add_argument("--split", choices=["all", "train", "eval"], default="all", help="Chỉ đo các frame camera thuộc split này")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    pipeline = load_pipeline(a.load_config, a.data_root)
    model, dm = pipeline.model, pipeline.datamanager
    model.eval()
    dev = model.device

    # ---- bản đồ độ cao mặt đất từ lidar gộp (mặc định các lần quét TRAIN)
    t0 = time.time()
    train_scans = scan_points(dm.train_lidar_dataset)
    eval_scans = scan_points(dm.eval_lidar_dataset)
    all_scans = sorted(train_scans + eval_scans, key=lambda s: s[0])
    map_scans = {"train": train_scans, "eval": eval_scans, "all": all_scans}[a.map_split]
    assert map_scans, f"Không có lần quét lidar nào thuộc split '{a.map_split}'"
    traj = np.stack([s[2] for s in all_scans])
    cam_pos = []
    for ds_ in (dm.train_dataset, dm.eval_dataset):
        cam_pos.append(ds_.cameras.camera_to_worlds[:, :3, 3].numpy())
    traj_xy = np.concatenate([traj[:, :2]] + [c[:, :2] for c in cam_pos])
    Hm, x0, y0, minfo = build_ground_map(np.concatenate([s[1] for s in map_scans]), traj_xy, cell=a.cell)
    minfo["map_split"] = a.map_split
    hm = HeightMap(Hm, x0, y0, a.cell, dev)
    with torch.no_grad():
        hl = hm(torch.as_tensor(traj[:, 0], device=dev), torch.as_tensor(traj[:, 1], device=dev)).cpu().numpy()
    minfo["lidar_height_above_ground_m"] = q(traj[:, 2] - hl)
    print(f"Bản đồ độ cao: {minfo['n_cells_final']} ô {a.cell} m từ {minfo['n_points']} điểm lidar {a.map_split} "
          f"({time.time() - t0:.0f}s). Lidar cao hơn mặt đất (trung vị): "
          f"{minfo['lidar_height_above_ground_m'].get('p50', float('nan')):.2f} m")
    np.savez_compressed(a.out / "ground_map.npz", H=Hm, x0=x0, y0=y0, cell=a.cell, traj=traj.astype(np.float32))

    # ---- thống kê Gaussian
    S, sample, ug_mask = gaussian_stats(model, hm, traj_xy, a.below)
    S["ground_map"] = minfo
    (a.out / "gaussians.json").write_text(json.dumps(S, indent=1))
    np.savez_compressed(a.out / "gaussians_sample.npz", **sample)
    U = S["underground_all"]
    print(f"Gaussian tĩnh trên bản đồ: {S['n_static_on_map']:,}; DƯỚI mặt đất > {a.below} m: {U['n']:,} "
          f"({100 * S['underground_frac_of_static_on_map']:.1f}%), độ đục trung vị {U['opacity'].get('p50', float('nan')):.3f}; "
          f"phần tổng độ đục quanh quỹ đạo do Gaussian dưới đất: {100 * S['underground_opacity_share_near_traj']:.1f}%")
    keep = (~ug_mask).float()
    ugf = ug_mask.float()

    probe = Probe(model)
    available = sorted({Path(f).parent.name for f in dm.train_dataset._dataparser_outputs.image_filenames})
    scan_t = np.array([s[0] for s in all_scans])
    checked = False
    for cam_name in a.camera:
        if cam_name not in available:
            print(f"BỎ QUA camera '{cam_name}': không có trong model. Các camera có: {available}")
            continue
        out = a.out / cam_name
        for sub in ("gt", "rgb", "rgb_ab", "maps"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        frames = [f for f in camera_frames(dm, cam_name) if a.split in ("all", f["split"])][::a.frame_step]
        if a.max_frames:
            frames = frames[:a.max_frames]
        print(f"\n=== {cam_name}: {len(frames)} frame", flush=True)
        meta, t0 = [], time.time()
        for k, f in enumerate(frames):
            dset, i = f["_ds"], f["idx"]
            cam = deepcopy(dset.cameras[i:i + 1]).to(dev)
            with torch.no_grad():
                F = probe.forward(cam)
                Fab = probe.forward(cam, keep)
                G = probe.geom(cam, None, ugf)
                Gab = probe.geom(cam, keep, None)
            H, W = G["acc"].shape
            if not checked:     # ED tự tính phải trùng độ sâu của model
                dm_ = F["depth"][..., 0]
                m = torch.isfinite(G["ed"]) & (F["accumulation"][..., 0] > 0.5)
                rel = ((G["ed"][m] - dm_[m]).abs() / dm_[m].clamp_min(1e-3)).median().item()
                print(f"  kiểm tra: ED tự tính vs độ sâu model, sai lệch tương đối trung vị = {rel:.2e}")
                checked = True
            c2w = cam.camera_to_worlds[0].float()                 # pose dataset: chiếu lidar vào ảnh thật
            c2w_d = probe.dstar_c2w(cam, a.dstar_pose, G["vm"])   # pose tính D* cho ảnh độ sâu render
            sl = (slice(None, None, a.ds), slice(None, None, a.ds))
            # K ở độ phân giải render: lấy từ camera (giống render_depth.py)
            scale = W / float(cam.width.item())
            Knp = np.array([[float(cam.fx) * scale, 0, float(cam.cx) * scale],
                            [0, float(cam.fy) * scale, float(cam.cy) * scale], [0, 0, 1]])
            Kt = torch.as_tensor(Knp, dtype=torch.float32, device=dev)
            with torch.no_grad():
                dstar = ground_depth(hm, c2w_d, pixel_rays(Kt, H, W, a.ds, dev))

            def rgb8(x):
                return (x[sl].clamp(0, 1) * 255).byte().cpu().numpy()

            Image.fromarray(rgb8(F["rgb"])).save(out / "rgb" / f"{k:03d}.png")
            Image.fromarray(rgb8(Fab["rgb"])).save(out / "rgb_ab" / f"{k:03d}.png")
            gt = dset.get_numpy_image(i)[:H, :W, :3]
            if gt.shape[:2] != (H, W):
                gt = np.asarray(Image.fromarray(gt).resize((W, H)))
            Image.fromarray(gt[::a.ds, ::a.ds]).save(out / "gt" / f"{k:03d}.png")

            Kds = Knp.copy()
            Kds[:2] /= a.ds
            hd, wd = dstar.shape
            j = int(np.argmin(np.abs(scan_t - f["time"])))
            lu, lv, ld, _ = project_lidar(all_scans[j][1], c2w.cpu().numpy().astype(np.float64), Kds, wd, hd)
            np.savez_compressed(out / "maps" / f"{k:03d}.npz",
                                ed=to16(G["ed"][sl]), ed_ab=to16(Gab["ed"][sl]), dunb=to16(G["dunb"][sl]),
                                dunb_ab=to16(Gab["dunb"][sl]), acc=to16(G["acc"][sl]), acc_ab=to16(Gab["acc"][sl]),
                                ug=to16(G["ug"][sl]), flat=to16(G["flat"][sl]), dstar=to16(dstar), lu=lu, lv=lv, ld=ld)
            meta.append({"k": k, "split": f["split"], "idx": i, "time": f["time"], "file": f["file"],
                         "K_render": Knp.tolist(), "H": H, "W": W, "ds": a.ds, "lidar_dt": float(scan_t[j] - f["time"])})
            del F, Fab, G, Gab
            if k % 10 == 0 or k == len(frames) - 1:
                print(f"  {k + 1}/{len(frames)} frame, {time.time() - t0:.0f}s", flush=True)
        (out / "frames.json").write_text(json.dumps({"camera": cam_name, "frames": meta}, indent=1))
    print(f"\nXong: {a.out}")


if __name__ == "__main__":
    main()
