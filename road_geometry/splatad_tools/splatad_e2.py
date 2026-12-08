"""Train SplatAD với ràng buộc độ sâu / hình học mặt đường (model chốt r13, docs/03). Không sửa mã nguồn neurad-studio:
script này vá lớp SplatADModel / SplatADPipeline trong tiến trình rồi gọi đúng lệnh train gốc của nerfstudio.

Bản đồ độ cao mặt đất dựng từ lidar train gộp (ground_probe.build_ground_map, ô 0,5 m). Ô đường: tia camera qua pixel
mask đường SegFormer (road_masks.py) cắt bản đồ -> bỏ phiếu cho ô đó; bản đồ nâng cho khớp điểm lidar trên ô đường
(<out>/road_prior.npz). D* = độ sâu nơi tia camera cắt bản đồ, kể cả vùng mù lidar. Gaussian "mặt đường" = Gaussian tĩnh
trên ô đường, tâm cách mặt đất ≤ --e3-band m.

Bốn thành phần của r13, mỗi cái bật/tắt riêng được (ablation: base = tắt hết, r1 = (1)+(2)+(3), r15 = r1 + (4a)):
  (1) Loss độ sâu D* (--e2-depth-loss): λ · mean |log ED − log D*| trên pixel mask đường của ảnh train (ED = độ sâu
      SplatAD). Đạo hàm theo trọng số Gaussian i là (z_i − ED)/Σw -> phạt thẳng phần trọng số rơi ra SAU mặt đường.
  (2) Bỏ `close_points` khởi tạo nằm dưới mặt đất (--e2-drop-ug-init): 300k điểm ngẫu nhiên trong hộp cảnh, một nửa nằm
      dưới đất, lidar không bao giờ phạt chúng.
  (3) Hình học Gaussian mặt đường:
        dẹt        mean relu(log s_min − log floor)          (--e3-flat; trục mỏng nhất -> floor 3 mm, không đặt 0)
        pháp tuyến mean (1 − |n_i · n_road(x_i)|)            (--e3-normal; n_i = trục mỏng nhất, n_road từ độ dốc bản đồ)
  (4) Chống lỗi dịch làn:
        (4a) độ rộng: mean relu(log s_k − log s_max), k = 2 trục lớn (--e3-extent, s_max = --e3-extent-max), áp cho
             Gaussian tĩnh trên ô đường có tâm ≤ mặt đất + e3_band (dải mặt đường VÀ mọi hạt bên dưới). Lý do: ED lấy
             độ sâu theo tâm hạt; hạt rộng làm tâm trung bình lệch về phía camera khi nhìn ngang (lanecheck/).
        (4b) camera ảo (--vc): dịch camera train vừa dùng sang ngang ±U(vc_min, vc_max) m, render ED phần tĩnh, phạt
             MỘT PHÍA phần ED xa hơn (1 + vc_margin) D* trên ô đường (không phạt gần hơn: vật che thật ở góc ảo).
  Mọi loss dùng cùng lịch tăng dần (--e2-start, --e2-ramp). Độ đục MCMC giữ nguyên mức phạt của SplatAD.

Cách chạy (Python của môi trường neurad-studio, trong thư mục neurad-studio); phần sau `--` là lệnh train gốc; cờ của
r13 xem lanecheck/train.sh hoặc server/paper_run.py:

    python splatad_e2.py --e2-masks road_masks_084.npz --e2-out <thư mục log> <cờ> -- \
        splatad --output-dir ... --max-num-iterations 30001 ... pandaset-data --data .../pandaset --sequence 084

Checkpoint ra có định dạng y hệt SplatAD gốc -> render_eval.py, render_depth.py, ground_probe.py nạp được bình thường.
D* (camera thật và camera ảo) tính từ đúng camera gsplat đã render (viewmat) trên bản đồ đã nâng; camera ảo lấy độ dịch
từ RNG riêng. Checkpoint r1, r13 đã train dùng hành vi cũ, tái lập bằng --e2-dstar-pose c2w --e2-dstar-offset False
--vc-seed -1 (Bad15 lệch <= 0,4 điểm, server_results/lanecheck/out/vm_*). Giới hạn: bỏ qua rolling shutter.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ground_probe import (HeightMap, build_ground_map, c2w_from_viewmat, check_world_frame,  # noqa: E402
                          ground_depth, quat_to_rotmat, world_frame_gap)

_CTX = {}      # datamanager bắt được lúc pipeline dựng (model được dựng SAU datamanager, cần camera cho E3)


# ---------------------------------------------------------------------------
# Phần lõi (không phụ thuộc nerfstudio -> kiểm thử được độc lập)
def lidar_world_points(lidars, point_clouds):
    """Điểm lidar train (có phản hồi) trong toạ độ world + vị trí lidar. Giống cách SplatADPipeline lấy seed points."""
    thr = float(getattr(lidars, "valid_lidar_distance_threshold", 1e9) or 1e9)
    pts, origins = [], []
    for l2w, pc in zip(lidars.lidar_to_worlds, point_clouds):
        l2w = l2w.float()
        p = pc[:, :3].float()
        p = p[p.norm(dim=-1) < thr]
        pts.append((p @ l2w[:3, :3].T + l2w[:3, 3]).numpy())
        origins.append(l2w[:3, 3].numpy())
    return np.concatenate(pts), np.stack(origins)


class GroundPrior:
    """Bản đồ độ cao mặt đất. `hm`: chỉ trong vùng có lidar (NaN ngoài) -> dùng cho D* và mask lớp mặt đường.
    `hm_full`: lấp toàn bộ bằng ô gần nhất + nới rộng `pad_m` mỗi phía -> chỉ dùng để lọc điểm khởi tạo ngẫu nhiên."""

    def __init__(self, pts, origins, cell=0.5, pad_m=60.0, device="cpu"):
        from scipy import ndimage
        Hm, x0, y0, info = build_ground_map(pts, origins[:, :2], cell=cell)
        assert np.isfinite(Hm).any(), "Bản đồ độ cao rỗng (không có điểm lidar train?)"
        miss = ~np.isfinite(Hm)
        _, (ii, jj) = ndimage.distance_transform_edt(miss, return_indices=True)
        p = int(round(pad_m / cell))
        full = np.pad(Hm[ii, jj], p, mode="edge")
        self.cell, self.Hm, self.x0, self.y0 = cell, Hm, x0, y0
        self.full, self.fx0, self.fy0 = full, x0 - p * cell, y0 - p * cell
        h_lidar = origins[:, 2] - HeightMap(Hm, x0, y0, cell, "cpu")(
            torch.as_tensor(origins[:, 0]), torch.as_tensor(origins[:, 1])).numpy()
        info["lidar_height_above_ground_m_p50"] = float(np.nanmedian(h_lidar))
        self.info = info
        self.to(device)

    def to(self, device):
        self.hm = HeightMap(self.Hm, self.x0, self.y0, self.cell, device)
        self.hm_full = HeightMap(self.full, self.fx0, self.fy0, self.cell, device)
        self.device = device
        return self


def filter_close_points(static_pts, n_close, hm_full, margin=0.5):
    """static_pts [N, 6] (x, y, z, r, g, b): n_close dòng cuối là `close_points` ngẫu nhiên của SplatAD.
    Bỏ những điểm trong số đó có z thấp hơn mặt đất quá `margin` m. Trả (tensor mới, số điểm bỏ)."""
    n_close = min(int(n_close), static_pts.shape[0])
    if n_close <= 0:
        return static_pts, 0
    head, close = static_pts[:-n_close], static_pts[-n_close:]
    with torch.no_grad():
        h = hm_full(close[:, 0].float(), close[:, 1].float())
    under = torch.isfinite(h) & (close[:, 2] < h - margin)
    return torch.cat([head, close[~under]], 0), int(under.sum())


def block_rays(K, H, W, ds, device):
    """Hướng tia (camera OpenCV, z = 1) qua TÂM các khối ds x ds của ảnh gốc: pixel (ds*j + ds/2, ds*i + ds/2).
    Lưới này trùng với F.interpolate(align_corners=False) khi phóng về độ phân giải render bất kỳ."""
    u = torch.arange(0, W // ds, device=device, dtype=torch.float32) * ds + ds / 2
    v = torch.arange(0, H // ds, device=device, dtype=torch.float32) * ds + ds / 2
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    return torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)


def resize_target(dstar, valid, H, W):
    """D* [h, w] (NaN = không có) + valid [h, w] -> độ phân giải render (H, W). Song tuyến cho D*, chỉ giữ pixel mà cả
    4 mẫu lân cận đều hợp lệ (không trộn giá trị qua mép mask)."""
    if dstar.shape == (H, W):
        return dstar, valid
    d = torch.nan_to_num(dstar.float(), nan=0.0)[None, None]
    v = valid.float()[None, None]
    d2 = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    v2 = F.interpolate(v, size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0.999
    return d2, v2


def depth_log_l1(pred, dstar, valid):
    """mean |log pred − log D*| trên pixel hợp lệ; kèm thống kê để theo dõi (sai số tương đối trung vị, % báo xa ≥ 1,5×)."""
    m = valid & torch.isfinite(pred) & (pred > 0)
    if int(m.sum()) < 64:
        return None, {}
    p, g = pred[m].clamp_min(0.05), dstar[m].clamp_min(0.05)
    loss = (torch.log(p) - torch.log(g)).abs().mean()
    with torch.no_grad():
        rel = ((p - g).abs() / g)
        st = {"n": int(m.sum()), "medrel": float(rel.median()), "far": float((p >= 1.5 * g).float().mean())}
    return loss, st


def vc_lateral(c2w, vel):
    """Hướng ngang vuông góc hướng chạy (world, |.| = 1): vel x z_up; không có vận tốc thì dùng trục x của camera."""
    up = torch.tensor([0.0, 0.0, 1.0], device=c2w.device)
    v = vel.reshape(-1)[:3].float() if vel is not None else None
    if v is None or float(v[:2].norm()) < 1e-3:
        v = torch.cross(up, c2w[:3, 0].float(), dim=0)          # trục x camera (OpenGL) -> hướng "tiến" giả
    v = torch.stack([v[0], v[1], v.new_zeros(())])
    r = torch.cross(v / v.norm().clamp_min(1e-8), up, dim=0)
    return r / r.norm().clamp_min(1e-8)


@torch.no_grad()
def vc_target(hm, road_map, K, H, W, c2w, ds, dmin, dmax):
    """D* [H, W] + valid cho camera ảo: tia cắt bản đồ độ cao, điểm chạm nằm trên Ô ĐƯỜNG, dmin < D* <= dmax.
    Không có mask SegFormer cho góc ảo -> dùng ô đường của prior (vật che chỉ làm ED GẦN hơn, loss một phía bỏ qua)."""
    rays = block_rays(K, H, W, ds, c2w.device)
    dstar = ground_depth(hm, c2w, rays, s_max=max(80.0, dmax * 2))
    d = torch.stack([rays[..., 0], -rays[..., 1], -rays[..., 2]], -1) @ c2w[:3, :3].T
    g = c2w[:3, 3] + torch.nan_to_num(dstar)[..., None] * d
    valid = torch.isfinite(dstar) & (dstar > dmin) & (dstar <= dmax)
    valid &= torch.nan_to_num(road_map(g[..., 0], g[..., 1])) > 0.5
    return resize_target(dstar, valid, H, W)


def vc_one_sided(ed, acc, dstar, valid, margin, acc_min):
    """mean relu(log ED − log((1 + margin) D*)) trên pixel hợp lệ: chỉ phạt ED XA hơn mặt đường (trọng số lọt ra sau).
    Không phạt ED gần hơn (vật che thật ở góc ảo: xe đỗ, cột). Trả (loss | None, thống kê)."""
    m = valid & torch.isfinite(ed) & (acc > acc_min) & (ed > 0)
    if int(m.sum()) < 64:
        return None, {}
    p, g = ed[m].clamp_min(0.05), dstar[m].clamp_min(0.05)
    loss = torch.relu(torch.log(p) - torch.log(g) - float(np.log1p(margin))).mean()
    with torch.no_grad():
        st = {"n": int(m.sum()), "far15": float((p > 1.15 * g).float().mean()),
              "near15": float((p < 0.85 * g).float().mean())}
    return loss, st


def e3_enabled(cfg):
    """Có loss hình học Gaussian mặt đường nào bật không (dẹt, pháp tuyến, độ rộng)."""
    return bool(getattr(cfg, "e3_flat", 0) or getattr(cfg, "e3_normal", 0) or getattr(cfg, "e3_extent", 0))


def needs_road(cfg):
    """Có cần dựng ô đường (RoadPrior) không: loss hình học hoặc camera ảo."""
    return e3_enabled(cfg) or bool(getattr(cfg, "vc", 0))


class E2:
    """Trạng thái E2 gắn vào model (model._e2)."""

    def __init__(self, cfg, prior):
        self.cfg, self.prior = cfg, prior
        self.masks = None
        if cfg.depth_loss or needs_road(cfg):
            assert cfg.masks and Path(cfg.masks).exists(), f"Thiếu file mask đường: {cfg.masks}"
            z = np.load(cfg.masks)
            self.masks = {k: z[k] for k in z.files}
        self.files = self.cams = None
        self.cache = {}
        self.log = {"n": 0, "loss": 0.0, "medrel": 0.0, "far": 0.0, "px": 0}
        self.next_print = 0
        self.history = []
        self.init_removed = 0
        self.init_done = False
        self.road = None          # RoadPrior (ô đường + bản đồ đã nâng)
        self.e3_last = None       # thống kê E3 của bước gần nhất được ghi log
        self.vc_log = {"n": 0, "loss": 0.0, "far15": 0.0, "near15": 0.0, "px": 0, "shift": 0.0, "fail": 0}
        self.vc_err = None
        self.vc_fail_total = 0
        # RNG riêng cho camera ảo (--vc-seed >= 0): không tiêu số ngẫu nhiên của RNG chung (chọn ảnh train, nhiễu MCMC),
        # để run có và không có camera ảo chỉ khác nhau đúng ở loss VC. -1 = dùng RNG chung như r13 đã train.
        seed = int(getattr(cfg, "vc_seed", -1))
        self.vc_gen = torch.Generator().manual_seed(seed) if seed >= 0 else None
        self.frame_gap = None     # world_frame_gap đo ở bước train đầu tiên (--e2-dstar-pose viewmat)
        self.vm_missing = 0       # số bước muốn D* theo viewmat nhưng không bắt được viewmat (dùng tạm c2w dataset)

    # --- dữ liệu camera train (gán sau khi pipeline dựng xong datamanager)
    def set_cameras(self, files, cameras):
        files = [str(f) for f in files]
        if self.files == files:          # đã gán lúc dựng model (E3) -> giữ cache D*
            return
        self.cache = {}
        self.files = files
        self.cams = cameras
        keys = [self.key(i) for i in range(len(self.files))]
        hit = sum(k in self.masks for k in keys) if self.masks is not None else 0
        print(f"[E2] {len(self.files)} ảnh train, {hit} ảnh có mask đường")
        if self.masks is not None and hit == 0:
            raise RuntimeError(f"[E2] Không ảnh train nào khớp mask. Ví dụ khoá ảnh: {keys[:3]}; "
                               f"khoá trong file mask: {list(self.masks)[:3]}")

    def key(self, i):
        p = Path(self.files[i])
        return f"{p.parent.name}__{p.stem}"

    def dstar_map(self, device=None):
        """Bản đồ độ cao để tính D* (camera thật và camera ảo). Mặc định (--e2-dstar-offset True) và khi đã có RoadPrior:
        bản đồ RoadPrior (đã nâng cho khớp lidar mặt đường), cùng bề mặt với loss hình học. Chưa có RoadPrior (lúc bỏ
        phiếu ô đường, hoặc run chỉ bật loss độ sâu) hoặc --e2-dstar-offset False (r1, r13 đã train): GroundPrior.hm
        (phân vị 10%, thấp hơn lidar mặt đường ~1,2 cm)."""
        if getattr(self.cfg, "dstar_offset", False) and self.road is not None:
            if device is not None and self.road.device != device:
                self.road.to(device)
            return self.road.hm
        if device is not None and self.prior.device != device:
            self.prior.to(device)
        return self.prior.hm

    @torch.no_grad()
    def target(self, i, device, vm=None):
        """(D* [h, w] float16, valid [h, w] bool) ở độ phân giải /ds của ảnh gốc, tính 1 lần cho mỗi ảnh train.
        vm: viewmat gsplat dùng ở bước này (--e2-dstar-pose viewmat) -> tia đi từ đúng camera đã render; None -> c2w dataset.
        Tính lại khi tâm camera theo viewmat dịch > 1 cm so với lần tính trước (vd. camera optimizer đang bật)."""
        c2w = c2w_from_viewmat(vm.to(device)) if vm is not None else None
        hit = self.cache.get(i)
        if hit is not None and (c2w is None or (hit[2] is not None and float((hit[2] - c2w[:3, 3]).norm()) < 0.01)):
            return hit[0], hit[1]
        ds = self.cfg.ds
        cam = self.cams[i]
        H, W = int(cam.height.item()), int(cam.width.item())
        K = torch.tensor([[float(cam.fx), 0, float(cam.cx)], [0, float(cam.fy), float(cam.cy)], [0, 0, 1]],
                         device=device)
        rays = block_rays(K, H, W, ds, device)
        if c2w is None:
            c2w = cam.camera_to_worlds.reshape(3, 4).float().to(device)
        dstar = ground_depth(self.dstar_map(device), c2w, rays, s_max=max(80.0, self.cfg.dmax * 2))
        m = self.masks.get(self.key(i)) if self.masks is not None else None
        if m is None:
            valid = torch.zeros_like(dstar, dtype=torch.bool)
        else:
            m = torch.as_tensor(m, device=device)
            h, w = dstar.shape
            m = m[:h, :w]
            if m.shape != (h, w):    # ảnh khác cỡ dự kiến -> co mask cho khớp
                m = F.interpolate(m.float()[None, None], size=(h, w), mode="nearest")[0, 0] > 0.5
            valid = m & torch.isfinite(dstar) & (dstar > self.cfg.dmin) & (dstar <= self.cfg.dmax)
        self.cache[i] = (dstar.half(), valid, c2w[:3, 3].clone() if vm is not None else None)
        return self.cache[i][0], self.cache[i][1]

    def ramp(self, step):
        c = self.cfg
        if step < c.start:
            return 0.0
        return min(1.0, (step - c.start + 1) / max(c.ramp, 1))

    def weight(self, step):
        return self.cfg.lam * self.ramp(step)

    def depth_loss(self, depth, cam_idx, step, vm=None):
        w = self.weight(step)
        if w <= 0:
            return None
        pred = depth[..., 0] if depth.dim() == 3 else depth
        if getattr(self.cfg, "dstar_pose", "c2w") == "viewmat" and vm is None:
            self.vm_missing += 1
            if self.vm_missing in (1, 100, 10000):
                print(f"[E2] CẢNH BÁO: --e2-dstar-pose viewmat nhưng không bắt được viewmat ({self.vm_missing} lần), "
                      f"D* tạm dùng c2w dataset", flush=True)
        dstar, valid = self.target(int(cam_idx), pred.device, vm)
        if not bool(valid.any()):
            return None
        d2, v2 = resize_target(dstar, valid, *pred.shape)
        loss, st = depth_log_l1(pred, d2, v2)
        if loss is None:
            return None
        L = self.log
        L["n"] += 1
        L["loss"] += float(loss.detach())
        L["medrel"] += st["medrel"]
        L["far"] += st["far"]
        L["px"] += st["n"]
        return w * loss

    def due(self, step):
        return step >= self.next_print

    def tick(self, step):
        """Gọi cuối mỗi get_loss_dict khi train: ghi log mỗi log_every bước."""
        if step >= self.next_print:
            self.flush(step)
            self.next_print = step + self.cfg.log_every

    def flush(self, step):
        L = self.log
        row = {"step": int(step)}
        if L["n"]:
            row.update({"images": L["n"], "loss": L["loss"] / L["n"], "medrel": L["medrel"] / L["n"],
                        "far": L["far"] / L["n"], "px_per_img": L["px"] / L["n"], "weight": self.weight(step)})
            print(f"[E2] bước {step}: {row['images']} ảnh, loss {row['loss']:.3f}, sai số tương đối trung vị "
                  f"{100 * row['medrel']:.1f}%, báo xa ≥1,5× {100 * row['far']:.1f}%, {row['px_per_img']:.0f} px/ảnh, "
                  f"λ {row['weight']:.3f}", flush=True)
        V = self.vc_log
        abort = None
        if V["n"] or V["fail"]:
            n = max(V["n"], 1)
            row.update({"vc_n": V["n"], "vc_loss": V["loss"] / n, "vc_far15": V["far15"] / n, "vc_near15": V["near15"] / n,
                        "vc_px": V["px"] / n, "vc_abs_shift_m": V["shift"] / n, "vc_fail": V["fail"],
                        "vc_fail_total": self.vc_fail_total})
            tries = V["n"] + V["fail"]
            max_frac = float(getattr(self.cfg, "vc_max_fail_frac", 1.0))
            if tries >= 20 and V["fail"] > max_frac * tries:
                abort = (f"[VC] {V['fail']}/{tries} lần render camera ảo lỗi trong {self.cfg.log_every} bước gần nhất "
                         f"(> {100 * max_frac:.0f}%, --vc-max-fail-frac): {self.vc_err}. Dừng train để không ra một run "
                         f"thực chất thiếu camera ảo; sửa lỗi rồi chạy lại lệnh train để train tiếp từ checkpoint.")
            print(f"[VC] bước {step}: {V['n']} camera ảo (dịch TB {row['vc_abs_shift_m']:.2f} m), loss {row['vc_loss']:.4f}, "
                  f"pixel đường báo XA >15%: {100 * row['vc_far15']:.1f}%, báo gần >15% (không phạt): "
                  f"{100 * row['vc_near15']:.1f}%, {row['vc_px']:.0f} px/ảnh"
                  + (f", {V['fail']} lần lỗi: {self.vc_err}" if V["fail"] else ""), flush=True)
            self.vc_log = {"n": 0, "loss": 0.0, "far15": 0.0, "near15": 0.0, "px": 0, "shift": 0.0, "fail": 0}
        if self.e3_last:
            row.update(self.e3_last)
            e = self.e3_last
            print(f"[E3] bước {step}: {e['e3_n_road']:,} Gaussian mặt đường, độ dày trung vị {1000 * e['e3_thick_p50_m']:.1f} mm, "
                  f"lệch pháp tuyến trung vị {e['e3_normal_err_p50_deg']:.1f}°, cách mặt đất trung vị "
                  f"{100 * e['e3_dist_abs_p50_m']:.1f} cm, loss dẹt/pháp tuyến {e['e3_flat']:.3f}/{e['e3_normal']:.3f}, "
                  f"hệ số {e['e3_ramp']:.2f}" + (
                      f", trục lớn (dải + dưới đất, {e['e3_smax_n']:,} hạt) trung vị {100 * e['e3_smax_p50_m']:.1f} cm, "
                      f"p99 {100 * e['e3_smax_p99_m']:.0f} cm, >10 cm {100 * e['e3_smax_gt10_frac']:.2f}% hạt, "
                      f">30 cm {e['e3_smax_gt30_n']:,} hạt, loss độ rộng {e['e3_extent']:.4f}"
                      if "e3_smax_p50_m" in e else ""), flush=True)
            self.e3_last = None
        if len(row) > 1:
            self.history.append(row)
            if self.cfg.out:
                Path(self.cfg.out).mkdir(parents=True, exist_ok=True)
                with open(Path(self.cfg.out) / "e2_log.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
        self.log = {"n": 0, "loss": 0.0, "medrel": 0.0, "far": 0.0, "px": 0}
        if abort:
            raise RuntimeError(abort)

    def e3_loss(self, means, log_scales, quats, ids, n_actors, step):
        """Loss hình học Gaussian mặt đường (dẹt, pháp tuyến, độ rộng) đã nhân λ · hệ số tăng dần. Trả dict (có thể rỗng)."""
        c, rp = self.cfg, self.road
        if rp is None or not e3_enabled(c):
            return {}
        r = self.ramp(step)
        log_now = self.due(step)
        if r <= 0 and not log_now:
            return {}
        sel = rp.select(means.detach(), ids, n_actors, c.e3_band)
        if int(sel.sum()) == 0:
            return {}
        T = e3_terms(means[sel], log_scales[sel], quats[sel], rp, c)
        sel_ext = None
        if c.e3_extent:
            # Tập của loss độ rộng: dải mặt đường + MỌI hạt bên dưới (trên ô đường). Hạt rộng nằm dưới dải ±e3_band
            # (tâm TB ~56 cm dưới đất ở pixel lỗi dịch làn, lanecheck/lane_center_check.py) bị lớp mặt đường che khỏi
            # camera thật nên loss ảnh không ràng buộc được.
            on_road, dz = rp.on_road(means.detach(), ids, n_actors)
            sel_ext = on_road & (dz <= c.e3_band)
            T["extent"] = extent_term(log_scales[sel_ext], c) if bool(sel_ext.any()) else log_scales.sum() * 0
        if log_now:
            with torch.no_grad():
                thick = torch.exp(log_scales[sel].detach().min(-1).values)
                sub = torch.randperm(thick.numel(), device=thick.device)[:200_000]
                self.e3_last = {"e3_n_road": int(sel.sum()), "e3_ramp": r,
                                "e3_thick_p50_m": float(thick[sub].median()),
                                "e3_normal_err_p50_deg": float(torch.rad2deg(torch.acos(T["_dot"][sub].clamp(0, 1))).median()),
                                "e3_dist_abs_p50_m": float(T["_dist"][sub].abs().median()),
                                "e3_flat": float(T["flat"].detach()), "e3_normal": float(T["normal"].detach())}
                if sel_ext is not None and bool(sel_ext.any()):      # thống kê trên đúng tập hạt loss độ rộng phạt
                    smax = torch.exp(log_scales[sel_ext].detach().max(-1).values)
                    sub2 = torch.randperm(smax.numel(), device=smax.device)[:200_000]
                    self.e3_last.update({"e3_smax_p50_m": float(smax[sub2].median()),
                                         "e3_smax_p99_m": float(torch.quantile(smax[sub2], 0.99)),
                                         "e3_smax_gt10_frac": float((smax > 0.10).float().mean()),
                                         "e3_smax_gt30_n": int((smax > 0.30).sum()),
                                         "e3_smax_n": int(smax.numel()),
                                         "e3_extent": float(T["extent"].detach())})
        out = {}
        for k, lam in (("flat", c.e3_flat), ("normal", c.e3_normal), ("extent", c.e3_extent)):
            if lam and r > 0 and k in T:
                out[f"e3_{k}_loss"] = lam * r * T[k]
        return out


# ---------------------------------------------------------------------------
# E3: mặt đường hình học
def ray_dirs_world(c2w, rays_cv):
    """Hướng tia world ứng với 1 m độ sâu (giống ground_depth): p = o + D* · d."""
    d_gl = torch.stack([rays_cv[..., 0], -rays_cv[..., 1], -rays_cv[..., 2]], -1)
    return d_gl @ c2w[:3, :3].T


def normal_grid(Hm, cell):
    """Pháp tuyến mặt đất từ độ dốc bản đồ (lấp NaN bằng ô gần nhất, làm mượt 1 ô). [3, ny, nx], NaN ngoài bản đồ."""
    from scipy import ndimage
    miss = ~np.isfinite(Hm)
    _, (ii, jj) = ndimage.distance_transform_edt(miss, return_indices=True)
    Hf = ndimage.gaussian_filter(Hm[ii, jj].astype(np.float64), 1.0)
    gy, gx = np.gradient(Hf, cell)
    n = np.stack([-gx, -gy, np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=0, keepdims=True)
    n[:, miss] = np.nan
    return n.astype(np.float32)


def fit_plane(x, y, z):
    """z = a x + b y + c (bình phương tối thiểu) -> (a, b, c), phần dư."""
    A = np.c_[x, y, np.ones_like(x)]
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return coef, z - A @ coef


class RoadPrior:
    """Ô đường + pháp tuyến trên lưới của bản đồ độ cao (cùng x0, y0, cell với GroundPrior.Hm; Hm đã nâng)."""

    def __init__(self, Hm, x0, y0, cell, road, normal, votes_road, votes_other, lidar_cnt, info, device="cpu"):
        self.Hm, self.x0, self.y0, self.cell = Hm, x0, y0, cell
        self.road, self.normal = road, normal
        self.votes_road, self.votes_other, self.lidar_cnt = votes_road, votes_other, lidar_cnt
        self.info = info
        self.to(device)

    def to(self, device):
        mk = lambda a: HeightMap(a, self.x0, self.y0, self.cell, device)  # noqa: E731
        self.hm = mk(self.Hm)
        self.road_map = mk(np.where(np.isfinite(self.Hm), self.road.astype(np.float32), np.nan))
        self.nmaps = [mk(self.normal[k]) for k in range(3)]
        self.device = device
        return self

    def normals(self, x, y):
        n = torch.stack([m(x, y) for m in self.nmaps], -1)
        return n / n.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def select(self, means, ids, n_actors, band):
        """Gaussian mặt đường: tĩnh, trên ô đường (nội suy > 0,5), tâm cách mặt đất ≤ band."""
        if self.device != means.device:
            self.to(means.device)
        h = self.hm(means[:, 0], means[:, 1])
        r = self.road_map(means[:, 0], means[:, 1])
        static = ids.reshape(-1) > n_actors - 0.5
        return static & torch.isfinite(h) & (torch.nan_to_num(r) > 0.5) & ((means[:, 2] - h).abs() <= band)

    @torch.no_grad()
    def on_road(self, means, ids, n_actors):
        """Gaussian tĩnh trên ô đường, KHÔNG giới hạn độ sâu; trả (mask, dz = tâm - mặt đất, m)."""
        if self.device != means.device:
            self.to(means.device)
        h = self.hm(means[:, 0], means[:, 1])
        r = self.road_map(means[:, 0], means[:, 1])
        static = ids.reshape(-1) > n_actors - 0.5
        ok = static & torch.isfinite(h) & (torch.nan_to_num(r) > 0.5)
        return ok, torch.nan_to_num(means[:, 2] - h, nan=0.0)

    def save(self, path, extra=None):
        np.savez_compressed(path, Hm=self.Hm, x0=self.x0, y0=self.y0, cell=self.cell, road=self.road,
                            normal=self.normal.astype(np.float16), votes_road=self.votes_road,
                            votes_other=self.votes_other, lidar_cnt=self.lidar_cnt,
                            info=json.dumps(self.info), **(extra or {}))


def load_road_prior(path, device="cpu"):
    """Đọc lại road_prior.npz (do lần train ghi) -> RoadPrior. Đọc được cả file của các run cũ (có thêm mảng điểm giả)."""
    z = np.load(path)
    return RoadPrior(z["Hm"], float(z["x0"]), float(z["y0"]), float(z["cell"]), z["road"], z["normal"].astype(np.float32),
                     z["votes_road"], z["votes_other"], z["lidar_cnt"], json.loads(str(z["info"])), device)


@torch.no_grad()
def build_road_prior(e2, prior, lidar_pts, cfg, device):
    """Ô đường (bỏ phiếu theo mask đường của mọi ảnh train) + bản đồ nâng cho khớp lidar mặt đường + pháp tuyến.
    e2: đã set_cameras + có mask."""
    Hm, x0, y0, cell = prior.Hm, prior.x0, prior.y0, prior.cell
    ny, nx = Hm.shape
    vr = torch.zeros(ny * nx, device=device)
    vo = torch.zeros(ny * nx, device=device)
    ds = cfg.ds
    n_img = 0
    for i in range(len(e2.files)):
        if e2.masks is None or e2.key(i) not in e2.masks:
            continue
        dstar, road = e2.target(i, device)
        dstar = dstar.float()
        cam = e2.cams[i]
        H, W = int(cam.height.item()), int(cam.width.item())
        K = torch.tensor([[float(cam.fx), 0, float(cam.cx)], [0, float(cam.fy), float(cam.cy)], [0, 0, 1]], device=device)
        c2w = cam.camera_to_worlds.reshape(3, 4).float().to(device)
        d = ray_dirs_world(c2w, block_rays(K, H, W, ds, device))
        ground = torch.isfinite(dstar) & (dstar > cfg.dmin) & (dstar <= cfg.dmax)
        p = c2w[:3, 3] + torch.nan_to_num(dstar)[..., None] * d
        ix = torch.floor((p[..., 0] - x0) / cell).long()
        iy = torch.floor((p[..., 1] - y0) / cell).long()
        inb = ground & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        flat = (iy * nx + ix)
        rm, om = inb & road, inb & ~road
        vr.index_add_(0, flat[rm], torch.ones(int(rm.sum()), device=device))
        vo.index_add_(0, flat[om], torch.ones(int(om.sum()), device=device))
        n_img += 1
    vr, vo = vr.reshape(ny, nx).cpu().numpy(), vo.reshape(ny, nx).cpu().numpy()
    road = np.isfinite(Hm) & (vr >= cfg.e3_min_votes) & (vr >= cfg.e3_road_frac * (vr + vo))

    # số điểm lidar thật sát mặt đất trong mỗi ô
    hm = HeightMap(Hm, x0, y0, cell, device)
    cnt = np.zeros(ny * nx, np.int64)
    dz = []
    for s in range(0, len(lidar_pts), 2_000_000):
        P = torch.as_tensor(lidar_pts[s:s + 2_000_000], device=device, dtype=torch.float32)
        h = hm(P[:, 0], P[:, 1])
        g = torch.isfinite(h) & ((P[:, 2] - h).abs() <= 0.15)
        ix = torch.floor((P[g, 0] - x0) / cell).long().clamp(0, nx - 1)
        iy = torch.floor((P[g, 1] - y0) / cell).long().clamp(0, ny - 1)
        fl = (iy * nx + ix).cpu().numpy()
        cnt += np.bincount(fl, minlength=ny * nx)
        dz.append((P[g, 2] - h[g]).cpu().numpy()[road.reshape(-1)[fl]][::7])
    cnt = cnt.reshape(ny, nx)
    # bản đồ lấy phân vị thấp (bỏ xe/cây) -> thấp hơn mặt đường thật một chút: đo lại bằng điểm lidar trên ô đường
    dz = np.concatenate(dz) if dz else np.zeros(0)
    offset = float(np.median(dz)) if len(dz) > 100 else 0.0

    normal = normal_grid(Hm, cell)
    yy, xx = np.nonzero(road)
    info = {"images_used": n_img, "n_road_cells": int(road.sum()), "road_area_m2": float(road.sum() * cell * cell),
            "map_offset_cm": 100 * offset,
            "road_cells_with_lidar_frac": float((road & (cnt > 0)).sum() / max(road.sum(), 1))}
    if len(yy) > 10:       # so sánh với ý tưởng ban đầu "một mặt phẳng cho cả đường"
        coef, res = fit_plane(x0 + (xx + 0.5) * cell, y0 + (yy + 0.5) * cell, Hm[yy, xx].astype(np.float64))
        tilt = np.degrees(np.arccos(np.clip(normal[2][road], -1, 1)))
        info.update({"single_plane_coef": coef.tolist(),
                     "single_plane_abs_residual_cm": {f"p{q}": float(np.percentile(np.abs(res) * 100, q)) for q in (50, 90, 99)},
                     "road_tilt_deg": {f"p{q}": float(np.nanpercentile(tilt, q)) for q in (50, 90, 99)}})
    return RoadPrior(Hm + np.float32(offset), x0, y0, cell, road, normal, vr.astype(np.float32), vo.astype(np.float32),
                     cnt.astype(np.int32), info, device)


def extent_term(log_scales, cfg):
    """Phạt 2 trục LỚN vượt e3_extent_max (m), trung bình trên các hạt đưa vào."""
    ext_max = float(np.log(getattr(cfg, "e3_extent_max", 0.10)))
    return torch.relu(log_scales.sort(-1).values[:, 1:] - ext_max).mean()


def e3_terms(means, log_scales, quats, rp, cfg):
    """Loss dẹt + pháp tuyến (chưa nhân λ) trên Gaussian mặt đường đã chọn, kèm khoảng cách tới mặt đất theo pháp tuyến
    và |cos| lệch pháp tuyến (chỉ để ghi log). Trả dict tensor."""
    floor = float(np.log(cfg.e3_floor))
    flat = torch.relu(log_scales.min(-1).values - floor).mean()
    xy = means[:, :2].detach()
    with torch.no_grad():
        n_r = rp.normals(xy[:, 0], xy[:, 1])
        h = rp.hm(xy[:, 0], xy[:, 1])
    R = quat_to_rotmat(quats)
    n_g = R[torch.arange(R.shape[0], device=R.device), :, log_scales.argmin(-1)]
    dot = (n_g * n_r).sum(-1).abs()
    normal = (1 - dot).mean()
    dist = (means[:, 2].detach() - h) * n_r[:, 2]
    return {"flat": flat, "normal": normal, "_dist": dist, "_dot": dot.detach()}


# ---------------------------------------------------------------------------
# Vá SplatAD
def install(cfg):
    from nerfstudio.models import splatad as S
    from nerfstudio.pipelines import splatad_pipeline as SP

    M, P = S.SplatADModel, SP.SplatADPipeline
    orig_pop, orig_create = M.populate_modules, M.create_gauss_param_dict
    orig_cam, orig_loss, orig_pipe = M.get_camera_outputs, M.get_loss_dict, P.__init__

    def populate_modules(self):
        meta = self.kwargs.get("metadata") or {}
        t0 = time.time()
        pts, origins = lidar_world_points(meta["lidars"], meta["point_clouds"])
        prior = GroundPrior(pts, origins, cell=cfg.cell)
        self._e2 = E2(cfg, prior)
        print(f"[E2] bản đồ độ cao: {prior.info['n_cells_final']} ô {cfg.cell} m từ {prior.info['n_points']} điểm lidar "
              f"train; lidar cao hơn mặt đất {prior.info['lidar_height_above_ground_m_p50']:.2f} m ({time.time() - t0:.0f}s)",
              flush=True)
        if cfg.depth_loss:
            self.config.output_depth_during_training = True     # cần ED khi train
        if needs_road(cfg):
            dm = _CTX.get("dm")
            if dm is None:
                raise RuntimeError("[E3] không lấy được datamanager khi dựng model (cần camera để dựng ô đường)")
            ds = dm.train_dataset
            self._e2.set_cameras(ds._dataparser_outputs.image_filenames, ds.cameras)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            t0 = time.time()
            rp = build_road_prior(self._e2, prior.to(dev), pts, cfg, dev)
            self._e2.road = rp
            if getattr(cfg, "dstar_offset", False):
                self._e2.cache = {}      # D* lúc bỏ phiếu ô đường tính trên bản đồ chưa nâng -> tính lại trên bản đồ RoadPrior
            inf = rp.info
            print(f"[E3] mặt đường: {inf['n_road_cells']:,} ô đường ({inf['road_area_m2']:.0f} m²) từ {inf['images_used']} ảnh; "
                  f"{100 * inf['road_cells_with_lidar_frac']:.1f}% ô có lidar thật; bản đồ nâng {inf['map_offset_cm']:.1f} cm "
                  f"cho khớp lidar mặt đường ({time.time() - t0:.0f}s)", flush=True)
            if "single_plane_abs_residual_cm" in inf:
                print(f"[E3] nếu coi cả đường là 1 mặt phẳng: lệch trung vị {inf['single_plane_abs_residual_cm']['p50']:.1f} cm, "
                      f"p90 {inf['single_plane_abs_residual_cm']['p90']:.1f} cm; độ nghiêng mặt đường p90 "
                      f"{inf['road_tilt_deg']['p90']:.1f}°", flush=True)
        orig_pop(self)
        print(f"[E2] khởi tạo: {self.num_points:,} Gaussian"
              + (f" (đã bỏ {self._e2.init_removed:,} close_points dưới mặt đất)" if cfg.drop_ug_init else ""), flush=True)

    def create_gauss_param_dict(self, dyn, static_list, flip_actors_at_init=True):
        e2 = getattr(self, "_e2", None)
        if e2 is not None and len(static_list) == 1 and not e2.init_done:
            e2.init_done = True
            if cfg.drop_ug_init:
                new, n = filter_close_points(static_list[0], int(self.config.n_far_points), e2.prior.hm_full,
                                             cfg.init_margin)
                e2.init_removed = n
                static_list = [new]
        return orig_create(self, dyn, static_list, flip_actors_at_init)

    def get_camera_outputs(self, camera):
        if not self.training:
            return orig_cam(self, camera)
        md = camera.metadata or {}
        self._e2_cam = md.get("cam_idx")
        self._e2_vm = None
        if getattr(cfg, "dstar_pose", "c2w") != "viewmat" or not cfg.depth_loss:
            return orig_cam(self, camera)
        # --e2-dstar-pose viewmat: ghi lại viewmat của lời gọi rasterization camera (không đổi gì khác) để D* đi từ
        # đúng camera gsplat đã render
        mod = sys.modules[type(self).__module__]
        orig_r = mod.rasterization

        def rec(*args, **kw):
            if not args and "means" in kw and "viewmats" in kw and self._e2_vm is None:
                e2 = self._e2
                if e2.frame_gap is None:     # 1 lần: viewmat phải là pose trong cùng hệ world với bản đồ độ cao
                    e2.frame_gap = world_frame_gap(kw["means"], self.means, self.id, int(self.dynamic_actors.n_actors))
                    print(f"[E2] tâm Gaussian tĩnh lúc render lệch tâm lưu trong model {100 * e2.frame_gap:.3f} cm "
                          f"(phải ~0 để D* theo viewmat đúng)", flush=True)
                    check_world_frame(e2.frame_gap, "E2")
                self._e2_vm = kw["viewmats"].reshape(-1, 4, 4)[0].detach()
            return orig_r(*args, **kw)

        mod.rasterization = rec
        try:
            return orig_cam(self, camera)
        finally:
            mod.rasterization = orig_r

    class _VCDone(Exception):
        pass

    def render_static_ed(self, cam, keep):
        """Render ED chỉ của Gaussian tĩnh cho `cam` (CÓ đạo hàm), dừng ngay sau rasterization camera (không chạy bộ
        giải mã / lidar / thống kê cho chiến lược MCMC). Trả (ED [H, W], acc [H, W], viewmat world->camera OpenCV)."""
        mod = sys.modules[type(self).__module__]
        orig_r, box = mod.rasterization, {}

        def hooked(*args, **kw):
            if args or "means" not in kw:
                return orig_r(*args, **kw)
            m = kw["means"]
            vm = kw["viewmats"].reshape(-1, 4, 4)[0]
            e2 = self._e2
            if e2.frame_gap is None:         # D* camera ảo tính theo viewmat: cần cùng hệ world với bản đồ độ cao
                e2.frame_gap = world_frame_gap(m, self.means, self.id, int(self.dynamic_actors.n_actors))
                print(f"[VC] tâm Gaussian tĩnh lúc render lệch tâm lưu trong model {100 * e2.frame_gap:.3f} cm "
                      f"(phải ~0 để D* theo viewmat đúng)", flush=True)
            check_world_frame(e2.frame_gap, "VC")
            z = m @ vm[2, :3] + vm[2, 3]
            cols = torch.stack([z, torch.ones_like(z)], -1).float()
            op = kw["opacities"]
            assert op.shape[0] == keep.shape[0], (op.shape, keep.shape)
            render, alpha, _ = orig_r(**dict(kw, colors=cols, render_mode="RGB", opacities=op * keep))
            a = alpha[0, ..., 0]
            box.update(ed=render[0, ..., 0] / a.clamp_min(1e-6), acc=a, vm=vm.detach())
            raise _VCDone()

        mod.rasterization = hooked
        try:
            orig_cam(self, cam)
        except _VCDone:
            pass
        finally:
            mod.rasterization = orig_r
        if "ed" not in box:
            raise RuntimeError("không bắt được lời gọi rasterization camera")
        return box["ed"], box["acc"], box["vm"]

    def virtual_loss(self, e2, cam_idx, step):
        """Camera ảo: dịch camera train vừa dùng sang ngang ±U(vc_min, vc_max) m, render ED phần tĩnh ở 1/vc_down độ
        phân giải, phạt MỘT PHÍA phần ED xa hơn mặt đường (trọng số lọt qua lớp mặt đường ở góc chưa train rơi vào hạt
        rất xa -> ED xa hơn thật; tia camera train đã có loss D* nên không thấy)."""
        w = cfg.vc * e2.ramp(step)
        if w <= 0 or cam_idx is None or e2.road is None or step % max(cfg.vc_every, 1):
            return None
        from copy import deepcopy
        dev = self.means.device
        i = int(cam_idx)
        cam = deepcopy(e2.cams[i:i + 1]).to(dev)
        if cam.metadata is None:
            cam.metadata = {}
        cam.metadata["cam_idx"] = i
        vel = cam.metadata.get("velocities")
        lat = vc_lateral(cam.camera_to_worlds[0].float(), vel[0] if vel is not None else None)
        g = e2.vc_gen            # RNG riêng (mặc định --vc-seed 0), không đụng RNG train; None = RNG chung (r13 đã train)
        mag = cfg.vc_min + (cfg.vc_max - cfg.vc_min) * float(torch.rand((), generator=g))
        sh = mag if float(torch.rand((), generator=g)) < 0.5 else -mag
        cam.camera_to_worlds[..., :3, 3] += sh * lat.to(cam.camera_to_worlds.dtype)
        if cfg.vc_down > 1:
            cam.rescale_output_resolution(1.0 / cfg.vc_down)
        keep = (self.id.detach().reshape(-1) > int(self.dynamic_actors.n_actors) - 0.5).float()
        ed, acc, vm = render_static_ed(self, cam, keep)
        H, W = ed.shape
        K = cam.get_intrinsics_matrices()[0].float().to(dev)
        sx, sy = W / float(cam.width.item()), H / float(cam.height.item())
        K = torch.diag(torch.tensor([sx, sy, 1.0], device=dev)) @ K
        # D* theo ĐÚNG camera gsplat dùng (viewmat), không theo c2w dataset (hai cái lệch ~20 cm, xem lanecheck)
        c2w = c2w_from_viewmat(vm)
        dstar, valid = vc_target(e2.dstar_map(dev), e2.road.road_map, K, H, W, c2w, cfg.vc_ds, cfg.dmin, cfg.vc_dmax)
        loss, st = vc_one_sided(ed, acc, dstar.float(), valid, cfg.vc_margin, cfg.vc_acc)
        if loss is None:
            return None
        V = e2.vc_log
        V["n"] += 1
        V["loss"] += float(loss.detach())
        V["far15"] += st["far15"]
        V["near15"] += st["near15"]
        V["px"] += st["n"]
        V["shift"] += abs(sh)
        e2.vc_ok = getattr(e2, "vc_ok", 0) + 1
        return w * loss

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        ld = orig_loss(self, outputs, batch, metrics_dict)
        e2 = getattr(self, "_e2", None)
        if e2 is None or not self.training:
            return ld
        cam_idx = getattr(self, "_e2_cam", None)
        step = int(self.step)
        if cfg.depth_loss and "image" in batch and cam_idx is not None and outputs.get("depth") is not None:
            l = e2.depth_loss(outputs["depth"], cam_idx, step, getattr(self, "_e2_vm", None))
            if l is not None:
                ld["e2_road_depth_loss"] = l
        if cfg.vc and "image" in batch:
            try:
                l = virtual_loss(self, e2, cam_idx, step)
            except Exception as ex:      # noqa: BLE001
                e2.vc_log["fail"] += 1
                e2.vc_err = f"{type(ex).__name__}: {ex}"[:300]
                e2.vc_fail_total = getattr(e2, "vc_fail_total", 0) + 1
                if getattr(e2, "vc_ok", 0) == 0 and e2.vc_fail_total >= 5:
                    raise          # hỏng ngay từ đầu -> dừng train, đừng chạy 70 phút vô ích
                l = None
            if l is not None:
                ld["vc_depth_loss"] = l
        if e2.road is not None:
            ld.update(e2.e3_loss(self.means, self.scales, self.quats, self.id.detach(),
                                 int(self.dynamic_actors.n_actors), step))
        e2.tick(step)
        self._e2_cam = None
        self._e2_vm = None
        return ld

    def pipe_init(self, config, device, *args, **kwargs):
        dmc = getattr(config, "datamanager", None)
        hooked = False
        if dmc is not None and hasattr(dmc, "setup"):
            orig_setup = dmc.setup

            def setup(*a, **k):
                _CTX["dm"] = orig_setup(*a, **k)
                return _CTX["dm"]
            try:
                object.__setattr__(dmc, "setup", setup)
                hooked = True
            except Exception as ex:     # noqa: BLE001
                print(f"[E2] không gắn được hook datamanager: {ex}")
        try:
            orig_pipe(self, config, device, *args, **kwargs)
        finally:
            if hooked:
                try:
                    object.__delattr__(dmc, "setup")
                except Exception:       # noqa: BLE001
                    pass
            _CTX.pop("dm", None)
        e2 = getattr(self.model, "_e2", None)
        if e2 is not None:
            ds = self.datamanager.train_dataset
            e2.set_cameras(ds._dataparser_outputs.image_filenames, ds.cameras)
            if cfg.out:
                Path(cfg.out).mkdir(parents=True, exist_ok=True)
                info = {"e2": vars(cfg), "ground_map": e2.prior.info, "init_removed": e2.init_removed}
                if e2.road is not None:
                    info["road"] = e2.road.info
                    traj = ds.cameras.camera_to_worlds.reshape(-1, 3, 4)[:, :, 3].detach().cpu().numpy()
                    e2.road.save(Path(cfg.out) / "road_prior.npz", {"cam_traj": traj.astype(np.float32)})
                (Path(cfg.out) / "e2_config.json").write_text(json.dumps(info, indent=1, default=str))

    M.populate_modules = populate_modules
    M.create_gauss_param_dict = create_gauss_param_dict
    M.get_camera_outputs = get_camera_outputs
    M.get_loss_dict = get_loss_dict
    P.__init__ = pipe_init
    print(f"[E2] đã vá SplatAD: depth_loss={cfg.depth_loss} (λ {cfg.lam}, từ bước {cfg.start}), "
          f"drop_ug_init={cfg.drop_ug_init}; D* theo pose {cfg.dstar_pose}, "
          f"bản đồ {'đã nâng (RoadPrior)' if cfg.dstar_offset else 'chưa nâng (GroundPrior)'}", flush=True)
    if e3_enabled(cfg):
        print(f"[E3] bật: λ dẹt {cfg.e3_flat} (sàn {1000 * cfg.e3_floor:.0f} mm), λ pháp tuyến {cfg.e3_normal}, "
              f"dải mặt đường ±{cfg.e3_band} m, λ độ rộng {cfg.e3_extent} (trục lớn ≤ {100 * cfg.e3_extent_max:.0f} cm, "
              f"dải + mọi hạt dưới mặt đường)", flush=True)
    if cfg.vc:
        print(f"[VC] bật camera ảo: λ {cfg.vc}, dịch ngang ±{cfg.vc_min}–{cfg.vc_max} m, mỗi {cfg.vc_every} bước, độ phân giải "
              f"1/{cfg.vc_down}, chỉ phạt ED xa hơn (1 + {cfg.vc_margin}) D*, pixel đường D* ≤ {cfg.vc_dmax} m, "
              f"RNG {'riêng (seed ' + str(cfg.vc_seed) + ')' if cfg.vc_seed >= 0 else 'chung'}, dừng nếu lỗi > "
              f"{100 * cfg.vc_max_fail_frac:.0f}%", flush=True)


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    b = lambda s: str(s).lower() in ("1", "true", "yes", "y")  # noqa: E731
    ap.add_argument("--e2-masks", dest="masks", default=None, help="road_masks.py output (.npz)")
    ap.add_argument("--e2-depth-loss", dest="depth_loss", type=b, default=True)
    ap.add_argument("--e2-lambda", dest="lam", type=float, default=0.1)
    ap.add_argument("--e2-start", dest="start", type=int, default=1000, help="Bật loss từ bước này")
    ap.add_argument("--e2-ramp", dest="ramp", type=int, default=1000, help="Tăng λ tuyến tính trong số bước này")
    ap.add_argument("--e2-dmin", dest="dmin", type=float, default=0.5)
    ap.add_argument("--e2-dmax", dest="dmax", type=float, default=40.0, help="Chỉ giám sát pixel có D* ≤ dmax (m)")
    ap.add_argument("--e2-ds", dest="ds", type=int, default=4, help="Phải trùng --ds của road_masks.py")
    ap.add_argument("--e2-drop-ug-init", dest="drop_ug_init", type=b, default=True)
    ap.add_argument("--e2-init-margin", dest="init_margin", type=float, default=0.5)
    ap.add_argument("--e2-dstar-pose", dest="dstar_pose", choices=["c2w", "viewmat"], default="viewmat",
                    help="Pose để tính D* camera thật: viewmat gsplat thật sự render (mặc định, khớp camera ảo) / "
                         "c2w dataset (r1, r13 đã train)")
    ap.add_argument("--e2-dstar-offset", dest="dstar_offset", type=b, default=True,
                    help="D* (camera thật + ảo) dùng bản đồ đã nâng cho khớp lidar mặt đường (mặc định). False = bản đồ "
                         "chưa nâng như r1, r13 đã train. Chỉ có tác dụng khi có RoadPrior (--e3-* hoặc --vc)")
    ap.add_argument("--e2-cell", dest="cell", type=float, default=0.5)
    ap.add_argument("--e2-log-every", dest="log_every", type=int, default=500)
    ap.add_argument("--e2-out", dest="out", default=None, help="Thư mục ghi e2_config.json + e2_log.jsonl + road_prior.npz")
    # Hình học Gaussian mặt đường (mặc định tắt)
    ap.add_argument("--e3-flat", dest="e3_flat", type=float, default=0.0, help="λ loss dẹt (0 = tắt)")
    ap.add_argument("--e3-normal", dest="e3_normal", type=float, default=0.0, help="λ loss pháp tuyến (0 = tắt)")
    ap.add_argument("--e3-band", dest="e3_band", type=float, default=0.3, help="Gaussian mặt đường: tâm cách mặt đất ≤ (m)")
    ap.add_argument("--e3-floor", dest="e3_floor", type=float, default=0.003, help="Độ dày tối thiểu mục tiêu (m)")
    ap.add_argument("--e3-extent", dest="e3_extent", type=float, default=0.0,
                    help="λ loss độ rộng: phạt 2 trục lớn vượt --e3-extent-max của Gaussian tĩnh trên ô đường có tâm "
                         "≤ mặt đất + e3_band (dải mặt đường + mọi hạt bên dưới); 0 = tắt")
    ap.add_argument("--e3-extent-max", dest="e3_extent_max", type=float, default=0.10, help="Trục lớn tối đa mục tiêu (m)")
    ap.add_argument("--e3-road-frac", dest="e3_road_frac", type=float, default=0.6,
                    help="Ô là đường nếu ≥ tỉ lệ này số tia mặt đất rơi vào ô thuộc mask đường")
    ap.add_argument("--e3-min-votes", dest="e3_min_votes", type=int, default=3)
    # Camera ảo (mặc định tắt)
    ap.add_argument("--vc", dest="vc", type=float, default=0.0, help="λ loss độ sâu một phía ở camera ảo (0 = tắt)")
    ap.add_argument("--vc-min", dest="vc_min", type=float, default=0.5, help="dịch ngang tối thiểu (m)")
    ap.add_argument("--vc-max", dest="vc_max", type=float, default=2.0, help="dịch ngang tối đa (m)")
    ap.add_argument("--vc-margin", dest="vc_margin", type=float, default=0.05, help="chỉ phạt ED > (1 + margin) D*")
    ap.add_argument("--vc-down", dest="vc_down", type=int, default=4, help="render camera ảo ở 1/vc_down độ phân giải")
    ap.add_argument("--vc-ds", dest="vc_ds", type=int, default=2, help="tính D* mỗi ds x ds pixel của ảnh đã thu nhỏ")
    ap.add_argument("--vc-every", dest="vc_every", type=int, default=1, help="mỗi bao nhiêu bước dùng 1 camera ảo")
    ap.add_argument("--vc-dmax", dest="vc_dmax", type=float, default=30.0, help="chỉ giám sát pixel có D* ≤ (m)")
    ap.add_argument("--vc-acc", dest="vc_acc", type=float, default=0.05, help="bỏ pixel có độ đục tích luỹ < mức này")
    ap.add_argument("--vc-seed", dest="vc_seed", type=int, default=0,
                    help="Seed RNG riêng cho độ dịch camera ảo (mặc định 0); -1 = RNG chung như r13 đã train "
                         "(làm đổi chuỗi ngẫu nhiên của cả lần train)")
    ap.add_argument("--vc-max-fail-frac", dest="vc_max_fail_frac", type=float, default=0.05,
                    help="Dừng train nếu trong một khoảng log (--e2-log-every bước) quá tỉ lệ này số lần render camera ảo bị lỗi")
    if "--" in argv:
        k = argv.index("--")
        mine, rest = argv[:k], argv[k + 1:]
    else:
        mine, rest = argv, []
    cfg = ap.parse_args(mine)
    if (cfg.depth_loss or needs_road(cfg)) and not cfg.masks:
        ap.error("--e2-depth-loss True / --e3-* / --vc cần --e2-masks")
    return cfg, rest


def main():
    cfg, rest = parse(sys.argv[1:])
    install(cfg)
    from nerfstudio.scripts.train import entrypoint
    sys.argv = [sys.argv[0]] + rest
    entrypoint()


if __name__ == "__main__":
    main()
