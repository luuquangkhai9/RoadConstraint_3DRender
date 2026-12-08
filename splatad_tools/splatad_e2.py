"""Thí nghiệm E2 (docs/02_de_xuat_cai_tien_splatad_mat_duong.md): train SplatAD với 3 thay đổi nhắm vào lỗi
"mặt đường gần xe bị rò" mà bước 0 (notebook 04) tìm ra. Không sửa mã nguồn neurad-studio: script này vá lớp
SplatADModel / SplatADPipeline trong tiến trình rồi gọi đúng lệnh train gốc của nerfstudio.

  (1) Giám sát độ sâu mặt đường dày đặc (P2a). Mỗi ảnh train: D* = độ sâu nơi tia camera cắt bản đồ độ cao mặt đất
      (dựng từ lidar train gộp, giống ground_probe.py) trên pixel mask đường SegFormer (road_masks.py), kể cả vùng mù lidar.
      Loss = λ · mean |log ED − log D*| (ED = độ sâu SplatAD). Đạo hàm của ED theo trọng số Gaussian i là
      (z_i − ED)/Σw → phạt thẳng phần trọng số rơi ra SAU mặt đường (thứ tạo mảng sáng).
  (2) Bỏ `close_points` khởi tạo nằm dưới mặt đất (E0'): 300k điểm ngẫu nhiên trong hộp cảnh (z ∈ [−25, 25] m) — một nửa
      nằm dưới đất, lidar không bao giờ phạt chúng.
  (3) Không phạt độ đục (mcmc_opacity_reg) với Gaussian lớp mặt đường (tâm cách mặt đất ≤ --e2-road-band m), để lớp
      mặt đường được phép đục hẳn. Các Gaussian khác giữ nguyên mức phạt. --e2-reg-scope road: chỉ miễn phạt trên Ô ĐƯỜNG
      (mặc định "all" miễn phạt cả vỉa hè, cỏ ±0,3 m -> MCMC dồn Gaussian ra ngoài đường, xem docs/03 mục 5.8).

E3 (mặt đường hình học, tắt mặc định; bật bằng các cờ --e3-*), áp lên Gaussian "mặt đường" = Gaussian tĩnh nằm trên ô
đường của bản đồ và cách mặt đất ≤ --e3-band m:
  (4) Ô đường: tia camera qua pixel mask đường cắt bản đồ độ cao -> bỏ phiếu cho ô đó (pixel mặt đất không phải đường
      bỏ phiếu chống). Điểm khởi tạo GIẢ: ô đường chưa có điểm lidar thật nào -> rải vài điểm trên mặt đất của ô, màu
      lấy từ ảnh. Tổng số điểm giả không vượt số close_points đã bỏ (giữ tổng Gaussian ≤ SplatAD gốc).
  (5) Dẹt:      mean relu(log s_min − log floor)                 (trục mỏng nhất -> floor, mặc định 3 mm, không đặt 0)
  (6) Pháp tuyến: mean (1 − |n_i · n_road(x_i)|)                 (n_i = trục mỏng nhất; n_road từ độ dốc bản đồ)
  (7) Neo mềm:  mean Huber(((z_i − h(x_i, y_i)) n_z) / δ)        (kéo về mặt đường theo phương pháp tuyến, δ = 3 cm;
      Gaussian vẫn trượt tự do TRONG mặt đường; không đóng băng vị trí để còn sửa được sai số bản đồ / hiệu chuẩn)
  Ba loss (5–7) dùng cùng lịch tăng dần với loss độ sâu (--e2-start, --e2-ramp). Mặt đường đã dùng ở <out>/road_prior.npz.

E4 (chất lượng mặt đường khi DỊCH LÀN, tắt mặc định; xem docs/04):
  (8) --e2-rs True: D* tính ở tư thế giữa ảnh, có rolling shutter (đúng đại lượng ED của SplatAD; xem rs_warp.py).
  (9) --e4-aniso: phạt Gaussian mặt đường hình KIM: mean relu(log(s_max / s_mid) − log --e4-aniso-max).
 (10) --e4-depth: render thêm 1 camera ẢO = camera train dịch ngang ±(0,5–3,5) m, loss log-L1 ED với D* của camera ảo
      (chỉ ô đường, bỏ pixel có vật che phía trước: ED < 0,9 D*).
 (11) --e4-rgb / --e4-tex: màu đường ở camera ảo so với ẢNH THẬT warp qua mặt đường (ảnh train cùng thời điểm, cùng hoặc khác
      camera; dùng embedding màu của camera nguồn nên không lẫn phơi sáng). L1 trên khối --e4-pool px + thống kê gradient khối.
      Chỉ lấy điểm mà ảnh nguồn đủ nét (mật độ pixel ≥ --e4-min-ratio lần camera ảo).

Mỗi thay đổi bật/tắt riêng được (để làm ablation). Cách chạy (Python của môi trường neurad-studio, trong thư mục
neurad-studio), phần sau `--` là lệnh train gốc y hệt notebook 02:

    python splatad_e2.py --e2-masks /tmp/road_masks_084.npz --e2-out <thư mục ghi log E2> -- \
        splatad --output-dir ... --max-num-iterations 10001 ... pandaset-data --data /tmp/data/pandaset --sequence 084

Checkpoint ra có định dạng y hệt SplatAD gốc → render_eval.py, render_depth.py, ground_probe.py nạp được bình thường.
Giới hạn: D* dùng pose camera của dataset (không theo camera optimizer, mặc định tắt). Không có --e2-rs thì bỏ qua rolling
shutter: ED ở camera trước/sau lệch tới v · 15 ms (scene 084: 17,5 m/s -> 26 cm ở mép ảnh).
"""
import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ground_probe import HeightMap, build_ground_map, ground_depth, quat_to_rotmat  # noqa: E402
from rs_warp import (RSCam, grid_uv, ground_hit, pyramid, road_rgb_losses, sample_mip,  # noqa: E402
                     source_visibility)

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


def e3_enabled(cfg):
    return bool(getattr(cfg, "e3_pseudo", False) or getattr(cfg, "e3_flat", 0) or getattr(cfg, "e3_normal", 0)
                or getattr(cfg, "e3_anchor", 0) or getattr(cfg, "e4_aniso", 0))


def virtual_enabled(cfg):
    """Có render camera ảo dịch làn khi train không (E4 10, 11)."""
    return bool(getattr(cfg, "e4_depth", 0) or getattr(cfg, "e4_rgb", 0) or getattr(cfg, "e4_tex", 0))


def needs_road(cfg):
    """Có cần dựng ô đường (RoadPrior) không: E3, hoặc chỉ miễn phạt độ đục trên ô đường."""
    return e3_enabled(cfg) or virtual_enabled(cfg) or bool(cfg.road_no_opacity_reg and getattr(cfg, "reg_scope", "all") == "road")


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
        self.road = None          # RoadPrior (E3)
        self.n_pseudo = 0
        self.reg_last = None      # số Gaussian được miễn phạt độ đục ở bước gần nhất được ghi log
        self.e3_last = None       # thống kê E3 của bước gần nhất được ghi log
        self.images = None        # i -> ảnh uint8 [H, W, 3] của ảnh train i (E4)
        self.img_cache, self.cand_cache = {}, {}
        self.rng = np.random.default_rng(0)
        self.n_img_steps = 0
        self.e4_log = {}
        self.e4_next_preview = 0
        self.rs_info = None

    # --- dữ liệu camera train (gán sau khi pipeline dựng xong datamanager)
    def set_cameras(self, files, cameras):
        files = [str(f) for f in files]
        if self.files == files:          # đã gán lúc dựng model (E3) -> giữ cache D*
            return
        self.cache, self.img_cache, self.cand_cache = {}, {}, {}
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

    def rs_cam(self, i, device, ttc_adj=0.0):
        return RSCam.from_cameras(self.cams[i:i + 1], device, ttc_adj=ttc_adj, rs=self.cfg.rs)

    @torch.no_grad()
    def target(self, i, device):
        """(D* [h, w] float16, valid [h, w] bool) ở độ phân giải /ds của ảnh gốc, tính 1 lần cho mỗi ảnh train."""
        if i in self.cache:
            return self.cache[i]
        if self.prior.device != device:
            self.prior.to(device)
        ds = self.cfg.ds
        rc = self.rs_cam(i, device)
        u, v = grid_uv(rc.H, rc.W, ds, device, center=True)
        _, dstar, _ = ground_hit(self.prior.hm, rc, u, v, ground_depth, s_max=max(80.0, self.cfg.dmax * 2))
        if self.rs_info is None and self.cfg.rs:
            self.rs_info = {"rst": rc.rst, "ttc": rc.ttc, "speed": float(rc.v_w.norm()), "v_fwd": rc.v_fwd}
            print(f"[E4] rolling shutter {1000 * rc.rst:.0f} ms, ttc {1000 * rc.ttc:.0f} ms, tốc độ "
                  f"{float(rc.v_w.norm()):.1f} m/s", flush=True)
            if not rc.rst or float(rc.v_w.norm()) == 0:
                print("[E4] CẢNH BÁO: metadata camera không có rolling shutter / vận tốc -> --e2-rs không có tác dụng", flush=True)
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
        self.cache[i] = (dstar.half(), valid)
        return self.cache[i]

    def ramp(self, step):
        c = self.cfg
        if step < c.start:
            return 0.0
        return min(1.0, (step - c.start + 1) / max(c.ramp, 1))

    def weight(self, step):
        return self.cfg.lam * self.ramp(step)

    def depth_loss(self, depth, cam_idx, step):
        w = self.weight(step)
        if w <= 0:
            return None
        pred = depth[..., 0] if depth.dim() == 3 else depth
        dstar, valid = self.target(int(cam_idx), pred.device)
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
        if self.reg_last:
            row.update(self.reg_last)
            print(f"[E2] bước {step}: miễn phạt độ đục {row['reg_n_exempt']:,} / {row['reg_n_total']:,} Gaussian", flush=True)
            self.reg_last = None
        if L["n"]:
            row.update({"images": L["n"], "loss": L["loss"] / L["n"], "medrel": L["medrel"] / L["n"],
                        "far": L["far"] / L["n"], "px_per_img": L["px"] / L["n"], "weight": self.weight(step)})
            print(f"[E2] bước {step}: {row['images']} ảnh, loss {row['loss']:.3f}, sai số tương đối trung vị "
                  f"{100 * row['medrel']:.1f}%, báo xa ≥1,5× {100 * row['far']:.1f}%, {row['px_per_img']:.0f} px/ảnh, "
                  f"λ {row['weight']:.3f}", flush=True)
        if self.e3_last:
            row.update(self.e3_last)
            e = self.e3_last
            print(f"[E3] bước {step}: {e['e3_n_road']:,} Gaussian mặt đường, độ dày trung vị {1000 * e['e3_thick_p50_m']:.1f} mm, "
                  f"lệch pháp tuyến trung vị {e['e3_normal_err_p50_deg']:.1f}°, cách mặt đất trung vị "
                  f"{100 * e['e3_dist_abs_p50_m']:.1f} cm, loss dẹt/pháp tuyến/neo {e['e3_flat']:.3f}/{e['e3_normal']:.3f}/"
                  f"{e['e3_anchor']:.3f}, dài/rộng p90 {e['e4_aspect_p90']:.1f}, hệ số {e['e3_ramp']:.2f}", flush=True)
            self.e3_last = None
        if len(row) > 1:
            self.history.append(row)
            if self.cfg.out:
                Path(self.cfg.out).mkdir(parents=True, exist_ok=True)
                with open(Path(self.cfg.out) / "e2_log.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
        if self.e4_log.get("n"):
            self.e4_flush(step)
        self.log = {"n": 0, "loss": 0.0, "medrel": 0.0, "far": 0.0, "px": 0}

    # --- E4: camera ảo dịch làn
    def add_e4(self, **kw):
        for k, v in kw.items():
            self.e4_log[k] = self.e4_log.get(k, 0) + v

    def e4_flush(self, step):
        e = self.e4_log
        nd, nr = max(e.get("n_depth", 0), 1), max(e.get("n_rgb", 0), 1)
        row = {"step": int(step), "n": e["n"], "n_rgb": e.get("n_rgb", 0),
               **{k: e[k] / nd for k in ("depth", "far", "px_geo") if k in e},
               **{k: e[k] / nr for k in ("rgb", "tex", "px_rgb") if k in e}}
        print(f"[E4] bước {step}: {row['n']} camera ảo ({row['n_rgb']} có màu): " +
              ", ".join(f"{k} {v:.4g}" for k, v in row.items() if k not in ("step", "n", "n_rgb")), flush=True)
        if self.cfg.out:
            Path(self.cfg.out).mkdir(parents=True, exist_ok=True)
            with open(Path(self.cfg.out) / "e4_log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
        self.e4_log = {}

    def e4_due(self, step):
        """Gọi 1 lần mỗi bước ảnh camera. True = bước này render thêm camera ảo."""
        c = self.cfg
        if not virtual_enabled(c) or step < c.e4_start:
            return False
        self.n_img_steps += 1
        return self.n_img_steps % max(1, c.e4_every) == 0

    def e4_ramp(self, step):
        return min(1.0, (step - self.cfg.e4_start + 1) / max(self.cfg.e4_ramp, 1))

    def candidates(self, i):
        """Ảnh train chụp gần cùng lúc với i (mọi camera), kể cả i; chỉ ảnh có mask."""
        if i not in self.cand_cache:
            t = self.cams.times.reshape(-1).float()
            near = torch.nonzero((t - t[i]).abs() <= self.cfg.e4_dt).reshape(-1).tolist()
            self.cand_cache[i] = [j for j in near if self.key(j) in (self.masks or {})]
        return self.cand_cache[i]

    def image(self, j, device):
        """Ảnh train j [3, H, W] uint8 trên GPU (giữ lại: 084 có 240 ảnh ~ 1,5 GB)."""
        if j not in self.img_cache:
            H, W = int(self.cams[j:j + 1].height.item()), int(self.cams[j:j + 1].width.item())
            im = np.array(self.images(j)[:H, :W, :3])
            self.img_cache[j] = torch.as_tensor(im, device=device).permute(2, 0, 1)
        return self.img_cache[j]

    def sensor_idx(self, j):
        x = (self.cams[j:j + 1].metadata or {}).get("sensor_idxs")
        return None if x is None else torch.as_tensor(x)

    def mask(self, j, device, shape):
        m = torch.as_tensor(self.masks[self.key(j)], device=device)[:shape[0], :shape[1]].bool()
        if m.shape != tuple(shape):
            m = F.interpolate(m.float()[None, None], size=tuple(shape), mode="nearest")[0, 0] > 0.5
        return m

    def e4_geometry(self, vc, device):
        """(z_row, D* z_center, điểm mặt đất, pixel hợp lệ) của camera ảo trên lưới khối ds."""
        c, rp = self.cfg, self.road
        u, v = grid_uv(vc.H, vc.W, c.ds, device, center=True)
        z_row, zc, g = ground_hit(rp.hm, vc, u, v, ground_depth, s_max=60.0)
        geo = torch.isfinite(z_row) & (zc >= c.dmin) & (zc <= c.e4_dmax)
        geo &= torch.nan_to_num(rp.road_map(g[..., 0], g[..., 1])) > 0.9       # > 0,9: bỏ ô sát mép đường
        return z_row, zc, g, geo

    @torch.no_grad()
    def e4_plan(self, i, device, ttc_adj=None):
        """Chọn độ dịch + ảnh nguồn cho camera ảo quanh ảnh train i. None = không có gì để giám sát.
        ttc_adj(j): hiệu chỉnh thời gian (giây) mà model học cho camera chụp ảnh j."""
        c, rp = self.cfg, self.road
        if rp.device != device:
            rp.to(device)
        adj = ttc_adj or (lambda j: 0.0)
        base = self.rs_cam(i, device)
        v_w = RSCam.from_cameras(self.cams[i:i + 1], device).v_w         # hướng xe chạy (kể cả khi tắt --e2-rs)
        if float(v_w[:2].norm()) < 0.5:
            return None                                                  # xe đứng yên: không biết hướng làn
        right = torch.stack([v_w[1], -v_w[0], torch.zeros_like(v_w[0])])
        right = right / right.norm()
        s = float(self.rng.uniform(c.e4_min_shift, c.e4_max_shift) * self.rng.choice([-1.0, 1.0]))

        def virt(j):
            """Tư thế của ảnh i dịch s m, thời gian đọc theo camera nguồn j (đúng như SplatAD sẽ render)."""
            m = base.c2w.clone()
            m[:3, 3] += s * right
            return RSCam(base.K, base.H, base.W, m, base.v_w, base.rst, base.ttc + adj(j))

        vc = virt(i)
        z_row, zc, g, geo = self.e4_geometry(vc, device)
        if int(geo.sum()) < 500:
            return None
        plan = {"i": i, "j": None, "shift": s, "offset": s * right, "zc": zc, "geo": geo, "cam": vc}
        if not (c.e4_rgb or c.e4_tex):
            return plan
        dens = vc.density(g, torch.nan_to_num(z_row))
        cov = {}
        for j in self.candidates(i):
            zs, _ = self.target(j, device)
            _, _, _, ok = source_visibility(self.rs_cam(j, device, adj(j)), g, dens, self.mask(j, device, zs.shape), zs,
                                            c.e4_min_ratio)
            n = int((ok & geo).sum())
            if n >= 500:
                cov[j] = n
        if not cov:
            return plan
        others = [j for j in cov if j != i]
        if i in cov and (not others or self.rng.random() < c.e4_same):
            j = i
        else:
            w = np.array([cov[k] for k in others], float)
            j = int(self.rng.choice(others, p=w / w.sum()))
        if j != i:                      # thời gian đọc theo camera nguồn: lệch vài mm, tính lại cho khớp
            vc = virt(j)
            _, zc, _, geo = self.e4_geometry(vc, device)
            plan.update(zc=zc, geo=geo, cam=vc)
        plan["j"] = j
        return plan

    @torch.no_grad()
    def e4_target(self, plan, device, ttc_adj=None):
        """Đích ở độ phân giải đầy đủ: zc, geo [H, W]; nếu có nguồn: rgb [3, H, W] + ok [H, W]."""
        c, vc, j = self.cfg, plan["cam"], plan["j"]
        zc, geo = resize_target(plan["zc"], plan["geo"], vc.H, vc.W)
        out = {"zc": zc, "geo": geo, "rgb": None, "ok": None}
        if j is None:
            return out
        u, v = grid_uv(vc.H, vc.W, 1, device)
        z_row = vc.center_to_row(v, zc)
        g = vc.unproject_row(u, v, z_row)
        src = self.rs_cam(j, device, ttc_adj(j) if ttc_adj else 0.0)
        zs, _ = self.target(j, device)
        su, sv, ratio, ok = source_visibility(src, g, vc.density(g, z_row), self.mask(j, device, zs.shape), zs, c.e4_min_ratio)
        out["rgb"] = sample_mip(pyramid(self.image(j, device).float() / 255), su, sv, src.H, src.W, ratio)
        out["ok"] = ok & geo
        return out

    def e4_loss(self, outputs, plan, tgt, step):
        """Loss ở camera ảo (đã nhân λ · hệ số). outputs: kết quả render camera ảo."""
        c = self.cfg
        r = self.e4_ramp(step)
        ed = outputs["depth"]
        ed = ed[..., 0] if ed.dim() == 3 else ed
        if ed.shape != tgt["zc"].shape:
            return {}                           # chưa ở độ phân giải đầy đủ
        clear = ed.detach() >= 0.9 * tgt["zc"]  # không có vật nào che phía trước mặt đường
        geo = tgt["geo"] & clear
        ld = {}
        self.add_e4(n=1)
        l, st = depth_log_l1(ed, tgt["zc"], geo)
        if l is not None:
            self.add_e4(depth=float(l.detach()), far=st["far"], px_geo=st["n"], n_depth=1)
            if c.e4_depth:
                ld["e4_virtual_depth_loss"] = c.e4_depth * r * l
        if tgt["rgb"] is not None:
            ok = tgt["ok"] & clear
            n = int(ok.sum())
            L = road_rgb_losses(outputs["rgb"].permute(2, 0, 1), tgt["rgb"], ok, c.e4_pool, c.e4_tex_block) if n >= c.e4_min_px else None
            if L is not None:
                self.add_e4(rgb=float(L[0].detach()), tex=float(L[1].detach()), px_rgb=n, n_rgb=1)
                if c.e4_rgb:
                    ld["e4_virtual_rgb_loss"] = c.e4_rgb * r * L[0]
                if c.e4_tex:
                    ld["e4_virtual_tex_loss"] = c.e4_tex * r * L[1]
                if c.out and step >= self.e4_next_preview:
                    self.e4_preview(outputs["rgb"], tgt["rgb"], ok, plan, step)
                    self.e4_next_preview = step + c.e4_preview_every
        return ld

    @torch.no_grad()
    def e4_preview(self, rgb, tgt, ok, plan, step):
        """Ảnh kiểm tra: camera ảo render | đích warp trên pixel ok | chênh lệch x4."""
        try:
            from PIL import Image
            p, o = rgb.permute(2, 0, 1), ok[None].float()
            im = torch.cat([p, p * (1 - o) * 0.3 + tgt * o, (p - tgt).abs() * 4 * o], 2)
            im = F.avg_pool2d(im[None], 2)[0].clamp(0, 1)
            d = Path(self.cfg.out) / "e4_preview"
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray((im.permute(1, 2, 0) * 255).byte().cpu().numpy()).save(
                d / f"{step:06d}_{self.key(plan['i'])}_shift{plan['shift']:+.1f}_from_{self.key(plan['j'])}.jpg", quality=85)
        except Exception as ex:      # noqa: BLE001
            print(f"[E4] không ghi được ảnh kiểm tra: {ex}", flush=True)

    def e3_loss(self, means, log_scales, quats, ids, n_actors, step):
        """Loss E3 đã nhân λ · hệ số tăng dần. Trả dict (có thể rỗng)."""
        c, rp = self.cfg, self.road
        if rp is None or not (c.e3_flat or c.e3_normal or c.e3_anchor or c.e4_aniso):
            return {}
        r = self.ramp(step)
        log_now = self.due(step)
        if r <= 0 and not log_now:
            return {}
        sel = rp.select(means.detach(), ids, n_actors, c.e3_band)
        if int(sel.sum()) == 0:
            return {}
        T = e3_terms(means[sel], log_scales[sel], quats[sel], rp, c)
        if log_now:
            with torch.no_grad():
                thick = torch.exp(log_scales[sel].detach().min(-1).values)
                sub = torch.randperm(thick.numel(), device=thick.device)[:200_000]
                self.e3_last = {"e3_n_road": int(sel.sum()), "e3_ramp": r,
                                "e3_thick_p50_m": float(thick[sub].median()),
                                "e3_normal_err_p50_deg": float(torch.rad2deg(torch.acos(T["_dot"][sub].clamp(0, 1))).median()),
                                "e3_dist_abs_p50_m": float(T["_dist"][sub].abs().median()),
                                "e3_flat": float(T["flat"].detach()), "e3_normal": float(T["normal"].detach()),
                                "e3_anchor": float(T["anchor"].detach()), "e4_aniso": float(T["aniso"].detach()),
                                "e4_aspect_p90": float(torch.quantile(T["_aspect"][sub], 0.9))}
        out = {}
        for k, lam in (("flat", c.e3_flat), ("normal", c.e3_normal), ("anchor", c.e3_anchor)):
            if lam and r > 0:
                out[f"e3_{k}_loss"] = lam * r * T[k]
        if c.e4_aniso and r > 0:
            out["e4_aniso_loss"] = c.e4_aniso * r * T["aniso"]
        return out

    def road_layer(self, means, ids, n_actors):
        """Gaussian tĩnh có tâm cách mặt đất ≤ road_band m. reg_scope "all": mọi ô của bản đồ (cả vỉa hè, cỏ);
        "road": chỉ ô đường."""
        if self.cfg.reg_scope == "road":
            return self.road.select(means, ids, n_actors, self.cfg.road_band)
        with torch.no_grad():
            if self.prior.device != means.device:
                self.prior.to(means.device)
            h = self.prior.hm(means[:, 0], means[:, 1])
            static = ids.reshape(-1) > n_actors - 0.5
            return static & torch.isfinite(h) & ((means[:, 2] - h).abs() <= self.cfg.road_band)


def opacity_reg_excluding(opacities, exclude, lam):
    """Giống mcmc_opacity_reg của SplatAD (λ · mean sigmoid(opacity)) nhưng các Gaussian `exclude` đóng góp 0."""
    op = torch.sigmoid(opacities).reshape(-1)
    return lam * (op * (~exclude).float()).sum() / max(op.numel(), 1)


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
    """Ô đường + pháp tuyến + điểm giả trên lưới của bản đồ độ cao (cùng x0, y0, cell với GroundPrior.Hm)."""

    def __init__(self, Hm, x0, y0, cell, road, normal, votes_road, votes_other, lidar_cnt, pseudo_xyz, pseudo_rgb,
                 info, device="cpu"):
        self.Hm, self.x0, self.y0, self.cell = Hm, x0, y0, cell
        self.road, self.normal = road, normal
        self.votes_road, self.votes_other, self.lidar_cnt = votes_road, votes_other, lidar_cnt
        self.pseudo_xyz, self.pseudo_rgb, self.info = pseudo_xyz, pseudo_rgb, info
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

    def save(self, path, extra=None):
        np.savez_compressed(path, Hm=self.Hm, x0=self.x0, y0=self.y0, cell=self.cell, road=self.road,
                            normal=self.normal.astype(np.float16), votes_road=self.votes_road,
                            votes_other=self.votes_other, lidar_cnt=self.lidar_cnt,
                            pseudo_xyz=self.pseudo_xyz.astype(np.float32), pseudo_rgb=self.pseudo_rgb.astype(np.uint8),
                            info=json.dumps(self.info), **(extra or {}))


def load_road_prior(path, device="cpu"):
    """Đọc lại road_prior.npz (do lần train E3 ghi) -> RoadPrior."""
    z = np.load(path)
    return RoadPrior(z["Hm"], float(z["x0"]), float(z["y0"]), float(z["cell"]), z["road"], z["normal"].astype(np.float32),
                     z["votes_road"], z["votes_other"], z["lidar_cnt"], z["pseudo_xyz"], z["pseudo_rgb"],
                     json.loads(str(z["info"])), device)


@torch.no_grad()
def build_road_prior(e2, prior, lidar_pts, images, cfg, device):
    """e2: đã set_cameras + có mask; images(i) -> ảnh uint8 [H, W, 3] của ảnh train i (để lấy màu điểm giả)."""
    Hm, x0, y0, cell = prior.Hm, prior.x0, prior.y0, prior.cell
    ny, nx = Hm.shape
    vr = torch.zeros(ny * nx, device=device)
    vo = torch.zeros(ny * nx, device=device)
    col = torch.zeros(ny * nx, 3, device=device)
    ds, o = cfg.ds, cfg.ds // 2
    n_img = 0
    for i in range(len(e2.files)):
        if e2.masks is None or e2.key(i) not in e2.masks:
            continue
        dstar, road = e2.target(i, device)
        dstar = dstar.float()
        rc = e2.rs_cam(i, device)
        u, v = grid_uv(rc.H, rc.W, ds, device, center=True)
        ground = torch.isfinite(dstar) & (dstar > cfg.dmin) & (dstar <= cfg.dmax)
        p = rc.unproject_row(u, v, rc.center_to_row(v, torch.nan_to_num(dstar)))
        ix = torch.floor((p[..., 0] - x0) / cell).long()
        iy = torch.floor((p[..., 1] - y0) / cell).long()
        inb = ground & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        flat = (iy * nx + ix)
        rm, om = inb & road, inb & ~road
        vr.index_add_(0, flat[rm], torch.ones(int(rm.sum()), device=device))
        vo.index_add_(0, flat[om], torch.ones(int(om.sum()), device=device))
        img = torch.as_tensor(np.ascontiguousarray(images(i)[o::ds, o::ds, :3]), device=device).float()
        h, w = dstar.shape
        img = img[:h, :w]
        if img.shape[:2] == (h, w):
            col.index_add_(0, flat[rm], img[rm])
        n_img += 1
    vr, vo = vr.reshape(ny, nx).cpu().numpy(), vo.reshape(ny, nx).cpu().numpy()
    col = (col.reshape(ny, nx, 3).cpu().numpy() / np.maximum(vr, 1)[..., None]).clip(0, 255)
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

    # điểm giả: ô đường chưa có điểm lidar thật nào -> lưới k x k điểm trong ô, nằm trên mặt đất
    pc = road & (cnt < cfg.e3_lidar_min)
    jy, jx = np.nonzero(pc)
    k = max(1, int(round(np.sqrt(cfg.e3_pseudo_per_cell))))
    off = (np.arange(k) + 0.5) / k
    oy, ox = np.meshgrid(off, off, indexing="ij")
    px = (x0 + (jx[:, None] + ox.reshape(1, -1)) * cell).reshape(-1)
    py = (y0 + (jy[:, None] + oy.reshape(1, -1)) * cell).reshape(-1)
    pz = hm(torch.as_tensor(px, device=device, dtype=torch.float32),
            torch.as_tensor(py, device=device, dtype=torch.float32)).cpu().numpy() + offset
    prgb = np.repeat(col[jy, jx], k * k, axis=0)
    ok = np.isfinite(pz)
    pseudo_xyz, pseudo_rgb = np.c_[px, py, pz][ok], prgb[ok]

    normal = normal_grid(Hm, cell)
    yy, xx = np.nonzero(road)
    info = {"images_used": n_img, "n_road_cells": int(road.sum()), "road_area_m2": float(road.sum() * cell * cell),
            "map_offset_cm": 100 * offset,
            "n_pseudo_cells": int(pc.sum()), "n_pseudo_points": int(len(pseudo_xyz)),
            "road_cells_with_lidar_frac": float(1 - pc.sum() / max(road.sum(), 1))}
    if len(yy) > 10:       # so sánh với ý tưởng ban đầu "một mặt phẳng cho cả đường"
        coef, res = fit_plane(x0 + (xx + 0.5) * cell, y0 + (yy + 0.5) * cell, Hm[yy, xx].astype(np.float64))
        tilt = np.degrees(np.arccos(np.clip(normal[2][road], -1, 1)))
        info.update({"single_plane_coef": coef.tolist(),
                     "single_plane_abs_residual_cm": {f"p{q}": float(np.percentile(np.abs(res) * 100, q)) for q in (50, 90, 99)},
                     "road_tilt_deg": {f"p{q}": float(np.nanpercentile(tilt, q)) for q in (50, 90, 99)}})
    return RoadPrior(Hm + np.float32(offset), x0, y0, cell, road, normal, vr.astype(np.float32), vo.astype(np.float32),
                     cnt.astype(np.int32), pseudo_xyz, pseudo_rgb, info, device)


def e3_terms(means, log_scales, quats, rp, cfg):
    """Ba loss E3 (chưa nhân λ) trên các Gaussian đã chọn. Trả dict tensor."""
    floor = float(np.log(cfg.e3_floor))
    flat = torch.relu(log_scales.min(-1).values - floor).mean()
    xy = means[:, :2].detach()
    with torch.no_grad():
        n_r = rp.normals(xy[:, 0], xy[:, 1])
        h = rp.hm(xy[:, 0], xy[:, 1])
    R = quat_to_rotmat(quats)
    n_g = R[torch.arange(R.shape[0], device=R.device), :, log_scales.argmin(-1)]
    normal = (1 - (n_g * n_r).sum(-1).abs()).mean()
    dist = (means[:, 2] - h) * n_r[:, 2]
    anchor = F.smooth_l1_loss(dist / cfg.e3_delta, torch.zeros_like(dist), beta=1.0)
    srt = log_scales.sort(-1).values
    aniso = torch.relu(srt[:, 2] - srt[:, 1] - float(np.log(cfg.e4_aniso_max))).mean()
    return {"flat": flat, "normal": normal, "anchor": anchor, "aniso": aniso,
            "_aspect": torch.exp(srt[:, 2] - srt[:, 1]).detach(), "_dist": dist.detach(), "_dot": (n_g * n_r).sum(-1).abs().detach()}


# ---------------------------------------------------------------------------
# Vá SplatAD
def install(cfg):
    from nerfstudio.model_components.strategy import ADMCMCStrategy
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
        if cfg.depth_loss or virtual_enabled(cfg):
            self.config.output_depth_during_training = True     # cần ED khi train
        if needs_road(cfg):
            dm = _CTX.get("dm")
            if dm is None:
                raise RuntimeError("[E3] không lấy được datamanager khi dựng model (cần camera + ảnh để dựng mặt đường)")
            ds = dm.train_dataset
            self._e2.set_cameras(ds._dataparser_outputs.image_filenames, ds.cameras)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            t0 = time.time()
            rp = build_road_prior(self._e2, prior.to(dev), pts, lambda i: ds.get_numpy_image(i), cfg, dev)
            self._e2.road = rp
            inf = rp.info
            print(f"[E3] mặt đường: {inf['n_road_cells']:,} ô đường ({inf['road_area_m2']:.0f} m²) từ {inf['images_used']} ảnh; "
                  f"{100 * inf['road_cells_with_lidar_frac']:.1f}% ô có lidar thật; {inf['n_pseudo_cells']:,} ô chỉ camera thấy "
                  f"-> {inf['n_pseudo_points']:,} điểm giả; bản đồ nâng {inf['map_offset_cm']:.1f} cm cho khớp lidar mặt đường "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if "single_plane_abs_residual_cm" in inf:
                print(f"[E3] nếu coi cả đường là 1 mặt phẳng: lệch trung vị {inf['single_plane_abs_residual_cm']['p50']:.1f} cm, "
                      f"p90 {inf['single_plane_abs_residual_cm']['p90']:.1f} cm; độ nghiêng mặt đường p90 "
                      f"{inf['road_tilt_deg']['p90']:.1f}°", flush=True)
        orig_pop(self)
        print(f"[E2] khởi tạo: {self.num_points:,} Gaussian"
              + (f" (đã bỏ {self._e2.init_removed:,} close_points dưới mặt đất)" if cfg.drop_ug_init else "")
              + (f", thêm {self._e2.n_pseudo:,} điểm giả trên mặt đường" if cfg.e3_pseudo else ""), flush=True)

    def create_gauss_param_dict(self, dyn, static_list, flip_actors_at_init=True):
        e2 = getattr(self, "_e2", None)
        if e2 is not None and len(static_list) == 1 and not e2.init_done:
            e2.init_done = True
            new = static_list[0]
            if cfg.drop_ug_init:
                new, n = filter_close_points(new, int(self.config.n_far_points), e2.prior.hm_full, cfg.init_margin)
                e2.init_removed = n
            if cfg.e3_pseudo and e2.road is not None and len(e2.road.pseudo_xyz):
                cap = cfg.e3_pseudo_max if cfg.e3_pseudo_max >= 0 else (e2.init_removed or len(e2.road.pseudo_xyz))
                P = np.c_[e2.road.pseudo_xyz, e2.road.pseudo_rgb.astype(np.float32)]
                if len(P) > cap:
                    P = P[np.random.default_rng(0).choice(len(P), cap, replace=False)]
                new = torch.cat([new, torch.as_tensor(P, dtype=new.dtype, device=new.device)], 0)
                e2.n_pseudo = len(P)
            static_list = [new]
        return orig_create(self, dyn, static_list, flip_actors_at_init)

    def get_camera_outputs(self, camera):
        if self.training:
            md = camera.metadata or {}
            self._e2_cam = md.get("cam_idx")
            self._e2_camera = camera
        return orig_cam(self, camera)

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        ld = orig_loss(self, outputs, batch, metrics_dict)
        e2 = getattr(self, "_e2", None)
        if e2 is None or not self.training:
            return ld
        lam_op = self.config.mcmc_opacity_reg_lambda
        if cfg.road_no_opacity_reg and lam_op and isinstance(self.strategy, ADMCMCStrategy):
            road = e2.road_layer(self.means.detach(), self.id.detach(), int(self.dynamic_actors.n_actors))
            ld["mcmc_opacity_reg"] = opacity_reg_excluding(self.opacities, road, lam_op)
            if e2.due(int(self.step)):
                e2.reg_last = {"reg_n_exempt": int(road.sum()), "reg_n_total": int(road.numel())}
        cam_idx = getattr(self, "_e2_cam", None)
        step = int(self.step)
        if cfg.depth_loss and "image" in batch and cam_idx is not None and outputs.get("depth") is not None:
            l = e2.depth_loss(outputs["depth"], cam_idx, step)
            if l is not None:
                ld["e2_road_depth_loss"] = l
        if e2.road is not None:
            ld.update(e2.e3_loss(self.means, self.scales, self.quats, self.id.detach(),
                                 int(self.dynamic_actors.n_actors), step))
        if "image" in batch and cam_idx is not None and e2.road is not None and e2.e4_due(step):
            ld.update(virtual_step(self, e2, int(cam_idx), step))
        e2.tick(step)
        self._e2_cam = self._e2_camera = None
        return ld

    def virtual_step(self, e2, i, step):
        """Render camera ảo dịch làn trong cùng bước train (gradient cộng dồn vào cùng 1 lần backward)."""
        camera = getattr(self, "_e2_camera", None)
        if camera is None or self._get_downscale_factor() != 1:
            return {}
        dev = self.means.device
        opt = self.camera_velocity_optimizer
        adj = None
        if cfg.rs and getattr(opt.config, "enabled", False) and hasattr(opt, "time_to_center_pixel_adjustment"):
            adj = opt.time_to_center_pixel_adjustment.detach().reshape(-1).cpu()

        def ttc_adj(j):
            k = e2.sensor_idx(j)
            return 0.0 if adj is None or k is None else float(adj[int(k.reshape(-1)[0])])

        plan = e2.e4_plan(i, dev, ttc_adj)
        if plan is None:
            return {}
        tgt = e2.e4_target(plan, dev, ttc_adj)
        vc = deepcopy(camera)
        vc.camera_to_worlds = vc.camera_to_worlds.clone()
        vc.camera_to_worlds[..., :3, 3] += plan["offset"].to(vc.camera_to_worlds)
        j = plan["j"]
        if j is not None and j != i:            # màu (embedding) theo camera nguồn
            k, old = e2.sensor_idx(j), (vc.metadata or {}).get("sensor_idxs")
            if k is None or old is None:
                return {}
            vc.metadata = dict(vc.metadata, sensor_idxs=k.reshape(old.shape).to(old))
        keep = {n: getattr(self, n) for n in ("info", "last_size") if hasattr(self, n)}
        try:
            out = orig_cam(self, vc)
        finally:
            for n, x in keep.items():           # densification / log của bước này vẫn dùng camera thật
                setattr(self, n, x)
        return e2.e4_loss(out, plan, tgt, step)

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
            e2.images = lambda i: ds.get_numpy_image(i)
            if cfg.out:
                Path(cfg.out).mkdir(parents=True, exist_ok=True)
                info = {"e2": vars(cfg), "ground_map": e2.prior.info, "init_removed": e2.init_removed}
                if e2.road is not None:
                    info.update({"road": e2.road.info, "n_pseudo_init": e2.n_pseudo})
                    traj = ds.cameras.camera_to_worlds.reshape(-1, 3, 4)[:, :, 3].detach().cpu().numpy()
                    e2.road.save(Path(cfg.out) / "road_prior.npz", {"cam_traj": traj.astype(np.float32)})
                (Path(cfg.out) / "e2_config.json").write_text(json.dumps(info, indent=1, default=str))

    M.populate_modules = populate_modules
    M.create_gauss_param_dict = create_gauss_param_dict
    M.get_camera_outputs = get_camera_outputs
    M.get_loss_dict = get_loss_dict
    P.__init__ = pipe_init
    print(f"[E2] đã vá SplatAD: depth_loss={cfg.depth_loss} (λ {cfg.lam}, từ bước {cfg.start}), "
          f"drop_ug_init={cfg.drop_ug_init}, road_no_opacity_reg={cfg.road_no_opacity_reg} (phạm vi: "
          f"{'chỉ ô đường' if cfg.reg_scope == 'road' else 'mọi ô sát mặt đất'})", flush=True)
    if cfg.rs or virtual_enabled(cfg) or cfg.e4_aniso:
        print(f"[E4] D* có rolling shutter={cfg.rs}; λ kim {cfg.e4_aniso} (dài/rộng ≤ {cfg.e4_aniso_max:g}); camera ảo: λ độ sâu "
              f"{cfg.e4_depth}, màu {cfg.e4_rgb}, kết cấu {cfg.e4_tex}, dịch ±{cfg.e4_min_shift:g}–{cfg.e4_max_shift:g} m, từ bước "
              f"{cfg.e4_start}, mỗi {cfg.e4_every} ảnh", flush=True)
    if e3_enabled(cfg):
        print(f"[E3] bật: điểm giả={cfg.e3_pseudo}, λ dẹt {cfg.e3_flat} (sàn {1000 * cfg.e3_floor:.0f} mm), λ pháp tuyến "
              f"{cfg.e3_normal}, λ neo {cfg.e3_anchor} (δ {100 * cfg.e3_delta:.0f} cm), dải mặt đường ±{cfg.e3_band} m", flush=True)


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
    ap.add_argument("--e2-road-no-opacity-reg", dest="road_no_opacity_reg", type=b, default=True)
    ap.add_argument("--e2-road-band", dest="road_band", type=float, default=0.3)
    ap.add_argument("--e2-reg-scope", dest="reg_scope", choices=["all", "road"], default="all",
                    help="Miễn phạt độ đục cho lớp sát mặt đất ở: mọi ô bản đồ (all, như E2 gốc) / chỉ ô đường (road)")
    ap.add_argument("--e2-cell", dest="cell", type=float, default=0.5)
    ap.add_argument("--e2-log-every", dest="log_every", type=int, default=500)
    ap.add_argument("--e2-out", dest="out", default=None, help="Thư mục ghi e2_config.json + e2_log.jsonl")
    # E3: mặt đường hình học (mặc định tắt hết -> hành vi y hệt E2)
    ap.add_argument("--e3-pseudo", dest="e3_pseudo", type=b, default=False, help="Thêm điểm khởi tạo giả trên ô đường chưa có lidar")
    ap.add_argument("--e3-flat", dest="e3_flat", type=float, default=0.0, help="λ loss dẹt (0 = tắt)")
    ap.add_argument("--e3-normal", dest="e3_normal", type=float, default=0.0, help="λ loss pháp tuyến (0 = tắt)")
    ap.add_argument("--e3-anchor", dest="e3_anchor", type=float, default=0.0, help="λ loss neo mềm (0 = tắt)")
    ap.add_argument("--e3-band", dest="e3_band", type=float, default=0.3, help="Gaussian mặt đường: tâm cách mặt đất ≤ (m)")
    ap.add_argument("--e3-floor", dest="e3_floor", type=float, default=0.003, help="Độ dày tối thiểu mục tiêu (m)")
    ap.add_argument("--e3-delta", dest="e3_delta", type=float, default=0.03, help="δ của Huber trong loss neo (m)")
    ap.add_argument("--e3-pseudo-max", dest="e3_pseudo_max", type=int, default=-1,
                    help="Số điểm giả tối đa; -1 = bằng số close_points đã bỏ (giữ tổng Gaussian ≤ gốc)")
    ap.add_argument("--e3-pseudo-per-cell", dest="e3_pseudo_per_cell", type=int, default=4)
    ap.add_argument("--e3-lidar-min", dest="e3_lidar_min", type=int, default=1,
                    help="Ô đường có ít hơn số điểm lidar sát đất này thì rải điểm giả")
    ap.add_argument("--e3-road-frac", dest="e3_road_frac", type=float, default=0.6,
                    help="Ô là đường nếu ≥ tỉ lệ này số tia mặt đất rơi vào ô thuộc mask đường")
    ap.add_argument("--e3-min-votes", dest="e3_min_votes", type=int, default=3)
    # E4: chất lượng mặt đường khi dịch làn (mặc định tắt hết)
    ap.add_argument("--e2-rs", dest="rs", type=b, default=False, help="D* có rolling shutter, tính ở tư thế giữa ảnh như ED")
    ap.add_argument("--e4-aniso", dest="e4_aniso", type=float, default=0.0, help="λ phạt Gaussian mặt đường hình kim (0 = tắt)")
    ap.add_argument("--e4-aniso-max", dest="e4_aniso_max", type=float, default=4.0, help="Tỉ lệ dài/rộng được phép")
    ap.add_argument("--e4-depth", dest="e4_depth", type=float, default=0.0, help="λ loss độ sâu ở camera ảo")
    ap.add_argument("--e4-rgb", dest="e4_rgb", type=float, default=0.0, help="λ L1 màu (trung bình khối) ở camera ảo")
    ap.add_argument("--e4-tex", dest="e4_tex", type=float, default=0.0, help="λ sai lệch thống kê gradient ở camera ảo")
    ap.add_argument("--e4-start", dest="e4_start", type=int, default=7000, help="Bật camera ảo (sau khi hết tăng độ phân giải)")
    ap.add_argument("--e4-ramp", dest="e4_ramp", type=int, default=2000)
    ap.add_argument("--e4-every", dest="e4_every", type=int, default=2, help="Cứ mấy ảnh camera thì render 1 camera ảo")
    ap.add_argument("--e4-min-shift", dest="e4_min_shift", type=float, default=0.5)
    ap.add_argument("--e4-max-shift", dest="e4_max_shift", type=float, default=3.5)
    ap.add_argument("--e4-dmax", dest="e4_dmax", type=float, default=20.0)
    ap.add_argument("--e4-min-ratio", dest="e4_min_ratio", type=float, default=0.6)
    ap.add_argument("--e4-min-px", dest="e4_min_px", type=int, default=5000)
    ap.add_argument("--e4-dt", dest="e4_dt", type=float, default=0.1, help="Ảnh nguồn lệch thời gian tối đa (s); nhỏ để bóng xe khớp")
    ap.add_argument("--e4-same", dest="e4_same", type=float, default=0.5, help="Xác suất lấy chính ảnh i làm nguồn")
    ap.add_argument("--e4-pool", dest="e4_pool", type=int, default=4)
    ap.add_argument("--e4-tex-block", dest="e4_tex_block", type=int, default=16)
    ap.add_argument("--e4-preview-every", dest="e4_preview_every", type=int, default=2500)
    if "--" in argv:
        k = argv.index("--")
        mine, rest = argv[:k], argv[k + 1:]
    else:
        mine, rest = argv, []
    cfg = ap.parse_args(mine)
    if (cfg.depth_loss or needs_road(cfg)) and not cfg.masks:
        ap.error("--e2-depth-loss True / E3 / E4 / --e2-reg-scope road cần --e2-masks")
    return cfg, rest


def main():
    cfg, rest = parse(sys.argv[1:])
    install(cfg)
    from nerfstudio.scripts.train import entrypoint
    sys.argv = [sys.argv[0]] + rest
    entrypoint()


if __name__ == "__main__":
    main()
