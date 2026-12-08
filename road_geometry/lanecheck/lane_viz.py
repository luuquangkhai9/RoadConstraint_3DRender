"""Ảnh so sánh nhiều model ở các góc nhìn chọn sẵn (camera thật hoặc dịch làn). Không train lại.

Mỗi góc nhìn ra 1 tấm JPG: hàng trên = ảnh thật (chưa dịch, để tham khảo) + chú thích; mỗi model 1 hàng gồm
    ảnh màu render (đủ model, cả xe động) | độ sâu ED (phần tĩnh, gần = vàng/đỏ, xa = xanh/tối) | sai số độ sâu mặt đường
Sai số = (ED - D*) / D* trên pixel đường (D* = tia cắt bản đồ mặt đất dựng từ lidar EVAL, ô đường của prior, 1-30 m),
y hệt lane_depth_check.py: ĐỎ = báo XA hơn thật, XANH = báo GẦN hơn thật (đậm hẳn ở ±30%), trắng = đúng,
TÍM = không có bề mặt (độ đục tích luỹ < 0,5). Vùng không phải đường: ảnh màu render tối đi.

    python lane_viz.py --model r1=<config.yml> --model r6=<config.yml> --model r9=<config.yml> --prior road_prior.npz \
        --out viz [--views right_camera:3:0,left_camera:-3:5,...] [--scale 3]
View = camera:dịch(m):k  (k = thứ tự frame EVAL của camera đó, như cột k trong out/<model>/rows.csv).
Ra: viz/<camera>_s<dịch>_k<k>.jpg, viz/index.txt (tỉ lệ pixel sai từng model, từng góc).

Bộ ảnh cho báo cáo (lc.sh fig): --views report --scale 2 --tiles --strips, thêm vào thư mục ra:
    sheets/<view>.jpg          tấm so sánh như trên (1 tấm / góc nhìn)
    tiles/<view>/<model>_{rgb,depth,err}.jpg, tiles/<camera>_k<k>_gt.jpg   từng ảnh lẻ (độ phân giải gốc / scale) để tự ghép hình
    strips/<camera>_k<k>_{rgb,depth,err}.jpg   cùng 1 frame, cột = mức dịch làn, hàng = model (hàng đầu: ảnh thật ở cột dịch 0)
    colorbar_depth.png, colorbar_err.png       thanh màu chú thích
    index.txt, index.csv       tỉ lệ pixel sai từng model, từng góc
"""
import argparse
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_VIEWS = ("right_camera:3:0,right_camera:3:1,right_camera:3:17,left_camera:-3:0,left_camera:-3:5,"
                 "right_camera:-3:10,right_camera:-3:13,right_camera:-3:34,right_camera:0:10,front_camera:0:10")
REPORT_SHIFTS = {"right_camera": (-3, -2, 0, 2, 3), "left_camera": (-3, -2, 0, 2, 3), "front_camera": (-3, 0, 3)}
REPORT_FRAMES = {"right_camera": (0, 1, 10, 13, 17, 34), "left_camera": (0, 5, 20), "front_camera": (0, 10, 20)}
REPORT_VIEWS = ",".join(f"{c}:{s}:{k}" for c in REPORT_SHIFTS for k in REPORT_FRAMES[c] for s in REPORT_SHIFTS[c])
DEPTH_MAX = 80.0      # thang màu độ sâu (m), như color_depth
ERR_FULL = 0.30       # |sai số| tô đậm hẳn
BAD = 0.15            # ngưỡng "sai" như lane_depth_check


# ---------------------------------------------------------------- tô màu (numpy thuần, kiểm thử được)
def turbo(x):
    """Bảng màu turbo xấp xỉ đa thức (Google), x trong [0, 1] -> RGB [0, 1]."""
    x = np.clip(x, 0, 1)[..., None]
    c = np.array([[0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
                  [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
                  [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973]])
    p = np.stack([x[..., 0] ** i for i in range(6)], -1)
    return np.clip(p @ c.T, 0, 1)


def color_depth(ed, acc, dmin=1.0, dmax=DEPTH_MAX):
    """Độ sâu -> màu theo nghịch đảo độ sâu (gần = đỏ, xa = xanh tối); không có bề mặt = đen."""
    inv = (1.0 / np.clip(np.nan_to_num(ed, nan=dmax), dmin, dmax) - 1.0 / dmax) / (1.0 / dmin - 1.0 / dmax)
    rgb = turbo(np.sqrt(inv))
    rgb[~(np.isfinite(ed) & (acc >= 0.5))] = 0
    return rgb


def color_error(rel, road, cov, rgb):
    """rel = (ED - D*) / D*; road = pixel được đo; cov = có bề mặt. Nền = ảnh màu tối đi."""
    base = 0.35 * rgb.mean(-1, keepdims=True).repeat(3, -1)
    t = np.clip(np.nan_to_num(rel) / ERR_FULL, -1, 1)[..., None]
    red, blue, white = np.array([0.9, 0.05, 0.05]), np.array([0.1, 0.3, 1.0]), np.ones(3)
    col = np.where(t > 0, white * (1 - t) + red * t, white * (1 + t) + blue * (-t))
    out = base.copy()
    m = road & cov
    out[m] = col[m]
    out[road & ~cov] = np.array([0.8, 0.1, 0.8])
    return out


def stats(rel, road, cov):
    n = int(road.sum())
    if n == 0:
        return {"n": 0, "bad": float("nan"), "far": float("nan"), "near": float("nan"), "hole": float("nan")}
    r = np.nan_to_num(rel)
    return {"n": n, "bad": 100 * float((road & (~cov | (np.abs(r) > BAD))).sum()) / n,
            "far": 100 * float((road & cov & (r > BAD)).sum()) / n, "near": 100 * float((road & cov & (r < -BAD)).sum()) / n,
            "hole": 100 * float((road & ~cov).sum()) / n}


def u8(a):
    return a if a.dtype == np.uint8 else (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def to_img(a):
    from PIL import Image
    return Image.fromarray(u8(a))


def shrink(a, w):
    """Ảnh [h, w0, 3] -> uint8 rộng w (giữ tỉ lệ). Giữ bản nhỏ trong bộ nhớ thay cho float cỡ đầy đủ."""
    from PIL import Image
    im = to_img(a)
    if im.width != w:
        im = im.resize((w, max(1, round(im.height * w / im.width))), Image.BILINEAR)
    return np.asarray(im)


def get_font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:            # Pillow cũ
        return ImageFont.load_default()


def compose_strip(title, shifts, labels, grid, gt, tile_w, tile_h):
    """Cùng 1 frame: cột = mức dịch, hàng = model. grid[label][shift] = (ảnh uint8, stats) | None.
    gt: ảnh thật (chưa dịch) đặt ở cột dịch 0 của hàng đầu, None thì bỏ hàng đó."""
    from PIL import Image, ImageDraw
    font = get_font(max(14, tile_h // 14))
    pad = max(20, tile_h // 10)
    lw = max(70, tile_w // 4)                      # cột nhãn model bên trái
    rows = ([("anh that", {0: (gt, None)})] if gt is not None and 0 in shifts else []) + [(l, grid[l]) for l in labels]
    W = lw + len(shifts) * tile_w
    H = 2 * pad + len(rows) * (tile_h + pad)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((4, 2), title, fill=(0, 0, 0), font=font)
    for c, s in enumerate(shifts):
        d.text((lw + c * tile_w + 4, pad + 2), f"dich {s:+g} m" if s else "khong dich (tu the that)", fill=(0, 0, 0), font=font)
    for r, (label, cells) in enumerate(rows):
        y = 2 * pad + r * (tile_h + pad)
        d.text((4, y + tile_h // 2), label, fill=(0, 0, 0), font=font)
        for c, s in enumerate(shifts):
            cell = cells.get(s)
            if cell is None or cell[0] is None:
                continue
            img, st = cell
            sheet.paste(to_img(img).resize((tile_w, tile_h)), (lw + c * tile_w, y))
            if st is not None:
                d.text((lw + c * tile_w + 4, y + tile_h + 2), f"sai {st['bad']:.1f}% (xa {st['far']:.1f}, gan {st['near']:.1f})",
                       fill=(0, 0, 0), font=font)
    return sheet


def colorbars(out):
    """Thanh màu: độ sâu (gần -> xa) và sai số độ sâu mặt đường (-30% -> +30%, cộng ô tím = không có bề mặt)."""
    from PIL import Image, ImageDraw
    W, Hb, pad = 900, 40, 34
    font = get_font(18)
    # độ sâu: vị trí x theo đúng biến đổi của color_depth (căn bậc hai nghịch đảo độ sâu), trái = gần
    t = np.linspace(1, 0, W)
    bar = turbo(t)[None].repeat(Hb, 0)
    im = Image.new("RGB", (W + 40, Hb + 2 * pad), (255, 255, 255))
    im.paste(to_img(bar), (20, pad))
    d = ImageDraw.Draw(im)
    d.text((20, 4), "Do sau ED (m): gan -> xa; den = khong co be mat", fill=(0, 0, 0), font=font)
    for dm in (1, 2, 3, 5, 10, 20, 40, 80):
        inv = (1.0 / dm - 1.0 / DEPTH_MAX) / (1.0 - 1.0 / DEPTH_MAX)
        x = 20 + int(round((1 - np.sqrt(inv)) * (W - 1)))
        d.line([(x, pad + Hb), (x, pad + Hb + 6)], fill=(0, 0, 0), width=2)
        d.text((x - 8, pad + Hb + 8), str(dm), fill=(0, 0, 0), font=font)
    im.save(out / "colorbar_depth.png")
    # sai số
    rel = np.linspace(-ERR_FULL * 1.1, ERR_FULL * 1.1, W)[None].repeat(Hb, 0)
    m = np.ones_like(rel, dtype=bool)
    bar = color_error(rel, m, m, np.zeros(rel.shape + (3,)))
    im = Image.new("RGB", (W + 200, Hb + 2 * pad), (255, 255, 255))
    im.paste(to_img(bar), (20, pad))
    d = ImageDraw.Draw(im)
    d.text((20, 4), "Sai so do sau mat duong (ED - D*) / D*: xanh = gan hon that, do = xa hon that", fill=(0, 0, 0), font=font)
    for p in (-30, -15, 0, 15, 30):
        x = 20 + int(round((p / 100 + ERR_FULL * 1.1) / (2 * ERR_FULL * 1.1) * (W - 1)))
        d.line([(x, pad + Hb), (x, pad + Hb + 6)], fill=(0, 0, 0), width=2)
        d.text((x - 14, pad + Hb + 8), f"{p:+d}%" if p else "0", fill=(0, 0, 0), font=font)
    d.rectangle([W + 50, pad, W + 50 + Hb, pad + Hb], fill=(204, 26, 204))
    d.text((W + 50 + Hb + 8, pad + 8), "khong co\nbe mat", fill=(0, 0, 0), font=font)
    im.save(out / "colorbar_err.png")


def compose(view_name, gt, rows, tile_w, tile_h):
    """gt: ảnh thật [h, w, 3] | None; rows: list (nhãn, ảnh màu, độ sâu màu, sai số màu, stats). -> PIL.Image."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=max(14, tile_h // 16))
    except TypeError:            # Pillow cũ
        font = ImageFont.load_default()
    pad = max(18, tile_h // 12)
    W = 3 * tile_w
    H = (tile_h + pad) * (len(rows) + 1)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((4, 2), f"{view_name} | hang dau: anh that (CHUA dich) | cot: render mau, do sau ED, sai so do sau mat duong",
           fill=(0, 0, 0), font=font)
    if gt is not None:
        sheet.paste(to_img(gt).resize((tile_w, tile_h)), (0, pad))
    leg = d.textbbox((0, 0), "A", font=font)[3] + 4
    x0 = tile_w + 10
    for i, (txt, col) in enumerate([("DO = bao XA hon that (dam o +30%)", (230, 13, 13)),
                                    ("XANH = bao GAN hon that (dam o -30%)", (26, 77, 255)),
                                    ("TRANG = dung, TIM = khong co be mat", (204, 26, 204)),
                                    ("Sai = |sai so| > 15% hoac khong co be mat", (0, 0, 0))]):
        d.text((x0, pad + 8 + i * leg), txt, fill=col, font=font)
    for j, (label, rgb, dep, err, st) in enumerate(rows):
        y = (tile_h + pad) * (j + 1)
        d.text((4, y + 2), f"{label}: sai {st['bad']:.1f}% (xa {st['far']:.1f}%, gan {st['near']:.1f}%, "
                           f"khong be mat {st['hole']:.1f}%) tren {st['n']:,} px duong", fill=(0, 0, 0), font=font)
        for c, a in enumerate((rgb, dep, err)):
            sheet.paste(to_img(a).resize((tile_w, tile_h)), (c * tile_w, y + pad))
    return sheet


# ---------------------------------------------------------------- render
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="nhãn=config.yml (theo thứ tự hàng)")
    ap.add_argument("--prior", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--views", default=DEFAULT_VIEWS, help="danh sách camera:dịch:k, hoặc 'report' (bộ cho báo cáo)")
    ap.add_argument("--scale", type=int, default=3, help="ảnh ra = độ phân giải gốc / scale")
    ap.add_argument("--dmin", type=float, default=1.0)
    ap.add_argument("--dmax", type=float, default=30.0)
    ap.add_argument("--dstar-pose", choices=["viewmat", "c2w"], default="viewmat",
                    help="Pose tính D*: viewmat gsplat đã render (mặc định) / c2w dataset (cách đo trước 12/2026)")
    ap.add_argument("--tiles", action="store_true", help="lưu thêm từng ảnh lẻ vào tiles/ (độ phân giải gốc / scale)")
    ap.add_argument("--strips", action="store_true", help="lưu thêm dải ảnh theo mức dịch làn vào strips/")
    ap.add_argument("--sheet-w", type=int, default=640, help="bề rộng mỗi ô trong tấm so sánh / dải ảnh")
    ap.add_argument("--quality", type=int, default=90)
    a = ap.parse_args()
    if a.views == "report":
        a.views = REPORT_VIEWS
    sheet_dir = a.out / "sheets" if (a.tiles or a.strips) else a.out

    import torch
    import torch.nn.functional as F
    from ground_probe import HeightMap, Probe, build_ground_map, ground_depth, pixel_rays, scan_points
    from render_depth import camera_frames, load_pipeline
    from splatad_e2 import load_road_prior

    views = []
    for v in a.views.split(","):
        cam, s, k = v.strip().split(":")
        views.append((cam, float(s), int(k)))
    a.out.mkdir(parents=True, exist_ok=True)
    sheet_dir.mkdir(parents=True, exist_ok=True)
    colorbars(a.out)
    tiles = {v: [] for v in views}
    gts = {}
    for spec in a.model:
        label, cfg = spec.split("=", 1)
        t0 = time.time()
        pipeline = load_pipeline(Path(cfg), None)
        model, dm = pipeline.model, pipeline.datamanager
        model.eval()
        dev = model.device
        rp = load_road_prior(a.prior, dev)
        train_scans, eval_scans = scan_points(dm.train_lidar_dataset), scan_points(dm.eval_lidar_dataset)
        traj = np.stack([s[2] for s in sorted(train_scans + eval_scans, key=lambda s: s[0])])
        cam_xy = [ds_.cameras.camera_to_worlds[:, :2, 3].numpy() for ds_ in (dm.train_dataset, dm.eval_dataset)]
        Hm, x0, y0, _ = build_ground_map(np.concatenate([s[1] for s in eval_scans]),
                                         np.concatenate([traj[:, :2]] + cam_xy), cell=0.5)
        hm = HeightMap(Hm, x0, y0, 0.5, dev)
        ids = model.gauss_params["id"].detach().reshape(-1)
        keep = (ids > int(model.dynamic_actors.n_actors) - 0.5).float()
        probe = Probe(model)
        shift_sign = dm.eval_lidar_dataset.metadata.get("lane_shift_sign", 1)
        print(f"=== {label}: nạp xong ({time.time() - t0:.0f}s), {len(views)} góc nhìn", flush=True)
        for (cam_name, s, k) in views:
            frames = [f for f in camera_frames(dm, cam_name) if f["split"] == "eval"]
            if k >= len(frames):
                print(f"  bỏ {cam_name}:{s:+g}:{k} (chỉ có {len(frames)} frame eval)", flush=True)
                continue
            dset, i = frames[k]["_ds"], frames[k]["idx"]
            cam = deepcopy(dset.cameras[i:i + 1]).to(dev)
            vel = cam.metadata["velocities"][0] if cam.metadata and "velocities" in cam.metadata else None
            if vel is None or float(vel.norm()) < 1e-3:
                vel = torch.tensor([1.0, 0.0, 0.0], device=dev)
            right = torch.cross(vel / vel.norm(), torch.tensor([0.0, 0.0, 1.0], device=dev), dim=0)
            c = deepcopy(cam)
            if s:
                c.camera_to_worlds[..., :2, 3] += s * shift_sign * right[:2]
            with torch.no_grad():
                out = probe.forward(c)
                rgb = out["rgb"].float()
                rgb = rgb.reshape(rgb.shape[-3], rgb.shape[-2], 3) if rgb.dim() > 3 else rgb
                G = probe.geom(c, keep, None)
                H, W = G["acc"].shape
                scale = W / float(c.width.item())
                K = torch.tensor([[float(c.fx) * scale, 0, float(c.cx) * scale],
                                  [0, float(c.fy) * scale, float(c.cy) * scale], [0, 0, 1]], device=dev)
                c2w = probe.dstar_c2w(c, a.dstar_pose, G["vm"])
                rays = pixel_rays(K, H, W, a.scale, dev)
                dstar = ground_depth(hm, c2w, rays)
                dvec = torch.stack([rays[..., 0], -rays[..., 1], -rays[..., 2]], -1) @ c2w[:3, :3].T
                g = c2w[:3, 3] + torch.nan_to_num(dstar)[..., None] * dvec
                road = torch.isfinite(dstar) & (dstar >= a.dmin) & (dstar <= a.dmax)
                road &= torch.nan_to_num(rp.road_map(g[..., 0], g[..., 1])) > 0.5
                sl = (slice(None, None, a.scale), slice(None, None, a.scale))
                ed, acc = G["ed"][sl].cpu().numpy(), G["acc"][sl].cpu().numpy()
                h, w = ed.shape
                rgb_s = F.adaptive_avg_pool2d(rgb.permute(2, 0, 1)[None], (h, w))[0].permute(1, 2, 0).cpu().numpy()
                del G, out
            ds_ = dstar.cpu().numpy()[:h, :w]
            rm = road.cpu().numpy()[:h, :w]
            cov = np.isfinite(ed) & (acc >= 0.5)
            rel = np.where(cov & rm, (np.nan_to_num(ed) - np.nan_to_num(ds_)) / np.maximum(np.nan_to_num(ds_), 1e-3), np.nan)
            st = stats(rel, rm, cov)
            imgs = (rgb_s, color_depth(ed, acc), color_error(rel, rm, cov, rgb_s))
            vname = f"{cam_name}_s{s:+g}_k{k}"
            if a.tiles:
                td = a.out / "tiles" / vname
                td.mkdir(parents=True, exist_ok=True)
                for kind, im in zip(("rgb", "depth", "err"), imgs):
                    to_img(im).save(td / f"{label}_{kind}.jpg", quality=a.quality)
            tiles[(cam_name, s, k)].append((label,) + tuple(shrink(im, a.sheet_w) for im in imgs) + (st,))
            del imgs
            if (cam_name, k) not in gts:
                try:
                    g_img = dset.get_numpy_image(i)
                    if a.tiles:
                        (a.out / "tiles").mkdir(parents=True, exist_ok=True)
                        to_img(shrink(g_img, w)).save(a.out / "tiles" / f"{cam_name}_k{k}_gt.jpg", quality=a.quality)
                    gts[(cam_name, k)] = shrink(g_img, a.sheet_w)
                except Exception as ex:      # noqa: BLE001
                    print(f"  không lấy được ảnh thật: {ex}", flush=True)
                    gts[(cam_name, k)] = None
            print(f"  {label} {cam_name} dịch {s:+g} k={k}: sai {st['bad']:.1f}% (xa {st['far']:.1f}%, gần "
                  f"{st['near']:.1f}%, không bề mặt {st['hole']:.1f}%)", flush=True)
        del pipeline, model, dm, probe
        torch.cuda.empty_cache()

    lines = ["Tỉ lệ pixel đường sai (|ED - D*| / D* > 15% hoặc không có bề mặt), như lane_depth_check.py"]
    csv = ["view,camera,shift_m,k,model,n_road_px,bad_pct,far_pct,near_pct,no_surface_pct"]
    for (cam_name, s, k), rows in tiles.items():
        if not rows:
            continue
        h, w = rows[0][1].shape[:2]
        name = f"{cam_name}_s{s:+g}_k{k}"
        compose(f"{cam_name} dich {s:+g} m, frame eval k={k}", gts.get((cam_name, k)), rows, w, h).save(
            sheet_dir / f"{name}.jpg", quality=88)
        lines.append(f"{name}: " + ", ".join(f"{r[0]} {r[4]['bad']:.1f}% (xa {r[4]['far']:.1f}, gần {r[4]['near']:.1f})"
                                              for r in rows))
        csv += [f"{name},{cam_name},{s:g},{k},{r[0]},{r[4]['n']},{r[4]['bad']:.2f},{r[4]['far']:.2f},"
                f"{r[4]['near']:.2f},{r[4]['hole']:.2f}" for r in rows]
    n_strip = 0
    if a.strips:
        (a.out / "strips").mkdir(parents=True, exist_ok=True)
        labels = [spec.split("=", 1)[0] for spec in a.model]
        for cam_name, k in dict.fromkeys((c, k) for (c, _, k) in views):
            shifts = sorted(s for (c, s, kk) in views if c == cam_name and kk == k and tiles[(c, s, kk)])
            if len(shifts) < 2:
                continue
            for j, kind in ((1, "rgb"), (2, "depth"), (3, "err")):
                grid = {l: {} for l in labels}
                for s in shifts:
                    for r in tiles[(cam_name, s, k)]:
                        grid[r[0]][s] = (r[j], r[4] if kind == "err" else None)
                h, w = tiles[(cam_name, shifts[0], k)][0][1].shape[:2]
                tw = min(w, 480)
                compose_strip(f"{cam_name}, frame eval k={k}: "
                              + {"rgb": "anh mau render", "depth": "do sau ED", "err": "sai so do sau mat duong"}[kind],
                              shifts, labels, grid, gts.get((cam_name, k)) if kind == "rgb" else None,
                              tw, round(h * tw / w)).save(a.out / "strips" / f"{cam_name}_k{k}_{kind}.jpg", quality=88)
                n_strip += 1
    (a.out / "index.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (a.out / "index.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Xong: {a.out} ({sum(1 for r in tiles.values() if r)} tấm so sánh, {n_strip} dải ảnh"
          f"{', có ảnh lẻ trong tiles/' if a.tiles else ''})")


if __name__ == "__main__":
    main()
