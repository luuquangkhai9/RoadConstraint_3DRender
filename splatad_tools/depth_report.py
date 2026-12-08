"""Dựng video RGB | độ sâu (có thang màu "Depth (m)") và đo độ chính xác độ sâu VÙNG ĐƯỜNG của SplatAD, cho từng camera,
rồi SO SÁNH CÁC CAMERA (vd. camera trước vs hai bên hông: vùng mù lidar sát xe).

Input: thư mục do render_depth.py tạo (mỗi camera một thư mục con có frames.json).
Chạy bằng Python có torch + transformers + matplotlib (Python mặc định của Kaggle):
    python depth_report.py --in /tmp/depth_084 --out /kaggle/working/depth_084

Output:
  <out>/camera_compare.csv, camera_compare.png     ★ bảng + biểu đồ so sánh các camera
  <out>/<camera>/
    rgb_depth.mp4                 trái: ảnh SplatAD render | phải: bản đồ độ sâu + thang màu (giống ảnh demo)
    rgb_depth_laneshift3.mp4      như trên, camera dịch ngang 3 m (vị trí xe chưa từng đi qua)
    road_depth_error.mp4          trái: ảnh thật, điểm lidar trên mặt đường tô màu theo sai số độ sâu | phải: độ sâu SplatAD
    stills/*.png                  vài khung hình tĩnh cho báo cáo
    road_depth_metrics.json       sai số độ sâu, độ phủ lidar, PSNR, độ phẳng mặt đường
    per_frame.csv                 chỉ số từng frame
    road_depth_error_plot.png     sai số theo khoảng cách + theo thời gian
    road_depth_diagnosis.mp4      ★ CHẨN ĐOÁN: điểm lidar trên đường tô theo NGUYÊN NHÂN sai | độ sâu trung vị camera
    road_depth_diagnosis.png      tỉ lệ từng nguyên nhân + sai số camera vs lidar do model render, theo khoảng cách
  <out>/camera_compare_diagnosis.png   tỉ lệ nguyên nhân của từng camera

Chẩn đoán (cần render_depth.py bản mới; với mỗi điểm lidar thật trên mặt đường, độ sâu thật d):
  dung         |ED - d| <= 15% d
  trong suot   tia camera tới 1.15 d mà độ đục tích luỹ vẫn < 0.5: mặt đường gần như trong suốt với camera,
               tia đi xuyên qua và ED bị kéo về các Gaussian ở xa phía sau
  chan truoc   độ đục tích luỹ đã >= 0.5 trước 0.85 d: Gaussian thừa (floater) chắn trước mặt đường
  ED bi keo    mặt đường đủ đục và đúng chỗ (độ sâu trung vị đúng) nhưng ED vẫn lệch vì phần đuôi phía sau
  + "lidar do model render": model render lại đúng tia lidar thật đi qua điểm đó. Lidar đúng mà camera sai
    -> hình học chỉ đúng theo góc nhìn của lidar (mặt đường được lidar giám sát theo tia của lidar, không theo tia camera).

Cách đo:
  * Độ sâu thật = lidar (đã chiếu vào ảnh trong render_depth.py, 1 lần quét gần thời điểm nhất).
    Vùng đường = SegFormer (Cityscapes, lớp "road") trên ảnh thật.
    Chỉ số: AbsRel = |d_pred - d_lidar| / d_lidar, MAE, RMSE (m), δ<1.25.
  * ĐỘ PHỦ LIDAR: trong các pixel mặt đường (xếp theo khoảng cách, lấy từ độ sâu render), bao nhiêu % có điểm lidar
    trong bán kính vài pixel. Vùng mù sát xe -> độ phủ 0-10 m thấp. Phần không có lidar thì KHÔNG đo được sai số.
  * PSNR toàn ảnh và vùng đường (ảnh render vs ảnh thật) -> "RGB có tốt không".
  * Ảnh dịch làn không có lidar -> đo ĐỘ PHẲNG: dựng điểm 3D mặt đường từ độ sâu render, khớp mặt phẳng, đo độ lệch (cm).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_regions import Segmenter  # noqa: E402  (SegFormer Cityscapes)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DIST_BINS = [(0, 10), (10, 20), (20, 40), (40, 80)]
BIN_LABELS = [f"{lo:g}-{hi:g}m" for lo, hi in DIST_BINS]

# Chẩn đoán: (khoá, nhãn ASCII trên video, nhãn biểu đồ, màu RGB)
CATS = [("ok", "dung (<=15%)", "đúng (≤15%)", (60, 200, 60)),
        ("transparent", "mat duong trong suot", "mặt đường trong suốt", (235, 45, 45)),
        ("floater", "vat chan phia truoc", "Gaussian chắn phía trước", (40, 170, 255)),
        ("tail", "ED bi keo (be mat dung)", "ED bị kéo (bề mặt đúng)", (255, 165, 0))]
TOL = 0.15


def classify(ed, d, w_lo, w_hi):
    """Mỗi điểm lidar trên đường -> chỉ số trong CATS. w_lo/w_hi = độ đục tích luỹ camera tới 0.85 d / 1.15 d."""
    cat = np.full(len(d), 3)
    cat[w_hi < 0.5] = 1
    cat[w_lo >= 0.5] = 2
    cat[np.abs(ed - d) <= TOL * d] = 0
    return cat


def diag_metrics(D):
    """D: dict mảng theo điểm (ed, d, cmed, cat, [lr_gt, lr_raw, lr_med, lr_acc], w_hi)."""
    n = len(D["d"]) if D else 0
    if n == 0:
        return {"n": 0}
    rel = lambda p, g: np.abs(p - g) / np.maximum(g, 1e-3)  # noqa: E731
    m = {"n": int(n)}
    for i, (key, *_r) in enumerate(CATS):
        m[f"frac_{key}"] = float(np.mean(D["cat"] == i))
    cam_ed, cam_med = rel(D["ed"], D["d"]), rel(D["cmed"], D["d"])
    m.update({"medrel_cam_ed": float(np.median(cam_ed)), "absrel_cam_ed": float(np.mean(cam_ed)),
              "medrel_cam_median": float(np.median(cam_med)), "absrel_cam_median": float(np.mean(cam_med)),
              "cam_opacity_at_1.15d_mean": float(np.mean(D["w_hi"]))})
    if "lr_gt" in D:
        l_raw, l_med = rel(D["lr_raw"], D["lr_gt"]), rel(D["lr_med"], D["lr_gt"])
        cam_bad = D["cat"] != 0
        lid_ok = l_med <= TOL
        m.update({"medrel_lidar_raw": float(np.median(l_raw)), "absrel_lidar_raw": float(np.mean(l_raw)),
                  "medrel_lidar_median": float(np.median(l_med)), "absrel_lidar_median": float(np.mean(l_med)),
                  "lidar_opacity_mean": float(np.mean(D["lr_acc"])),
                  "frac_lidar_ok": float(np.mean(lid_ok)),
                  "frac_lidar_ok_among_cam_wrong": float(np.mean(lid_ok[cam_bad])) if cam_bad.any() else None})
    return m


# ---------------------------------------------------------------------------
# Vẽ
def colorize(x, vmin, vmax, cmap):
    t = np.clip((x.astype(np.float32) - vmin) / (vmax - vmin), 0, 1)
    return (plt.get_cmap(cmap)(t)[..., :3] * 255).astype(np.uint8)


def colorbar_img(height, vmin, vmax, cmap, label, width=None):
    """Thang màu dọc giống ảnh mẫu: tiêu đề ở trên, 5 vạch chia."""
    width = width or max(110, height // 7)
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor("white")
    fs = max(7, height // 50)
    ax = fig.add_axes([0.10, 0.03, 0.14, 0.88])
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    cb = matplotlib.colorbar.ColorbarBase(ax, cmap=plt.get_cmap(cmap), norm=norm, ticks=np.linspace(vmin, vmax, 5))
    cb.ax.set_yticklabels([f"{t:.3g}" for t in np.linspace(vmin, vmax, 5)])
    cb.ax.tick_params(labelsize=fs)
    fig.text(0.04, 0.955, label, fontsize=fs, ha="left", va="center")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    if img.shape[0] != height:
        img = np.asarray(Image.fromarray(img).resize((int(img.shape[1] * height / img.shape[0]), height)))
    return img


def put_text(img, text, line=0, scale=None, color=(255, 255, 0)):
    """Chữ ASCII (cv2 không vẽ được dấu tiếng Việt) ở góc trên trái; line = dòng thứ mấy."""
    import cv2
    H = img.shape[0]
    scale = scale or max(0.5, H / 900)
    org = (int(0.015 * img.shape[1]), int(H * (0.05 + 0.055 * line)))
    th = max(2, int(scale * 2.5))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)
    return img


def resize_w(img, width):
    h, w = img.shape[:2]
    h2 = int(round(h * width / w / 2)) * 2
    return np.asarray(Image.fromarray(img).resize((width, h2), Image.BILINEAR))


class VideoWriter:
    def __init__(self, path, fps, width):
        import imageio.v2 as iio
        self.w = iio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=2)
        self.width, self.path, self.n = width, path, 0

    def add(self, frame):
        self.w.append_data(resize_w(frame, self.width))
        self.n += 1

    def close(self):
        self.w.close()
        print(f"  video: {self.path} ({self.n} frame)")


# ---------------------------------------------------------------------------
# Đo
def depth_metrics(pred, gt):
    if len(gt) == 0:
        return {"n": 0}
    err = pred - gt
    ratio = np.maximum(pred / gt, gt / np.maximum(pred, 1e-6))
    return {"n": int(len(gt)), "abs_rel": float(np.mean(np.abs(err) / gt)), "mae_m": float(np.mean(np.abs(err))),
            "median_abs_m": float(np.median(np.abs(err))), "rmse_m": float(np.sqrt(np.mean(err ** 2))),
            "bias_m": float(np.mean(err)), "delta1": float(np.mean(ratio < 1.25))}


def psnr(a, b, mask=None):
    d = (a.astype(np.float32) - b.astype(np.float32)) / 255.0
    d = d ** 2
    if mask is not None:
        if mask.sum() < 100:
            return np.nan
        d = d[mask]
    return float(10 * np.log10(1.0 / max(float(d.mean()), 1e-10)))


def plane_flatness(depth, mask, K, dmin=2.0, dmax=30.0, max_pts=30000, rng=np.random.default_rng(0)):
    """Khớp mặt phẳng y = a x + b z + c (toạ độ camera OpenCV, y hướng xuống) cho điểm mặt đường; trả độ lệch (m)."""
    v, u = np.nonzero(mask & (depth > dmin) & (depth < dmax))
    if len(u) < 500:
        return None
    if len(u) > max_pts:
        sel = rng.choice(len(u), max_pts, replace=False)
        u, v = u[sel], v[sel]
    z = depth[v, u].astype(np.float64)
    x = (u - K[0][2]) / K[0][0] * z
    y = (v - K[1][2]) / K[1][1] * z
    A = np.stack([x, z, np.ones_like(z)], 1)
    keep = np.ones(len(z), bool)
    for _ in range(4):   # khớp bền vững: bỏ dần điểm lệch xa (xe đỗ, vỉa hè bị mask nhầm...)
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        r = y - A @ coef
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) * 1.4826 + 1e-3
        keep = np.abs(r) < 3 * mad
    r = np.abs(r)
    return {"median_cm": float(np.median(r) * 100), "p90_cm": float(np.percentile(r, 90) * 100),
            "frac_gt_20cm": float(np.mean(r > 0.2)), "n": int(len(r))}


# ---------------------------------------------------------------------------
def report_camera(inp, out, a, seg):
    """Toàn bộ video + số liệu cho 1 camera. Trả về 1 dòng tóm tắt cho bảng so sánh."""
    import cv2
    meta = json.load(open(os.path.join(inp, "frames.json")))
    frames, shifts, cam = meta["frames"], [f"{s:g}" for s in meta["shifts"]], meta["camera"]
    print(f"\n===== {cam}: {len(frames)} frame =====", flush=True)
    os.makedirs(os.path.join(out, "stills"), exist_ok=True)
    H = frames[0]["H"]
    cbar = colorbar_img(H, a.dmin, a.dmax, a.cmap, "Depth (m)")
    ebar = colorbar_img(H, 0, a.err_max, "RdYlGn_r", "|Δd| (m)")
    still_ks = {len(frames) // 4, len(frames) // 2, 3 * len(frames) // 4}
    cov_radius = max(4, round(H / 150))   # pixel "có lidar" nếu cách điểm lidar gần nhất <= bán kính này

    vids = {s: VideoWriter(os.path.join(out, "rgb_depth.mp4" if s == "0" else f"rgb_depth_laneshift{s}.mp4"),
                           a.fps, a.width) for s in shifts}
    verr = VideoWriter(os.path.join(out, "road_depth_error.mp4"), a.fps, a.width)

    # chẩn đoán: chỉ có khi render_depth.py bản mới đã ghi đường cong độ đục (cw) vào lidar/*.npz
    sf = meta.get("surf_factors")
    has_diag = bool(sf) and "cw" in np.load(os.path.join(inp, "lidar", f"{frames[0]['k']:03d}.npz")).files
    vdiag, diag_pool = None, {}
    if has_diag:
        i_lo, i_hi = (int(np.argmin(np.abs(np.array(sf) - x))) for x in (1 - TOL, 1 + TOL))
        vdiag = VideoWriter(os.path.join(out, "road_depth_diagnosis.mp4"), a.fps, a.width)
        mbar = colorbar_img(H, a.dmin, a.dmax, a.cmap, "Median depth (m)")
    else:
        print("  (không có dữ liệu chẩn đoán: cần chạy render_depth.py bản mới)")

    pooled, cov, rows = {}, {lab: [0, 0] for lab in BIN_LABELS}, []
    for f in frames:
        k, split, K = f["k"], f["split"], f["K"]
        tag = "EVAL (khong dung khi train)" if split == "eval" else "train"
        gt = np.asarray(Image.open(os.path.join(inp, "gt", f"{k:03d}.png")).convert("RGB"))
        lab_gt, _ = seg(gt.astype(np.float32) / 255)
        road_gt = lab_gt == seg.road_id
        row = {"k": k, "split": split, "time": f["time"], "road_frac_gt": float(road_gt.mean())}

        for s in shifts:
            rgb = np.asarray(Image.open(os.path.join(inp, f"shift{s}", "rgb", f"{k:03d}.png")).convert("RGB"))
            depth = np.load(os.path.join(inp, f"shift{s}", "depth", f"{k:03d}.npy")).astype(np.float32)

            # video RGB | độ sâu
            left = put_text(rgb.copy(), f"{cam} | SplatAD | frame {k} | {tag}" + ("" if s == "0" else f" | lane shift {s} m"))
            frame = np.concatenate([left, colorize(depth, a.dmin, a.dmax, a.cmap), cbar], 1)
            vids[s].add(frame)
            if k in still_ks:
                Image.fromarray(resize_w(frame, a.width)).save(os.path.join(out, "stills", f"rgb_depth_shift{s}_{k:03d}.png"))

            # độ phẳng mặt đường dựng từ độ sâu render (mask đường lấy trên chính ảnh render)
            lab_pr, _ = seg(rgb.astype(np.float32) / 255)
            fl = plane_flatness(depth, lab_pr == seg.road_id, K)
            row[f"road_frac_render_shift{s}"] = float((lab_pr == seg.road_id).mean())
            if fl:
                row.update({f"flat_{kk}_shift{s}": vv for kk, vv in fl.items() if kk != "n"})

            if s != "0":
                continue
            # RGB có tốt không
            row["psnr_full"] = psnr(rgb, gt)
            row["psnr_road"] = psnr(rgb, gt, road_gt)

            # so với lidar (chỉ có ở đúng vị trí xe)
            L = np.load(os.path.join(inp, "lidar", f"{k:03d}.npz"))
            u, v, d = L["u"].astype(int), L["v"].astype(int), L["d"]
            ok = (d >= a.dmin) & (d <= a.max_dist)
            u, v, d = u[ok], v[ok], d[ok]
            pred = depth[v, u]
            on_road = road_gt[v, u]

            # độ phủ lidar trên mặt đường, theo khoảng cách (khoảng cách của pixel lấy từ độ sâu render)
            has_lidar = np.ones(road_gt.shape, np.uint8)
            has_lidar[v, u] = 0
            near = cv2.distanceTransform(has_lidar, cv2.DIST_L2, 3) <= cov_radius
            for (lo, hi), lab in zip(DIST_BINS, BIN_LABELS):
                sel = road_gt & (depth >= lo) & (depth < hi)
                n_sel, n_cov = int(sel.sum()), int((sel & near).sum())
                cov[lab][0] += n_cov
                cov[lab][1] += n_sel
                row[f"coverage_{lab}"] = n_cov / n_sel if n_sel else np.nan
            row["road_lidar_near_m"] = float(np.percentile(d[on_road], 2)) if on_road.sum() >= 20 else np.nan

            m_road = depth_metrics(pred[on_road], d[on_road])
            row.update({f"road_{kk}": vv for kk, vv in m_road.items()})
            row.update({f"all_{kk}": vv for kk, vv in depth_metrics(pred, d).items()})
            for grp, sel in (("road", on_road), ("non_road", ~on_road)):
                for lo, hi in DIST_BINS + [(0, a.max_dist)]:
                    b = sel & (d >= lo) & (d < hi)
                    for sp in (split, "all"):
                        pooled.setdefault((sp, grp, f"{lo:g}-{hi:g}m"), []).append((pred[b], d[b]))

            acc_path = os.path.join(inp, "shift0", "acc", f"{k:03d}.png")
            if os.path.exists(acc_path):
                acc = np.asarray(Image.open(acc_path), dtype=np.float32) / 255
                row["road_cam_acc_mean"] = float(acc[road_gt].mean()) if road_gt.any() else np.nan

            if has_diag:
                ex = {kk: L[kk][ok] for kk in ("cw", "cmed", "lr_gt", "lr_raw", "lr_med", "lr_acc") if kk in L.files}
                r = on_road
                cw = ex["cw"][r].astype(np.float32)
                ed, dd = pred[r], d[r]
                cmed = ex["cmed"][r]
                cmed = np.where(np.isfinite(cmed), cmed, ed)      # tia không bao giờ đủ đục -> dùng ED
                cat = classify(ed, dd, cw[:, i_lo], cw[:, i_hi])
                D = {"ed": ed, "d": dd, "cmed": cmed, "cat": cat, "w_hi": cw[:, i_hi]}
                D.update({kk: ex[kk][r] for kk in ("lr_gt", "lr_raw", "lr_med", "lr_acc") if kk in ex})
                fm = diag_metrics(D)
                row.update({f"diag_{kk}": vv for kk, vv in fm.items() if kk != "n" and vv is not None})
                for lo, hi in DIST_BINS + [(0, a.max_dist)]:
                    b = (dd >= lo) & (dd < hi)
                    for sp in (split, "all"):
                        diag_pool.setdefault((sp, f"{lo:g}-{hi:g}m"), []).append({kk: vv[b] for kk, vv in D.items()})

                # video chẩn đoán: ảnh thật + điểm lidar tô theo nguyên nhân | độ sâu trung vị camera
                dvis = gt.copy()
                dvis[road_gt] = (0.75 * dvis[road_gt] + 0.25 * np.array([60, 60, 255])).astype(np.uint8)
                ur, vr = u[r], v[r]
                rad = max(2, H // 300)
                for i, (_key, lab, _lab_vi, colr) in enumerate(CATS):
                    for uu, vv in zip(ur[cat == i], vr[cat == i]):
                        cv2.circle(dvis, (int(uu), int(vv)), rad, colr, -1)
                put_text(dvis, f"{cam} | nguyen nhan sai do sau duong | frame {k} | {tag}")
                for i, (key, lab, _lab_vi, colr) in enumerate(CATS):
                    pct = 100 * fm.get(f"frac_{key}", np.nan) if fm["n"] else float("nan")
                    put_text(dvis, f"{lab}: {pct:.0f}%", line=1 + i, color=colr)
                if fm["n"]:
                    txt = f"medRel: cam ED {fm['medrel_cam_ed']:.2f} | cam median {fm['medrel_cam_median']:.2f}"
                    if "medrel_lidar_raw" in fm:
                        txt += f" | lidar(model) {fm['medrel_lidar_raw']:.2f}"
                    put_text(dvis, txt, line=5)
                mp = os.path.join(inp, "shift0", "depth_median", f"{k:03d}.npy")
                dmed_map = np.load(mp).astype(np.float32) if os.path.exists(mp) else np.full_like(depth, np.nan)
                right = colorize(np.where(np.isfinite(dmed_map), dmed_map, a.dmax), a.dmin, a.dmax, a.cmap)
                put_text(right, "do sau trung vi camera (noi do duc tich luy = 0.5)")
                put_text(right, "vang = xa hoac khong bao gio du duc", line=1)
                frame = np.concatenate([dvis, right, mbar], 1)
                vdiag.add(frame)
                if k in still_ks:
                    Image.fromarray(resize_w(frame, a.width)).save(os.path.join(out, "stills", f"road_diagnosis_{k:03d}.png"))

            # video sai số: ảnh thật + điểm lidar trên đường tô theo |Δd|
            vis = gt.copy()
            vis[road_gt] = (0.75 * vis[road_gt] + 0.25 * np.array([60, 60, 255])).astype(np.uint8)
            col = colorize(np.abs(pred[on_road] - d[on_road]), 0, a.err_max, "RdYlGn_r")
            rad = max(2, H // 300)
            for (uu, vv), cc in zip(zip(u[on_road], v[on_road]), col):
                cv2.circle(vis, (int(uu), int(vv)), rad, tuple(int(c) for c in cc), -1)
            txt = (f"Road vs lidar: AbsRel {m_road.get('abs_rel', float('nan')):.3f}, "
                   f"median |dd| {m_road.get('median_abs_m', float('nan')):.2f} m" if m_road["n"] else "khong co diem lidar tren duong")
            put_text(vis, f"{cam} | anh that + lidar | frame {k} | {tag}")
            put_text(vis, txt, line=1)
            frame = np.concatenate([vis, ebar, colorize(depth, a.dmin, a.dmax, a.cmap), cbar], 1)
            verr.add(frame)
            if k in still_ks:
                Image.fromarray(resize_w(frame, a.width)).save(os.path.join(out, "stills", f"road_error_{k:03d}.png"))
        rows.append(row)
        if k % 20 == 0:
            print(f"  frame {k + 1}/{len(frames)}", flush=True)

    for vw in vids.values():
        vw.close()
    verr.close()
    if vdiag is not None:
        vdiag.close()

    # ---- tổng hợp
    df = pd.DataFrame(rows)
    df.round(4).to_csv(os.path.join(out, "per_frame.csv"), index=False)
    lidar_metrics = {}
    for (sp, grp, rng), lst in sorted(pooled.items()):
        p = np.concatenate([x[0] for x in lst]) if lst else np.array([])
        g = np.concatenate([x[1] for x in lst]) if lst else np.array([])
        lidar_metrics.setdefault(sp, {}).setdefault(grp, {})[rng] = depth_metrics(p, g)
    coverage = {lab: (c / n if n else None) for lab, (c, n) in cov.items()}
    flat = {}
    for s in shifts:
        c = f"flat_median_cm_shift{s}"
        if c in df:
            flat[f"shift{s}m"] = {"median_cm": float(df[c].mean()), "p90_cm": float(df[f"flat_p90_cm_shift{s}"].mean()),
                                  "frac_gt_20cm": float(df[f"flat_frac_gt_20cm_shift{s}"].mean()),
                                  "road_frac_render": float(df[f"road_frac_render_shift{s}"].mean())}
    rgb_q = {sp: {"psnr_full": float(df.loc[df.split == sp, "psnr_full"].mean()),
                  "psnr_road": float(df.loc[df.split == sp, "psnr_road"].mean())} for sp in ("train", "eval")}
    summary = {"camera": cam, "n_frames": len(frames), "dmax": a.dmax, "max_dist": a.max_dist,
               "coverage_radius_px": cov_radius, "road_lidar_coverage": coverage,
               "road_lidar_near_m_median": float(df["road_lidar_near_m"].median()),
               "rgb_psnr": rgb_q, "lidar_depth_error": lidar_metrics, "road_flatness": flat}
    if "road_cam_acc_mean" in df:
        summary["road_cam_opacity_mean"] = float(df["road_cam_acc_mean"].mean())
    diag = {}
    for (sp, rng), lst in sorted(diag_pool.items()):
        keys = lst[0].keys() if lst else []
        D = {kk: np.concatenate([x[kk] for x in lst]) for kk in keys}
        diag.setdefault(sp, {})[rng] = diag_metrics(D)
    if diag:
        summary["diagnosis"] = {"tolerance": TOL, "categories": {c[0]: c[2] for c in CATS}, "by_split": diag}
        diagnosis_plot(diag.get("all", {}), cam, os.path.join(out, "road_depth_diagnosis.png"))
    with open(os.path.join(out, "road_depth_metrics.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    # ---- biểu đồ của camera
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(BIN_LABELS))
    for j, (sp, grp, c) in enumerate((("train", "road", "#4C78A8"), ("eval", "road", "#F58518"), ("eval", "non_road", "#9D9D9D"))):
        vals = [lidar_metrics.get(sp, {}).get(grp, {}).get(l, {}).get("median_abs_m", np.nan) for l in BIN_LABELS]
        ax[0].bar(x + (j - 1) * 0.27, vals, 0.27, label=f"{grp} ({sp})", color=c)
    ax[0].set_xticks(x, BIN_LABELS)
    ax[0].set_ylabel("median |d_SplatAD - d_lidar| (m)")
    ax[0].set_title(f"{cam}: sai số độ sâu theo khoảng cách")
    ax[0].legend()
    for sp, c in (("train", "#4C78A8"), ("eval", "#F58518")):
        d_ = df[df.split == sp]
        if "road_abs_rel" in d_:
            ax[1].plot(d_["k"], d_["road_abs_rel"], "o-", ms=3, color=c, label=sp)
    ax[1].set_xlabel("frame")
    ax[1].set_ylabel("AbsRel vùng đường")
    ax[1].set_title("Sai số tương đối vùng đường theo thời gian")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "road_depth_error_plot.png"), dpi=120)
    plt.close(fig)

    # ---- dòng tóm tắt cho bảng so sánh
    ev = lidar_metrics.get("eval", {}).get("road", {})
    row = {"camera": cam, "psnr_full_eval": rgb_q["eval"]["psnr_full"], "psnr_road_eval": rgb_q["eval"]["psnr_road"],
           "road_lidar_near_m": summary["road_lidar_near_m_median"]}
    row.update({f"coverage_{lab}": coverage[lab] for lab in BIN_LABELS})
    row.update({f"road_err_eval_{lab}": ev.get(lab, {}).get("median_abs_m", np.nan) for lab in BIN_LABELS})
    row["road_absrel_eval_all"] = ev.get(f"0-{a.max_dist:g}m", {}).get("abs_rel", np.nan)
    for s in shifts:
        row[f"flat_median_cm_shift{s}"] = flat.get(f"shift{s}m", {}).get("median_cm", np.nan)
    dall = diag.get("all", {}).get(f"0-{a.max_dist:g}m", {})
    if dall.get("n"):
        for c in CATS:
            row[f"diag_{c[0]}"] = dall[f"frac_{c[0]}"]
        for kk in ("medrel_cam_ed", "medrel_cam_median", "medrel_lidar_raw", "medrel_lidar_median",
                   "frac_lidar_ok_among_cam_wrong"):
            row[kk] = dall.get(kk, np.nan)
        print("  chẩn đoán điểm lidar trên đường (mọi frame): " +
              ", ".join(f"{c[2]} {100 * dall[f'frac_{c[0]}']:.0f}%" for c in CATS))
        if "medrel_lidar_raw" in dall:
            print(f"  sai số tương đối trung vị: camera ED {dall['medrel_cam_ed']:.3f}, camera trung vị "
                  f"{dall['medrel_cam_median']:.3f}, lidar do model render {dall['medrel_lidar_raw']:.3f}")
    print(f"  độ phủ lidar mặt đường: " + ", ".join(f"{lab} {100 * (coverage[lab] or 0):.0f}%" for lab in BIN_LABELS))
    print(f"  điểm lidar gần nhất chạm mặt đường (trung vị các frame): {row['road_lidar_near_m']:.1f} m")
    print(f"  PSNR eval: toàn ảnh {row['psnr_full_eval']:.2f} dB, vùng đường {row['psnr_road_eval']:.2f} dB")
    return row


def _stack_cats(ax, labels, fracs):
    """Cột chồng tỉ lệ các nguyên nhân. fracs: list (mỗi cột) dict frac_<key>."""
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for key, _lab, lab_vi, colr in CATS:
        vals = np.array([f.get(f"frac_{key}", np.nan) * 100 if f.get("n") else np.nan for f in fracs])
        ax.bar(x, np.nan_to_num(vals), 0.6, bottom=bottom, label=lab_vi, color=np.array(colr) / 255)
        bottom += np.nan_to_num(vals)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% điểm lidar trên mặt đường")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)


def diagnosis_plot(dbins, cam, path):
    """dbins: {"0-10m": diag_metrics, ...} gộp mọi frame của 1 camera."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    fr = [dbins.get(l, {"n": 0}) for l in BIN_LABELS]
    _stack_cats(ax[0], [f"{l}\n(n={f['n']})" for l, f in zip(BIN_LABELS, fr)], fr)
    ax[0].set_title(f"{cam}: nguyên nhân sai độ sâu mặt đường")
    series = [("medrel_cam_ed", "camera: ED (độ sâu kỳ vọng)", "#E45756"),
              ("medrel_cam_median", "camera: độ sâu trung vị", "#F58518"),
              ("medrel_lidar_raw", "lidar do model render (Σ w·r)", "#4C78A8"),
              ("medrel_lidar_median", "lidar do model render (trung vị)", "#72B7B2")]
    series = [s for s in series if any(s[0] in f for f in fr)]
    x = np.arange(len(BIN_LABELS))
    w = 0.8 / max(len(series), 1)
    for j, (key, lab, c) in enumerate(series):
        ax[1].bar(x + (j - (len(series) - 1) / 2) * w, [f.get(key, np.nan) for f in fr], w, label=lab, color=c)
    ax[1].axhline(TOL, color="k", ls="--", lw=0.8)
    ax[1].set_xticks(x, BIN_LABELS)
    ax[1].set_ylabel("sai số tương đối trung vị |Δ|/d")
    ax[1].set_title("Cùng các điểm lidar: camera vs lidar do model render")
    ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def compare_diagnosis_plot(C, path):
    cams = C["camera"].tolist()
    fr = [{"n": 1, **{f"frac_{c[0]}": r[f"diag_{c[0]}"] for c in CATS}} for _, r in C.iterrows()]
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(cams)), 4.8))
    _stack_cats(ax, [c.replace("_camera", "") for c in cams], fr)
    ax.set_title("Nguyên nhân sai độ sâu mặt đường theo camera (mọi frame, 0-80 m)")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def compare_plot(C, path):
    cams = C["camera"].tolist()
    x = np.arange(len(BIN_LABELS))
    w = 0.8 / max(len(cams), 1)
    colors = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for i, cam in enumerate(cams):
        r = C[C.camera == cam].iloc[0]
        off = (i - (len(cams) - 1) / 2) * w
        ax[0].bar(x + off, [100 * (r[f"coverage_{l}"] if pd.notna(r[f"coverage_{l}"]) else np.nan) for l in BIN_LABELS],
                  w, label=cam, color=colors[i % 10])
        ax[1].bar(x + off, [r[f"road_err_eval_{l}"] for l in BIN_LABELS], w, label=cam, color=colors[i % 10])
    for a_, t, yl in ((ax[0], "Độ phủ lidar trên mặt đường", "% pixel đường có lidar"),
                      (ax[1], "Sai số độ sâu mặt đường (frame eval)", "median |Δd| (m)")):
        a_.set_xticks(x, BIN_LABELS)
        a_.set_title(t)
        a_.set_ylabel(yl)
        a_.set_xlabel("khoảng cách tới camera")
    ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    xi = np.arange(len(cams))
    ax[2].bar(xi - 0.2, C["psnr_full_eval"], 0.4, label="toàn ảnh", color="#4C78A8")
    ax[2].bar(xi + 0.2, C["psnr_road_eval"], 0.4, label="vùng đường", color="#F58518")
    ax[2].set_xticks(xi, [c.replace("_camera", "") for c in cams], rotation=20)
    ax[2].set_title("PSNR ảnh render (frame eval)")
    ax[2].set_ylabel("dB")
    ax[2].set_ylim(max(0, np.nanmin(C[["psnr_full_eval", "psnr_road_eval"]].values) - 3), None)
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="Thư mục của render_depth.py (chứa các thư mục camera)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dmin", type=float, default=0.5)
    ap.add_argument("--dmax", type=float, default=100.0, help="Độ sâu ứng với màu sáng nhất của thang màu (m)")
    ap.add_argument("--cmap", default="inferno", help="inferno (giống ảnh mẫu 1), gray (ảnh mẫu 2), magma, turbo...")
    ap.add_argument("--err-max", type=float, default=2.0, help="Sai số (m) ứng với màu đỏ nhất ở video sai số")
    ap.add_argument("--max-dist", type=float, default=80.0, help="Chỉ đo điểm lidar gần hơn (m)")
    ap.add_argument("--fps", type=int, default=10, help="PandaSet chụp 10 Hz -> 10 fps = tốc độ thật")
    ap.add_argument("--width", type=int, default=1920, help="Chiều rộng video")
    a = ap.parse_args()

    if os.path.exists(os.path.join(a.inp, "frames.json")):       # 1 camera, kiểu thư mục cũ
        cam_dirs = [a.inp]
    else:
        cam_dirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.inp, "*", "frames.json")))
    if not cam_dirs:
        raise SystemExit(f"Không thấy frames.json trong {a.inp} hoặc các thư mục con")
    seg = Segmenter("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for cd in cam_dirs:
        cam = json.load(open(os.path.join(cd, "frames.json")))["camera"]
        rows.append(report_camera(cd, os.path.join(a.out, cam), a, seg))

    C = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    C.round(4).to_csv(os.path.join(a.out, "camera_compare.csv"), index=False)
    compare_plot(C, os.path.join(a.out, "camera_compare.png"))
    if "diag_ok" in C and C["diag_ok"].notna().any():
        compare_diagnosis_plot(C[C["diag_ok"].notna()], os.path.join(a.out, "camera_compare_diagnosis.png"))
    show = C.copy()
    for l in BIN_LABELS:
        show[f"coverage_{l}"] = (100 * show[f"coverage_{l}"]).round(0)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n=== SO SÁNH CAMERA (độ phủ %: pixel mặt đường có lidar; err: median |Δd| m ở frame eval) ===")
        print(show.round(3).to_string(index=False))
    print(f"\nKết quả: {a.out}  (camera_compare.csv, camera_compare.png, <camera>/...)")


if __name__ == "__main__":
    main()
