"""Báo cáo BƯỚC 0 (chẩn đoán mặt đường gần xe) từ kết quả của ground_probe.py.

Chạy bằng Python có torch + transformers + matplotlib + imageio-ffmpeg (Python mặc định của Kaggle):
    python ground_report.py --in /tmp/ground_084 --out /kaggle/working/ground_084

Vùng đường = SegFormer (Cityscapes, lớp road) trên ảnh thật. Độ sâu thật D* = tia camera cắt bản đồ độ cao mặt đất
(lidar train gộp) -> có ở MỌI pixel đường, kể cả vùng mù lidar. Bốn cách tính độ sâu được so với D*:
    ED            độ sâu SplatAD (kỳ vọng, chuẩn hoá theo độ đục)
    ED_ab         ED khi TẮT Gaussian nằm dưới mặt đất
    unbiased      độ sâu không lệch (giao tia - mặt phẳng Gaussian, kiểu PGSR)
    unbiased_ab   như trên, tắt Gaussian dưới đất
Chỉ số theo khoảng cách D*: tỉ lệ pixel sai > 15% ("bad"), tỉ lệ pixel báo xa gấp >= 1.5 lần ("far" = mảng sáng),
sai số tương đối trung vị; tỉ lệ thủng (độ đục < 0.5); phần độ đục do Gaussian dưới đất đóng góp; PSNR ảnh.

Kết quả:
    verdict.md                    ★ kết luận bằng chữ cho từng camera
    summary.csv, summary.json     số liệu theo camera x khoảng cách x cách tính độ sâu
    bad_rate_by_distance.png      tỉ lệ pixel sai / mảng sáng theo khoảng cách, 4 cách tính độ sâu
    underground_gaussians.png     Gaussian theo độ cao so với mặt đất (số lượng + độ đục) + bản đồ vị trí Gaussian dưới đất
    <camera>/ground_diag.mp4      2x3 ô: ảnh thật + mask | ED | ED tắt Gaussian dưới đất | độ sâu không lệch | độ đục | phần dưới đất
    <camera>/stills/*.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from depth_report import VideoWriter, colorbar_img, colorize, psnr, put_text  # noqa: E402
from eval_regions import Segmenter  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BINS = [(0, 5), (5, 10), (10, 20), (20, 40)]
BIN_LABELS = [f"{lo:g}-{hi:g}m" for lo, hi in BINS]
VARIANTS = [("ed", "ED (SplatAD)", "#d62728"), ("ed_ab", "ED, tắt Gaussian dưới đất", "#ff7f0e"),
            ("dunb", "không lệch", "#1f77b4"), ("dunb_ab", "không lệch, tắt dưới đất", "#2ca02c")]
TOL, FAR = 0.15, 1.5


def depth_stats(pred, gt):
    """pred có thể NaN (tia không chạm Gaussian nào) -> tính là sai và là 'xa'."""
    if len(gt) == 0:
        return {"n": 0}
    rel = np.abs(pred - gt) / gt
    rel = np.where(np.isfinite(rel), rel, np.inf)
    far = ~np.isfinite(pred) | (pred > FAR * gt)
    return {"n": int(len(gt)), "bad": float(np.mean(rel > TOL)), "far": float(np.mean(far)),
            "medrel": float(np.median(rel))}


class Pool:
    """Gom pixel đường của mọi frame theo (nhóm frame, khoảng cách)."""

    def __init__(self):
        self.d = {}

    def add(self, key, **arrs):
        L = self.d.setdefault(key, {})
        for k, v in arrs.items():
            L.setdefault(k, []).append(v)

    def get(self, key):
        return {k: np.concatenate(v) for k, v in self.d.get(key, {}).items()}


def report_camera(inp, out, a, seg):
    meta = json.load(open(os.path.join(inp, "frames.json")))
    cam, frames = meta["camera"], meta["frames"]
    print(f"\n===== {cam}: {len(frames)} frame =====", flush=True)
    os.makedirs(os.path.join(out, "stills"), exist_ok=True)
    pool, psn, per_frame = Pool(), {"full": [], "full_ab": [], "road": [], "road_ab": []}, []
    lid = {lab: [] for lab in BIN_LABELS}
    vid = None
    still_ks = {len(frames) // 4, len(frames) // 2, 3 * len(frames) // 4}
    for f in frames:
        k = f["k"]
        M = np.load(os.path.join(inp, "maps", f"{k:03d}.npz"))
        mp = {n: M[n].astype(np.float32) for n in ("ed", "ed_ab", "dunb", "dunb_ab", "acc", "acc_ab", "ug", "flat", "dstar")}
        gt = np.asarray(Image.open(os.path.join(inp, "gt", f"{k:03d}.png")).convert("RGB"))
        rgb = np.asarray(Image.open(os.path.join(inp, "rgb", f"{k:03d}.png")).convert("RGB"))
        rgb_ab = np.asarray(Image.open(os.path.join(inp, "rgb_ab", f"{k:03d}.png")).convert("RGB"))
        h, w = mp["dstar"].shape
        gt, rgb, rgb_ab = gt[:h, :w], rgb[:h, :w], rgb_ab[:h, :w]
        lab, _ = seg(gt.astype(np.float32) / 255)
        road = lab == seg.road_id
        ds_ = mp["dstar"]
        valid = road & np.isfinite(ds_) & (ds_ > 0.5) & (ds_ <= BINS[-1][1])
        groups = ("all", f["split"])
        row = {"k": k, "split": f["split"]}
        for (lo, hi), lb in zip(BINS, BIN_LABELS):
            m = valid & (ds_ >= lo) & (ds_ < hi)
            if not m.any():
                continue
            arr = {n: mp[n][m] for n in mp}
            for g in groups:
                pool.add((g, lb), **arr)
            if lb in ("0-5m", "5-10m"):
                row[f"bad_ed_{lb}"] = depth_stats(arr["ed"], arr["dstar"])["bad"]
                row[f"bad_ed_ab_{lb}"] = depth_stats(arr["ed_ab"], arr["dstar"])["bad"]
        # độ tin cậy của D*: so với lidar thật trên pixel đường
        lu, lv, ld = M["lu"].astype(np.int64), M["lv"].astype(np.int64), M["ld"].astype(np.float32)
        if len(ld):
            dl = ds_[lv, lu]
            ok = road[lv, lu] & np.isfinite(dl)
            for (lo, hi), lb in zip(BINS, BIN_LABELS):
                mm = ok & (ld >= lo) & (ld < hi)
                lid[lb].append(np.abs(dl[mm] - ld[mm]) / ld[mm])
        psn["full"].append(psnr(gt, rgb))
        psn["full_ab"].append(psnr(gt, rgb_ab))
        psn["road"].append(psnr(gt, rgb, road))
        psn["road_ab"].append(psnr(gt, rgb_ab, road))
        row.update({"psnr_full": psn["full"][-1], "psnr_full_ab": psn["full_ab"][-1], "psnr_road": psn["road"][-1],
                    "psnr_road_ab": psn["road_ab"][-1]})
        per_frame.append(row)

        # ---- khung hình 2x3
        def dcol(x):
            return colorize(np.where(np.isfinite(x), x, a.dmax), a.dmin, a.dmax, a.cmap)

        tint = gt.copy()
        tint[road] = (0.6 * tint[road] + 0.4 * np.array([60, 120, 255])).astype(np.uint8)
        panels = [tint, dcol(mp["ed"]), dcol(mp["ed_ab"]), dcol(mp["dunb"]),
                  colorize(mp["acc"], 0, 1, "gray"), colorize(mp["ug"], 0, 1, "magma")]
        titles = ["GT + road mask (SegFormer)", "ED = SplatAD depth", "ED, underground Gaussians OFF",
                  "Unbiased depth (ray-plane)", "Accumulated opacity (0-1)", "Opacity share from underground (0-1)"]
        near = valid & (ds_ < 10)
        for i, (p, t) in enumerate(zip(panels, titles)):
            p = np.ascontiguousarray(p)
            put_text(p, t, 0)
            if i in (1, 2, 3) and near.any():
                key = ("ed", "ed_ab", "dunb")[i - 1]
                st = depth_stats(mp[key][near], ds_[near])
                put_text(p, f"0-10 m road: bad {100 * st['bad']:.0f}%  far {100 * st['far']:.0f}%", 1)
            if i == 0:
                put_text(p, f"{cam}  frame {k}  ({f['split']})", 1)
            if i == 4 and near.any():
                put_text(p, f"0-10 m road: acc<0.5 on {100 * np.mean(mp['acc'][near] < 0.5):.0f}%", 1)
            if i == 5 and near.any():
                put_text(p, f"0-10 m road: mean share {100 * np.mean(mp['ug'][near]):.0f}%", 1)
            panels[i] = p
        grid = np.concatenate([np.concatenate(panels[:3], 1), np.concatenate(panels[3:], 1)], 0)
        cb = colorbar_img(grid.shape[0], a.dmin, a.dmax, a.cmap, "Depth (m)")
        frame = np.concatenate([grid, cb], 1)
        if vid is None:
            vid = VideoWriter(os.path.join(out, "ground_diag.mp4"), a.fps, a.width)
        vid.add(frame)
        if k in still_ks:
            Image.fromarray(frame).save(os.path.join(out, "stills", f"ground_diag_{k:03d}.png"))
    if vid is not None:
        vid.close()

    # ---- tổng hợp
    rows = []
    for g in ("all", "train", "eval"):
        for lb in BIN_LABELS:
            P = pool.get((g, lb))
            if not P:
                continue
            base = {"camera": cam, "frames": g, "dist": lb, "n_px": int(len(P["dstar"])),
                    "hole_rate": float(np.mean(P["acc"] < 0.5)), "hole_rate_ab": float(np.mean(P["acc_ab"] < 0.5)),
                    "ug_share_mean": float(np.mean(P["ug"])), "flat_mean": float(np.nanmean(P["flat"]))}
            for key, _, _ in VARIANTS:
                st = depth_stats(P[key], P["dstar"])
                base.update({f"{key}_{m}": st[m] for m in ("bad", "far", "medrel")})
            rows.append(base)
    lidar_check = {lb: (float(np.median(np.concatenate(v))) if v and sum(map(len, v)) else None)
                   for lb, v in lid.items()}
    P = {k: float(np.nanmean(v)) for k, v in psn.items()}
    pd.DataFrame(per_frame).to_csv(os.path.join(out, "per_frame.csv"), index=False)
    return rows, {"camera": cam, "psnr": P, "dstar_vs_lidar_medrel": lidar_check}


def verdict(cam, rows, extra, G):
    """Kết luận theo các ngưỡng đơn giản (in kèm số liệu để tự đánh giá)."""
    R = {r["dist"]: r for r in rows if r["camera"] == cam and r["frames"] == "all"}
    near = [R[b] for b in ("0-5m", "5-10m") if b in R]
    if not near:
        return f"### {cam}\n\nKhông có pixel đường 0–10 m có độ sâu mặt đất (D*).\n"
    w = np.array([r["n_px"] for r in near], float)

    def avg(key):
        return float(np.sum([r[key] * n for r, n in zip(near, w)]) / w.sum())

    bad, bad_ab, bad_u, bad_uab = (avg(f"{v}_bad") for v in ("ed", "ed_ab", "dunb", "dunb_ab"))
    far, far_ab = avg("ed_far"), avg("ed_ab_far")
    hole, hole_ab, ugs = avg("hole_rate"), avg("hole_rate_ab"), avg("ug_share_mean")
    ps = extra["psnr"]
    drop_road = ps["road"] - ps["road_ab"]
    L = [f"### {cam}", ""]
    chk = extra["dstar_vs_lidar_medrel"]
    vals = [v for v in chk.values() if v is not None]
    if vals:
        L.append(f"- **Độ tin cậy của D\\*** (so với lidar thật trên pixel đường): sai số tương đối trung vị "
                 + ", ".join(f"{k} {100 * v:.1f}%" for k, v in chk.items() if v is not None)
                 + (" → đủ tin cậy." if max(vals) < 0.05 else " → **lệch đáng kể, đọc các số dưới đây thận trọng**."))
    L.append(f"- Mặt đường 0–10 m: ED sai >15% ở **{100 * bad:.0f}%** pixel, báo xa gấp ≥1,5 lần (mảng sáng) ở "
             f"**{100 * far:.0f}%**. Độ đục < 0,5 (thủng) ở {100 * hole:.0f}%.")
    L.append(f"- Gaussian dưới mặt đất góp trung bình **{100 * ugs:.0f}%** độ đục của tia camera trên mặt đường 0–10 m.")
    if bad > 0 and bad_ab < 0.7 * bad:
        L.append(f"- **Tắt Gaussian dưới đất** giảm pixel sai từ {100 * bad:.0f}% → {100 * bad_ab:.0f}% "
                 f"(mảng sáng {100 * far:.0f}% → {100 * far_ab:.0f}%) → **xác nhận nguyên nhân B'**: "
                 "chúng là thứ kéo độ sâu ra xa.")
    elif bad_ab > bad + 0.1:
        L.append(f"- Tắt Gaussian dưới đất: pixel sai {100 * bad:.0f}% → {100 * bad_ab:.0f}% (mảng sáng {100 * far:.0f}% → "
                 f"{100 * far_ab:.0f}%), độ đục vẫn ~1 → **lớp mặt đường bị rò**: tia camera đi xuyên mặt đường, phần "
                 "trọng số còn lại rơi vào Gaussian dưới đất; tắt chúng thì phần đó rơi vào Gaussian còn xa hơn. "
                 "Gaussian dưới đất là *triệu chứng*, gốc là mặt đường không đủ đục (A/B/B'').")
    else:
        L.append(f"- Tắt Gaussian dưới đất: pixel sai {100 * bad:.0f}% → {100 * bad_ab:.0f}% → **không phải nguyên nhân chính**.")
    if hole_ab > hole + 0.05:
        L.append(f"  - Nhưng sau khi tắt, tỉ lệ thủng tăng {100 * hole:.0f}% → {100 * hole_ab:.0f}%: lớp mặt đường thật quá mỏng, "
                 "tia camera vốn đi xuyên qua và lấy độ đục từ Gaussian dưới đất.")
    if drop_road > 1.0:
        L.append(f"  - PSNR vùng đường giảm {drop_road:.1f} dB khi tắt → camera **đang dùng** Gaussian dưới đất để tạo màu "
                 "mặt đường (mặt đường bị “vẽ” từ dưới đất lên).")
    else:
        L.append(f"  - PSNR vùng đường thay đổi {drop_road:+.1f} dB khi tắt → chúng hầu như không góp vào màu, chỉ làm hỏng độ sâu.")
    if bad > 0 and bad_u < 0.7 * bad:
        L.append(f"- **Độ sâu không lệch** (giao tia–mặt phẳng): pixel sai {100 * bad:.0f}% → {100 * bad_u:.0f}% → "
                 "một phần lỗi đến từ **cách tính ED** (nguyên nhân C) → P3 có ích.")
    else:
        L.append(f"- Độ sâu không lệch: pixel sai {100 * bad:.0f}% → {100 * bad_u:.0f}% → cách tính ED không phải nguyên nhân chính.")
    L.append(f"- Còn lại khi tắt Gaussian dưới đất **và** dùng độ sâu không lệch: {100 * bad_uab:.0f}% pixel sai → "
             "phần lỗi hình học thật (thiếu giám sát + mơ hồ hình học, nguyên nhân A/B) mà P1/P2 cần sửa.")
    L.append(f"- PSNR toàn ảnh {ps['full']:.2f} dB (tắt dưới đất: {ps['full_ab']:.2f}); vùng đường {ps['road']:.2f} "
             f"({ps['road_ab']:.2f}).")
    return "\n".join(L) + "\n"


def bar_plot(df, path):
    cams = list(dict.fromkeys(df["camera"]))
    fig, axes = plt.subplots(2, len(cams), figsize=(5.2 * len(cams), 7.5), squeeze=False)
    x = np.arange(len(BIN_LABELS))
    wd = 0.2
    for j, cam in enumerate(cams):
        D = df[(df.camera == cam) & (df.frames == "all")].set_index("dist").reindex(BIN_LABELS)
        for r, (metric, title) in enumerate((("bad", "Tỉ lệ pixel đường sai > 15%"),
                                             ("far", "Tỉ lệ pixel báo xa ≥ 1,5× (mảng sáng)"))):
            ax = axes[r, j]
            for i, (key, lab, col) in enumerate(VARIANTS):
                ax.bar(x + (i - 1.5) * wd, 100 * D[f"{key}_{metric}"].values, wd, label=lab, color=col)
            ax.set_xticks(x)
            ax.set_xticklabels(BIN_LABELS)
            ax.set_ylim(0, 100)
            ax.set_ylabel("%")
            ax.set_title(f"{cam}: {title}", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            if r == 1:
                ax.set_xlabel("khoảng cách theo D* (độ sâu mặt đất)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def gaussian_plot(inp, path):
    S = np.load(os.path.join(inp, "gaussians_sample.npz"))
    G = np.load(os.path.join(inp, "ground_map.npz"))
    J = json.load(open(os.path.join(inp, "gaussians.json")))
    below, op, near = S["below"], S["opacity"].astype(np.float32), S["near"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    m = near & np.isfinite(below)
    bins = np.linspace(-6, 30, 145)          # close_points khởi tạo trải tới ~25 m dưới đất
    ax[0].hist(-below[m], bins=-bins[::-1], color="#555", log=True)
    ax[0].axvline(-J["below_threshold_m"], color="r", ls="--")
    ax[0].set_xlabel("độ cao tâm Gaussian so với mặt đất (m)  (âm = dưới đất)")
    ax[0].set_ylabel("số Gaussian (log)")
    ax[0].set_title(f"Gaussian tĩnh trong {J['near_traj_m']:g} m quanh quỹ đạo (mẫu)")
    ax[1].hist(-below[m], bins=-bins[::-1], weights=op[m], color="#c44", log=True)
    ax[1].axvline(-J["below_threshold_m"], color="r", ls="--")
    ax[1].set_xlabel("độ cao so với mặt đất (m)")
    ax[1].set_title("như trên, cộng theo độ đục")
    Hm, traj = G["H"], G["traj"]
    x0, y0, c = float(G["x0"]), float(G["y0"]), float(G["cell"])
    ext = [x0, x0 + c * Hm.shape[1], y0, y0 + c * Hm.shape[0]]
    im = ax[2].imshow(Hm, origin="lower", extent=ext, cmap="terrain")
    plt.colorbar(im, ax=ax[2], label="độ cao mặt đất (m)")
    ug = np.isfinite(below) & (below > J["below_threshold_m"])
    if ug.any():
        ax[2].scatter(S["xy"][ug, 0], S["xy"][ug, 1], s=0.3, c="r", alpha=0.3, label="Gaussian dưới đất")
    ax[2].plot(traj[:, 0], traj[:, 1], "k-", lw=1.5, label="quỹ đạo lidar")
    ax[2].set_aspect("equal")
    ax[2].legend(fontsize=8, loc="upper right", markerscale=10)
    ax[2].set_title("bản đồ độ cao + vị trí Gaussian dưới đất")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dmin", type=float, default=0.5)
    ap.add_argument("--dmax", type=float, default=100.0)
    ap.add_argument("--cmap", default="inferno")
    ap.add_argument("--fps", type=int, default=5)
    ap.add_argument("--width", type=int, default=1800)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seg = Segmenter("cuda" if torch.cuda.is_available() else "cpu")
    J = gaussian_plot(a.inp, os.path.join(a.out, "underground_gaussians.png"))
    rows, extras = [], []
    cams = sorted(d for d in os.listdir(a.inp) if os.path.exists(os.path.join(a.inp, d, "frames.json")))
    for cam in cams:
        r, e = report_camera(os.path.join(a.inp, cam), os.path.join(a.out, cam), a, seg)
        rows += r
        extras.append(e)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    bar_plot(df, os.path.join(a.out, "bad_rate_by_distance.png"))
    U = J["underground_all"]
    head = ["# Bước 0: chẩn đoán mặt đường gần xe", "",
            f"- Gaussian tĩnh trên vùng bản đồ: {J['n_static_on_map']:,}; **dưới mặt đất > {J['below_threshold_m']:g} m: "
            f"{U['n']:,} ({100 * J['underground_frac_of_static_on_map']:.1f}%)**, độ đục trung vị "
            f"{U['opacity'].get('p50', float('nan')):.3f}, sâu dưới đất trung vị "
            f"{J['depth_below_ground_m_underground'].get('p50', float('nan')):.1f} m.",
            f"- Trong {J['near_traj_m']:g} m quanh quỹ đạo, Gaussian dưới đất chiếm "
            f"**{100 * J['underground_opacity_share_near_traj']:.1f}%** tổng độ đục.",
            f"- Lớp Gaussian sát mặt đất (±0,3 m): {J['ground_layer_near_traj']['n']:,}; s_max trung vị "
            f"{J['ground_layer_near_traj']['s_max_m'].get('p50', float('nan')):.2f} m; "
            f"{100 * (J['ground_layer_frac_smax_gt_1m'] or 0):.0f}% dài > 1 m, "
            f"{100 * (J['ground_layer_frac_smax_gt_3m'] or 0):.0f}% dài > 3 m; tỉ lệ dài/rộng trung vị "
            f"{J['ground_layer_near_traj']['aspect_max_mid'].get('p50', float('nan')):.1f}.",
            f"- Lidar cao hơn mặt đất (kiểm tra bản đồ độ cao): trung vị "
            f"{J['ground_map']['lidar_height_above_ground_m'].get('p50', float('nan')):.2f} m.", ""]
    text = "\n".join(head) + "\n" + "\n".join(verdict(c, rows, e, J) for c, e in zip(cams, extras))
    open(os.path.join(a.out, "verdict.md"), "w", encoding="utf-8").write(text)
    json.dump({"gaussians": J, "cameras": extras, "rows": rows}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()
