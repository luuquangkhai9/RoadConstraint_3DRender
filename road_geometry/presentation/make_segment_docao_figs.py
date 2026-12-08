"""Tách ảnh có sẵn + vẽ thêm từ road_prior.npz (run r1) cho slide segment và bản đồ độ cao.
   python road_geometry/presentation/make_segment_docao_figs.py  ->  presentation/figs_segment_do_cao/"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
P = HERE.parents[1] / "server_results/paper_084"
O = HERE / "figs_segment_do_cao"
op = lambda f: Image.open(P / f).convert("RGB")


def crop(f, box, name):
    op(f).crop(box).save(O / name)


s = "01_segment_map/front_camera_40.jpg"
for k, n in enumerate(("01_anh_goc.png", "02_segment_cac_lop.png", "03_mat_na_duong.png")):
    crop(s, (960 * k, 36, 960 * (k + 1), 540), n)
crop("visuals/02_lidar_road/front_camera_frame020.png", (960, 22, 1920, 540), "04_lidar_chieu_len_anh.png")
Image.open(HERE / "figs/hm_grid_masked.png").save(O / "05_luoi_mat_duong.png")


crop("visuals/04_loss/front_camera_loss_frame020.png", (48, 34, 472, 272), "12_pixel_tinh_loss.png")
crop("visuals/04_loss/front_camera_loss_frame020.png", (593, 34, 1017, 272), "13_D_sao_lidar_train.png")
crop("visuals/05_depth/front_camera_depth_frame020.png", (473, 33, 856, 304), "14_lidar_thua_mot_luot.png")

z = np.load(P / "logs/r1/road_prior.npz")
road, c, x0, y0 = z["road"], float(z["cell"]), float(z["x0"]), float(z["y0"])
Hm, vr, vo, cnt, nrm = z["Hm"].astype(float), z["votes_road"], z["votes_other"], z["lidar_cnt"], z["normal"].astype(float)
ny, nx = Hm.shape
ext = [y0, y0 + ny * c, x0, x0 + nx * c]
t = z["cam_traj"]; t = t[np.argsort(t[:, 1])]
t = np.array([t[max(0, k - 9):k + 10].mean(0) for k in range(len(t))])
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15, "text.color": "#17405E", "axes.labelcolor": "#17405E",
                     "xtick.color": "#4F6B7E", "ytick.color": "#4F6B7E", "axes.edgecolor": "#9CCBE8"})


def fig(name, A, cmap, lim, label, extend="neither", ticks=None):
    g, ax = plt.subplots(figsize=(9.6, 3.6), dpi=200)
    im = ax.imshow(np.ma.masked_invalid(A).T, origin="lower", extent=ext, cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="nearest")
    ax.plot(t[:, 1], t[:, 0], color="#C8553D", lw=2.5)
    ax.set_xlabel("dọc đường (m)"); ax.set_ylabel("ngang (m)"); ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    cb = g.colorbar(im, ax=ax, fraction=.022, pad=.02, extend=extend); cb.set_label("" if ticks else label); cb.outline.set_visible(False)
    if ticks:
        cb.set_ticks(ticks[0]); cb.set_ticklabels(ticks[1])
    g.tight_layout(pad=.3); g.savefig(O / name); plt.close(g)


tot = vr + vo
fig("06_ti_le_phieu_duong.png", np.where(tot > 0, 100 * vr / np.maximum(tot, 1), np.nan), "Blues", (0, 100), "phiếu đường (%)")
fig("07_o_duong.png", np.where(np.isfinite(Hm), road.astype(float), np.nan), matplotlib.colors.ListedColormap(["#E3E8EC", "#2F6F97"]), (0, 1), "", ticks=([.25, .75], ["khác", "đường"]))
Image.open(HERE / "figs/hm_height.png").save(O / "08_ban_do_do_cao.png")
fig("09_so_diem_lidar.png", np.where(road, cnt, np.nan), "YlGnBu", (0, 80), "điểm lidar / ô", "max")
tilt = np.degrees(np.arctan2(np.hypot(nrm[0], nrm[1]), nrm[2]))   # không dùng arccos(nz): nz lưu float16 nên bị làm tròn
fig("10_do_nghieng.png", np.where(road, tilt, np.nan), "YlOrRd", (0, 5), "độ nghiêng (°)", "max")
yy, xx = np.nonzero(road)
gx, gy = np.meshgrid(x0 + (np.arange(nx) + .5) * c, y0 + (np.arange(ny) + .5) * c)
k = np.linalg.lstsq(np.c_[gx[road], gy[road], np.ones(road.sum())], Hm[road], rcond=None)[0]
res = 100 * (Hm - k[0] * gx - k[1] * gy - k[2])
fig("11_lech_so_voi_mat_phang.png", np.where(road, res, np.nan), "RdBu_r", (-40, 40), "lệch (cm)", "both")
print("có phiếu:", int((tot > 0).sum()), "ô; >=3 phiếu đường:", int(((vr >= 3) & np.isfinite(Hm)).sum()), "; và >=60%:", int((np.isfinite(Hm) & (vr >= 3) & (vr >= .6 * tot)).sum()), "=", int(road.sum()))
print("phiếu/ô đường trung vị", np.median(tot[road]), "ti le phieu duong trung vi", np.median(vr[road] / tot[road]), "nghiêng", np.percentile(tilt[road], [50, 90]))
