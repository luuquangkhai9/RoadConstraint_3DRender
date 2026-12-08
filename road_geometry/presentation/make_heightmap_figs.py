"""Hình cho 3 slide "bản đồ độ cao": đọc road_prior.npz (run r1) -> figs/hm_height.png, figs/hm_section.json
   python road_geometry/presentation/make_heightmap_figs.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
z = np.load(HERE.parents[1] / "server_results/paper_084/logs/r1/road_prior.npz")
H, road, c = z["Hm"].astype(float), z["road"], float(z["cell"])
x0, y0, traj = float(z["x0"]), float(z["y0"]), z["cam_traj"]
ny, nx = H.shape
yy, xx = np.nonzero(road)
X, Y = x0 + (xx + .5) * c, y0 + (yy + .5) * c
coef, *_ = np.linalg.lstsq(np.c_[X, Y, np.ones_like(X)], H[yy, xx], rcond=None)
gx, gy = np.meshgrid(x0 + (np.arange(nx) + .5) * c, y0 + (np.arange(ny) + .5) * c)
res = H - (coef[0] * gx + coef[1] * gy + coef[2])
med = np.median(H[road])
ext = [y0, y0 + ny * c, x0, x0 + nx * c]        # trục ngang = dọc đường
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15, "text.color": "#17405E", "axes.labelcolor": "#17405E",
                     "xtick.color": "#4F6B7E", "ytick.color": "#4F6B7E", "axes.edgecolor": "#9CCBE8"})


def fig(name, A, cmap, lim, label, faint):
    f, ax = plt.subplots(figsize=(9.6, 3.6), dpi=200)
    if faint:
        ax.imshow(np.ma.masked_invalid(A).T, origin="lower", extent=ext, cmap=cmap, vmin=lim[0], vmax=lim[1], alpha=.38, interpolation="nearest")
    im = ax.imshow(np.ma.masked_where(~road, A).T, origin="lower", extent=ext, cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="nearest")
    t = traj[np.argsort(traj[:, 1])]            # gộp 3 camera: trung bình trượt để ra một đường xe chạy
    t = np.array([t[max(0, k - 9):k + 10].mean(0) for k in range(len(t))])
    ax.plot(t[:, 1], t[:, 0], color="#C8553D", lw=3)
    ax.set_xlabel("dọc đường (m)"); ax.set_ylabel("ngang (m)")
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    cb = f.colorbar(im, ax=ax, fraction=.022, pad=.02, extend="both"); cb.set_label(label); cb.outline.set_visible(False)
    f.tight_layout(pad=.3); f.savefig(HERE / "figs" / name); plt.close(f)


fig("hm_height.png", H - med, "YlGnBu_r", (-.4, .5), "độ cao (m)", True)

# mặt cắt ngang tại y = 0 m (giữa đoạn đường), từ ô đường ngoài cùng bên này sang rãnh mép bên kia, kể cả dải giữa đường
j = int((0 - y0) / c)
xe = float(np.median(traj[abs(traj[:, 1]) < 3, 0]))
dx = x0 + (np.arange(nx) + .5) * c - xe
ii = np.nonzero(road[j] & (dx > -25) & (dx < 9))[0]
i, n = ii[0], ii[-1] - ii[0] + 1
xs = x0 + (np.arange(i, i + n) + .5) * c
out = {"y": y0 + (j + .5) * c, "n": int(n), "dist": (xs - xe).round(2).tolist(), "map_cm": ((H[j, i:i + n] - med) * 100).round(1).tolist(),
       "plane_cm": (((coef[0] * xs + coef[1] * (y0 + (j + .5) * c) + coef[2]) - med) * 100).round(1).tolist(),
       "res_p50_p90_cm": np.percentile(abs(res[road]) * 100, [50, 90]).round(1).tolist()}
(HERE / "figs/hm_section.json").write_text(json.dumps(out))
print({k: v for k, v in out.items() if k not in ("dist",)}); print(out["dist"][0], out["dist"][-1])
