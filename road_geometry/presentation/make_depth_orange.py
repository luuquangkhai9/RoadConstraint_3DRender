"""Phần Kết quả: ảnh độ sâu tông cam vàng (cùng tông inferno với slide 21-22) + công thức độ sâu lidar.
Không có chữ trong ảnh: nhãn, số liệu đặt bằng chữ Canva.
   figs_results_r13/s_depth3.jpg   - slide mới: 4 hàng (base render, base độ sâu, r13 render, r13 độ sâu)
                                     x 3 cột (camera trước k0, camera trái k20, camera phải k1), vị trí thật
   figs_results_r13/grid_render_o.jpg - slide 23 đổi màu: độ sâu turbo -> cam vàng, sai số trắng-đỏ -> kem-cam
   figs_results_r13/s28_lane_o.jpg    - slide 28 đổi màu sai số
   figs_results_r13/cb_depth_o.png, cb_err_o.png - thanh màu mới (vị trí mốc in ra để đặt nhãn)
   figs_results_r13/f_lidar_depth.png - công thức độ sâu lidar (median sai số bình phương) dùng trong SplatAD
Chọn frame (Bad15 ở vị trí thật, figs/index.txt): trước k0 base 32,9% -> r13 0,0% (vệt sọc rõ);
trái k20 72,0% -> 0,1% (mặt đường thoáng; k5 bị xe che nửa đường); phải k1 76,0% -> 0,1%.
   python road_geometry/presentation/make_depth_orange.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from PIL import Image

from recolor_lib import depth_colorbar, depth_turbo_to_inferno, err_to_orange

HERE = Path(__file__).resolve().parent
T = HERE.parents[1] / "server_results/lanecheck/figs/tiles"
OUT = HERE / "figs_results_r13"
GAP = 10


def load(view, name, kind=None):
    a = np.asarray(Image.open(T / view / f"{name}.jpg").convert("RGB"))
    if kind == "depth":
        a = depth_turbo_to_inferno(a)
    elif kind == "err":
        a = err_to_orange(a)
    return Image.fromarray(a)


def grid(rows, gaps=None, gap=GAP):
    w = rows[0][0].width
    hs = [r[0].height for r in rows]
    gaps = gaps or [gap] * (len(rows) - 1)
    S = Image.new("RGB", (len(rows[0]) * w + (len(rows[0]) - 1) * gap, sum(hs) + sum(gaps)), "white")
    y = 0
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            S.paste(im, (c * (w + gap), y))
        y += hs[r] + (gaps[r] if r < len(gaps) else 0)
    return S


def save(im, name, **kw):
    im.save(OUT / name, **kw)
    print(name, im.size)


# 1. slide mới: 3 camera
VIEWS = ("front_camera_s+0_k0", "left_camera_s+0_k20", "right_camera_s+0_k1")
C = (0, 200, 960, 540)
rows = []
for m in ("base", "r13"):
    rows.append([load(v, f"{m}_rgb").crop(C) for v in VIEWS])
    rows.append([load(v, f"{m}_depth", "depth").crop(C) for v in VIEWS])
save(grid(rows, [6, 30, 6], gap=12), "s_depth3.jpg", quality=93)

# 2. slide 23: như grid_render.jpg (camera trước, frame eval 10), đổi màu
v = "front_camera_s+0_k10"
save(grid([[load(v, f"{m}_rgb"), load(v, f"{m}_depth", "depth"), load(v, f"{m}_err", "err")] for m in ("base", "r13")],
          gap=12), "grid_render_o.jpg", quality=92)

# 3. slide 28: như s28_lane.jpg (camera phải frame 17, dịch 0 / trái 2 / trái 3 m), đổi màu sai số
C28 = (0, 190, 960, 540)
rows = []
for m in ("base", "r13"):
    rows.append([load(f"right_camera_s{s}_k17", f"{m}_rgb").crop(C28) for s in ("+0", "+2", "+3")])
    rows.append([load(f"right_camera_s{s}_k17", f"{m}_err", "err").crop(C28) for s in ("+0", "+2", "+3")])
save(grid(rows, [6, 28, 6]), "s28_lane_o.jpg", quality=93)

# 4. thanh màu
bar, pos = depth_colorbar(800, 28)
save(Image.fromarray(bar), "cb_depth_o.png")
print("  mốc độ sâu (m) -> x:", dict(zip((2, 5, 10, 20, 40, 80), [round(p, 3) for p in pos])))
x = np.linspace(0, 1, 800)
t = x * 2 - 1
blue, white = np.array([0.1, 0.3, 1.0]), np.ones(3)
ylorbr = colormaps["YlOrBr"](np.clip(t, 0, 1) * 0.92)[:, :3]
col = np.where(t[:, None] > 0, ylorbr, white * (1 + t[:, None]) + blue * (-t[:, None]))
save(Image.fromarray((col * 255 + 0.5).astype(np.uint8)[None].repeat(28, 0)), "cb_err_o.png")

# 5. công thức độ sâu lidar (SplatAD: median_l2 = median((pred - gt)^2) trên các tia lidar có điểm trả về)
plt.rcParams["mathtext.fontset"] = "cm"
tex = r"$\mathrm{Depth} = \underset{r\,\in\,\mathcal{R}}{\mathrm{median}}\;\left(\hat{D}(r) - D_{\mathrm{lidar}}(r)\right)^{2}$"
f = plt.figure(figsize=(9, 1.4))
f.text(0.5, 0.5, tex, ha="center", va="center", fontsize=30)
f.savefig(OUT / "f_lidar_depth.png", dpi=250, transparent=True, bbox_inches="tight", pad_inches=0.05)
plt.close(f)
print("f_lidar_depth.png", Image.open(OUT / "f_lidar_depth.png").size)
