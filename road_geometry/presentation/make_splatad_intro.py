"""Slide giới thiệu SplatAD (phần Động lực nghiên cứu): 4 ảnh minh hoạ, không có chữ (nhãn đặt bằng chữ Canva).
   figs_canva/sa_cam.jpg     - ảnh camera thật (camera trước, frame eval 10)
   figs_canva/sa_lidar.jpg   - điểm lidar chiếu lên ảnh camera trước (tô một màu, ảnh nền làm tối)
   figs_canva/sa_gauss.jpg   - minh hoạ cảnh là tập Gaussian (elip lấy màu từ ảnh thật)
   figs_canva/sa_render.jpg  - ảnh render của SplatAD gốc ở cùng frame
   figs_canva/sa_depth.jpg   - độ sâu render của SplatAD gốc (tông cam vàng như phần kết quả)
Tất cả cắt cùng khung C để xếp thẳng hàng.
   python road_geometry/presentation/make_splatad_intro.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from PIL import Image

from recolor_lib import depth_turbo_to_inferno

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]   # thư mục gốc repo (chứa server_results/)
T = ROOT / "server_results/lanecheck/figs/tiles"
OUT = HERE / "figs_canva"
C = (0, 150, 960, 510)          # 960 x 360


def save(a, name):
    im = Image.fromarray(a) if isinstance(a, np.ndarray) else a
    im.save(OUT / name, quality=93)
    print(name, im.size)


cam = Image.open(T / "front_camera_k10_gt.jpg").convert("RGB")
save(cam.crop(C), "sa_cam.jpg")

rgb = Image.open(T / "front_camera_s+0_k10/base_rgb.jpg").convert("RGB")
save(rgb.crop(C), "sa_render.jpg")
dep = np.asarray(Image.open(T / "front_camera_s+0_k10/base_depth.jpg").convert("RGB"))
save(Image.fromarray(depth_turbo_to_inferno(dep)).crop(C), "sa_depth.jpg")

# lidar: ảnh chiếu điểm (đỏ / xanh lá / tím = nhãn đường cũ) -> mọi điểm một màu xanh lơ, nền tối
li = np.asarray(Image.open(HERE / "figs_segment_do_cao/04_lidar_chieu_len_anh.png").convert("RGB")).astype(np.float32) / 255
li = li[140:500, :960]          # ảnh nguồn 960x518, khung khác ảnh camera
r, g, b = li[..., 0], li[..., 1], li[..., 2]
mark = ((r > 0.6) & (g < 0.35) & (b < 0.35)) | ((g > 0.55) & (r < 0.45) & (b < 0.45)) | ((r > 0.6) & (b > 0.6) & (g < 0.4))
base = li.mean(-1, keepdims=True).repeat(3, -1) * 0.6
base[mark] = (0.30, 0.95, 1.0)
save((base * 255 + 0.5).astype(np.uint8), "sa_lidar.jpg")

# Gaussian: elip màu lấy từ ảnh thật, kích thước nhỏ dần về phía xa (gần chân trời)
a = np.asarray(cam).astype(np.float32) / 255
H, W = a.shape[:2]
rng = np.random.default_rng(3)
n = 26000
ys = rng.uniform(C[1], C[3], n)
xs = rng.uniform(0, W, n)
f = plt.figure(figsize=(9.6, 3.6), dpi=100)
ax = f.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(C[3], C[1]); ax.axis("off")
ax.add_patch(plt.Rectangle((0, C[1]), W, C[3] - C[1], color=(0.93, 0.95, 0.98)))
order = np.argsort(ys)          # xa vẽ trước, gần vẽ sau
for i in order:
    x, y = xs[i], ys[i]
    near = np.clip((y - 250) / 260, 0, 1)
    s = 5 + 8 * near
    col = a[int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))]
    ax.add_patch(Ellipse((x, y), s * rng.uniform(1.0, 2.6), s * rng.uniform(0.35, 0.9),
                         angle=rng.uniform(0, 180), color=col, alpha=0.9, lw=0))
f.savefig(OUT / "sa_gauss.png", dpi=100)
plt.close(f)
save(Image.open(OUT / "sa_gauss.png").convert("RGB"), "sa_gauss.jpg")
(OUT / "sa_gauss.png").unlink()
