"""Ghép mặt nạ mặt đường (SegFormer) và lưới ô bản đồ độ cao lên cùng một ảnh (front_camera, frame 40).
Hai ảnh nguồn cùng khung hình nhưng cắt lệch dọc vài pixel; dò độ lệch bằng vùng trời rồi tô xanh vùng mặt nạ
dưới các đường lưới (giữ nguyên nét lưới xanh lơ).
   python road_geometry/presentation/make_grid_mask_overlay.py  ->  figs_segment_do_cao/15_luoi_va_mat_na.png"""
from pathlib import Path
import numpy as np
from PIL import Image

D = Path(__file__).resolve().parent / "figs_segment_do_cao"
rd = lambda f: np.asarray(Image.open(D / f).convert("RGB")).astype(float)
a, m, g = rd("01_anh_goc.png"), rd("03_mat_na_duong.png"), rd("05_luoi_mat_duong.png")
dy = min(range(30), key=lambda d: np.abs(g[d:d + 150] - a[:150]).mean())
g = g[dy:dy + a.shape[0]]
mask = (m[..., 2] - m[..., 0] > 60) & (np.abs(m - a).sum(-1) > 40)
cyan = (g[..., 1] > 200) & (g[..., 2] > 200) & (g[..., 0] < 120)
sel = mask & ~cyan
g[sel] = 0.55 * g[sel] + 0.45 * np.array([40, 80, 230.])
Image.fromarray(g.astype(np.uint8)).save(D / "15_luoi_va_mat_na.png")
print("dy", dy, "mask", round(mask.mean(), 3))
