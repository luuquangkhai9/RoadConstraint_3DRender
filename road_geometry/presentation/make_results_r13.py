"""Ảnh ghép cho phần Kết quả theo model chốt r13 (scene 084, frame eval). Không có chữ trong ảnh:
nhãn, số liệu và tiêu đề được đặt bằng chữ gốc của Canva.
   figs_results_r13/grid_render.jpg  - 2 hàng (base, r13) x 3 cột (ảnh render, độ sâu render, sai số độ sâu), camera trước, frame eval 10
   figs_results_r13/grid_dz.jpg      - 2 hàng (base, r13) x 2 cột (dịch 0 m, dịch 3 m): độ cao bề mặt render − mặt đất thật, camera trước
   figs_results_r13/grid_ne.jpg      - như trên, lệch pháp tuyến
   figs_results_r13/grid_geo.jpg     - 2 hàng (base, r13) x 2 cột (dz, lệch pháp tuyến), vị trí thật (dùng trên deck)
   figs_results_r13/grid_lane.jpg    - 3 hàng (base, r1, r13) x 3 cột (dịch 0, trái 2 m, trái 3 m): sai số độ sâu, camera phải, frame eval 0
   figs_results_r13/grid_nvs.jpg     - 2 hàng (base, r13) x 2 cột (dịch phải 3 m, dịch trái 3 m): ảnh render, camera trước, frame eval 10
   figs_results_r13/lim_lane.jpg     - 1 hàng r13: camera phải frame 1 dịch trái 2 m / 3 m, frame 13 dịch phải 3 m
   figs_results_r13/texture.jpg      - 1 hàng phóng to mặt đường: ảnh thật, base, r13 (camera trước, frame eval 10)
   figs_results_r13/cb_*.png         - thanh màu (độ sâu, sai số, dz, pháp tuyến)
   python road_geometry/presentation/make_results_r13.py"""
from pathlib import Path
import numpy as np
import matplotlib.cm as cm
from PIL import Image

HERE = Path(__file__).resolve().parent
LC = HERE.parents[1] / "server_results/lanecheck"
T = LC / "figs/tiles"
OUT = HERE / "figs_results_r13"
OUT.mkdir(exist_ok=True)
GAP = 12


def tile(view, name, crop=None):
    im = Image.open(T / view / f"{name}.jpg").convert("RGB")
    return im.crop(crop) if crop else im


def grid(rows, gap=GAP):
    h = max(im.height for im in rows[0]); w = max(im.width for im in rows[0])
    S = Image.new("RGB", (len(rows[0]) * w + (len(rows[0]) - 1) * gap, len(rows) * h + (len(rows) - 1) * gap), "white")
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            S.paste(im, (c * (w + gap), r * (h + gap)))
    return S


def save(im, name):
    im.save(OUT / name, quality=92)
    print(name, im.size)


# 1. render ở vị trí thật
v = "front_camera_s+0_k10"
save(grid([[tile(v, f"{m}_{k}") for k in ("rgb", "depth", "err")] for m in ("base", "r13")]), "grid_render.jpg")

# 2-3. bản đồ dz và pháp tuyến (preview: 3 cột x 4 hàng ô 960x540; hàng = dịch 0/1/2/3 m)
PV = {"base": HERE.parents[1] / "server_results/paper_084/diag/base/flat/preview_front_camera.png",
      "r13": LC / "diag/r13/flat/preview_front_camera.png"}
Y0 = 230                                             # bỏ phần trời/cây phía trên, giữ mặt đường
for col, name in ((1, "grid_dz.jpg"), (2, "grid_ne.jpg")):
    rows = []
    for m in ("base", "r13"):
        P = Image.open(PV[m]).convert("RGB")
        rows.append([P.crop((col * 960, r * 540 + Y0, col * 960 + 960, r * 540 + 540)) for r in (0, 3)])
    save(grid(rows), name)

# 3b. gộp: 2 hàng (base, r13) x 2 cột (dz, lệch pháp tuyến), vị trí thật
rows = []
for m in ("base", "r13"):
    P = Image.open(PV[m]).convert("RGB")
    rows.append([P.crop((c * 960, Y0, c * 960 + 960, 540)) for c in (1, 2)])
save(grid(rows), "grid_geo.jpg")

# 4. dịch làn, camera phải, frame 0
C = (0, 170, 960, 540)
save(grid([[tile(f"right_camera_s{s}_k0", f"{m}_err", C) for s in ("+0", "+2", "+3")] for m in ("base", "r1", "r13")]),
     "grid_lane.jpg")

# 5. ảnh render ở góc dịch làn, camera trước
save(grid([[tile(f"front_camera_s{s}_k10", f"{m}_rgb") for s in ("-3", "+3")] for m in ("base", "r13")]), "grid_nvs.jpg")

# 6. hạn chế: các góc còn sai của r13
save(grid([[tile("right_camera_s+2_k1", "r13_err", C), tile("right_camera_s+3_k1", "r13_err", C),
             tile("right_camera_s-3_k13", "r13_err", C)]]), "lim_lane.jpg")

# 7. vân mặt đường (phóng to 2x vùng đường gần xe)
Z = (180, 400, 620, 540)                              # 440x140 -> phóng 2x
gt = Image.open(T / "front_camera_k10_gt.jpg").convert("RGB")
zs = [im.crop(Z).resize((880, 280), Image.LANCZOS) for im in (gt, tile(v, "base_rgb"), tile(v, "r13_rgb"))]
save(grid([zs]), "texture.jpg")


# 8. thanh màu (trái -> phải)
def bar(rgb, name):
    a = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[None].repeat(28, 0)
    Image.fromarray(a).save(OUT / name)
    print(name)


x = np.linspace(0, 1, 800)
# độ sâu: như lane_viz.color_depth (turbo của căn bậc hai nghịch đảo độ sâu, 1-80 m); trái = gần
bar(cm.turbo(1 - x)[:, :3], "cb_depth.png")              # x = 1 - sqrt(nghịch đảo độ sâu chuẩn hoá)
# sai số: (ED - D*)/D*, -30% (xanh, báo gần) .. 0 (trắng) .. +30% (đỏ, báo xa)
t = (x * 2 - 1)[:, None]
red, blue, white = np.array([0.9, 0.05, 0.05]), np.array([0.1, 0.3, 1.0]), np.ones(3)
bar(np.where(t > 0, white * (1 - t) + red * t, white * (1 + t) + blue * (-t)), "cb_err.png")
bar(cm.RdBu_r(x)[:, :3], "cb_dz.png")
bar(cm.magma(x)[:, :3], "cb_ne.png")

# vị trí vạch độ sâu trên cb_depth (0..1 từ trái), cho nhãn chữ trong Canva
for d in (1, 2, 5, 10, 20, 80):
    iv = (1 / d - 1 / 80) / (1 - 1 / 80)
    print(f"depth {d} m -> x = {1 - np.sqrt(iv):.3f}")
