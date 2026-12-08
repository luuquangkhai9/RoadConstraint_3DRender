"""Hình cho slide 27-29 (chỉ SplatAD gốc và r13), mỗi bản đồ đi kèm ảnh render của chính góc nhìn đó.
Không có chữ trong ảnh: nhãn, số liệu đặt bằng chữ Canva.
   figs_results_r13/s27_geo.jpg  - 2 hàng (base, r13) x 3 cột (ảnh render | dz | lệch pháp tuyến),
                                   camera trước, frame eval 20 (frame giữa của road_flatness), vị trí thật
   figs_results_r13/s28_lane.jpg - 4 hàng (base render, base sai số, r13 render, r13 sai số) x 3 cột (dịch 0 / trái 2 / trái 3 m),
                                   camera phải, frame eval 17
   figs_results_r13/s29_nvs.jpg  - 3 hàng (ảnh thật, base, r13) x 3 cột (vị trí thật, dịch phải 3 m, dịch trái 3 m),
                                   camera trước, frame eval 20; ô không có ảnh thật để xám
Chọn frame: frame 10 camera trước có khối nhiễu lớn khi dịch phải 3 m ở cả hai mô hình nên bỏ;
frame 0 camera phải r13 còn sai 20% khi dịch 3 m (đầu cảnh, đã nói ở phần Hạn chế) nên bỏ.
   python road_geometry/presentation/make_slides27_29_r13.py"""
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
SR = HERE.parents[1] / "server_results"
T = SR / "lanecheck/figs/tiles"
OUT = HERE / "figs_results_r13"
GAP = 10


def grid(rows, gaps=None):
    w = rows[0][0].width
    hs = [r[0].height for r in rows]
    gaps = gaps or [GAP] * (len(rows) - 1)
    S = Image.new("RGB", (len(rows[0]) * w + (len(rows[0]) - 1) * GAP, sum(hs) + sum(gaps)), "white")
    y = 0
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            S.paste(im, (c * (w + GAP), y))
        y += hs[r] + (gaps[r] if r < len(gaps) else 0)
    return S


def save(im, name):
    im.save(OUT / name, quality=93)
    print(name, im.size)


# slide 27: preview 2880x2160 = 3 cột x 4 hàng ô 960x540, hàng 0 = vị trí thật
PV = {"base": SR / "paper_084/diag/base/flat/preview_front_camera.png",
      "r13": SR / "lanecheck/diag/r13/flat/preview_front_camera.png"}
Y0 = 200
rows = []
for m in ("base", "r13"):
    P = Image.open(PV[m]).convert("RGB")
    rows.append([P.crop((c * 960, Y0, c * 960 + 960, 540)) for c in range(3)])
save(grid(rows, [24]), "s27_geo.jpg")

# slide 28: dịch làn camera phải frame 17 (s+ = dịch sang trái)
C = (0, 190, 960, 540)
v = lambda s: f"right_camera_s{s}_k17"
rows = []
for m in ("base", "r13"):
    for t in ("rgb", "err"):
        rows.append([Image.open(T / v(s) / f"{m}_{t}.jpg").convert("RGB").crop(C) for s in ("+0", "+2", "+3")])
save(grid(rows, [6, 28, 6]), "s28_lane.jpg")

# slide 29: camera trước frame 20 (s-3 = dịch phải, s+3 = dịch trái)
gt = Image.open(T / "front_camera_k20_gt.jpg").convert("RGB")
blank = Image.new("RGB", gt.size, (214, 220, 230))
rows = [[gt, blank, blank]]
for m in ("base", "r13"):
    rows.append([Image.open(T / f"front_camera_s{s}_k20" / f"{m}_rgb.jpg").convert("RGB") for s in ("+0", "-3", "+3")])
save(grid(rows, [24, GAP]), "s29_nvs.jpg")
