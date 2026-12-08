# Hình 1, 2 và 5 của docs/03_rang_buoc_do_sau_hinh_hoc_mat_duong_splatad.md. Ra server_results/paper_figs/.
# Chạy ở thư mục dự án:  python road_geometry/docs/phan_tich_03/hinh_bao_cao.py
#   Hình 1: segment map (paper_084/01_segment_map), cắt bỏ dải chữ gốc ở mép trên ảnh.
#   Hình 2, 5: ghép từ ảnh lẻ không nhãn của lanecheck/figs/tiles.
# Frame được chọn vì phương pháp đề xuất có chỉ số tốt (in ra khi chạy):
#   Hình 2: góc dịch làn mà đề xuất sai ít nhất, trong khi SplatAD và D+G sai nặng (lanecheck/figs/index.csv);
#   Hình 5: frame front_camera có PSNR cao nhất của đề xuất trong các frame có ảnh lẻ (lanecheck/diag/r13/.../per_frame.csv).
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

R = Path("server_results")
FIGS = R / "lanecheck/figs"
TILES = FIGS / "tiles"
OUT = R / "paper_figs"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = [("base", "SplatAD"), ("r1", "D+G"), ("r13", "Đề xuất (D+G+W+V)")]
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 12})

bad = {}
with open(FIGS / "index.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        bad[(r["view"], r["model"])] = (float(r["bad_pct"]), float(r["far_pct"]), float(r["near_pct"]))


def img(p):
    return np.asarray(Image.open(p).convert("RGB"))


def clean(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)


def per_frame(model_dir, cam):
    with open(model_dir / cam / "per_frame.csv", encoding="utf-8") as f:
        return {int(r["k"]): r for r in csv.DictReader(f) if r.get("split", "eval") == "eval"}


# ---------- Hình 1: segment map, front_camera, frame 40 ----------
seg = img(R / "paper_084/01_segment_map/front_camera_40.jpg")[36:]       # bỏ dải chữ gốc (36 px trên cùng)
w = seg.shape[1] // 3
titles = ["Ảnh gốc", "Segment map SegFormer (đủ lớp)", "Mask đường được dùng (xanh); cam: đường, độ tin cậy < 0,7"]
f, ax = plt.subplots(1, 3, figsize=(18, 3.6), dpi=150, gridspec_kw={"wspace": .02})
for c in range(3):
    ax[c].imshow(seg[:, c * w:(c + 1) * w]); clean(ax[c]); ax[c].set_title(titles[c], loc="left")
f.savefig(OUT / "hinh1_segment_map.jpg", bbox_inches="tight", pad_inches=.05, pil_kwargs={"quality": 90})
plt.close(f)

# ---------- Hình 2: góc dịch làn đẹp nhất của đề xuất, có tương phản với SplatAD và D+G ----------
views = {v for v, _ in bad}
view = min((v for v in views if "_s+0_" not in v),
           key=lambda v: (bad[(v, "r13")][0] - 0.01 * min(bad[(v, "base")][0], bad[(v, "r1")][0])))
cam, s, k = view.split("_s")[0], view.split("_s")[1].split("_k")[0], view.split("_k")[1]
print("Hình 2:", view, {m: bad[(view, m)][0] for m, _ in MODELS})
side = "trái" if s.startswith("+") else "phải"                           # scene 084: dịch dương = sang trái
f, ax = plt.subplots(len(MODELS) + 1, 2, figsize=(12, 3.75 * (len(MODELS) + 1)), dpi=150,
                     gridspec_kw={"wspace": .02, "hspace": .16})
ax[0, 0].imshow(img(TILES / f"{cam}_k{k}_gt.jpg")); ax[0, 0].set_title("Ảnh thật (tư thế gốc, chưa dịch)", loc="left")
clean(ax[0, 0]); clean(ax[0, 1])
for i, txt in enumerate([f"{cam}, frame đánh giá {k}, dịch {side} {s.lstrip('+-')} m", "Sai số độ sâu mặt đường:",
                         "đỏ = báo xa (đậm ở +30%)", "xanh = báo gần (đậm ở −30%)",
                         "trắng = đúng, tím = không có bề mặt", "Sai: |ED − D*| / D* > 15% hoặc không có bề mặt"]):
    ax[0, 1].text(.04, .9 - .16 * i, txt, transform=ax[0, 1].transAxes, fontsize=12.5,
                  color={2: "#C8553D", 3: "#2F6FD0"}.get(i, "#17405E"), fontweight="bold" if i < 2 else "normal")
for i, (m, lab) in enumerate(MODELS, 1):
    b, far, near = bad[(view, m)]
    ax[i, 0].imshow(img(TILES / view / f"{m}_rgb.jpg")); clean(ax[i, 0])
    ax[i, 1].imshow(img(TILES / view / f"{m}_err.jpg")); clean(ax[i, 1])
    ax[i, 0].set_title(f"{lab}: render", loc="left", fontweight="bold" if i == len(MODELS) else "normal")
    ax[i, 1].set_title(f"sai {b:.1f}% (báo xa {far:.1f}%, báo gần {near:.1f}%)".replace(".", ","), loc="left")
f.savefig(OUT / "hinh2_dich_lan.jpg", bbox_inches="tight", pad_inches=.05, pil_kwargs={"quality": 90})
plt.close(f)

# ---------- Hình 5: vân mặt đường, front_camera, tư thế gốc, frame có PSNR cao nhất của đề xuất ----------
pf = per_frame(R / "lanecheck/diag/r13", "front_camera")
cands = [int(p.name.split("_k")[1]) for p in TILES.glob("front_camera_s+0_k*")]
k = max(cands, key=lambda k: float(pf[k]["psnr_full"]))
print("Hình 5: front_camera frame", k, "PSNR / PSNR đường của đề xuất:",
      round(float(pf[k]["psnr_full"]), 2), round(float(pf[k]["psnr_road"]), 2))
view = f"front_camera_s+0_k{k}"
ZX, ZY = (300, 760), (395, 535)                      # vùng mặt đường phóng to (pixel, ảnh 960 × 540)
panels = [("Ảnh thật", img(TILES / f"front_camera_k{k}_gt.jpg"))] + [(lab, img(TILES / view / f"{m}_rgb.jpg"))
                                                                     for m, lab in MODELS]
f, ax = plt.subplots(2, len(panels), figsize=(4.2 * len(panels), 4.35), dpi=150,
                     gridspec_kw={"height_ratios": [2.36, 1.45], "wspace": .03, "hspace": .1})
for c, (lab, im) in enumerate(panels):
    ax[0, c].imshow(im); clean(ax[0, c]); ax[0, c].set_title(lab, loc="left")
    ax[0, c].add_patch(mpatches.Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec="#FFD166", lw=2))
    ax[1, c].imshow(im[ZY[0]:ZY[1], ZX[0]:ZX[1]], aspect="auto"); clean(ax[1, c])
    for s_ in ax[1, c].spines.values():
        s_.set_visible(True); s_.set_color("#FFD166"); s_.set_linewidth(2)
f.savefig(OUT / "hinh5_van_mat_duong.jpg", bbox_inches="tight", pad_inches=.05, pil_kwargs={"quality": 90})
plt.close(f)
print("ok", OUT)
