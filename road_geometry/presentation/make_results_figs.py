"""Hình cho mục Kết quả (base so với r1, scene 084, frame eval):
   figs/res_depth.png      - ảnh thật + độ sâu render của base và r1 (camera trước, frame eval 20)
   figs/res_bad15_dist.png - Bad15 theo khoảng cách, 3 camera
   figs/res_flat.png       - độ lệch bề mặt δ và lệch pháp tuyến θ (camera trái, vị trí thật)
   python road_geometry/presentation/make_results_figs.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "server_results/paper_084"
INK, MID, BLUE, PASTEL, CORAL, RED, MUTE = "#17405E", "#2F6F97", "#5FA8D3", "#9CCBE8", "#F2A48F", "#C8553D", "#4F6B7E"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 14, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": PASTEL})


def load(p):
    return np.asarray(Image.open(p).convert("RGB"))


def clean(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)


# ---------- 1. độ sâu render: base và r1 ----------
st = {m: load(R / f"diag/{m}/front_camera/stills/ground_diag_020.png") for m in ("base", "r1")}
Y0, Y1 = 64, 540                                  # bỏ dòng chữ chú thích trong ảnh gốc
f = plt.figure(figsize=(16, 3.55), dpi=170)
gs = f.add_gridspec(1, 4, width_ratios=[1, 1, 1, .055], wspace=.03)
panels = [(st["r1"][Y0:Y1, 0:960], "Ảnh thật + mặt nạ đường"),
          (st["base"][Y0:Y1, 960:1920], "SplatAD gốc: độ sâu render"),
          (st["r1"][Y0:Y1, 960:1920], "Phương pháp đề xuất: độ sâu render")]
for i, (img, t) in enumerate(panels):
    a = f.add_subplot(gs[0, i]); a.imshow(img); clean(a)
    a.set_title(t, loc="left", fontsize=15, fontweight="bold" if i == 2 else "normal")
cb = st["base"][80:1060, 2905:2925]               # thanh màu gốc của ảnh chẩn đoán
a = f.add_subplot(gs[0, 3]); a.imshow(cb, aspect="auto"); clean(a)
a.set_title("m", fontsize=13)
a.text(1.25, 1, "100", transform=a.transAxes, va="top", fontsize=12, color=MUTE)
a.text(1.25, 0, "0,5", transform=a.transAxes, va="bottom", fontsize=12, color=MUTE)
f.text(.5, -.04, "Camera trước, frame eval 20. Mảng sáng trên mặt đường = độ sâu render bị kéo ra xa (lỗi rò).",
       ha="center", fontsize=13, color=MUTE)
f.savefig(HERE / "figs/res_depth.png", bbox_inches="tight", pad_inches=.06); plt.close(f)

# ---------- 2. Bad15 theo khoảng cách (compare/compare.md, mục 2) ----------
bins = ["0–5 m", "5–10 m", "10–20 m", "20–40 m"]
data = {"Camera trước": ([np.nan, 45.0, 28.4, 27.5], [np.nan, 0.0, 0.0, 0.6]),
        "Camera trái": ([68.8, 87.7, 69.5, 48.5], [0.0, 0.1, 0.6, 3.0]),
        "Camera phải": ([54.5, 83.6, 67.3, 48.8], [0.1, 0.3, 8.7, 5.5])}
f, axs = plt.subplots(1, 3, figsize=(15, 4.1), dpi=170, sharey=True, gridspec_kw={"wspace": .06})
x = np.arange(4); w = .38
for a, (cam, (b, r)) in zip(axs, data.items()):
    a.bar(x - w / 2, b, w, color=CORAL, label="SplatAD gốc")
    a.bar(x + w / 2, r, w, color=BLUE, label="Phương pháp đề xuất")
    for xi, (vb, vr) in enumerate(zip(b, r)):
        if np.isnan(vb):
            a.text(xi, 6, "không có\npixel", ha="center", fontsize=11, color=MUTE)
            continue
        a.text(xi - w / 2, vb + 1.5, f"{vb:.0f}", ha="center", fontsize=12, color=RED)
        a.text(xi + w / 2, vr + 1.5, f"{vr:.1f}".replace(".", ","), ha="center", fontsize=12, color=MID, fontweight="bold")
    a.set_xticks(x, bins); a.set_title(cam, loc="left", fontsize=15, fontweight="bold")
    a.spines[["top", "right"]].set_visible(False); a.set_ylim(0, 100)
    a.yaxis.grid(True, color="#E3EEF5"); a.set_axisbelow(True)
axs[0].set_ylabel("Bad₁₅ (%)")
axs[0].legend(frameon=False, loc="upper right", fontsize=12)
f.savefig(HERE / "figs/res_bad15_dist.png", bbox_inches="tight", pad_inches=.06); plt.close(f)

# ---------- 3. đường phẳng: δ và θ (preview hàng 0 = vị trí camera thật) ----------
pv = {m: load(R / f"diag/{m}/flat/preview_left_camera.png") for m in ("base", "r1")}
Y0, Y1 = 300, 540
f = plt.figure(figsize=(14, 5.0), dpi=170)
gs = f.add_gridspec(2, 3, width_ratios=[1, 1, .04], wspace=.04, hspace=.16)
for r_, (m, lab) in enumerate((("base", "SplatAD gốc"), ("r1", "Phương pháp đề xuất"))):
    for c_, (x0, t) in enumerate(((960, "Độ lệch bề mặt δ"), (1920, "Lệch pháp tuyến θ"))):
        a = f.add_subplot(gs[r_, c_]); a.imshow(pv[m][Y0:Y1, x0:x0 + 960]); clean(a)
        if r_ == 0:
            a.set_title(t, loc="left", fontsize=15, fontweight="bold")
        if c_ == 0:
            a.set_ylabel(lab, fontsize=14)
cax = f.add_subplot(gs[0, 2])
f.colorbar(cm.ScalarMappable(mcolors.Normalize(-20, 20), "RdBu_r"), cax=cax).set_label("δ (cm)")
cax = f.add_subplot(gs[1, 2])
f.colorbar(cm.ScalarMappable(mcolors.Normalize(0, 30), "magma"), cax=cax).set_label("θ (°)")
f.text(.45, .0, "Camera trái, frame eval, vị trí camera thật. Đen ở cột δ: điểm render rơi ra ngoài bản đồ (bị kéo quá xa).",
       ha="center", fontsize=12.5, color=MUTE)
f.savefig(HERE / "figs/res_flat.png", bbox_inches="tight", pad_inches=.06); plt.close(f)
print("ok")
