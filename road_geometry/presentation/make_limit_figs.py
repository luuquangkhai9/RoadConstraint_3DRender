"""Hình cho chương Hạn chế (scene 084, frame eval):
   figs/lim_texture.png - vân mặt đường base so với r1 (cắt từ docs/hinh_03/hinh8_van_mat_duong.jpg)
   figs/lim_shift.png   - Bad15 theo mức dịch làn + bản đồ độ cao lệch của r1, camera phải dịch 3 m
                          (số liệu: compare/flatness.md, docs/03 Bảng 14; ảnh: docs/hinh_03/hinh9_dich_3m_right.jpg)
   python road_geometry/presentation/make_limit_figs.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
H3 = HERE.parent / "docs/hinh_03"
INK, MID, BLUE, PASTEL, CORAL, RED, MUTE = "#17405E", "#2F6F97", "#5FA8D3", "#9CCBE8", "#F2A48F", "#C8553D", "#4F6B7E"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 14, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": PASTEL})


def clean(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)


# ---------- 1. vân mặt đường: base (trên trái) và r1 (dưới trái) của hình 8 ----------
im = np.asarray(Image.open(H3 / "hinh8_van_mat_duong.jpg").convert("RGB"))
pan = {"base": im[34:215, 0:960], "r1": im[256:437, 0:960]}          # bỏ nhãn chữ ở góc ảnh gốc
ZX, ZY = (180, 560), (95, 181)                                          # vùng phóng to (toạ độ trong panel)
f = plt.figure(figsize=(16, 5.6), dpi=170)
gs = f.add_gridspec(2, 2, height_ratios=[1, 1.05], wspace=.03, hspace=.14)
for c, (m, lab) in enumerate((("base", "SplatAD gốc"), ("r1", "Phương pháp đề xuất"))):
    a = f.add_subplot(gs[0, c]); a.imshow(pan[m]); clean(a)
    a.add_patch(mpatches.Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec="#FFD166", lw=2))
    a.set_title(lab, loc="left", fontsize=15, fontweight="bold" if c else "normal")
    z = f.add_subplot(gs[1, c]); z.imshow(pan[m][ZY[0]:ZY[1], ZX[0]:ZX[1]], aspect="auto"); clean(z)
    for s in z.spines.values():
        s.set_visible(True); s.set_color("#FFD166"); s.set_linewidth(2)
    z.set_title("phóng to: " + ("nhiều vệt hình kim" if m == "base" else "mịn hơn, ít chi tiết vân"),
                loc="left", fontsize=13, color=MUTE)
f.text(.5, .0, "Camera trước, frame eval giữa, góc nhìn gốc, chỉ Gaussian tĩnh.", ha="center", fontsize=12.5, color=MUTE)
f.savefig(HERE / "figs/lim_texture.png", bbox_inches="tight", pad_inches=.06); plt.close(f)

# ---------- 2. dịch làn: Bad15 theo mức dịch + ảnh lệch độ cao r1, camera phải, dịch 3 m ----------
shift = [0, 1, 2, 3]
all3 = [0.9, 1.8, 4.0, 7.6]           # flatness.md, 1–30 m, gộp front/left/right (theo pixel)
right = [2.3, 4.4, 10.6, 19.9]        # docs/03 Bảng 14, right_camera (trung bình theo frame)
im9 = np.asarray(Image.open(H3 / "hinh9_dich_3m_right.jpg").convert("RGB"))
r1p = im9[34:298, 966:1926]           # panel r1 (trên phải), bỏ nhãn chữ

f = plt.figure(figsize=(16, 4.6), dpi=170)
gs = f.add_gridspec(1, 2, width_ratios=[.9, 1.55], wspace=.12)
a = f.add_subplot(gs[0, 0])
a.plot(shift, right, "-o", color=RED, lw=2.5, ms=8, label="Camera phải")
a.plot(shift, all3, "-o", color=MID, lw=2.5, ms=8, label="Gộp 3 camera")
for x, y in zip(shift, right):
    a.text(x - .12, y + 1.0, f"{y:.1f}".replace(".", ","), ha="center", fontsize=12, color=RED)
for x, y in zip(shift, all3):
    a.text(x, y - 2.3, f"{y:.1f}".replace(".", ","), ha="center", fontsize=12, color=MID)
a.set_xticks(shift, [f"{s} m" for s in shift]); a.set_xlabel("Dịch sang làn trái")
a.set_ylabel("Bad₁₅ (%)"); a.set_ylim(-3.5, 24); a.set_xlim(-.3, 3.3)
a.spines[["top", "right"]].set_visible(False); a.yaxis.grid(True, color="#E3EEF5"); a.set_axisbelow(True)
a.legend(frameon=False, loc="upper left", fontsize=12)
a.set_title("Lỗi độ sâu tăng khi dịch xa", loc="left", fontsize=15, fontweight="bold")

b = f.add_subplot(gs[0, 1]); b.imshow(r1p); clean(b)
b.set_title("Phương pháp đề xuất, camera phải, dịch 3 m: độ cao bề mặt render − mặt đất thật",
            loc="left", fontsize=13.5)
f.canvas.draw(); bp = b.get_position()                     # thanh màu cao đúng bằng ảnh
cax = f.add_axes([bp.x1 + .008, bp.y0, .01, bp.height])
f.colorbar(cm.ScalarMappable(mcolors.Normalize(-20, 20), "RdBu_r"), cax=cax).set_label("cm")
f.text(.5, -.1, "Đỏ: bề mặt nổi cao hơn mặt đất thật. Dải đường sát bên phải xe gần như chưa được camera phải nhìn thấy khi train.",
       ha="center", fontsize=12.5, color=MUTE)
f.savefig(HERE / "figs/lim_shift.png", bbox_inches="tight", pad_inches=.06); plt.close(f)
print("ok")
