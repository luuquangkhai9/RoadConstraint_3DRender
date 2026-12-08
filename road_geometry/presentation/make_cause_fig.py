"""Hình 3 nguyên nhân cho slide 5 (Động lực nghiên cứu).

Ra: figs/cause_3panel.png, 3720x960 px, nền trong suốt, 3 thẻ trắng.
Chữ tiêu đề và chú thích đặt trong Canva, hình chỉ có nhãn ngắn.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle, Circle, Polygon
from matplotlib import font_manager as fm

for f in ("segoeui.ttf", "segoeuib.ttf"):
    fm.fontManager.addfont(f"C:/Windows/Fonts/{f}")
plt.rcParams["font.family"] = "Segoe UI"

NAVY, BLUE, TEXT = "#0f3460", "#245095", "#10074b"
RED, GREEN = "#c8553d", "#2e8b57"
ROAD, ROAD_D = "#8c9198", "#5f646b"
FS = 15

W, H, GAP = 600, 480, 30
fig = plt.figure(figsize=(18.6, 4.8), dpi=200)
fig.patch.set_alpha(0)


def panel(i):
    x0 = i * (W + GAP) / 1860
    ax = fig.add_axes([x0, 0, W / 1860, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.add_patch(FancyBboxPatch((4, 4), W - 8, H - 8, boxstyle="round,pad=0,rounding_size=22",
                                fc="white", ec="#b9d3ee", lw=2))
    return ax


def car(ax, x, y, s=1.0, sensor=None):
    ax.add_patch(FancyBboxPatch((x, y + 14 * s), 120 * s, 34 * s, boxstyle="round,pad=0,rounding_size=8",
                                fc=BLUE, ec="none"))
    ax.add_patch(Polygon([[x + 22 * s, y + 48 * s], [x + 38 * s, y + 70 * s], [x + 88 * s, y + 70 * s],
                          [x + 104 * s, y + 48 * s]], fc=BLUE, ec="none"))
    for wx in (x + 26 * s, x + 94 * s):
        ax.add_patch(Circle((wx, y + 13 * s), 13 * s, fc=NAVY, ec="white", lw=1.5))
    if sensor == "lidar":
        ax.add_patch(Rectangle((x + 55 * s, y + 70 * s), 16 * s, 12 * s, fc=NAVY))
        return x + 63 * s, y + 82 * s
    if sensor == "camera":
        ax.add_patch(Rectangle((x + 92 * s, y + 52 * s), 18 * s, 13 * s, fc=NAVY))
        return x + 110 * s, y + 58 * s


# ---------- 1. Lidar thưa ----------
ax = panel(0)
g = 275  # mặt đất
ax.add_patch(Rectangle((20, g - 60), W - 40, 60, fc="#e9ecef", ec="none"))
ax.plot([20, W - 20], [g, g], color=ROAD_D, lw=3)
sx, sy = car(ax, 30, g, 1.2, "lidar")
hits = [228, 272, 330, 410, 525]
for hx in hits:
    ax.plot([sx, hx], [sy, g], color=RED, lw=1.6, alpha=.85)
    ax.add_patch(Circle((hx, g), 6, fc=RED, ec="white", lw=1.2, zorder=5))
# vùng sát xe không có tia
ax.add_patch(Rectangle((30, g - 58), 228 - 30 - 12, 56, fc=RED, alpha=.14, ec="none"))
ax.text((30 + 216) / 2, g - 30, "sát xe:\nkhông có tia", ha="center", va="center", fontsize=FS, color=RED,
        weight="bold", linespacing=1.1)
# khe giữa hai vòng quét
for a, b in ((325, 410), (410, 525)):
    ax.annotate("", xy=(a + 8, g - 22), xytext=(b - 8, g - 22),
                arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1.4))
ax.text(424, g - 48, "khe giữa các vòng quét", ha="center", va="center", fontsize=FS - 1, color=TEXT)
ax.text(300, 440, "Một lượt quét lidar, nhìn từ bên hông xe", ha="center", fontsize=FS, color=TEXT)
ax.add_patch(Circle((48, 160), 6, fc=RED, ec="white"))
ax.text(62, 160, "điểm lidar chạm đường: chỉ ở đây có giám sát độ sâu", va="center",
        fontsize=FS - 1, color=TEXT)
ax.text(300, 95, "→ nhiều vùng mặt đường không được\ngiám sát độ sâu", ha="center", va="center",
        fontsize=FS, color=RED, weight="bold", linespacing=1.15)

# ---------- 2. Đường đều màu ----------
ax = panel(1)
g = 200
ax.add_patch(Rectangle((20, 40), W - 40, g - 40, fc="#f1f3f5", ec="none"))
ax.plot([20, W - 20], [g, g], color=ROAD_D, lw=2.5, ls="--")
ax.text(W - 28, g + 10, "mặt đường thật", ha="right", va="bottom", fontsize=FS - 1, color=ROAD_D)
cx, cy = car(ax, 22, g, 0.9, "camera")
# tia camera
hx = 300
t = np.linspace(0, 1, 2)
ex, ey = 470, g - (cy - g) * (470 - cx) / (hx - cx) + 0  # kéo dài qua mặt đất
ey = cy + (g - cy) * (ex - cx) / (hx - cx)
ax.plot([cx, hx], [cy, g], color=TEXT, lw=2)
ax.plot([hx, ex], [g, ey], color=RED, lw=2, ls=(0, (5, 3)))
# lớp Gaussian mặt đường mờ
for x in range(60, W - 30, 34):
    ax.add_patch(Ellipse((x, g), 40, 13, angle=0, fc=ROAD, alpha=.32, ec="none"))
ax.text(60, g - 22, "Gaussian mặt đường mờ\n(độ đục trung vị 0,22)", va="top", fontsize=FS - 1,
        color=ROAD_D, linespacing=1.1)
# Gaussian phía sau, cùng màu
for (x, y, w, h, a) in ((ex - 12, ey + 18, 70, 34, 20), (ex + 40, ey - 6, 56, 28, -15)):
    ax.add_patch(Ellipse((x, y), w, h, angle=a, fc=ROAD, alpha=.95, ec=ROAD_D, lw=1))
ax.add_patch(Circle((hx, g), 6, fc=GREEN, ec="white", zorder=6))
ax.text(hx + 10, g + 10, "D* đúng", fontsize=FS, color=GREEN, weight="bold", va="bottom")
ax.add_patch(Circle((ex, ey), 6, fc=RED, ec="white", zorder=6))
ax.text(ex - 6, ey - 40, "độ sâu render:\nquá xa", fontsize=FS, color=RED, weight="bold",
        ha="right", va="top", linespacing=1.1)
# hai ô màu: ảnh thật và ảnh render
for k, (lab, y) in enumerate((("pixel ảnh thật", 420), ("pixel render", 370))):
    ax.add_patch(FancyBboxPatch((330, y - 16), 34, 32, boxstyle="round,pad=0,rounding_size=5", fc=ROAD, ec="none"))
    ax.text(376, y, lab, va="center", fontsize=FS - 1, color=TEXT)
ax.text(330, 326, "cùng màu → loss ảnh = 0", fontsize=FS, color=GREEN, weight="bold", va="center")
ax.text(40, 420, "Màu đúng,", fontsize=FS + 1, color=GREEN, weight="bold", va="center")
ax.text(40, 388, "vị trí sai", fontsize=FS + 1, color=RED, weight="bold", va="center")

# ---------- 3. Hình học tự do ----------
ax = panel(2)
rng = np.random.default_rng(3)
slope = 8  # độ
xs = np.arange(70, W - 40, 46)


def row(y0, label, color, free):
    ang = np.radians(slope)
    xa, xb = 40, W - 40
    ax.plot([xa, xb], [y0, y0 + (xb - xa) * np.tan(ang)], color="#b0b5bb", lw=2, ls="--", zorder=0)
    for x in xs:
        y = y0 + (x - xa) * np.tan(ang)
        if free:
            a = slope + rng.uniform(-65, 65); h = rng.uniform(14, 30); dy = rng.uniform(-14, 14)
        else:
            a, h, dy = slope, 10, 0
        ax.add_patch(Ellipse((x, y + dy), 44, h, angle=a, fc=color, alpha=.8, ec="white", lw=1, zorder=2))
        n = np.radians(a + 90)
        ax.annotate("", xy=(x + 26 * np.cos(n), y + dy + 26 * np.sin(n)), xytext=(x, y + dy),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.2, mutation_scale=9))
    ax.text(40, y0 + 92, label, fontsize=FS + 1, weight="bold", color=color, va="center")


row(300, "SplatAD gốc: dày, nghiêng tùy ý", RED, True)
row(80, "Mong muốn: dẹt, nằm theo dốc đường", GREEN, False)
ax.text(W - 40, 30, "mũi tên: pháp tuyến của Gaussian", ha="right", fontsize=FS - 2, color=TEXT)

out = str(Path(__file__).resolve().parent / "figs" / "cause_3panel.png")
fig.savefig(out, dpi=200, transparent=True)
print(out)
