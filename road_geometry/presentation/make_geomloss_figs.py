"""Hình minh hoạ cho slide loss hình học Gaussian (mặt cắt 2D, số minh hoạ):
   figs/gl_select.png  - chọn lớp Gaussian mặt đường (dải ±0,3 m quanh mặt đất, trên ô đường, Gaussian tĩnh)
   figs/gl_flat_normal.png - loss dẹt và loss pháp tuyến: trước / sau
   python road_geometry/presentation/make_geomloss_figs.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch

HERE = Path(__file__).resolve().parent
INK, MID, BLUE, PASTEL, CORAL, RED, MUTE, PALE = "#17405E", "#2F6F97", "#5FA8D3", "#9CCBE8", "#F2A48F", "#C8553D", "#4F6B7E", "#CFE6F5"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 14, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": PASTEL})


def ground(x):
    return 0.06 * np.sin(x / 1.6) + 0.02 * x


def slope_deg(x):
    return np.degrees(np.arctan(0.06 / 1.6 * np.cos(x / 1.6) + 0.02))


def ell(ax, x, y, w, h, ang, fc, ec, alpha=.9, z=3):
    ax.add_patch(Ellipse((x, y), w, h, angle=ang, fc=fc, ec=ec, lw=1.5, alpha=alpha, zorder=z))


# ---------- 1. chọn lớp mặt đường ----------
f, ax = plt.subplots(figsize=(12, 3.6), dpi=170)
x = np.linspace(0, 10, 400)
g = ground(x)
ax.fill_between(x, g - .3, g + .3, color=PALE, zorder=0)
ax.plot(x, g, color=INK, lw=2.5, zorder=2)
ax.fill_between(x, -1.2, g, color="#E9EEF2", zorder=1)
ax.text(4.55, ground(4.55) + .36, "dải ±0,3 m quanh mặt đất h(x, y)", fontsize=13, color=MID)
rng = np.random.default_rng(3)
# Gaussian trong dải, trên ô đường -> được chọn
for xi in np.arange(.5, 6.6, .55):
    ell(ax, xi + rng.uniform(-.1, .1), ground(xi) + rng.uniform(-.18, .18), .5, rng.uniform(.12, .3), rng.uniform(-35, 35), BLUE, INK)
# vỉa hè: trong dải nhưng không phải ô đường
for xi in (7.4, 7.9, 8.4):
    ell(ax, xi, ground(xi) + .05, .45, .2, rng.uniform(-20, 20), "#C9D3DA", MUTE)
# xe: Gaussian động
ax.add_patch(plt.Rectangle((2.4, ground(2.4) + .25), 1.9, .75, fc="#F7D9CF", ec=CORAL, lw=1.5, zorder=2, ls="--"))
for xi, yi in ((2.8, .55), (3.4, .7), (3.9, .5)):
    ell(ax, xi, ground(xi) + yi, .45, .3, 10, CORAL, RED, z=4)
# cây: cao hơn dải
for yi in (1.0, 1.4, 1.8):
    ell(ax, 9.3, ground(9.3) + yi, .6, .35, 0, "#C9D3DA", MUTE)
ax.annotate("", xy=(7.0, -.55), xytext=(9.9, -.55), arrowprops=dict(arrowstyle="<->", color=MUTE))
ax.text(8.45, -.5, "vỉa hè (không phải ô đường)", ha="center", va="bottom", fontsize=12, color=MUTE)
ax.text(3.35, ground(3.35) + 1.08, "xe (Gaussian động)", ha="center", fontsize=12, color=RED)
ax.text(9.3, ground(9.3) + 2.12, "cây", ha="center", fontsize=12, color=MUTE)
ax.text(.2, -.95, "Xanh: Gaussian mặt đường được ràng buộc.   Xám, cam: không bị ràng buộc", fontsize=13, color=INK)
ax.set_xlim(0, 10); ax.set_ylim(-1.1, 2.4); ax.set_aspect("equal"); ax.axis("off")
f.savefig(HERE / "figs/gl_select.png", bbox_inches="tight", pad_inches=.05); plt.close(f)

# ---------- 2. loss dẹt + loss pháp tuyến ----------
f, axs = plt.subplots(1, 2, figsize=(12, 4.1), dpi=170, gridspec_kw={"wspace": .05})
for a, title, after in zip(axs, ["Trước: dày, nghiêng lung tung", "Sau: dẹt, nằm theo mặt đường"], [False, True]):
    x = np.linspace(0, 5, 200)
    a.fill_between(x, -1, ground(x), color="#E9EEF2"); a.plot(x, ground(x), color=INK, lw=2.5)
    rng = np.random.default_rng(7)
    for xi in np.arange(.45, 4.8, .62):
        yi = ground(xi)
        if after:
            ell(a, xi, yi + .04, .6, .07, slope_deg(xi), BLUE, INK, z=4)
        else:
            ell(a, xi, yi + rng.uniform(-.06, .06), .6, rng.uniform(.18, .32), slope_deg(xi) + rng.uniform(-50, 50), BLUE, INK)
    # một Gaussian minh hoạ trục ngắn nhất và pháp tuyến
    xc = 2.9; yc = ground(xc) + .85
    th = np.radians(slope_deg(xc))
    nr = np.array([-np.sin(th), np.cos(th)])
    if after:
        ang, w, h = slope_deg(xc), 1.1, .07
    else:
        ang, w, h = slope_deg(xc) + 38, 1.0, .42
    ell(a, xc, yc, w, h, ang, PASTEL, INK, alpha=1, z=5)
    t = np.radians(ang)
    ng = np.array([-np.sin(t), np.cos(t)])
    a.add_patch(FancyArrowPatch((xc, yc), (xc + .75 * nr[0], yc + .75 * nr[1]), arrowstyle="-|>", mutation_scale=16, color=INK, lw=2, zorder=6))
    a.add_patch(FancyArrowPatch((xc, yc), (xc + .75 * ng[0], yc + .75 * ng[1]), arrowstyle="-|>", mutation_scale=16, color=RED, lw=2, zorder=7))
    if not after:
        a.text(xc + .75 * ng[0] - .05, yc + .75 * ng[1] + .05, "n_G", color=RED, fontsize=14, fontweight="bold", ha="right")
        a.text(xc + .75 * nr[0] + .08, yc + .75 * nr[1] + .02, "n_đường", color=INK, fontsize=14, fontweight="bold")
        a.text(xc + .62, yc - .38, f"độ dày\n= trục ngắn nhất", fontsize=12, color=MUTE)
    else:
        a.text(xc + .12, yc + .78, "n_G trùng n_đường", color=INK, fontsize=14, fontweight="bold")
        a.text(xc + .62, yc - .3, "độ dày ≤ 3 mm", fontsize=12, color=MUTE)
    a.set_title(title, loc="left", fontsize=16, fontweight="bold")
    a.set_xlim(0, 5); a.set_ylim(-.45, 2.0); a.set_aspect("equal"); a.axis("off")
f.savefig(HERE / "figs/gl_flat_normal.png", bbox_inches="tight", pad_inches=.05); plt.close(f)
print("ok")
