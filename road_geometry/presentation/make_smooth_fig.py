"""Hình cho slide Làm mượt bản đồ độ cao (Gauss có trọng số, σ = 1 ô = 0,5 m):
   figs/hm_smooth.png - trái: bậc 4 cm trước/sau làm mượt (ví dụ 1 chiều, docs/06 trang 7);
                        phải: trọng số Gauss theo khoảng cách ô.
   Số tính bằng scipy.ndimage.gaussian_filter1d(σ = 1), giống ground_probe.build_ground_map.
   python road_geometry/presentation/make_smooth_fig.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
INK, MID, BLUE, PASTEL, CORAL, RED, MUTE = "#17405E", "#2F6F97", "#5FA8D3", "#9CCBE8", "#F2A48F", "#C8553D", "#4F6B7E"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 14, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": PASTEL})
vn = mticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))

# ---- dữ liệu: bậc 4 cm, kéo dài 2 phía cho khỏi ảnh hưởng mép
z = np.r_[np.full(10, -2.10), np.full(10, -2.06)]
h = ndimage.gaussian_filter1d(z, 1.0)
sl = slice(7, 13)                       # 6 ô hiển thị = ô 1..6 trong bảng
x = np.arange(1, 7)
zs, hs = z[sl], h[sl]
jump = np.abs(np.diff(hs)).max()

f, (a, b) = plt.subplots(1, 2, figsize=(15, 5.4), dpi=170, gridspec_kw={"width_ratios": [1.35, 1], "wspace": .28})

# ---- trái: trước / sau
a.step(x, zs, where="mid", color=CORAL, lw=3.5, label="Trước: bậc thang")
a.plot(x, hs, "-o", color=MID, lw=3, ms=8, label="Sau khi làm mượt")
for xi, v in zip(x, hs):
    a.annotate(f"{v:.3f}".replace(".", ","), (xi, v), textcoords="offset points", xytext=(0, 12 if xi == 4 else -24),
               ha="center", fontsize=12, color=MID)
a.annotate("", xy=(3.5, -2.06), xytext=(3.5, -2.10), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.8))
a.text(3.35, -2.08, "bậc\n4 cm", ha="right", va="center", fontsize=13, color=RED)
a.text(6.45, -2.095, f"chênh lớn nhất giữa\nhai ô cạnh nhau: {100 * jump:.1f} cm".replace(".", ","),
       ha="right", va="center", fontsize=13, color=INK)
a.set_xticks(x, [f"ô {i}" for i in x])
a.set_xlim(.5, 6.5); a.set_ylim(-2.106, -2.052)
a.yaxis.set_major_formatter(vn)
a.set_ylabel("độ cao (m)")
a.set_title("Bậc 4 cm trở thành dốc thoải", loc="left", fontsize=17, fontweight="bold")
a.legend(loc="upper left", frameon=False, fontsize=13)
for s in ("top", "right"):
    a.spines[s].set_visible(False)

# ---- phải: trọng số Gauss
k = np.arange(-3, 4)
w = np.exp(-k ** 2 / 2); w /= np.exp(-np.arange(-8, 9) ** 2 / 2).sum()
xx = np.linspace(-3.4, 3.4, 300)
b.plot(xx, np.exp(-xx ** 2 / 2) * w[3], color=PASTEL, lw=2.5)
b.bar(k, w, width=.6, color=[MID if i == 0 else BLUE for i in k])
for ki, wi in zip(k, w):
    if wi > .01:
        b.text(ki, wi + .012, f"{100 * wi:.0f}%", ha="center", fontsize=13, fontweight="bold", color=INK)
b.set_xticks(k, [f"{i:+d}" if i else "0" for i in k])
b.set_xlabel("khoảng cách tới ô đang xét (ô; 1 ô = 0,5 m)")
b.set_yticks([]); b.set_ylim(0, .47)
b.set_title("Trọng số Gauss, σ = 1 ô = 0,5 m", loc="left", fontsize=17, fontweight="bold")
for s in ("top", "right", "left"):
    b.spines[s].set_visible(False)

out = HERE / "figs" / "hm_smooth.png"
f.savefig(out, bbox_inches="tight", facecolor="white")
print("->", out, "| sau:", np.round(hs, 4), "| chênh max (cm):", round(100 * jump, 2), "| w:", np.round(w, 3))
