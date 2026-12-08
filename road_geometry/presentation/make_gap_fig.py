"""Hình cho slide Khoảng trống (Related Work): hai hướng nghiên cứu trước và vùng giao của đề tài.
   figs/gap_venn.png
   python road_geometry/presentation/make_gap_fig.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

HERE = Path(__file__).resolve().parent
INK, MID, PASTEL, CORAL, RED, MUTE = "#17405E", "#2F6F97", "#9CCBE8", "#F2A48F", "#C8553D", "#4F6B7E"
GREEN = "#2E8B57"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15, "text.color": INK})

f, a = plt.subplots(figsize=(11, 7), dpi=170)
a.set_xlim(0, 11); a.set_ylim(0, 7); a.set_aspect("equal"); a.axis("off")

R, cy, L, Rx = 3.0, 3.45, 3.4, 7.6
a.add_patch(mpatches.Circle((L, cy), R, fc=PASTEL, ec=MID, lw=2, alpha=.55))
a.add_patch(mpatches.Circle((Rx, cy), R, fc=CORAL, ec=RED, lw=2, alpha=.45))
a.text(L - .3, cy + R + .2, "Ép mặt đường phẳng", ha="center", fontsize=18, fontweight="bold", color=MID)
a.text(Rx + .3, cy + R + .2, "Giám sát độ sâu dày", ha="center", fontsize=18, fontweight="bold", color=RED)


def bullet(x, y, ok, lines):
    a.text(x, y, "✓" if ok else "✗", ha="left", va="center", fontsize=16, fontweight="bold",
           color=GREEN if ok else RED, fontfamily="Segoe UI Symbol")
    for k, s in enumerate(lines):
        a.text(x + .38, y - k * .42, s, ha="left", va="center", fontsize=15, color=INK)


bullet(0.95, 4.6, True, ["Gaussian nằm phẳng"])
bullet(0.95, 3.85, False, ["Không theo độ dốc"])
bullet(0.95, 3.1, False, ["Không kiểm tra", "độ sâu render"])

bullet(6.75, 4.6, True, ["Độ sâu dày"])
bullet(6.75, 3.85, False, ["Áp toàn ảnh, không", "riêng mặt đường"])

a.text(5.5, cy + .5, "Đề tài", ha="center", va="center", fontsize=19, fontweight="bold", color=INK)
for k, s in enumerate(("Cả hai,", "chỉ cho", "mặt đường")):
    a.text(5.5, cy - .1 - k * .45, s, ha="center", va="center", fontsize=14, color=INK)

a.text(5.5, .05, "Mặt đường gần xe: vùng lidar phủ ít, dễ sai hình học nhất", ha="center", va="bottom",
       fontsize=14, color=MUTE, style="italic")

out = HERE / "figs" / "gap_venn.png"
f.savefig(out, bbox_inches="tight", facecolor="white")
print("->", out)
