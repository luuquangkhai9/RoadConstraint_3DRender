"""Hình cho slide tổng hợp phương pháp (không chứa kết quả thực nghiệm):
   figs/pipeline_overview.png - từ dữ liệu train tới 3 thành phần gắn vào SplatAD
   figs/pipeline_timeline.png - lịch bật các thành phần trong 30.000 bước train
   python road_geometry/presentation/make_pipeline_figs.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
INK, MID, BLUE, PASTEL, CORAL, RED, MUTE, PALE = "#17405E", "#2F6F97", "#5FA8D3", "#9CCBE8", "#F2A48F", "#C8553D", "#4F6B7E", "#CFE6F5"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 14, "text.color": INK})


def box(ax, x, y, w, h, title, sub="", fc="white", ec=PASTEL, tc=INK, lw=1.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=lw, zorder=3))
    if sub:
        ax.text(x + w / 2, y + h * .64, title, ha="center", va="center", fontsize=14.5, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * .3, sub, ha="center", va="center", fontsize=11.5, color=MUTE if tc == INK else tc, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=14.5, fontweight="bold", color=tc, zorder=4)


def arrow(ax, p, q, c=MID, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, color=c, lw=1.6, zorder=2,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


# ---------- 1. sơ đồ tổng hợp ----------
f, ax = plt.subplots(figsize=(15, 6.6), dpi=170)
ax.set_xlim(0, 16.2); ax.set_ylim(0, 7.6); ax.axis("off")

# nền ba giai đoạn
for x0, x1, lab in ((0.1, 2.9, "Dữ liệu train"), (3.2, 10.75, "Chuẩn bị: làm một lần, trước khi train"),
                    (11.05, 16.1, "Gắn vào SplatAD khi train")):
    ax.add_patch(FancyBboxPatch((x0, .15), x1 - x0, 6.75, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="#F4F9FC", ec="none", zorder=0))
    ax.text((x0 + x1) / 2, 7.2, lab, ha="center", va="center", fontsize=15, fontweight="bold", color=MID)

W1, H = 2.5, 1.25
# đầu vào
box(ax, .25, 5.1, W1, H, "Ảnh camera", "240 ảnh, 6 camera")
box(ax, .25, 1.0, W1, H, "Lidar", "40 lượt quét")
# chuẩn bị bước 1
box(ax, 3.45, 5.1, 2.75, H, "Mặt nạ đường", "SegFormer, tin cậy ≥ 0,7")
box(ax, 3.45, 1.0, 2.75, H, "Bản đồ độ cao h", "lưới 0,5 m, mức thấp 10%")
arrow(ax, (.25 + W1, 5.1 + H / 2), (3.45, 5.1 + H / 2))
arrow(ax, (.25 + W1, 1.0 + H / 2), (3.45, 1.0 + H / 2))
# chuẩn bị bước 2: ba sản phẩm
X2, W2 = 7.25, 3.3
P = {"dstar": 5.45, "road": 3.25, "init": 1.0}
box(ax, X2, P["dstar"], W2, H, "D* cho pixel đường", "tia camera cắt bản đồ")
box(ax, X2, P["road"], W2, H, "Ô đường + pháp tuyến", "bỏ phiếu từ ảnh; độ dốc của h")
box(ax, X2, P["init"], W2, H, "Lọc điểm khởi tạo", "bỏ điểm thấp hơn h quá 0,5 m")
mask_r, hm_r = (6.2, 5.1 + H / 2), (6.2, 1.0 + H / 2)
arrow(ax, mask_r, (X2, P["dstar"] + H * .62))
arrow(ax, mask_r, (X2, P["road"] + H * .7))
arrow(ax, hm_r, (X2, P["dstar"] + H * .3))
arrow(ax, hm_r, (X2, P["road"] + H * .3))
arrow(ax, hm_r, (X2, P["init"] + H / 2))
# ba thành phần trong lúc train
X3, W3 = 11.35, 4.5
comps = [("dstar", "Loss độ sâu", "kéo độ sâu render về D*", BLUE),
         ("road", "Loss dẹt + loss pháp tuyến", "giữ Gaussian đường mỏng, đúng hướng", BLUE),
         ("init", "Khởi tạo sạch", "không có Gaussian ngầm dưới đất", PASTEL)]
for k, t, s, c in comps:
    box(ax, X3, P[k], W3, H, t, s, fc="#EAF4FB", ec=c, lw=2.2)
    arrow(ax, (X2 + W2, P[k] + H / 2), (X3, P[k] + H / 2), c=INK)
ax.text(X3 + W3 / 2, .5, "Mô hình và cách render của SplatAD giữ nguyên", ha="center", fontsize=12.5, color=MUTE, style="italic")
f.savefig(HERE / "figs/pipeline_overview.png", bbox_inches="tight", pad_inches=.05); plt.close(f)

# ---------- 2. lịch train ----------
# trục x không tuyến tính: 0–2.000 bước chiếm 55% bề rộng, 2.000–30.000 chiếm phần còn lại
def X(t):
    return t / 2000 * 5.5 if t <= 2000 else 5.5 + (t - 2000) / 28000 * 4.5


f, ax = plt.subplots(figsize=(13, 4.4), dpi=170)
ax.set_xlim(-.6, 10.4); ax.set_ylim(-1.75, 2.35); ax.axis("off")
# đường λ(t), cao 1 đơn vị = 0,1
ts = [0, 1000, 2000, 30000]
lam = [0, 0, 1, 1]
ax.plot([X(t) for t in ts], lam, color=RED, lw=3, zorder=3)
ax.fill_between([X(t) for t in ts], lam, color=CORAL, alpha=.18, zorder=1)
ax.plot([0, 10], [0, 0], color=INK, lw=1.8, zorder=2)
ax.plot([0, 0], [0, 1.25], color=INK, lw=1.5)
ax.text(-.12, 1, "0,1", ha="right", va="center", fontsize=13); ax.text(-.12, 0, "0", ha="right", va="center", fontsize=13)
ax.text(-.12, 1.45, "λ(t)", ha="right", va="center", fontsize=14, fontweight="bold", color=RED)
ax.plot([-.05, 0], [1, 1], color=INK, lw=1.5)
# dấu ngắt trục
for dx in (-.07, .07):
    ax.plot([X(5000) + dx - .06, X(5000) + dx + .06], [-.1, .1], color=INK, lw=1.5, zorder=4)
ax.add_patch(plt.Rectangle((X(5000) - .05, -.12), .1, .24, fc="white", ec="none", zorder=3))
for t, lab in ((0, "0"), (1000, "1.000"), (2000, "2.000"), (30000, "30.000 bước")):
    ax.plot([X(t)] * 2, [-.07, .07], color=INK, lw=1.5)
    ax.text(X(t), -.3, lab, ha="center", va="top", fontsize=13)
for t in (1000, 2000):
    ax.plot([X(t)] * 2, [0, 2.0], color=PASTEL, lw=1.2, ls="--", zorder=0)
# chú thích giai đoạn
ax.text(X(500), 1.75, "Chỉ loss gốc\ncủa SplatAD", ha="center", va="center", fontsize=13)
ax.text(X(1500), 1.75, "λ tăng dần\n0 → 0,1", ha="center", va="center", fontsize=13)
ax.text(X(16000), 1.75, "λ = 0,1 cho loss độ sâu, loss dẹt, loss pháp tuyến", ha="center", va="center", fontsize=13, fontweight="bold")
ax.text(X(16000), .55, "chọn lại lớp Gaussian mặt đường ở mỗi bước", ha="center", va="center", fontsize=12, color=MUTE, style="italic")
# bước 0
ax.plot(0, 0, "o", ms=11, color=BLUE, mec=INK, zorder=5)
ax.text(0, -1.0, "●  Bước 0: Gaussian khởi tạo từ tập điểm đã lọc điểm dưới đất", fontsize=13, color=INK, va="center")
ax.text(0, -1.5, "Loss gốc của SplatAD (ảnh, lidar, ...) bật suốt quá trình train", fontsize=13, color=MUTE, va="center")
f.savefig(HERE / "figs/pipeline_timeline.png", bbox_inches="tight", pad_inches=.05); plt.close(f)
print("ok")
