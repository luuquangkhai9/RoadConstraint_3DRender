# Vẽ hình cho slide (bảng màu xanh biển pastel) -> slides/figs/
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch, Polygon
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]   # gốc repo (bản lưu trữ: road_geometry/archive/slides_v0)
R = ROOT / "server_results/paper_084"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)
BG, PB, PL, HD, INK, CORAL = "#F4FAFC", "#A8D8EA", "#CBE9F3", "#1F6F8B", "#12343B", "#E8835F"
C = {"base": CORAL, "e2": "#3AA3D6", "e3": "#0F6A96"}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 20, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#9FBAC2", "figure.facecolor": BG,
                     "axes.facecolor": BG, "savefig.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False})


def canvas(w, h):
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=150 if fig.get_figwidth() < 16 else 120); plt.close(fig); print(name)


def box(ax, x, y, w, h, t, fc=PL, ec=HD, fs=21, color=INK, weight="normal", lw=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=16", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=color, weight=weight, linespacing=1.35)


def arrow(ax, a, b, color=HD, lw=3, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=24, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))


# ---------- ảnh ghép ----------
def tile(name, rowcol, crop=(0, 40, 960, 540)):
    im = Image.open(R / "visuals/06_compare" / name).convert("RGB")
    r, c = rowcol
    x0, y0, x1, y1 = crop
    return im.crop((c * 960 + x0, r * 540 + y0, c * 960 + x1, r * 540 + y1))


def panels(ims, labels, cols, name, tw=760, colors=None):
    h = int(tw * ims[0].height / ims[0].width)
    rows = int(np.ceil(len(ims) / cols)); lab, g = 50, 18
    W = cols * tw + (cols - 1) * g; H = rows * (h + lab) + (rows - 1) * g
    fig, ax = canvas(W, H)
    for i, (im, t) in enumerate(zip(ims, labels)):
        r, c = divmod(i, cols); x, y = c * (tw + g), r * (h + lab + g)
        ax.text(x + 4, y + lab / 2, t, va="center", fontsize=23, weight="bold", color=(colors or [HD] * 9)[i])
        ax.imshow(np.asarray(im.resize((tw * 2, h * 2))), extent=(x, x + tw, y + h + lab, y + lab), aspect="auto", zorder=1)
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    save(fig, name)


F = "front_camera_compare_frame020.png"
road = (0, 180, 960, 540)
panels([tile(F, (0, 1)), tile(F, (1, 1))], ["Ảnh render (SplatAD gốc): nhìn đúng", "Độ sâu: mặt đường bị “thủng”"], 2,
       "01_motivation.png", colors=[HD, "#B4532F"])
panels([tile(F, (1, 0), road), tile(F, (1, 1), road), tile(F, (1, 2), road), tile(F, (1, 3), road)],
       ["Độ sâu D* từ lidar", "SplatAD gốc", "E2", "E3"], 2, "07_depth_compare.png", colors=[HD, "#B4532F", HD, HD])
panels([tile(F, (2, 1)), tile(F, (2, 2)), tile(F, (2, 3))], ["SplatAD gốc", "E2", "E3"], 3, "09b_lane_shift.png", tw=520)
diag = lambda m: Image.open(R / f"diag/{m}/front_camera/stills/ground_diag_020.png").convert("RGB").crop((960, 70, 1920, 540))
panels([diag("e3_nd"), diag("e3")], ["Bỏ loss độ sâu (e3_nd)", "Đủ thành phần (E3)"], 2, "10_ablation.png", colors=["#B4532F", HD])
Image.open(R / "01_segment_map/front_camera_40.jpg").convert("RGB").crop((1920, 40, 2880, 540)).save(OUT / "00_road_mask.jpg", quality=93)

# ---------- 02 tia lọt qua mặt đường ----------
fig, ax = canvas(1280, 640)
ax.add_patch(Polygon([(0, 360), (1280, 360), (1280, 640), (0, 640)], fc="#E4F3F9", ec="none"))
ax.plot([0, 1280], [360, 360], color=HD, lw=4)
ax.text(1265, 318, "mặt đường thật", ha="right", fontsize=21, color=HD, weight="bold")
rng = np.random.default_rng(3)
for x in np.linspace(200, 1230, 16):
    ax.add_patch(Ellipse((x, 360 + rng.normal(0, 9)), 74, 24, angle=rng.uniform(-70, 70), fc=PB, ec=HD, lw=1.2, alpha=.55))
cam = np.array([90, 90.]); deep = np.array([900, 505.])
d = (deep - cam) / np.linalg.norm(deep - cam); hit = cam + d * (360 - cam[1]) / d[1]
ax.plot([cam[0], hit[0]], [cam[1], hit[1]], color=INK, lw=3)
arrow(ax, hit, deep, CORAL, 3.5, "--")
for p in (deep, deep + [70, -45], deep + [-120, -20]):
    ax.add_patch(Ellipse(p, 95, 60, angle=20, fc=CORAL, ec="#B4532F", alpha=.75))
ax.add_patch(Ellipse(hit, 22, 22, fc=HD, ec="white", lw=2, zorder=5))
ax.add_patch(FancyBboxPatch((42, 55), 70, 52, boxstyle="round,pad=0,rounding_size=8", fc=HD, ec="none"))
ax.add_patch(Polygon([(112, 70), (135, 56), (135, 106), (112, 92)], fc=HD))
ax.text(150, 62, "camera", fontsize=21, weight="bold", color=HD)
ax.text(hit[0] + 15, 310, "độ sâu đúng D*", fontsize=20, color=HD, weight="bold")
ax.text(40, 420, "Gaussian mặt đường mờ\n(độ đục trung vị 0,22)", fontsize=20, color=INK, va="top", linespacing=1.4)
ax.text(1262, 620, "Gaussian chìm dưới đất: màu đúng, vị trí sai", fontsize=20, color="#B4532F", weight="bold", ha="right", va="bottom", linespacing=1.35)
save(fig, "02_leak.png")

# ---------- 03 pipeline SplatAD ----------
fig, ax = canvas(1600, 560)
box(ax, 30, 70, 270, 120, "Ảnh 6 camera"); box(ax, 30, 350, 270, 120, "Điểm lidar")
box(ax, 400, 200, 330, 140, "Gaussian 3D\n(tĩnh + vật thể động)", fc=PB, weight="bold")
box(ax, 830, 70, 310, 120, "Render camera"); box(ax, 830, 350, 310, 120, "Render lidar")
box(ax, 1240, 70, 330, 120, "Loss màu\n(không có độ sâu)", fc="#FBE3DA", ec=CORAL, color="#9A4323", weight="bold")
box(ax, 1240, 350, 330, 120, "Loss độ sâu lidar\n(theo tia lidar)")
for a, b in (((300, 130), (400, 245)), ((300, 410), (400, 295)), ((730, 245), (830, 130)), ((730, 295), (830, 410)),
             ((1140, 130), (1240, 130)), ((1140, 410), (1240, 410))): arrow(ax, a, b)
ax.text(1405, 225, "↑ khoảng trống em xử lý", ha="center", va="center", fontsize=21, color="#9A4323", weight="bold")
save(fig, "03_pipeline.png")

# ---------- 04 phương pháp ----------
fig, ax = canvas(1700, 600)
box(ax, 20, 70, 300, 110, "Ảnh camera"); box(ax, 20, 400, 300, 110, "Lidar (frame train)")
box(ax, 400, 70, 300, 110, "Mặt nạ đường\n(SegFormer)"); box(ax, 400, 400, 300, 110, "Bản đồ độ cao\n(ô 0,5 m)")
box(ax, 780, 225, 250, 130, "Độ sâu đích D*\ntrên tia camera", fc=PB, weight="bold")
ax.add_patch(FancyBboxPatch((1110, 40), 560, 225, boxstyle="round,pad=0,rounding_size=20", fc="#FFFFFF", ec=HD, lw=3))
ax.text(1140, 80, "E2 – phần chính", fontsize=25, weight="bold", color=HD, va="center")
ax.text(1140, 128, "• Loss độ sâu log với D*\n• Bỏ điểm khởi tạo dưới đất\n• Không phạt độ đục lớp sát đất", fontsize=21, va="top", linespacing=1.45)
ax.add_patch(FancyBboxPatch((1110, 320), 560, 225, boxstyle="round,pad=0,rounding_size=20", fc="#FFFFFF", ec=PB, lw=3))
ax.text(1140, 360, "E3 = E2 + ràng buộc bề mặt", fontsize=25, weight="bold", color=HD, va="center")
ax.text(1140, 408, "• Dẹt – pháp tuyến – neo độ cao\n• Điểm giả ở ô đường\n  chưa có lidar", fontsize=21, va="top", linespacing=1.45)
for a, b in (((320, 125), (400, 125)), ((320, 455), (400, 455)), ((700, 125), (800, 220)), ((700, 455), (800, 360)),
             ((1030, 270), (1110, 180)), ((1390, 265), (1390, 320)), ((700, 490), (1110, 490))): arrow(ax, a, b)
save(fig, "04_method.png")

# ---------- 05 E2 ----------
fig, ax = canvas(1100, 640)
xs = np.linspace(0, 1100, 23); hs = 440 + 12 * np.sin(xs / 170) + 6 * np.cos(xs / 60)
for a, b, h in zip(xs[:-1], xs[1:], hs): ax.add_patch(plt.Rectangle((a + 1, h), b - a - 2, 640 - h, fc=PL, ec="none")); ax.plot([a + 1, b - 1], [h, h], color=HD, lw=4)
ax.add_patch(FancyBboxPatch((42, 95), 70, 52, boxstyle="round,pad=0,rounding_size=8", fc=HD, ec="none"))
ax.add_patch(Polygon([(112, 110), (135, 96), (135, 146), (112, 132)], fc=HD))
h0 = np.array([590., 440.]); cam = np.array([135., 121.])
k = np.argmin(abs(xs - h0[0])); h0[1] = hs[k]
ax.plot([cam[0], h0[0]], [cam[1], h0[1]], color=INK, lw=3)
ed = cam + (h0 - cam) * 1.22
ax.plot([h0[0], ed[0]], [h0[1], ed[1]], color=CORAL, lw=3, ls="--")
ax.add_patch(Ellipse(ed, 26, 26, fc=CORAL, ec="white", lw=2, zorder=6)); ax.add_patch(Ellipse(h0, 26, 26, fc=HD, ec="white", lw=2, zorder=6))
ax.text(h0[0] + 25, h0[1] - 30, "D*: tia cắt bản đồ độ cao", fontsize=21, weight="bold", color=HD)
ax.text(ed[0] + 28, ed[1] + 10, "ED: độ sâu render", fontsize=21, weight="bold", color="#9A4323", va="center")
ax.text(150, 88, "camera", fontsize=21, weight="bold", color=HD)
ax.text(25, 605, "Bản đồ độ cao từ lidar train, ô 0,5 m", fontsize=20, color=INK)
ax.text(1085, 50, r"L = 0,1 · mean | log ED − log D* |", fontsize=26, weight="bold", color=HD, ha="right")
save(fig, "05_e2.png")

# ---------- 06 E3 ----------
fig, ax = canvas(1500, 520)
rng = np.random.default_rng(1)
for i, (t, sub) in enumerate((("Dẹt", "cạnh ngắn nhất ≤ 3 mm"), ("Pháp tuyến", "hướng theo mặt đường"), ("Neo độ cao", "kéo về bản đồ, Huber 3 cm"))):
    x = i * 500; box(ax, x + 12, 12, 476, 496, "", fc="#FFFFFF", ec=PB, lw=3)
    ax.text(x + 250, 62, t, ha="center", va="center", fontsize=28, weight="bold", color=HD)
    ax.text(x + 250, 465, sub, ha="center", va="center", fontsize=22)
    for y in (200, 370): ax.plot([x + 60, x + 440], [y, y], color="#9FBAC2", lw=2)
    for j, xx in enumerate(np.linspace(x + 110, x + 390, 4)):
        if i == 0: b = dict(w=80, h=64, a=0, y=200); e = dict(w=80, h=12, a=0, y=370)
        elif i == 1: b = dict(w=84, h=14, a=[60, -50, 70, -35][j], y=200); e = dict(w=84, h=14, a=0, y=370)
        else: b = dict(w=84, h=14, a=0, y=200 + [-34, 28, -18, 40][j]); e = dict(w=84, h=14, a=0, y=370)
        ax.add_patch(Ellipse((xx, b["y"]), b["w"], b["h"], angle=b["a"], fc=CORAL, ec="#B4532F", alpha=.8))
        ax.add_patch(Ellipse((xx, e["y"]), e["w"], e["h"], angle=e["a"], fc="#4FA3C7", ec=HD, alpha=.95))
    arrow(ax, (x + 250, 262), (x + 250, 322))
save(fig, "06_e3.png")

# ---------- 08 cột độ sâu ----------
D = {"base": [45.0, 76.9, 65.8], "e2": [.2, .2, 1.1], "e3": [.3, .1, .3]}
N = {"base": "SplatAD gốc", "e2": "E2", "e3": "E3"}
vi = lambda v, n=1: f"{v:.{n}f}".replace(".", ",")
fig, ax = plt.subplots(figsize=(9, 6.2)); w = .26
for i, m in enumerate(D):
    xx = np.arange(3) + (i - 1) * (w + .02)
    ax.bar(xx, D[m], w, color=C[m], label=N[m])
    for a, v in zip(xx, D[m]): ax.text(a, v + 1.2, vi(v), ha="center", fontsize=19, weight="bold" if m == "base" else "normal")
ax.set_xticks(range(3), ["Camera trước", "Camera trái", "Camera phải"]); ax.set_ylim(0, 90); ax.set_yticks([0, 25, 50, 75])
ax.set_ylabel("Pixel đường sai > 15% (%)"); ax.grid(axis="y", color="#D7E7ED", lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.13), fontsize=20, columnspacing=1.2, handlelength=1)
fig.tight_layout(); save(fig, "08_depth_bar.png")

# ---------- 09 dịch làn ----------
L = {"base": [59.0, 60.7, 63.4, 65.4], "e2": [1.3, 2.5, 3.9, 6.5], "e3": [1.2, 2.0, 2.8, 4.4]}
fig, ax = plt.subplots(figsize=(9, 6.2))
for m, v in L.items():
    ax.plot(range(4), v, color=C[m], lw=3, marker="o", ms=10, mec=BG, mew=2)
    dy = {"base": 0, "e2": 2.8, "e3": -2.6}[m]
    ax.text(3.1, v[-1] + dy, f"{N[m]}: {vi(v[-1])}%", va="center", fontsize=20, weight="bold")
ax.set_xlim(-.1, 4.35); ax.set_ylim(0, 80); ax.set_xticks(range(4), ["0", "1", "2", "3"]); ax.set_yticks([0, 25, 50, 75])
ax.set_xlabel("Camera dịch ngang (m)"); ax.set_ylabel("Pixel đường sai > 15% (%)")
ax.grid(axis="y", color="#D7E7ED", lw=1); ax.tick_params(length=0); fig.tight_layout(); save(fig, "09_lane_bar.png")
