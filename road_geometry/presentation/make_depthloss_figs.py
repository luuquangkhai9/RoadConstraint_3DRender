"""Hình cho slide loss độ sâu: figs/dl_before_after.png (cắt từ visuals/04_loss), figs/dl_ray_weights.png (sơ đồ minh hoạ)
   python road_geometry/presentation/make_depthloss_figs.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15, "text.color": "#17405E", "axes.labelcolor": "#17405E",
                     "xtick.color": "#4F6B7E", "ytick.color": "#4F6B7E", "axes.edgecolor": "#9CCBE8"})

# 1. trước / sau: cắt từ hình chẩn đoán frame eval 20, camera trước
src = np.asarray(Image.open(HERE.parents[1] / "server_results/paper_084/visuals/04_loss/front_camera_loss_frame020.png").convert("RGB"))
ED = {"base": (48, 330, 472, 566), "e2": (48, 621, 472, 860)}
ER = {"base": (558, 345, 953, 558), "e2": (558, 636, 953, 851)}
f, ax = plt.subplots(2, 2, figsize=(12, 6.6), dpi=170, gridspec_kw={"wspace": .04, "hspace": .22})
for r, (k, name, err) in enumerate([("base", "SplatAD gốc", "0,216"), ("e2", "Có loss độ sâu (E2)", "0,014")]):
    x0, y0, x1, y1 = ED[k]; ax[r, 0].imshow(src[y0:y1, x0:x1])
    x0, y0, x1, y1 = ER[k]; ax[r, 1].imshow(src[y0:y1, x0:x1], aspect="auto")
    ax[r, 0].set_title(f"{name}: độ sâu render ED", fontsize=15, loc="left")
    ax[r, 1].set_title(f"|log ED − log D*| trên pixel đường, trung bình {err}", fontsize=15, loc="left")
    for a in ax[r]:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
f.text(.5, .015, "Camera trước, frame eval 20. Màu sáng ở hình phải = sai nhiều (thang 0 đến 1)", ha="center", fontsize=13, color="#4F6B7E")
f.savefig(HERE / "figs/dl_before_after.png", bbox_inches="tight", pad_inches=.08); plt.close(f)

# 2. sơ đồ trọng số dọc tia: vì sao ED bị kéo xa và loss sửa thế nào (số minh hoạ)
f, ax = plt.subplots(1, 2, figsize=(12, 4.2), dpi=170, sharey=True, gridspec_kw={"wspace": .08})
cases = [("Vấn đề: mặt đường bị rò", [(5, .80, "#5FA8D3"), (60, .20, "#F2A48F")]),
         ("Mục tiêu của loss độ sâu", [(5, .995, "#5FA8D3"), (60, .005, "#F2A48F")])]
for a, (t, ws) in zip(ax, cases):
    ed = sum(z * w for z, w, _ in ws) / sum(w for _, w, _ in ws)
    for z, w, c in ws:
        a.bar(z, w, width=3.2, color=c)
        pct = f"{w * 100:.1f}".rstrip("0").rstrip(".").replace(".", ",") + "%"
        if z < 20:
            a.text(z + 2.2, w - .07, pct, ha="left", fontsize=14, fontweight="bold")
        else:
            a.text(z, w + .03, pct, ha="center", fontsize=14, fontweight="bold")
    a.axvline(5, color="#17405E", lw=2, ls="--"); a.text(7.2, 1.02, "D* = 5 m", fontsize=14, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1), zorder=5)
    a.axvline(ed, color="#C8553D", lw=2.5)
    a.text(ed + 1.2, .62, f"ED = {ed:.1f} m".replace(".", ","), color="#C8553D", fontsize=14, fontweight="bold")
    a.set_title(t, loc="left", fontsize=16, fontweight="bold"); a.set_xlim(0, 66); a.set_ylim(0, 1.08)
    a.set_xlabel("độ sâu dọc tia (m)"); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("trọng số wᵢ")
ax[0].text(60, .32, "Gaussian\nsau mặt đường", ha="center", fontsize=12, color="#4F6B7E")
ax[0].text(7.0, .22, "Gaussian\nmặt\nđường", ha="left", fontsize=12, color="#4F6B7E")
f.text(.5, -.12, "Số minh hoạ. ED = Σ wᵢ zᵢ / Σ wᵢ: chỉ 20% trọng số ở xa cũng kéo ED từ 5 m lên 16 m", ha="center", fontsize=13, color="#4F6B7E")
f.savefig(HERE / "figs/dl_ray_weights.png", bbox_inches="tight", pad_inches=.08); plt.close(f)

# 3. đầu vào của loss (phần phương pháp, không phải kết quả): pixel được tính loss và D* đích
f, ax = plt.subplots(1, 2, figsize=(12, 3.7), dpi=170, gridspec_kw={"wspace": .06})
for a, (x0, y0, x1, y1), t in zip(ax, [(48, 34, 472, 272), (593, 34, 1017, 272)],
                                   ["Pixel tính loss: mặt nạ đường, 0,5 < D* ≤ 40 m", "D* đích: tia camera cắt bản đồ độ cao"]):
    a.imshow(src[y0:y1, x0:x1]); a.set_title(t, fontsize=15, loc="left"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
f.savefig(HERE / "figs/dl_inputs.png", bbox_inches="tight", pad_inches=.08); plt.close(f)
print("ok")
