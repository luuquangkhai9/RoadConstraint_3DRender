"""Công thức loss tổng cho slide 10 (Tổng quan phương pháp), theo r13. Ảnh PNG nền trong, mỗi cụm một màu
khớp với sơ đồ trên slide: SplatAD gốc (xanh đậm), mục tiêu 1 độ sâu (xanh dương), mục tiêu 2 hình dạng (xanh lá),
lịch λ(t) (đỏ cam). In ra vị trí (tỉ lệ 0..1 theo chiều ngang) của các cụm để đặt nhãn chữ trong Canva.
   f10_total.png    - L = L_SplatAD + λ(t)(L_depth + L_vc + L_flat + L_normal + L_extent)
   f10_splatad.png  - L_SplatAD = 0.8 L1 + 0.2 L_SSIM + 0.1 L_range + 0.1 L_los + L_int + 0.1 L_drop + L_MCMC
Trọng số SplatAD lấy từ config.yml của bản gốc (ssim_lambda 0.2, depth_lambda 0.1, line_of_sight_lambda 0.1,
intensity_lambda 1.0, ray_drop_lambda 0.1, mcmc_opacity_reg_lambda 0.005, mcmc_scale_reg_lambda 0.001).
   python road_geometry/presentation/make_slide10_formula.py"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams["mathtext.fontset"] = "cm"
OUT = Path(__file__).resolve().parent / "figs_method_r13"
OUT.mkdir(exist_ok=True)
NAVY, BLUE, GREEN, RED = "#10074b", "#245095", "#2e8b57", "#c8553d"
L = r"\mathcal{L}"


def sub(s):
    return rf"{L}_{{\mathrm{{{s}}}}}"


PLUS = r"$\:+\:$"
FS = 40
DPI = 200
PAD = 0.06


def compose(pieces, name):
    """pieces: [(tex, color, group|None)]. Đặt nối tiếp trên cùng đường chân chữ, trả về khoảng x của từng nhóm."""
    fig = plt.figure(figsize=(30, 2), dpi=DPI)
    r = fig.canvas.get_renderer()
    x, spans, objs = 0.0, {}, []
    for tex, col, grp in pieces:
        t = fig.text(x / (30 * DPI), 0.4, tex, fontsize=FS, color=col, va="baseline", ha="left")
        bb = t.get_window_extent(renderer=r)
        objs.append(t)
        if grp:
            a, b = spans.get(grp, (bb.x0, bb.x1))
            spans[grp] = (min(a, bb.x0), max(b, bb.x1))
        x = bb.x1
    # vùng bao toàn bộ (pixel của figure) -> cắt đúng như bbox_inches="tight"
    bbs = [o.get_window_extent(renderer=r) for o in objs]
    x0, x1 = min(b.x0 for b in bbs), max(b.x1 for b in bbs)
    fig.savefig(OUT / name, dpi=DPI, transparent=True, bbox_inches="tight", pad_inches=PAD)
    plt.close(fig)
    W = Image.open(OUT / name).size[0]
    pad = PAD * DPI
    rel = {g: ((a - x0 + pad) / W, (b - x0 + pad) / W) for g, (a, b) in spans.items()}
    print(name, Image.open(OUT / name).size, json.dumps({k: [round(v[0], 4), round(v[1], 4)] for k, v in rel.items()}))
    return rel


compose([
    (rf"${L}\:=\:$", NAVY, None),
    (rf"${sub('SplatAD')}$", NAVY, "splatad"),
    (PLUS, NAVY, None),
    (r"$\lambda(t)$", RED, "lambda"),
    (r"$($", NAVY, None),
    (rf"${sub('depth')}+{sub('vc')}$", BLUE, "g1"),
    (PLUS, NAVY, None),
    (rf"${sub('flat')}+{sub('normal')}+{sub('extent')}$", GREEN, "g2"),
    (r"$)$", NAVY, None),
], "f10_total.png")

compose([
    (rf"${sub('SplatAD')}\:=\:$", NAVY, None),
    (rf"$0.8\,{L}_{{1}}+0.2\,{sub('SSIM')}$", NAVY, "img"),
    (PLUS, NAVY, None),
    (rf"$0.1\,{sub('range')}+0.1\,{sub('los')}+{sub('int')}+0.1\,{sub('drop')}$", NAVY, "lidar"),
    (PLUS, NAVY, None),
    (rf"${sub('MCMC')}$", NAVY, "mcmc"),
], "f10_splatad.png")
