"""Slide 16 (loss dẹt + loss pháp tuyến): bố cục 2 cột, mỗi cột: tiêu đề, công thức rút gọn, hình vẽ, 2 gạch đầu dòng.
  Hình trái: Gaussian dày bị ép thành lớp mỏng nằm trên mặt đường.
  Hình phải: mặt đường dốc, Gaussian nghiêng sai (n_G lệch n_road) được xoay cho nằm theo mặt đường.
   python road_geometry/presentation/make_slide16_ops.py -> canva_results/p16_ops.json"""
import json, math
from pathlib import Path
PID = "PBZXdFy1gsJJVJTQ"; L = lambda i: f"{PID}-{i}"
NAVY, BLUE, GREY, ORANGE, RED = "#0f3460", "#245095", "#c3cad6", "#e07b39", "#c8553d"
rect = lambda x, y, w, h: f"M{x:.1f} {y:.1f}L{x+w:.1f} {y:.1f}L{x+w:.1f} {y+h:.1f}L{x:.1f} {y+h:.1f}Z"
poly = lambda p: "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in p) + "Z"
def ell(cx, cy, rx, ry, a=0):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    x1, y1, x2, y2 = cx - rx * c, cy - rx * s, cx + rx * c, cy + rx * s
    return f"M{x1:.1f} {y1:.1f}A{rx} {ry} {a:.1f} 1 0 {x2:.1f} {y2:.1f}A{rx} {ry} {a:.1f} 1 0 {x1:.1f} {y1:.1f}Z"
def arrow(x1, y1, x2, y2, w=4, hl=16, hw=12):
    dx, dy = x2 - x1, y2 - y1; n = math.hypot(dx, dy); ux, uy = dx / n, dy / n; px, py = -uy, ux
    bx, by = x2 - ux * hl, y2 - uy * hl
    return poly([(x1 + px*w/2, y1 + py*w/2), (bx + px*w/2, by + py*w/2), (bx + px*hw/2, by + py*hw/2), (x2, y2),
                 (bx - px*hw/2, by - py*hw/2), (bx - px*w/2, by - py*w/2), (x1 - px*w/2, y1 - py*w/2)])
ops, texts = [], []
W, H, TOP = 860, 270, 440
def shape(path, color, left):
    ops.append(dict(type="insert_shape", page_id=PID, top=TOP, left=left, width=W, height=H, path=path,
                    view_box_width=W, view_box_height=H, color=color))
def label(s, vx, vy, left, width, size=20, color=NAVY, bold=False):
    texts.append(dict(text=s, top=TOP + vy, left=left + vx, width=width, size=size, color=color, bold=bold))
# ---- cột trái: loss dẹt
X = 72
shape(rect(0, 222, W, 48), GREY, X); shape(rect(0, 219, W, 4), NAVY, X)
shape(ell(200, 135, 120, 52), ORANGE, X)
shape(arrow(200, 20, 200, 78) + arrow(200, 250, 200, 192), RED, X)
shape(arrow(360, 135, 470, 135, w=6, hl=22, hw=22), NAVY, X)
shape(ell(670, 212, 175, 6), BLUE, X)
label("dày → bị phạt", 250, 30, X, 220, 20, RED, True)
label("s_min ≤ 3 mm: không phạt", 560, 165, X, 300, 20, BLUE, True)
# ---- cột phải: loss pháp tuyến
X = 990
k = 120 / 860; road_a = -math.degrees(math.atan(k))
ry = lambda x: 255 - k * x
shape(poly([(0, ry(0)), (W, ry(W)), (W, H), (0, H)]), GREY, X)
shape(poly([(0, ry(0) - 2), (W, ry(W) - 2), (W, ry(W) + 2), (0, ry(0) + 2)]), NAVY, X)
def normal(cx, cy, a, L=80):
    r = math.radians(a); return cx + math.sin(r) * L, cy - math.cos(r) * L
# Gaussian nghiêng sai
cx, cy, a = 200, ry(200) - 26, road_a + 32
shape(ell(cx, cy, 100, 15, a), ORANGE, X)
shape(arrow(cx, cy, *normal(cx, cy, a)), ORANGE, X)
shape(arrow(cx, cy, *normal(cx, cy, road_a)), NAVY, X)
tx, ty = normal(cx, cy, a, 92); label("n_G", tx - 10, ty - 28, X, 60, 22, ORANGE, True)
tx, ty = normal(cx, cy, road_a, 92); label("n_road", tx - 75, ty - 28, X, 90, 22, NAVY, True)
shape(arrow(380, 130, 480, 118, w=6, hl=22, hw=22), NAVY, X)
# Gaussian đã nằm theo mặt đường
cx, cy = 660, ry(660) - 8
shape(ell(cx, cy, 150, 9, road_a), BLUE, X)
shape(arrow(cx, cy, *normal(cx, cy, road_a)), NAVY, X)
tx, ty = normal(cx, cy, road_a, 92); label("n_G = n_road → loss 0", tx + 10, ty - 10, X, 260, 20, BLUE, True)
json.dump({"ops": ops, "texts": texts}, open(Path(__file__).resolve().parent / "canva_results" / "p16_ops.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(ops), texts)
