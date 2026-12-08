"""Slide 14 (loss độ sâu): 2 minh hoạ bằng hình khối Canva.
  1. Cạnh công thức ED: tia camera cắt mặt đường thưa, Gaussian phía sau kéo ED ra xa hơn D*.
  2. Cạnh công thức L1: dọc các pixel đường, D*(p) và ED(p), đoạn đỏ là |ED - D*| được cộng lại.
   python road_geometry/presentation/make_slide14_ops.py -> canva_results/p14_ops.json"""
import json, math
from pathlib import Path
PID = "PBBQl0JDBVXh3m2q"
NAVY, BLUE, LBLUE, GREY, RED, ORANGE = "#0f3460", "#245095", "#8fb3e3", "#c3cad6", "#c8553d", "#e07b39"
rect = lambda x, y, w, h: f"M{x:.1f} {y:.1f}L{x+w:.1f} {y:.1f}L{x+w:.1f} {y+h:.1f}L{x:.1f} {y+h:.1f}Z"
poly = lambda p: "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in p) + "Z"
def ell(cx, cy, rx, ry): return f"M{cx-rx:.1f} {cy:.1f}A{rx} {ry} 0 1 0 {cx+rx:.1f} {cy:.1f}A{rx} {ry} 0 1 0 {cx-rx:.1f} {cy:.1f}Z"
def seg(x1, y1, x2, y2, w):
    dx, dy = x2 - x1, y2 - y1; n = math.hypot(dx, dy); nx, ny = -dy / n * w / 2, dx / n * w / 2
    return poly([(x1+nx, y1+ny), (x2+nx, y2+ny), (x2-nx, y2-ny), (x1-nx, y1-ny)])
ops = []
def shape(path, color, box):
    T, L, W, H = box
    ops.append(dict(type="insert_shape", page_id=PID, top=T, left=L, width=W, height=H, path=path,
                    view_box_width=W, view_box_height=H, color=color))
# ---- hình 1
B1 = (245, 860, 470, 300)
shape(rect(0, 190, 470, 100), GREY, B1)
shape(rect(0, 188, 470, 4), NAVY, B1)
shape(ell(215, 188, 30, 7) + ell(385, 188, 30, 7), BLUE, B1)            # lớp mặt đường (thưa)
shape(ell(300, 188, 22, 5), LBLUE, B1)                                  # Gaussian mặt đường mờ ở chỗ tia đi qua
P = lambda t: (60 + 240 * t, 42 + 148 * t)
shape(ell(*P(1.2), 17, 11) + ell(*P(1.42), 17, 11), ORANGE, B1)         # Gaussian nằm sau mặt đường
shape(seg(*P(0.0), *P(1.5), 2.4), NAVY, B1)
shape(rect(18, 28, 34, 24) + poly([(52, 34), (64, 28), (64, 52), (52, 46)]), NAVY, B1)   # camera
shape(ell(*P(1.0), 6, 6), BLUE, B1)
shape(ell(*P(1.13), 7, 7), RED, B1)
# ---- hình 2
B2 = (630, 860, 990, 250)
shape(rect(30, 222, 760, 3), "#6b7280", B2)
off = [18, 26, 8, 30, 12, 22, 5, 28, 15, 20, 10, 24]
xs = [55 + k * 66 for k in range(12)]
ds = [40 + 120 * k / 11 + 8 * math.sin(k * 1.3) for k in range(12)]
shape("".join(seg(xs[k], ds[k], xs[k+1], ds[k+1], 3) for k in range(11)), BLUE, B2)
shape("".join(rect(x - 2, d, 4, o) for x, d, o in zip(xs, ds, off)), RED, B2)
shape("".join(ell(x, d, 6, 6) for x, d in zip(xs, ds)), BLUE, B2)
shape("".join(ell(x, d + o, 7, 7) for x, d, o in zip(xs, ds, off)), ORANGE, B2)
shape(ell(828, 40, 7, 7), BLUE, B2)
shape(ell(828, 88, 7, 7), ORANGE, B2)
shape(rect(826, 124, 4, 30), RED, B2)
json.dump(ops, open(Path(__file__).resolve().parent / "canva_results" / "p14_ops.json", "w", encoding="utf-8"), ensure_ascii=False)
print(json.dumps(ops, ensure_ascii=False))
