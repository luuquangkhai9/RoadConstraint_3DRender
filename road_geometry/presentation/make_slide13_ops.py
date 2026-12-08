"""Slide 13 (làm mượt Gauss): minh hoạ lưới ô, ô mục tiêu j ở giữa, các ô xung quanh góp vào j
theo trọng số Gauss (σ = 0,5 m = 1 ô). Màu ô = trọng số, mũi tên dày = góp nhiều, ô trống không góp.
   python road_geometry/presentation/make_slide13_ops.py -> canva_results/p13_ops.json"""
import json, math
from pathlib import Path

PID = "PBj9xqmfmdt1Zsb3"
T, L, W, H = 505, 90, 1000, 360
NC, NR, C, X0, Y0 = 9, 5, 64, 10, 20
TC, TR = 4, 2
EMPTY = {(2, 1), (6, 3), (7, 0)}
SHADES = ["#245095", "#4f78b8", "#8fb3e3", "#c3d4ea", "#eef3fa"]   # trọng số giảm dần
NAVY, RED = "#0f3460", "#c8553d"
ARROW = "#e07b39"
rect = lambda x, y, w, h: f"M{x:.1f} {y:.1f}L{x+w:.1f} {y:.1f}L{x+w:.1f} {y+h:.1f}L{x:.1f} {y+h:.1f}Z"
poly = lambda p: "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in p) + "Z"
ops = []
def shape(path, color):
    ops.append(dict(type="insert_shape", page_id=PID, top=T, left=L, width=W, height=H, path=path,
                    view_box_width=W, view_box_height=H, color=color))
def bucket(w): return 0 if w > .9 else 1 if w > .5 else 2 if w > .3 else 3 if w > .1 else 4
paths = [""] * 5; grey = ""; arrows = []
for c in range(NC):
    for r in range(NR):
        x, y = X0 + c * C, Y0 + r * C
        if (c, r) in EMPTY:
            grey += rect(x, y, C, C); continue
        d2 = (c - TC) ** 2 + (r - TR) ** 2
        w = math.exp(-d2 / 2)
        paths[bucket(w)] += rect(x, y, C, C)
        if 0 < d2 <= 5: arrows.append((c, r, w))
for i, p in enumerate(paths):
    if p: shape(p, SHADES[i])
shape(grey, "#d9dde3")
# dấu x trên ô trống
xs = ""
for c, r in EMPTY:
    cx, cy, s, t = X0 + c * C + C / 2, Y0 + r * C + C / 2, 12, 1.6
    for a in (45, -45):
        u, v = math.cos(math.radians(a)), math.sin(math.radians(a))
        xs += poly([(cx - s*u - t*v, cy - s*v + t*u), (cx + s*u - t*v, cy + s*v + t*u),
                    (cx + s*u + t*v, cy + s*v - t*u), (cx - s*u + t*v, cy - s*v - t*u)])
shape(xs, "#9aa3ae")
# đường lưới
lw = 1.5
shape("".join(rect(X0 + i * C - lw/2, Y0, lw, NR * C) for i in range(NC + 1))
      + "".join(rect(X0, Y0 + j * C - lw/2, NC * C, lw) for j in range(NR + 1)), "#ffffff")
# mũi tên từ ô lân cận về ô mục tiêu
tx, ty = X0 + TC * C + C / 2, Y0 + TR * C + C / 2
arr = ""
for c, r, w in arrows:
    sx, sy = X0 + c * C + C / 2, Y0 + r * C + C / 2
    dx, dy = tx - sx, ty - sy; n = math.hypot(dx, dy); ux, uy = dx / n, dy / n
    ex, ey = tx - ux * 26, ty - uy * 26            # dừng ở mép ô mục tiêu
    bx, by = sx + ux * 8, sy + uy * 8
    hw, hl = 1 + 3.5 * w, 9 + 5 * w
    px, py = -uy, ux
    hx, hy = ex - ux * hl, ey - uy * hl
    arr += poly([(bx + px*hw/2, by + py*hw/2), (hx + px*hw/2, hy + py*hw/2), (hx + px*(hw/2+4), hy + py*(hw/2+4)),
                 (ex, ey), (hx - px*(hw/2+4), hy - py*(hw/2+4)), (hx - px*hw/2, hy - py*hw/2), (bx - px*hw/2, by - py*hw/2)])
shape(arr, ARROW)
# viền đỏ ô mục tiêu
x, y, b = X0 + TC * C, Y0 + TR * C, 4
shape(rect(x-b, y-b, C+2*b, b) + rect(x-b, y+C, C+2*b, b) + rect(x-b, y, b, C) + rect(x+C, y, b, C), RED)
# chú giải
LX = 640
shape("".join(rect(LX + i * 34, 40, 34, 26) for i in range(1)), SHADES[0])
for i in range(1, 5): shape(rect(LX + i * 34, 40, 34, 26), SHADES[i])
shape(rect(LX, 150, 30, 30) , "#d9dde3")
shape(rect(LX - 2, 255, 34, 4) + rect(LX - 2, 285, 34, 4) + rect(LX - 2, 255, 4, 34) + rect(LX + 28, 255, 4, 34), RED)
json.dump(ops, open(Path(__file__).resolve().parent / "canva_results" / "p13_ops.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(ops), json.dumps(ops, ensure_ascii=False))
