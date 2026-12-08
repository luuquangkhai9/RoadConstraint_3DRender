"""Slide 8 (Khoảng trống): 3 thẻ  Hình học  +  Độ sâu  ->  Đề tài.
Sinh thao tác insert_shape (Canva) + danh sách nhãn chữ.

Cách dùng: python make_gap_slide8.py <outdir>
Ra: gap_ops.json, gap_texts.json
"""
import json
import math
import re
import sys

PAGE = "PB9mL0RhgBSKDt8w"
CX = [76, 690, 1304]
CT, CW, CH, HB = 300, 540, 540, 90
PW, PH = 492, 250
PT = CT + 106

NAVY, BLUE, TEXT = "#0f3460", "#245095", "#10074b"
RED, GREEN, GREY = "#c8553d", "#2e8b57", "#6b7280"
ROAD, ROAD_D = "#8c9198", "#5f646b"
G_FILL, PANEL_BG = "#8fb3e3", "#f1f6fc"


def f(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def shift_path(d, dx, dy):
    out = []
    for cmd, args in re.findall(r"([MLAZ])([^MLAZ]*)", d):
        nums = [float(v) for v in args.replace(",", " ").split()]
        if cmd in "ML":
            nums = [nums[0] + dx, nums[1] + dy]
        elif cmd == "A":
            nums[5] += dx
            nums[6] += dy
        out.append(cmd + " ".join(f(v) for v in nums))
    return "".join(out)


class Shape:
    def __init__(self):
        self.d, self.pts = [], []

    def poly(self, pts):
        self.d.append("M" + "L".join(f"{f(x)} {f(y)}" for x, y in pts) + "Z")
        self.pts += pts
        return self

    def ellipse(self, cx, cy, rx, ry, deg=0.0):
        a = math.radians(deg)
        x1, y1 = cx + rx * math.cos(a), cy + rx * math.sin(a)
        x2, y2 = cx - rx * math.cos(a), cy - rx * math.sin(a)
        self.d.append(f"M{f(x1)} {f(y1)}A{f(rx)} {f(ry)} {f(deg)} 1 1 {f(x2)} {f(y2)}"
                      f"A{f(rx)} {f(ry)} {f(deg)} 1 1 {f(x1)} {f(y1)}Z")
        r = max(rx, ry)
        self.pts += [(cx - r, cy - r), (cx + r, cy + r)]
        return self

    def circle(self, cx, cy, r):
        return self.ellipse(cx, cy, r, r)

    def rect(self, x, y, w, h):
        return self.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])

    def seg(self, x1, y1, x2, y2, w):
        L = math.hypot(x2 - x1, y2 - y1)
        nx, ny = -(y2 - y1) / L * w / 2, (x2 - x1) / L * w / 2
        return self.poly([(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)])

    def arrow(self, x1, y1, x2, y2, w=3.0, head=9.0):
        L = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = -uy, ux
        bx, by = x2 - ux * head, y2 - uy * head
        hw = w / 2
        return self.poly([(x1 + nx * hw, y1 + ny * hw), (bx + nx * hw, by + ny * hw),
                          (bx + nx * head * 0.6, by + ny * head * 0.6), (x2, y2),
                          (bx - nx * head * 0.6, by - ny * head * 0.6), (bx - nx * hw, by - ny * hw),
                          (x1 - nx * hw, y1 - ny * hw)])

    def op(self, ox, oy, color, opacity=None, stroke=None, sw=None, raw=None):
        m = 2
        xs = [p[0] for p in self.pts]
        ys = [p[1] for p in self.pts]
        x0, y0 = min(xs) - m, min(ys) - m
        w, h = max(xs) + m - x0, max(ys) + m - y0
        d = raw if raw else shift_path(" ".join(self.d), -x0, -y0)
        o = {"type": "insert_shape", "page_id": PAGE,
             "top": round(oy + y0, 1), "left": round(ox + x0, 1),
             "width": round(w, 1), "height": round(h, 1), "path": d,
             "view_box_width": round(w, 1), "view_box_height": round(h, 1), "color": color}
        if opacity is not None:
            o["opacity"] = opacity
        if stroke:
            o["stroke_color"] = stroke
            o["stroke_weight"] = sw or 1
        return o


def rrect_path(W, H, r, top_only=False):
    if top_only:
        return f"M0 {r}A{r} {r} 0 0 1 {r} 0L{W-r} 0A{r} {r} 0 0 1 {W} {r}L{W} {H}L0 {H}Z"
    return (f"M{r} 0L{W-r} 0A{r} {r} 0 0 1 {W} {r}L{W} {H-r}A{r} {r} 0 0 1 {W-r} {H}"
            f"L{r} {H}A{r} {r} 0 0 1 0 {H-r}L0 {r}A{r} {r} 0 0 1 {r} 0Z")


ops, texts = [], []


def box(x, y, w, h, r, color, stroke=None, sw=None, top_only=False):
    o = {"type": "insert_shape", "page_id": PAGE, "top": y, "left": x, "width": w, "height": h,
         "path": rrect_path(w, h, r, top_only), "view_box_width": w, "view_box_height": h, "color": color}
    if stroke:
        o["stroke_color"], o["stroke_weight"] = stroke, sw
    ops.append(o)


def label(x, y, t, color=GREY, size=18, bold=False, kind="label"):
    texts.append({"text": t, "top": y, "left": x, "color": color, "size": size, "bold": bold, "kind": kind})


def camera(s, x, y):
    s.rect(x, y, 34, 24).poly([(x + 34, y + 6), (x + 50, y - 2), (x + 50, y + 26), (x + 34, y + 18)])
    return (x + 50, y + 12)


def check(ox, oy):
    s = Shape()
    s.seg(0, 12, 9, 22, 5).seg(9, 22, 26, 2, 5)
    return s.op(ox, oy, GREEN)


def cross(ox, oy):
    s = Shape()
    s.seg(2, 2, 22, 22, 5).seg(22, 2, 2, 22, 5)
    return s.op(ox, oy, RED)


heads = [("HƯỚNG 1–2", "Ràng buộc hình học", NAVY),
         ("HƯỚNG 3", "Giám sát độ sâu", NAVY),
         ("ĐỀ TÀI", "Kết hợp cho mặt đường", GREEN)]
items = [[(True, "Hạt đường dẹt, nằm trên mặt đường"),
          (False, "Không kiểm tra độ sâu render")],
         [(True, "Có độ sâu dày cho mọi pixel"),
          (False, "Áp cho toàn ảnh, hoặc ép đường về một độ cao")],
         [(True, "Giám sát độ sâu render của pixel đường bằng lidar"),
          (True, "Hạt đường dẹt, bám theo độ dốc thật")]]

for i, x in enumerate(CX):
    hc = heads[i][2]
    box(x, CT, CW, CH, 16, "#ffffff", GREEN if i == 2 else "#b8c9e4", 3 if i == 2 else 2)
    box(x, CT, CW, HB, 16, hc, top_only=True)
    label(x + 28, CT + 12, heads[i][0], "#a9c4ec" if i < 2 else "#d4f0de", 18, True, "head_small")
    label(x + 28, CT + 40, heads[i][1], "#ffffff", 30, True, "head")
    box(x + 24, PT, PW, PH, 10, PANEL_BG)
    for k, (ok, t) in enumerate(items[i]):
        ty = PT + PH + 22 + k * 74
        ops.append(check(x + 26, ty + 6) if ok else cross(x + 28, ty + 6))
        label(x + 66, ty, t, TEXT, 24, False, "item")

# ---------- Ô A: hình học, không kiểm độ sâu ----------
ox, oy = CX[0] + 24, PT
ops.append(Shape().rect(24, 176, 450, 16).op(ox, oy, ROAD))
fl = Shape()
GX = (240, 294, 348, 402, 456)
for gx in GX:
    fl.ellipse(gx, 169, 22, 6)
ops.append(fl.op(ox, oy, G_FILL, 0.9, BLUE, 2))
nr = Shape()
for gx in GX:
    nr.arrow(gx, 162, gx, 102, 3, 11)
ops.append(nr.op(ox, oy, NAVY))
cam = Shape()
O = camera(cam, 20, 52)
ops.append(cam.op(ox, oy, NAVY))
ops.append(Shape().seg(O[0], O[1], 160, 162, 2).op(ox, oy, "#9aa5b5"))
ops.append(Shape().circle(166, 168, 14).op(ox, oy, "#ffffff", None, GREY, 2))
label(ox + 160, oy + 156, "?", GREY, 20, True, "q")
label(ox + 70, oy + 200, "độ sâu render: không được kiểm", GREY, 18)

# ---------- Ô B: độ sâu mọi pixel ----------
ox, oy = CX[1] + 24, PT
ops.append(Shape().rect(60, 176, 418, 16).op(ox, oy, ROAD))
ops.append(Shape().rect(398, 52, 76, 124).op(ox, oy, "#b9c3d1", None, ROAD_D, 2))
ops.append(Shape().rect(334, 148, 7, 28).op(ox, oy, "#8a6b4f"))
ops.append(Shape().circle(337, 134, 19).op(ox, oy, "#7fb08a"))
cam = Shape()
O = camera(cam, 16, 70)
ops.append(cam.op(ox, oy, NAVY))
hits = [(110, 176), (172, 176), (236, 176), (292, 176), (318, 134), (398, 76), (398, 124)]
rays = Shape()
for hx, hy in hits:
    rays.seg(O[0], O[1], hx, hy, 1.6)
ops.append(rays.op(ox, oy, "#9aa5b5"))
dots = Shape()
for hx, hy in hits:
    dots.circle(hx, hy, 6)
ops.append(dots.op(ox, oy, RED))
label(ox + 130, oy + 200, "độ sâu ở mọi pixel", RED, 18, True)

# ---------- Ô C: đề tài ----------
ox, oy = CX[2] + 24, PT
x0, y0, x1, y1 = 20, 184, 474, 112          # mép trên mặt đường dốc
yt = lambda x: y0 + (y1 - y0) * (x - x0) / (x1 - x0)
ops.append(Shape().poly([(x0, y0), (x1, y1), (x1, y1 + 16), (x0, y0 + 16)]).op(ox, oy, ROAD))
th = math.atan2(y1 - y0, x1 - x0)
deg = math.degrees(th)
nx, ny = math.sin(th), -math.cos(th)          # pháp tuyến hướng lên
gs = Shape()
GX = (300, 356, 412)
for gx in GX:
    gs.ellipse(gx + nx * 6, yt(gx) + ny * 6, 24, 6, deg)
ops.append(gs.op(ox, oy, G_FILL, 0.9, BLUE, 2))
nr = Shape()
for gx in GX:
    bx, by = gx + nx * 13, yt(gx) + ny * 13
    nr.arrow(bx, by, bx + nx * 58, by + ny * 58, 3, 11)
ops.append(nr.op(ox, oy, NAVY))
lid = Shape()
for lx in range(36, 470, 26):
    lid.circle(lx, yt(lx) + 2, 3)
ops.append(lid.op(ox, oy, TEXT))
cam = Shape()
O = camera(cam, 16, 40)
ops.append(cam.op(ox, oy, NAVY))
HX = (104, 164, 224)
rays = Shape()
for hx in HX:
    rays.seg(O[0], O[1], hx, yt(hx), 1.6)
ops.append(rays.op(ox, oy, "#9aa5b5"))
ring = Shape()
for hx in HX:
    ring.circle(hx, yt(hx), 7)
ops.append(ring.op(ox, oy, GREEN, 0.9))
label(ox + 40, oy + 214, "độ sâu pixel đường ↔ điểm lidar", GREEN, 18, True)
label(ox + 250, oy + 18, "bám dốc thật", BLUE, 18, True)

# ---------- dấu + và mũi tên giữa các thẻ ----------
gx1 = (CX[0] + CW + CX[1]) / 2
mid = CT + CH / 2
plus = Shape().rect(-18, -4, 36, 8).rect(-4, -18, 8, 36)
ops.append(plus.op(gx1, mid, NAVY))
gx2 = (CX[1] + CW + CX[2]) / 2
ops.append(Shape().arrow(-26, 0, 26, 0, 9, 22).op(gx2, mid, GREEN))

out = sys.argv[1] if len(sys.argv) > 1 else "."
json.dump(ops, open(f"{out}/gap_ops.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(texts, open(f"{out}/gap_texts.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(ops), "shapes,", len(texts), "labels")
