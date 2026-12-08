"""Sinh 3 minh hoạ nhìn ngang cho slide 7 (Nghiên cứu liên quan) dưới dạng
thao tác insert_shape của Canva + một file SVG xem trước.

Bản 2: ô minh hoạ cao 240 px, không ghi tên bài báo trong hình.

Cách dùng: python make_related_work_icons.py <outdir>
Ra: rw_ops.json (danh sách thao tác), rw_texts.json (nhãn chữ), rw_preview.svg
"""
import json
import math
import re
import sys

PAGE = "PBZjgfKCVWYr46nX"
PANEL_TOP = 506
PANEL_W, PANEL_H = 496, 240
PANEL_X = [104, 696, 1288]

NAVY, BLUE, TEXT = "#0f3460", "#245095", "#10074b"
RED, GREEN, GREY = "#c8553d", "#2e8b57", "#6b7280"
ROAD, ROAD_D, ROAD_L = "#8c9198", "#5f646b", "#c9ccd1"
G_FILL, PANEL_BG = "#8fb3e3", "#f1f6fc"


def f(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


class Shape:
    """Một hình Canva: nhiều subpath, cùng màu, toạ độ theo panel."""

    def __init__(self):
        self.d = []
        self.pts = []

    def poly(self, pts, close=True):
        self.d.append("M" + "L".join(f"{f(x)} {f(y)}" for x, y in pts) + ("Z" if close else ""))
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
        return self.ellipse(cx, cy, r, r, 0)

    def rect(self, x, y, w, h):
        return self.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])

    def arrow(self, x1, y1, x2, y2, w=3.0, head=9.0):
        """Mũi tên đặc (thân + đầu) từ (x1,y1) tới (x2,y2)."""
        L = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = -uy, ux
        bx, by = x2 - ux * head, y2 - uy * head
        hw = w / 2
        self.poly([(x1 + nx * hw, y1 + ny * hw), (bx + nx * hw, by + ny * hw),
                   (bx + nx * head * 0.6, by + ny * head * 0.6), (x2, y2),
                   (bx - nx * head * 0.6, by - ny * head * 0.6), (bx - nx * hw, by - ny * hw),
                   (x1 - nx * hw, y1 - ny * hw)])
        return self

    def arrow_body(self, x1, y1, x2, y2, w):
        L = math.hypot(x2 - x1, y2 - y1)
        nx, ny = -(y2 - y1) / L * w / 2, (x2 - x1) / L * w / 2
        return self.poly([(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)])

    def op(self, px, color, opacity=None, stroke=None, sw=None):
        """Chuyển sang insert_shape: khung bao sát hình, toạ độ trang."""
        m = 2
        xs = [p[0] for p in self.pts]
        ys = [p[1] for p in self.pts]
        x0, y0 = min(xs) - m, min(ys) - m
        x1, y1 = max(xs) + m, max(ys) + m
        w, h = x1 - x0, y1 - y0
        d = " ".join(self.d)
        o = {"type": "insert_shape", "page_id": PAGE,
             "top": round(PANEL_TOP + y0, 1), "left": round(px + x0, 1),
             "width": round(w, 1), "height": round(h, 1),
             "path": shift_path(d, -x0, -y0),
             "view_box_width": round(w, 1), "view_box_height": round(h, 1),
             "color": color}
        if opacity is not None:
            o["opacity"] = opacity
        if stroke:
            o["stroke_color"] = stroke
            o["stroke_weight"] = sw or 1
        return o


def shift_path(d, dx, dy):
    """Dời mọi toạ độ tuyệt đối M/L/A trong path đi (dx, dy)."""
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


def panel(px):
    s = Shape().poly([(0, 0), (PANEL_W, 0), (PANEL_W, PANEL_H), (0, PANEL_H)])
    W, H = PANEL_W, PANEL_H
    s.d = [f"M10 0L{W-10} 0A10 10 0 0 1 {W} 10L{W} {H-10}A10 10 0 0 1 {W-10} {H}"
           f"L10 {H}A10 10 0 0 1 0 {H-10}L0 10A10 10 0 0 1 10 0Z"]
    return s.op(px, PANEL_BG)


ops, texts = [], []


def emit(o):
    ops.append(o)


def label(px, x, y, t, color=GREY, size=18, bold=False):
    texts.append({"text": t, "top": PANEL_TOP + y, "left": px + x,
                  "color": color, "size": size, "bold": bold})


# ---------- Ô 1: ép Gaussian nằm dẹt, hướng lên ----------
px = PANEL_X[0]
emit(panel(px))
emit(Shape().rect(236, 160, 250, 18).op(px, ROAD))                           # mặt đường
emit(Shape().ellipse(80, 124, 60, 28, -28).op(px, G_FILL, 0.85, BLUE, 2))    # hạt tự do
emit(Shape().arrow(152, 124, 226, 124, 5, 15).op(px, BLUE))                  # ép
flat = Shape()
FX = (264, 314, 364, 414, 464)
for x in FX:
    flat.ellipse(x, 152, 23, 6)
emit(flat.op(px, G_FILL, 0.9, BLUE, 2))
nrm = Shape()
for x in FX:
    nrm.arrow(x, 145, x, 80, 3, 11)
emit(nrm.op(px, NAVY))
label(px, 144, 88, "phạt / khoá", BLUE, 18, True)
label(px, 40, 166, "hạt tự do", GREY, 18)
label(px, 236, 188, "hạt dẹt, pháp tuyến hướng lên", GREY, 18)

# ---------- Ô 2: bề mặt đường riêng, gắn hạt lên ----------
px = PANEL_X[1]
emit(panel(px))
yc = lambda x: 186 - 52 * math.sin(math.pi * (x - 10) / 476)
dy = lambda x: -52 * math.pi / 476 * math.cos(math.pi * (x - 10) / 476)
xs = [10 + i * 4 for i in range(120)] + [486]
ground = [(x, yc(x)) for x in xs] + [(486, 230), (10, 230)]
emit(Shape().poly(ground).op(px, ROAD_L))
dash = Shape()
for i in range(0, len(xs) - 1, 3):
    a, b = xs[i], xs[min(i + 2, len(xs) - 1)]
    dash.arrow_body(a, yc(a), b, yc(b), 3.5)
emit(dash.op(px, GREEN))
on = Shape()
for x in (62, 186, 310, 434):
    ang = math.degrees(math.atan(dy(x)))
    on.ellipse(x, yc(x) - 6, 30, 6, ang)
emit(on.op(px, G_FILL, 0.9, BLUE, 2))
off = Shape()
for x, a in ((124, 32), (372, -36)):
    off.ellipse(x, yc(x) - 62, 27, 11, a)
emit(off.op(px, G_FILL, 0.6, BLUE, 2))
pull = Shape()
for x in (124, 372):
    pull.arrow(x, yc(x) - 46, x, yc(x) - 12, 3, 10)
emit(pull.op(px, NAVY))
label(px, 178, 52, "kéo hạt về bề mặt", BLUE, 18, True)
label(px, 92, 196, "bề mặt riêng (SDF / bản đồ độ cao)", GREEN, 18, True)

# ---------- Ô 3: độ sâu dày cho mọi pixel ----------
px = PANEL_X[2]
emit(panel(px))
emit(Shape().rect(60, 186, 422, 14).op(px, ROAD))                             # mặt đường
emit(Shape().rect(404, 62, 74, 124).op(px, "#b9c3d1", None, ROAD_D, 2))       # nhà
emit(Shape().rect(338, 158, 7, 28).op(px, "#8a6b4f"))                         # thân cây
emit(Shape().circle(341, 144, 19).op(px, "#7fb08a"))                          # tán cây
cam = Shape().rect(16, 80, 34, 24).poly([(50, 86), (66, 78), (66, 106), (50, 98)])
emit(cam.op(px, NAVY))
O = (66, 92)
hits = [(118, 186), (180, 186), (244, 186), (300, 186), (322, 144), (404, 86), (404, 134)]
rays = Shape()
for hx, hy in hits:
    rays.arrow_body(O[0], O[1], hx, hy, 1.6)
emit(rays.op(px, "#9aa5b5"))
dots = Shape()
for hx, hy in hits:
    dots.circle(hx, hy, 6)
emit(dots.op(px, RED))
label(px, 16, 112, "camera", GREY, 18)
label(px, 84, 18, "từ mesh lidar hoặc mô hình ước lượng độ sâu", GREY, 18)
label(px, 130, 206, "độ sâu có ở mọi pixel", RED, 18, True)

out = sys.argv[1] if len(sys.argv) > 1 else "."
json.dump(ops, open(f"{out}/rw_ops.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(texts, open(f"{out}/rw_texts.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(ops), "shapes,", len(texts), "labels")
