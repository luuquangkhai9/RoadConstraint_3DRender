"""Phần Phương pháp (r13): sinh thao tác Canva cho các hình vẽ bằng shape gốc.

Trang:
  p10  Tổng quan: sơ đồ 5 thành phần, gom theo 2 mục tiêu
  p15  Loss hình học: minh hoạ trước / sau trên mặt đường có dốc
  p17  Loss độ rộng: Gaussian rộng báo gần / Gaussian nhỏ đúng
  p18  Camera ảo: nhìn từ trên + đồ thị loss một phía
  p19  Tổng hợp: thẻ mục tiêu + lịch λ(t)

Cách dùng: python make_method_r13.py <outdir>
Ra: <page>_shapes.json (insert_shape), <page>_texts.json (nhãn: add_text + định dạng)
"""
import json
import math
import re
import sys

NAVY, BLUE, TEXT = "#0f3460", "#245095", "#10074b"
RED, GREEN, GREY = "#c8553d", "#2e8b57", "#6b7280"
ROAD, ROAD_D = "#8c9198", "#5f646b"
G_FILL, PANEL_BG, CARD_S = "#8fb3e3", "#f1f6fc", "#b8c9e4"
RAY, ARROW = "#9aa5b5", "#5a7bb0"
LGREEN, LBLUE = "#dff2e6", "#e3ecf8"

PAGES = {
    "p10": "PBMxyfCDtyZbgsF1",
    "p15": "PBXgCkRS9V604x2R",
    "p17": "PB5YSxbyTPGLdNkY",
    "p18": "PBYQdyTHtW5bHRpT",
    "p19": "PBNGVQ1BKt6QJtBD",
}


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

    def dashed(self, x1, y1, x2, y2, w, on=10, off=8):
        L = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        s = 0.0
        while s < L:
            e = min(s + on, L)
            self.seg(x1 + ux * s, y1 + uy * s, x1 + ux * e, y1 + uy * e, w)
            s += on + off
        return self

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

    def darrow(self, x1, y1, x2, y2, w=3.0, head=9.0):
        """Mũi tên hai đầu."""
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        self.arrow(mx, my, x2, y2, w, head)
        return self.arrow(mx, my, x1, y1, w, head)

    def op(self, page, ox, oy, color, opacity=None, stroke=None, sw=None):
        m = 2
        xs = [p[0] for p in self.pts]
        ys = [p[1] for p in self.pts]
        x0, y0 = min(xs) - m, min(ys) - m
        w, h = max(xs) + m - x0, max(ys) + m - y0
        d = shift_path(" ".join(self.d), -x0, -y0)
        o = {"type": "insert_shape", "page_id": page,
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


class Page:
    def __init__(self, key):
        self.key, self.id = key, PAGES[key]
        self.ops, self.texts = [], []

    def box(self, x, y, w, h, r, color, stroke=None, sw=None, top_only=False, opacity=None):
        o = {"type": "insert_shape", "page_id": self.id, "top": round(y, 1), "left": round(x, 1),
             "width": w, "height": h, "path": rrect_path(w, h, r, top_only),
             "view_box_width": w, "view_box_height": h, "color": color}
        if stroke:
            o["stroke_color"], o["stroke_weight"] = stroke, sw
        if opacity is not None:
            o["opacity"] = opacity
        self.ops.append(o)

    def add(self, shape, ox, oy, color, opacity=None, stroke=None, sw=None):
        self.ops.append(shape.op(self.id, ox, oy, color, opacity, stroke, sw))

    def label(self, x, y, t, color=GREY, size=20, bold=False, width=None, italic=False, align="start"):
        assert t not in [z["text"] for z in self.texts], t
        self.texts.append({"text": t, "top": round(y, 1), "left": round(x, 1), "color": color,
                           "size": size, "bold": bold, "width": width, "italic": italic, "align": align})

    def dump(self, out):
        json.dump(self.ops, open(f"{out}/{self.key}_shapes.json", "w", encoding="utf-8"), ensure_ascii=False)
        json.dump(self.texts, open(f"{out}/{self.key}_texts.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(self.key, len(self.ops), "shapes,", len(self.texts), "labels")


def camera_side(s, x, y):
    """Camera nhìn ngang sang phải; trả về tâm quang học."""
    s.rect(x, y, 34, 24).poly([(x + 34, y + 6), (x + 50, y - 2), (x + 50, y + 26), (x + 34, y + 18)])
    return (x + 50, y + 12)


def camera_top(s, x, y, sc=1.0):
    """Camera nhìn từ trên xuống, hướng sang phải, tâm (x, y)."""
    w, h = 26 * sc, 20 * sc
    s.rect(x - w, y - h / 2, w, h).poly([(x, y - 4 * sc), (x + 12 * sc, y - 11 * sc),
                                         (x + 12 * sc, y + 11 * sc), (x, y + 4 * sc)])
    return s


out = sys.argv[1] if len(sys.argv) > 1 else "."

# =====================================================================
# p10 Tổng quan
# =====================================================================
P = Page("p10")
BH = 96


def node(pg, x, y, w, title, sub, h=BH, tsize=24, ssize=19, fill="#ffffff", stroke=CARD_S):
    pg.box(x, y, w, h, 12, fill, stroke, 2)
    pg.label(x + 16, y + 14, title, NAVY, tsize, True, w - 32)
    pg.label(x + 16, y + 14 + tsize * 1.45, sub, GREY, ssize, False, w - 32)


# cột
XA, WA = 72, 250
XB1, WB1 = 392, 280
XB2, WB2 = 742, 340
XC, WC = 1150, 698
Y0 = 330
P.label(XA, Y0, "DỮ LIỆU TRAIN", BLUE, 20, True)
P.label(XB1, Y0, "CHUẨN BỊ: MỘT LẦN, TRƯỚC KHI TRAIN", BLUE, 20, True)
P.label(XC, Y0, "GẮN VÀO SPLATAD KHI TRAIN", BLUE, 20, True)
# nền mờ cho cột chuẩn bị
P.box(XB1 - 16, Y0 + 40, XB2 + WB2 - XB1 + 32, 520, 16, "#ffffff", opacity=0.35)

R1, R2, R3 = 445, 645, 835          # tâm 3 hàng
RB = 735                            # tâm hàng bản đồ độ cao
node(P, XA, R1 - BH / 2, WA, "Ảnh camera", "6 camera, frame train")
node(P, XA, RB - BH / 2, WA, "Lidar", "các lượt quét train")
node(P, XB1, R1 - BH / 2, WB1, "Mặt nạ đường", "SegFormer, tin cậy ≥ 0,7")
node(P, XB1, RB - BH / 2, WB1, "Bản đồ độ cao h", "lưới 0,5 m, làm mượt Gauss")
node(P, XB2, R1 - BH / 2, WB2, "D* cho pixel đường", "tia camera cắt bản đồ h")
node(P, XB2, R2 - BH / 2, WB2, "Ô đường + pháp tuyến", "bỏ phiếu từ ảnh; độ dốc của h")
node(P, XB2, R3 - BH / 2, WB2, "Lọc điểm khởi tạo", "bỏ điểm sâu hơn 0,5 m dưới h")


def group(pg, y, h, color, head, items):
    pg.box(XC, y, WC, h, 14, "#ffffff", color, 3)
    pg.box(XC, y, WC, 44, 14, color, top_only=True)
    pg.label(XC + 18, y + 8, head, "#ffffff", 22, True)
    iw = (WC - 16 * 3) / 2
    for k, (t, s) in enumerate(items):
        x = XC + 16 + k * (iw + 16)
        pg.box(x, y + 56, iw, h - 70, 10, PANEL_BG)
        pg.label(x + 14, y + 64, t, NAVY, 24, True, iw - 28)
        pg.label(x + 14, y + 100, s, GREY, 19, False, iw - 28)


GH = 170
group(P, R1 - 85, GH, BLUE, "MỤC TIÊU 1 · ĐỘ SÂU MẶT ĐƯỜNG ĐÚNG",
      [("Loss độ sâu", "góc camera thật: kéo độ sâu render về D*"),
       ("Camera ảo", "góc dịch làn 0,5–2 m: chặn tia lọt qua mặt đường")])
group(P, R2 - 85, GH, GREEN, "MỤC TIÊU 2 · HẠT GAUSS ĐƯỜNG PHẲNG TỰ NHIÊN",
      [("Loss dẹt + pháp tuyến", "mỏng, nằm theo mặt đường"),
       ("Loss độ rộng", "≤ 10 cm, kể cả Gaussian dưới mặt đường")])
P.box(XC, R3 - 40, WC, 80, 12, "#ffffff", NAVY, 2)
P.label(XC + 18, R3 - 40 + 22, "Khởi tạo sạch", NAVY, 24, True)
P.label(XC + 230, R3 - 40 + 26, "không có Gaussian ngầm dưới đất từ bước 0", GREY, 19, False, WC - 250)

ar = Shape()
AW, AH = 3, 12
ar.arrow(XA + WA, R1, XB1 - 4, R1, AW, AH)
ar.arrow(XA + WA, RB, XB1 - 4, RB, AW, AH)
ar.arrow(XB1 + WB1, R1, XB2 - 4, R1, AW, AH)
ar.arrow(XB1 + WB1, R1 + 18, XB2 - 4, R2 - 14, AW, AH)
ar.arrow(XB1 + WB1, RB - 20, XB2 - 4, R1 + 26, AW, AH)
ar.arrow(XB1 + WB1, RB - 4, XB2 - 4, R2 + 10, AW, AH)
ar.arrow(XB1 + WB1, RB + 14, XB2 - 4, R3, AW, AH)
ar.arrow(XB2 + WB2, R1, XC - 4, R1, AW, AH)
ar.arrow(XB2 + WB2, R2, XC - 4, R2, AW, AH)
ar.arrow(XB2 + WB2, R3, XC - 4, R3, AW, AH)
P.add(ar, 0, 0, ARROW)
P.dump(out)

# =====================================================================
# p15 Loss hình học: trước / sau trên đường có dốc
# =====================================================================
P = Page("p15")
PX, PY, PW_, PH_ = 1000, 600, 790, 372
P.box(PX, PY, PW_, PH_, 14, "#ffffff", CARD_S, 2)


def yroad(x, base):
    t = min(max((x - 20) / 750, 0), 1)
    return base - 46 * (1 - math.cos(math.pi * t)) / 2


def sroad(x):
    t = min(max((x - 20) / 750, 0), 1)
    return -46 * math.pi / (2 * 750) * math.sin(math.pi * t)


def road_band(pg, ox, oy, base):
    xs = [20 + i * 10 for i in range(76)]
    top = [(x, yroad(x, base)) for x in xs]
    pg.add(Shape().poly(top + [(x, y + 16) for x, y in reversed(top)]), ox, oy, ROAD)


ROWS = [(PY, 150, "Trước: dày, nghiêng lộn xộn, quá rộng", RED),
        (PY + 186, 150, "Sau: mỏng, nằm theo mặt đường, nhỏ", GREEN)]
# hàng trước
oy = PY
road_band(P, PX, oy, 150)
gs = Shape()
rnd = [(70, 18, 16, -32), (150, 60, 14, 10), (275, 26, 15, 38), (360, 44, 12, -20),
       (470, 70, 15, 6), (585, 24, 16, -40), (680, 50, 13, 24)]
for gx, rx, ry, deg in rnd:
    a = math.atan(sroad(gx))
    gs.ellipse(gx, yroad(gx, 150) - ry * 0.7, rx, ry, math.degrees(a) + deg)
P.add(gs, PX, oy, G_FILL, 0.9, BLUE, 2)
# pháp tuyến lệch vs pháp tuyến đường tại một Gaussian
gx, rx, ry, deg = rnd[2]
cx, cy = gx, yroad(gx, 150) - ry * 0.7
a = math.atan(sroad(gx))
nG = (math.sin(a + math.radians(deg)), -math.cos(a + math.radians(deg)))
nR = (math.sin(a), -math.cos(a))
P.add(Shape().arrow(cx, cy, cx + nG[0] * 70, cy + nG[1] * 70, 3, 11), PX, oy, RED)
P.add(Shape().arrow(cx, cy, cx + nR[0] * 70, cy + nR[1] * 70, 3, 11), PX, oy, NAVY)
P.label(PX + cx + nG[0] * 70 + 8, oy + cy + nG[1] * 70 - 16, "n_G", RED, 20, True)
P.label(PX + cx + nR[0] * 70 - 100, oy + cy + nR[1] * 70 - 16, "n_đường", NAVY, 20, True)
P.label(PX + 20, oy + 12, ROWS[0][2], RED, 22, True)
# vạch phân cách
P.add(Shape().dashed(20, 0, PW_ - 20, 0, 2, 10, 8), PX, PY + 182, CARD_S)
# hàng sau
oy = PY + 186
road_band(P, PX, oy, 150)
gs, nr = Shape(), Shape()
for i, gx in enumerate(range(40, 760, 30)):
    a = math.atan(sroad(gx))
    nx, ny = math.sin(a), -math.cos(a)
    gs.ellipse(gx + nx * 4, yroad(gx, 150) + ny * 4, 16, 4, math.degrees(a))
    if i % 4 == 1:
        bx, by = gx + nx * 10, yroad(gx, 150) + ny * 10
        nr.arrow(bx, by, bx + nx * 46, by + ny * 46, 3, 10)
P.add(gs, PX, oy, G_FILL, 0.9, BLUE, 2)
P.add(nr, PX, oy, NAVY)
P.label(PX + 20, oy + 12, ROWS[1][2], GREEN, 22, True)
P.dump(out)

# =====================================================================
# p17 Loss độ rộng
# =====================================================================
P = Page("p17")
RX0, RW0 = 1010, 838
PANELS = [(250, "Gaussian rộng: độ sâu báo gần", RED), (530, "Gaussian nhỏ: tâm sát điểm tia chạm", GREEN)]
GY = 128                       # mặt đường trong panel
for k, (py, title, col) in enumerate(PANELS):
    P.box(RX0, py, RW0, 260, 14, "#ffffff", CARD_S, 2)
    P.label(RX0 + 20, py + 12, title, col, 22, True)
    P.add(Shape().rect(20, GY, RW0 - 40, 14), RX0, py, ROAD)
    cam = Shape()
    O = camera_side(cam, 24, 50)
    P.add(cam, RX0, py, NAVY)
    Px = 600
    P.add(Shape().seg(O[0], O[1], Px, GY, 2.2), RX0, py, RAY)
    if k == 0:
        cx = 430
        P.add(Shape().ellipse(cx, GY - 3, 210, 8), RX0, py, G_FILL, 0.9, BLUE, 2)
        P.add(Shape().circle(cx, GY - 3, 8), RX0, py, RED)
        P.add(Shape().circle(Px, GY, 8), RX0, py, GREEN)
        P.label(RX0 + cx - 62, py + GY + 18, "tâm Gaussian", RED, 19, True)
        P.label(RX0 + Px - 8, py + GY + 18, "P: tia chạm đất", GREEN, 19, True)
        b = Shape()
        b.darrow(O[0] - 10, GY + 70, cx, GY + 70, 3, 10)
        P.add(b, RX0, py, RED)
        b = Shape()
        b.darrow(O[0] - 10, GY + 106, Px, GY + 106, 3, 10)
        P.add(b, RX0, py, GREEN)
        P.label(RX0 + cx + 14, py + GY + 56, "độ sâu render: báo gần", RED, 19, True)
        P.label(RX0 + Px + 14, py + GY + 92, "D*: độ sâu thật", GREEN, 19, True)
    else:
        gs = Shape()
        for gx in range(70, RW0 - 40, 34):
            gs.ellipse(gx, GY - 3, 15, 4)
        P.add(gs, RX0, py, G_FILL, 0.9, BLUE, 2)
        P.add(Shape().circle(Px, GY, 8), RX0, py, GREEN)
        P.label(RX0 + Px - 8, py + GY + 18, "tâm ≈ P", GREEN, 19, True)
        b = Shape()
        b.darrow(O[0] - 10, GY + 70, Px, GY + 70, 3, 10)
        P.add(b, RX0, py, GREEN)
        P.label(RX0 + Px + 14, py + GY + 56, "độ sâu render ≈ D*", GREEN, 19, True)
P.dump(out)

# =====================================================================
# p18 Camera ảo
# =====================================================================
P = Page("p18")
AX, AY, AW_, AH_ = 1010, 250, 838, 372
P.box(AX, AY, AW_, AH_, 14, "#ffffff", CARD_S, 2)
P.label(AX + 20, AY + 12, "Nhìn từ trên xuống", NAVY, 22, True)
P.label(AX + 300, AY + 16, "camera ảo: dịch ngang 0,5–2 m", GREEN, 19, True)
RY0, RH0 = 66, 250                       # dải đường trong panel
P.add(Shape().rect(20, RY0, AW_ - 40, RH0), AX, AY, "#c9ced4")
YC = RY0 + RH0 / 2                       # tâm làn xe chạy
M = 26                                   # 1 m ≈ 26 px
band = Shape()
band.rect(150, YC - 2 * M, 650, 1.5 * M).rect(150, YC + 0.5 * M, 650, 1.5 * M)
P.add(band, AX, AY, LGREEN, 0.75)
lane = Shape()
for yy in (RY0 + RH0 / 3, RY0 + 2 * RH0 / 3):
    lane.dashed(30, yy, AW_ - 30, yy, 4, 26, 20)
P.add(lane, AX, AY, "#ffffff", 0.8)
P.add(Shape().rect(20, RY0 - 4, AW_ - 40, 4).rect(20, RY0 + RH0, AW_ - 40, 4), AX, AY, ROAD_D)
P.add(Shape().seg(40, YC, AW_ - 40, YC, 3), AX, AY, NAVY)
cams = Shape()
for cx in (110, 330, 720):
    camera_top(cams, cx, YC)
P.add(cams, AX, AY, NAVY)
vc, vfr = Shape(), Shape()
for dy in (-1.6 * M, 1.0 * M):
    camera_top(vc, 330, YC + dy)
    vfr.poly([(342, YC + dy), (560, YC + dy - 64), (560, YC + dy + 64)])
P.add(vfr, AX, AY, GREEN, 0.16)
P.add(vc, AX, AY, "#ffffff", None, GREEN, 3)
va = Shape()
va.arrow(318, YC - 8, 318, YC - 1.6 * M + 12, 2.5, 9).arrow(318, YC + 8, 318, YC + 1.0 * M - 12, 2.5, 9)
P.add(va, AX, AY, GREEN)
P.label(AX + 40, AY + RY0 + RH0 + 14, "quỹ đạo camera thật", NAVY, 19, True)
P.label(AX + 330, AY + RY0 + RH0 + 14, "vùng dịch (trái hoặc phải, ngẫu nhiên mỗi bước)", GREEN, 19, False)

BX, BY, BW, BH2 = 1010, 642, 838, 200
P.box(BX, BY, BW, BH2, 14, "#ffffff", CARD_S, 2)
P.label(BX + 20, BY + 12, "Chỉ phạt báo xa", NAVY, 22, True)
ox0, oy0, sx = 70, 166, 330


def px(r):
    return ox0 + (r - 0.5) * sx


ax = Shape()
ax.arrow(ox0, oy0, BW - 40, oy0, 2.5, 10).arrow(ox0, oy0, ox0, 50, 2.5, 10)
P.add(ax, BX, BY, GREY)
pts = [(px(0.5), oy0), (px(1.05), oy0)]
r = 1.05
while px(r) < BW - 60:
    pts.append((px(r), oy0 - 150 * math.log(r / 1.05)))
    r += 0.02
th = 4
P.add(Shape().poly(pts + [(x, y - th) for x, y in reversed(pts)]), BX, BY, RED)
P.add(Shape().dashed(px(1.05), oy0, px(1.05), oy0 - 30, 2, 6, 6), BX, BY, GREY)
P.label(BX + px(1.05) - 26, BY + oy0 + 4, "1,05", GREY, 18)
P.label(BX + BW - 140, BY + oy0 + 4, "ED / D*", GREY, 18, True)
P.label(BX + px(0.56), BY + oy0 - 62, "báo gần: không phạt", GREEN, 18, True)
P.label(BX + px(0.56), BY + oy0 - 38, "(có thể có vật che)", GREY, 17)
P.label(BX + px(1.78), BY + oy0 - 62, "báo xa: phạt", RED, 18, True)
P.label(BX + px(1.78), BY + oy0 - 38, "(tia lọt qua mặt đường)", GREY, 17)
P.dump(out)

# =====================================================================
# p19 Tổng hợp
# =====================================================================
P = Page("p19")
CY, CHh = 356, 340
CWc, GAP = 572, 30
cards = [
    (BLUE, "MỤC TIÊU 1 · ĐỘ SÂU MẶT ĐƯỜNG ĐÚNG",
     [("Loss độ sâu  (depth)", "góc camera thật: kéo độ sâu render về D*"),
      ("Camera ảo  (vc)", "góc dịch làn 0,5–2 m: chỉ phạt báo xa"),
      ("D* từ bản đồ độ cao", "có cả ở vùng lidar không quét tới")]),
    (GREEN, "MỤC TIÊU 2 · HẠT GAUSS PHẲNG TỰ NHIÊN",
     [("Loss dẹt  (flat)", "trục mỏng nhất ≤ 3 mm"),
      ("Loss pháp tuyến  (normal)", "nằm theo pháp tuyến cục bộ của h"),
      ("Loss độ rộng  (extent)", "2 trục lớn ≤ 10 cm, cả dưới mặt đường")]),
    (NAVY, "KHỞI TẠO VÀ PHẦN GIỮ NGUYÊN",
     [("Lọc điểm khởi tạo", "bỏ điểm sâu hơn 0,5 m dưới mặt đất (bước 0)"),
      ("Loss gốc SplatAD", "ảnh, lidar, phạt độ đục: giữ nguyên"),
      ("Mô hình đầu ra", "vẫn là SplatAD, tốc độ render không đổi")]),
]
for i, (col, head, rows) in enumerate(cards):
    x = 72 + i * (CWc + GAP)
    P.box(x, CY, CWc, CHh, 14, "#ffffff", col, 3)
    P.box(x, CY, CWc, 48, 14, col, top_only=True)
    P.label(x + 18, CY + 10, head, "#ffffff", 21, True)
    for k, (t, s) in enumerate(rows):
        yy = CY + 66 + k * 98
        P.box(x + 16, yy, 6, 74, 3, col)
        P.label(x + 36, yy - 2, t, NAVY, 24, True, CWc - 56)
        P.label(x + 36, yy + 34, s, GREY, 20, False, CWc - 56)

# lịch huấn luyện
TX0, TX1, TY = 120, 1180, 930
xs = {0: TX0, 1000: TX0 + 300, 2000: TX0 + 560, 30000: TX1}
tl = Shape()
tl.rect(TX0, TY, TX1 - TX0, 4)
for s, x in xs.items():
    tl.rect(x - 1.5, TY - 8, 3, 20)
P.add(tl, 0, 0, GREY)
seg = Shape()
seg.rect(TX0, TY - 6, xs[1000] - TX0, 16)
P.add(seg, 0, 0, "#c3cfe0")
seg = Shape()
seg.rect(xs[1000], TY - 6, xs[2000] - xs[1000], 16)
P.add(seg, 0, 0, "#8fb3e3")
seg = Shape()
seg.rect(xs[2000], TY - 6, TX1 - xs[2000], 16)
P.add(seg, 0, 0, BLUE)
# đường λ(t)
LY0, LY1 = TY - 26, TY - 150
lam = Shape()
pts = [(TX0, LY0), (xs[1000], LY0), (xs[2000], LY1), (TX1, LY1)]
for a, b in zip(pts, pts[1:]):
    lam.seg(a[0], a[1], b[0], b[1], 4)
P.add(lam, 0, 0, RED)
P.label(TX1 - 230, LY1 - 34, "λ = 0,1", RED, 22, True)
P.label(TX0 + 8, LY0 - 34, "λ = 0", RED, 20, True)
for s, x in xs.items():
    P.label(x - 30, TY + 18, f"{s:,}".replace(",", "."), GREY, 19, True)
P.label(TX0 + 6, TY + 48, "chỉ loss gốc SplatAD", GREY, 18)
P.label(xs[1000] + 6, TY + 48, "λ tăng dần", GREY, 18)
P.label(xs[2000] + 160, TY + 48, "đủ 5 loss mới, λ = 0,1 (tới bước 30.000)", GREY, 18)
P.label(TX1 + 14, TY - 12, "bước", GREY, 19, True)
P.dump(out)
