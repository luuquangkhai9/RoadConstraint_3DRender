"""Slide 8 (Khoảng trống) – bản 2: bố cục hội tụ.
Trái: 2 dải nhỏ (Hướng 1–2, Hướng 3) -> ngoặc gom -> Phải: thẻ lớn "Đề tài"
với minh hoạ mặt đường phẳng tự nhiên (phẳng cục bộ, theo dốc, không ép một độ cao).

Cách dùng: python make_gap_slide8_v2.py <outdir>
Ra: v2_shapes.json (insert_shape), v2_texts.json (nhãn chữ + định dạng)
"""
import json
import math
import sys

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from make_gap_slide8 import Shape, rrect_path, PAGE  # noqa: E402  (tái dùng helper)

NAVY, BLUE, TEXT = "#0f3460", "#245095", "#10074b"
RED, GREEN, GREY = "#c8553d", "#2e8b57", "#6b7280"
ROAD, ROAD_D = "#8c9198", "#5f646b"
G_FILL, PANEL_BG, CARD_S = "#8fb3e3", "#f1f6fc", "#b8c9e4"
RAY = "#9aa5b5"

ops, texts = [], []


def box(x, y, w, h, r, color, stroke=None, sw=None, top_only=False):
    o = {"type": "insert_shape", "page_id": PAGE, "top": y, "left": x, "width": w, "height": h,
         "path": rrect_path(w, h, r, top_only), "view_box_width": w, "view_box_height": h, "color": color}
    if stroke:
        o["stroke_color"], o["stroke_weight"] = stroke, sw
    ops.append(o)


def label(x, y, t, color=GREY, size=18, bold=False, width=None, italic=False):
    texts.append({"text": t, "top": round(y, 1), "left": round(x, 1), "color": color, "size": size,
                  "bold": bold, "width": width, "italic": italic})


def camera(s, x, y):
    s.rect(x, y, 34, 24).poly([(x + 34, y + 6), (x + 50, y - 2), (x + 50, y + 26), (x + 34, y + 18)])
    return (x + 50, y + 12)


def check(ox, oy):
    return Shape().seg(0, 12, 9, 22, 5).seg(9, 22, 26, 2, 5).op(ox, oy, GREEN)


def cross(ox, oy):
    return Shape().seg(2, 2, 22, 22, 5).seg(22, 2, 2, 22, 5).op(ox, oy, RED)


# ================= Dải trái =================
LX, LW, LH = 76, 760, 318
ROWS = [292, 638]
PW, PH = 400, 206


def strip(y, tag, title, items):
    box(LX, y, LW, LH, 14, "#ffffff", CARD_S, 2)
    box(LX, y + 18, 6, LH - 36, 3, NAVY)                       # vạch nhấn trái
    label(LX + 32, y + 14, tag, BLUE, 18, True)
    label(LX + 32, y + 38, title, NAVY, 28, True)
    box(LX + 32, y + 92, PW, PH, 10, PANEL_BG)
    tx = LX + 32 + PW + 30
    for k, (ok, t) in enumerate(items):
        ty = y + 100 + k * 100
        ops.append(check(tx, ty + 4) if ok else cross(tx + 1, ty + 4))
        label(tx + 40, ty, t, TEXT, 22, False, LX + LW - (tx + 40) - 18)
    return LX + 32, y + 92


# --- Hướng 1–2 ---
ox, oy = strip(ROWS[0], "HƯỚNG 1–2", "Ràng buộc hình học",
               [(True, "Hạt đường dẹt, nằm trên mặt đường"),
                (False, "Không giám sát độ sâu render")])
ops.append(Shape().rect(20, 150, 364, 14).op(ox, oy, ROAD))
fl, nr = Shape(), Shape()
for gx in (196, 240, 284, 328, 372):
    fl.ellipse(gx, 144, 20, 5)
    nr.arrow(gx, 138, gx, 84, 3, 10)
ops.append(fl.op(ox, oy, G_FILL, 0.9, BLUE, 2))
ops.append(nr.op(ox, oy, NAVY))
cam = Shape()
O = camera(cam, 16, 34)
ops.append(cam.op(ox, oy, NAVY))
ops.append(Shape().seg(O[0], O[1], 134, 136, 2).op(ox, oy, RAY))
ops.append(Shape().circle(140, 142, 13).op(ox, oy, "#ffffff", None, GREY, 2))
label(ox + 134, oy + 130, "?", GREY, 20, True)
label(ox + 60, oy + 174, "độ sâu render: không được kiểm", GREY, 18)

# --- Hướng 3 ---
ox, oy = strip(ROWS[1], "HƯỚNG 3", "Giám sát độ sâu",
               [(True, "Có độ sâu dày cho mọi pixel"),
                (False, "Áp cho toàn ảnh, hoặc ép đường về một độ cao")])
ops.append(Shape().rect(50, 150, 334, 14).op(ox, oy, ROAD))
ops.append(Shape().rect(318, 40, 64, 110).op(ox, oy, "#b9c3d1", None, ROAD_D, 2))
ops.append(Shape().rect(266, 124, 7, 26).op(ox, oy, "#8a6b4f"))
ops.append(Shape().circle(269, 110, 17).op(ox, oy, "#7fb08a"))
cam = Shape()
O = camera(cam, 14, 56)
ops.append(cam.op(ox, oy, NAVY))
hits = [(100, 150), (148, 150), (200, 150), (244, 150), (254, 110), (318, 62), (318, 112)]
rays, dots = Shape(), Shape()
for hx, hy in hits:
    rays.seg(O[0], O[1], hx, hy, 1.6)
    dots.circle(hx, hy, 6)
ops.append(rays.op(ox, oy, RAY))
ops.append(dots.op(ox, oy, RED))
label(ox + 110, oy + 174, "độ sâu ở mọi pixel", RED, 18, True)

# ================= Ngoặc gom -> thẻ phải =================
RX, RY, RW, RH = 940, 292, 904, 664
ya, yb = ROWS[0] + LH / 2, ROWS[1] + LH / 2
ym = (ya + yb) / 2
br = Shape()
br.seg(LX + LW + 6, ya, 876, ya, 5).seg(LX + LW + 6, yb, 876, yb, 5).seg(876, ya - 2.5, 876, yb + 2.5, 5)
ops.append(br.op(0, 0, NAVY))
ops.append(Shape().arrow(876, ym, RX - 8, ym, 9, 24).op(0, 0, GREEN))

# ================= Thẻ Đề tài =================
box(RX, RY, RW, RH, 16, "#ffffff", GREEN, 3)
box(RX, RY, RW, 86, 16, GREEN, top_only=True)
label(RX + 28, RY + 12, "ĐỀ TÀI", "#d4f0de", 18, True)
label(RX + 28, RY + 38, "Kết hợp cả hai, cho riêng mặt đường", "#ffffff", 30, True)
IX, IY, IW, IH = RX + 24, RY + 108, RW - 48, 318
box(IX, IY, IW, IH, 10, PANEL_BG)


def yt(x):
    """Mép trên mặt đường thật: chuyển dốc mềm từ thấp (trái) lên cao (phải)."""
    t = min(max((x - 30) / 790, 0), 1)
    return 252 - 72 * (1 - math.cos(math.pi * t)) / 2


def slope(x):
    t = min(max((x - 30) / 790, 0), 1)
    return -72 * math.pi / (2 * 790) * math.sin(math.pi * t)


XS = [30 + i * 10 for i in range(80)]
top = [(x, yt(x)) for x in XS]
ops.append(Shape().poly(top + [(x, y + 20) for x, y in reversed(top)]).op(IX, IY, ROAD))

# đường ngang "một độ cao chung" (nét đứt)
MEAN = 216
dash = Shape()
for x in range(30, 820, 22):
    dash.rect(x, MEAN - 1.5, 12, 3)
ops.append(dash.op(IX, IY, GREY, 0.8))
label(IX + 590, IY + MEAN + 8, "không ép về một độ cao chung", GREY, 17, False, None, True)

# điểm lidar trên mặt đường thật
lid = Shape()
for x in range(40, 820, 20):
    lid.circle(x, yt(x) + 3, 3)
ops.append(lid.op(IX, IY, TEXT))

# hạt Gauss dẹt, nối liền, nghiêng theo mặt đường tại chỗ
gs, nr = Shape(), Shape()
GX = [372 + i * 44 for i in range(10)]
for i, gx in enumerate(GX):
    a = math.atan(slope(gx))
    nx, ny = math.sin(a), -math.cos(a)
    gs.ellipse(gx + nx * 5, yt(gx) + ny * 5, 24, 5, math.degrees(a))
    if i % 2 == 0:
        bx, by = gx + nx * 12, yt(gx) + ny * 12
        nr.arrow(bx, by, bx + nx * 52, by + ny * 52, 3, 11)
ops.append(gs.op(IX, IY, G_FILL, 0.9, BLUE, 2))
ops.append(nr.op(IX, IY, NAVY))
label(IX + 430, IY + 64, "phẳng cục bộ, theo dốc tự nhiên", BLUE, 19, True)

# camera + tia tới pixel đường, khớp với điểm lidar
cam = Shape()
O = camera(cam, 34, 46)
ops.append(cam.op(IX, IY, NAVY))
HX = (130, 200, 270)
rays, ring = Shape(), Shape()
for hx in HX:
    rays.seg(O[0], O[1], hx, yt(hx), 1.8)
    ring.circle(hx, yt(hx), 8)
ops.append(rays.op(IX, IY, RAY))
ops.append(ring.op(IX, IY, GREEN, 0.9))
label(IX + 40, IY + 284, "độ sâu pixel đường ↔ điểm lidar", GREEN, 18, True)

# hai mục tiêu
GY = IY + IH + 26
for k, (head, sub) in enumerate([
        ("Độ sâu mặt đường chính xác hơn",
         "giám sát độ sâu render của pixel đường bằng lidar"),
        ("Hạt đường phẳng, bám sát mặt đường thật",
         "phẳng trong từng vùng nhỏ, vẫn theo dốc và độ nghiêng tự nhiên")]):
    y = GY + k * 92
    ops.append(check(RX + 30, y + 6))
    label(RX + 72, y, head, TEXT, 26, True)
    label(RX + 72, y + 38, sub, GREY, 20)

out = sys.argv[1] if len(sys.argv) > 1 else "."
json.dump(ops, open(f"{out}/v2_shapes.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(texts, open(f"{out}/v2_texts.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(ops), "shapes,", len(texts), "labels")
