"""Slide 12 (phân đoạn mặt đường + độ sâu đích D*): thay khối gạch đầu dòng bên trái bằng 3 thẻ bước,
mỗi thẻ có hình vẽ bằng hình khối Canva. Giữ nguyên hai ảnh thật bên phải (mặt nạ SegFormer, bản đồ D*).
   1. Phân đoạn mặt đường: khung ảnh, mặt nạ gốc + phần giữ lại sau khi cắt mép.
   2. Kéo tia tìm D*: nhìn ngang, camera -> tia -> cắt bề mặt bản đồ độ cao.
   3. Bỏ phiếu ô mặt đường: lưới nhìn từ trên, chấm xanh lá/đỏ là phiếu, ô đa số 'đường' tô xanh.
In danh sách op Canva (JSON) ra canva_results/p12_ops.json.
   python road_geometry/presentation/make_slide12_ops.py"""
import json, math, random
from pathlib import Path

PID = "PB3gH7KqkJ6j8gyM"
CX, CW, CH, GAP, Y0 = 72, 1023, 215, 15, 262          # thẻ
IL, IW, IH = 455, 625, 185                            # vùng hình trong thẻ (lệch trái trang, cao)
NAVY, BLUE, LBLUE, PALE, GREY, GREEN, RED = "#0f3460", "#245095", "#8fb3e3", "#dbe8f7", "#c3cad6", "#2e8b57", "#c8553d"


def rect(x, y, w, h): return f"M{x:.1f} {y:.1f}L{x+w:.1f} {y:.1f}L{x+w:.1f} {y+h:.1f}L{x:.1f} {y+h:.1f}Z"
def circ(cx, cy, r): return f"M{cx-r:.1f} {cy:.1f}A{r} {r} 0 1 0 {cx+r:.1f} {cy:.1f}A{r} {r} 0 1 0 {cx-r:.1f} {cy:.1f}Z"
def poly(pts): return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + "Z"


def seg(x1, y1, x2, y2, w):
    dx, dy = x2 - x1, y2 - y1
    n = math.hypot(dx, dy); nx, ny = -dy / n * w / 2, dx / n * w / 2
    return poly([(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)])


ops, texts = [], []


def shape(path, color, top, left, w, h):
    ops.append(dict(type="insert_shape", page_id=PID, top=top, left=left, width=w, height=h, path=path,
                    view_box_width=w, view_box_height=h, color=color))


def ill(path, color, k):   # hình trong vùng minh hoạ của thẻ k
    shape(path, color, Y0 + k * (CH + GAP) + 15, IL, IW, IH)


def text(s, top, left, width, style):
    ops.append(dict(type="add_text", page_id=PID, text=s, top=top, left=left, width=width))
    texts.append((s, style))


card = ("M14 0L{a} 0A14 14 0 0 1 {w} 14L{w} {b}A14 14 0 0 1 {a} {h}L14 {h}A14 14 0 0 1 0 {b}L0 14A14 14 0 0 1 14 0Z"
        .format(a=CW - 14, w=CW, b=CH - 14, h=CH))
TITLES = ["Phân đoạn mặt đường", "Kéo tia tìm độ sâu D*", "Bỏ phiếu ô mặt đường"]
CAPS = ["SegFormer tách pixel đường; cắt bớt mép để không lẫn vỉa hè, chân xe",
        "tia từ camera qua pixel đường cắt bản đồ độ cao; khoảng cách tới điểm cắt là D*",
        "mỗi tia bỏ phiếu cho ô nó chạm; ô đa số \"đường\" dùng để chọn Gaussian cho loss hình học"]
for k in range(3):
    y = Y0 + k * (CH + GAP)
    ops.append(dict(type="insert_shape", page_id=PID, top=y, left=CX, width=CW, height=CH, path=card,
                    view_box_width=CW, view_box_height=CH, color="#ffffff", stroke_color="#b8c9e4", stroke_weight=2))
    shape(circ(20, 20, 20), BLUE, y + 18, 90, 40, 40)
    text(str(k + 1), y + 25, 90, 40, "num")
    text(TITLES[k], y + 22, 144, 300, "title")
    text(CAPS[k], y + 76, 92, 340, "cap")

# ---- thẻ 1: khung ảnh + mặt nạ
fx, fy, fw, fh, hz = 60, 8, 320, 170, 80
ill(rect(fx, fy, fw, hz), PALE, 0)
ill(rect(fx, fy + hz, fw, fh - hz), GREY, 0)
ill(poly([(fx + 140, fy + hz), (fx + 180, fy + hz), (fx + fw - 10, fy + fh), (fx + 10, fy + fh)]), LBLUE, 0)
ill(poly([(fx + 148, fy + hz + 8), (fx + 172, fy + hz + 8), (fx + fw - 45, fy + fh), (fx + 45, fy + fh)]), BLUE, 0)
ill(rect(fx + 238, fy + 112, 56, 34) + rect(fx + 230, fy + 128, 72, 22), "#6b7280", 0)   # xe đỗ sát mép
ill(rect(fx - 1.5, fy - 1.5, fw + 3, 3) + rect(fx - 1.5, fy + fh - 1.5, fw + 3, 3)
    + rect(fx - 1.5, fy - 1.5, 3, fh + 3) + rect(fx + fw - 1.5, fy - 1.5, 3, fh + 3), NAVY, 0)
ill(rect(420, 52, 22, 22), LBLUE, 0)
ill(rect(420, 104, 22, 22), BLUE, 0)
t0 = Y0 + 15
text("mặt nạ gốc", t0 + 51, IL + 452, 170, "leg")
text("giữ lại sau khi cắt mép", t0 + 96, IL + 452, 170, "leg")

# ---- thẻ 2: nhìn ngang
def g(x): return 140 + 7 * math.sin(x / 70) + 4 * math.sin(x / 23)
xs = [10 + i * 6 for i in range(101)]
top_edge = [(x, g(x)) for x in xs]
ill(poly(top_edge + [(xs[-1], 182), (xs[0], 182)]), GREY, 1)
band = [(x, g(x) - 1.8) for x in xs] + [(x, g(x) + 1.8) for x in reversed(xs)]
ill(poly(band), BLUE, 1)
cam = (70, 42)
ill(rect(44, 30, 34, 24) + poly([(78, 36), (90, 30), (90, 54), (78, 48)]), NAVY, 1)
ill(rect(55, 54, 4, 86), "#6b7280", 1)                                             # cột gắn camera (xe)
ill("".join(seg(90, 42, x, g(x), 1.6) for x in (190, 290, 560)), LBLUE, 1)
hx = 420
ill(seg(90, 42, hx, g(hx), 3.2), RED, 1)
ill(circ(hx, g(hx), 6), RED, 1)
t1 = Y0 + (CH + GAP) + 15
text("camera", t1 + 58, IL + 18, 90, "leg")
text("D*", t1 + 52, IL + 262, 60, "dstar")
text("bản đồ độ cao h(x, y)", t1 + 150, IL + 430, 190, "legb")

# ---- thẻ 3: lưới bỏ phiếu
random.seed(7)
X0, YY0, C, NC, NR = 30, 12, 32, 10, 5
road = lambda c, r: 1 <= r <= 3 and not (c >= 8 and r == 1)
fill, grn, red = "", "", ""
for c in range(NC):
    for r in range(NR):
        x, y = X0 + c * C, YY0 + r * C
        if (c, r) in {(0, 0), (9, 4), (5, 0)}:
            continue                                       # ô không có tia nào
        n = random.choice([3, 4])
        isr = road(c, r)
        nr = n - (1 if random.random() < 0.35 else 0) if isr else (1 if random.random() < 0.3 else 0)
        if isr:
            fill += rect(x, y, C, C)
        for i in range(n):
            px, py = x + 7 + (i % 2) * 16 + random.uniform(-2, 2), y + 9 + (i // 2) * 13 + random.uniform(-2, 2)
            if i < nr: grn += circ(px, py, 3)
            else: red += circ(px, py, 3)
ill(rect(X0, YY0, NC * C, NR * C), "#f4f7fb", 2)
ill(fill, "#c3d4ea", 2)
lw = 1.2
ill("".join(rect(X0 + i * C - lw / 2, YY0, lw, NR * C) for i in range(NC + 1))
    + "".join(rect(X0, YY0 + j * C - lw / 2, NC * C, lw) for j in range(NR + 1)), LBLUE, 2)
ill(grn, GREEN, 2)
ill(red, RED, 2)
ill(circ(386, 44, 6), GREEN, 2)
ill(circ(386, 92, 6), RED, 2)
ill(rect(377, 131, 18, 18), "#c3d4ea", 2)
t2 = Y0 + 2 * (CH + GAP) + 15
text("phiếu \"đường\"", t2 + 32, IL + 402, 220, "leg")
text("phiếu \"không phải đường\"", t2 + 80, IL + 402, 220, "leg")
text("ô mặt đường (đa số)", t2 + 128, IL + 402, 220, "leg")

out = Path(__file__).resolve().parent / "canva_results"
json.dump({"ops": ops, "texts": texts}, open(out / "p12_ops.json", "w", encoding="utf-8"), ensure_ascii=False)
print(json.dumps(ops, ensure_ascii=False))
