"""Sinh thao tác Canva (insert_shape / add_text) để dựng hình 3 nguyên nhân ở slide 5
bằng phần tử gốc của Canva, cùng hình học với make_cause_fig.py.

Ra: cause_ops_p{1,2,3}.json (danh sách operation) và cause_fmt.json (định dạng chữ theo nội dung).
Chạy: python make_cause_canva_ops.py <thư mục ra>
"""
import json, math, sys
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
PAGE = "PBK9Jjh99HC3H5r7"
X0, Y0, S = 60, 270, 1800 / 1860          # vị trí và tỉ lệ của hình cũ trên slide
NAVY, BLUE, TEXT = "#0f3460", "#245095", "#10074b"
RED, GREEN, ROAD, ROAD_D = "#c8553d", "#2e8b57", "#8c9198", "#5f646b"
fmt = {}


def P(i, x, y):
    return X0 + (i * 630 + x) * S, Y0 + (480 - y) * S


class Path:
    def __init__(self):
        self.d, self.xs, self.ys = [], [], []

    def pt(self, x, y):
        self.xs.append(x); self.ys.append(y)

    def line(self, pts):
        for k, (x, y) in enumerate(pts):
            self.d.append(("M" if k == 0 else "L", [x, y])); self.pt(x, y)

    def poly(self, pts):
        self.line(pts); self.d.append(("Z", []))

    def ellipse(self, cx, cy, rx, ry, deg):
        """deg: góc xoay ngược chiều kim đồng hồ (hệ y hướng lên), đổi dấu cho hệ y hướng xuống."""
        r = math.radians(-deg)
        ax, ay = rx * math.cos(r), rx * math.sin(r)
        self.d.append(("M", [cx + ax, cy + ay]))
        self.d.append(("A", [rx, ry, -deg, 1, 1, cx - ax, cy - ay]))
        self.d.append(("A", [rx, ry, -deg, 1, 1, cx + ax, cy + ay]))
        self.d.append(("Z", []))
        hw = math.hypot(rx * math.cos(r), ry * math.sin(r))
        hh = math.hypot(rx * math.sin(r), ry * math.cos(r))
        self.pt(cx - hw, cy - hh); self.pt(cx + hw, cy + hh)

    def circle(self, cx, cy, r):
        self.ellipse(cx, cy, r, r, 0)

    def seg(self, a, b, w):
        """Đoạn thẳng dạng dải tô màu (Canva không vẽ nét của path hở)."""
        (x1, y1), (x2, y2) = a, b
        L = math.hypot(x2 - x1, y2 - y1) or 1e-6
        nx, ny = -(y2 - y1) / L * w / 2, (x2 - x1) / L * w / 2
        self.poly([(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)])

    def dashed(self, a, b, dash, gap, w=2):
        (x1, y1), (x2, y2) = a, b
        L = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / L, (y2 - y1) / L
        t = 0
        while t < L:
            e = min(t + dash, L)
            self.seg((x1 + ux * t, y1 + uy * t), (x1 + ux * e, y1 + uy * e), w)
            t = e + gap

    def op(self, fill=None, stroke=None, sw=0, opacity=None, pad=None):
        pad = (sw / 2 + 1) if pad is None else pad
        bx0, by0 = min(self.xs) - pad, min(self.ys) - pad
        bw, bh = max(self.xs) + pad - bx0, max(self.ys) + pad - by0
        parts = []
        for c, v in self.d:
            if c == "A":
                rx, ry, rot, la, sw_, x, y = v
                parts.append(f"A{rx:.1f} {ry:.1f} {rot:.1f} {la} {sw_} {x - bx0:.1f} {y - by0:.1f}")
            elif c == "Z":
                parts.append("Z")
            else:
                parts.append(f"{c}{v[0] - bx0:.1f} {v[1] - by0:.1f}")
        o = dict(type="insert_shape", page_id=PAGE, top=round(by0, 1), left=round(bx0, 1),
                 width=round(bw, 1), height=round(bh, 1), path=" ".join(parts),
                 view_box_width=round(bw, 1), view_box_height=round(bh, 1))
        if fill: o["color"] = fill
        if stroke: o["stroke_color"] = stroke; o["stroke_weight"] = sw
        if opacity is not None: o["opacity"] = opacity
        return o


def rect(i, x0, y0, x1, y1, **kw):
    p = Path(); a, b = P(i, x0, y1), P(i, x1, y0)
    p.poly([a, (b[0], a[1]), b, (a[0], b[1])])
    rnd = kw.pop("round", None)
    o = p.op(**kw)
    if rnd: o["corner_rounding"] = rnd
    return o


def text(i, s, x, y, size, color, va="center", ha="left", w=520, bold=False, lines=1, lh=1.2):
    X, Y = P(i, x, y); w = w * S
    h = lines * lh * size
    top = {"center": Y - h / 2, "top": Y, "bottom": Y - h}[va]
    left = {"left": X, "center": X - w / 2, "right": X - w}[ha]
    fmt[s] = dict(font_size=size, color=color, font_weight="bold" if bold else "normal", line_height=lh,
                  text_align={"left": "start", "center": "center", "right": "end"}[ha])
    return dict(type="add_text", page_id=PAGE, text=s, top=round(top, 1), left=round(left, 1), width=round(w, 1))


def card(i):
    return rect(i, 4, 4, 596, 476, fill="#ffffff", stroke="#b9d3ee", sw=2, round=22)


def car(i, x, y, s, sensor):
    ops = [rect(i, x, y + 14 * s, x + 120 * s, y + 48 * s, fill=BLUE, round=8)]
    p = Path(); p.poly([P(i, x + 22 * s, y + 48 * s), P(i, x + 38 * s, y + 70 * s), P(i, x + 88 * s, y + 70 * s),
                        P(i, x + 104 * s, y + 48 * s)]); ops.append(p.op(fill=BLUE))
    p = Path()
    for wx in (x + 26 * s, x + 94 * s):
        p.circle(*P(i, wx, y + 13 * s), 13 * s * S)
    ops.append(p.op(fill=NAVY, stroke="#ffffff", sw=1.5))
    if sensor == "lidar":
        ops.append(rect(i, x + 55 * s, y + 70 * s, x + 71 * s, y + 82 * s, fill=NAVY))
        return ops, (x + 63 * s, y + 82 * s)
    ops.append(rect(i, x + 92 * s, y + 52 * s, x + 110 * s, y + 65 * s, fill=NAVY))
    return ops, (x + 110 * s, y + 58 * s)


def arrow2(i, a, b, y, color, sw=1.4, head=8):
    p = Path(); A, B = P(i, a, y), P(i, b, y)
    p.seg((A[0] + head, A[1]), (B[0] - head, B[1]), sw)
    p.poly([A, (A[0] + head, A[1] - head / 2), (A[0] + head, A[1] + head / 2)])
    p.poly([B, (B[0] - head, B[1] - head / 2), (B[0] - head, B[1] + head / 2)])
    return p.op(fill=color)


# ---------------- ô 1 ----------------
i, g, ops = 0, 275, []
ops.append(card(i))
ops.append(rect(i, 20, g - 60, 580, g, fill="#e9ecef"))
ops.append(rect(i, 30, g - 58, 216, g - 2, fill=RED, opacity=0.14))
p = Path(); p.seg(P(i, 20, g), P(i, 580, g), 3); ops.append(p.op(fill=ROAD_D))
c, (sx, sy) = car(i, 30, g, 1.2, "lidar"); ops += c
hits = [228, 272, 330, 410, 525]
p = Path()
for hx in hits: p.seg(P(i, sx, sy), P(i, hx, g), 2)
ops.append(p.op(fill=RED, opacity=0.85))
p = Path()
for hx in hits: p.circle(*P(i, hx, g), 6)
ops.append(p.op(fill=RED, stroke="#ffffff", sw=1.2))
for a, b in ((330, 410), (410, 525)):
    ops.append(arrow2(i, a + 8, b - 8, g - 22, TEXT))
p = Path(); p.circle(*P(i, 48, 160), 6); ops.append(p.op(fill=RED, stroke="#ffffff", sw=1))
ops.append(text(i, "sát xe:\nkhông có tia", 123, g - 30, 20, RED, ha="center", w=200, bold=True, lines=2))
ops.append(text(i, "khe giữa các vòng quét", 424, g - 48, 19, TEXT, ha="center", w=300))
ops.append(text(i, "Một lượt quét lidar, nhìn từ bên hông xe", 300, 452, 20, TEXT, ha="center", w=560))
ops.append(text(i, "điểm lidar chạm đường: chỉ ở đây có giám sát độ sâu", 62, 160, 19, TEXT, w=525))
ops.append(text(i, "→ nhiều vùng mặt đường không được\ngiám sát độ sâu", 300, 95, 20, RED, ha="center",
                w=520, bold=True, lines=2))
json.dump(ops, open(f"{OUT}/cause_ops_p1.json", "w", encoding="utf-8"), ensure_ascii=False)

# ---------------- ô 2 ----------------
i, g, ops = 1, 200, []
ops.append(card(i))
ops.append(rect(i, 20, 40, 580, g, fill="#f1f3f5"))
p = Path(); p.dashed(P(i, 20, g), P(i, 580, g), 12, 7, 2.5); ops.append(p.op(fill=ROAD_D))
c, (cx, cy) = car(i, 22, g, 0.9, "camera"); ops += c
hx, ex = 300, 470
ey = cy + (g - cy) * (ex - cx) / (hx - cx)
p = Path(); p.seg(P(i, cx, cy), P(i, hx, g), 2.5); ops.append(p.op(fill=TEXT))
p = Path(); p.dashed(P(i, hx, g), P(i, ex, ey), 10, 6, 2.5); ops.append(p.op(fill=RED))
p = Path()
for x in range(60, 570, 34): p.ellipse(*P(i, x, g), 20 * S, 6.5 * S, 0)
ops.append(p.op(fill=ROAD, opacity=0.32))
p = Path()
p.ellipse(*P(i, ex - 12, ey + 18), 35 * S, 17 * S, 20)
p.ellipse(*P(i, ex + 40, ey - 6), 28 * S, 14 * S, -15)
ops.append(p.op(fill=ROAD, stroke=ROAD_D, sw=1, opacity=0.95))
p = Path(); p.circle(*P(i, hx, g), 6); ops.append(p.op(fill=GREEN, stroke="#ffffff", sw=1.2))
p = Path(); p.circle(*P(i, ex, ey), 6); ops.append(p.op(fill=RED, stroke="#ffffff", sw=1.2))
for y in (420, 370):
    ops.append(rect(i, 330, y - 16, 364, y + 16, fill=ROAD, round=5))
ops.append(text(i, "mặt đường thật", 572, g + 8, 19, ROAD_D, va="bottom", ha="right", w=220))
ops.append(text(i, "Gaussian mặt đường mờ\n(độ đục trung vị 0,22)", 60, g - 22, 19, ROAD_D, va="top", w=300, lines=2))
ops.append(text(i, "D* đúng", 310, g + 8, 20, GREEN, va="bottom", w=120, bold=True))
ops.append(text(i, "độ sâu render:\nquá xa", ex - 6, ey - 40, 20, RED, va="top", ha="right", w=200, bold=True, lines=2))
ops.append(text(i, "pixel ảnh thật", 376, 420, 19, TEXT, w=200))
ops.append(text(i, "pixel render", 376, 370, 19, TEXT, w=200))
ops.append(text(i, "cùng màu → loss ảnh = 0", 330, 326, 20, GREEN, w=260, bold=True))
ops.append(text(i, "Màu đúng,", 40, 420, 22, GREEN, w=220, bold=True))
ops.append(text(i, "vị trí sai", 40, 388, 22, RED, w=220, bold=True))
json.dump(ops, open(f"{OUT}/cause_ops_p2.json", "w", encoding="utf-8"), ensure_ascii=False)

# ---------------- ô 3 ----------------
i, ops = 2, []
ops.append(card(i))
rng = np.random.default_rng(3)
slope, xs = 8, np.arange(70, 600 - 40, 46)
tan = math.tan(math.radians(slope))


def row(y0, label, color, free):
    out = []
    p = Path(); p.dashed(P(i, 40, y0), P(i, 560, y0 + 520 * tan), 8, 5, 2); out.append(p.op(fill="#b0b5bb"))
    el, ar = Path(), Path()
    for x in xs:
        y = y0 + (x - 40) * tan
        if free:
            a = slope + rng.uniform(-65, 65); h = rng.uniform(14, 30); dy = rng.uniform(-14, 14)
        else:
            a, h, dy = slope, 10, 0
        el.ellipse(*P(i, x, y + dy), 22 * S, h / 2 * S, a)
        n = math.radians(a + 90)
        tx, ty = x + 26 * math.cos(n), y + dy + 26 * math.sin(n)
        A, B = P(i, x, y + dy), P(i, tx, ty)
        ux, uy = (B[0] - A[0]) / 26 / S, (B[1] - A[1]) / 26 / S
        hl, hw = 8, 3.5
        ar.seg(A, (B[0] - ux * hl, B[1] - uy * hl), 1.6)
        ar.poly([B, (B[0] - ux * hl - uy * hw, B[1] - uy * hl + ux * hw),
                 (B[0] - ux * hl + uy * hw, B[1] - uy * hl - ux * hw)])
    out.append(el.op(fill=color, stroke="#ffffff", sw=1, opacity=0.8))
    out.append(ar.op(fill=NAVY))
    out.append(text(i, label, 40, y0 + 92, 22, color, w=540, bold=True))
    return out


ops += row(300, "SplatAD gốc: dày, nghiêng tùy ý", RED, True)
ops += row(80, "Mong muốn: dẹt, nằm theo dốc đường", GREEN, False)
ops.append(text(i, "mũi tên: pháp tuyến của Gaussian", 560, 30, 18, TEXT, va="bottom", ha="right", w=400))
json.dump(ops, open(f"{OUT}/cause_ops_p3.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(fmt, open(f"{OUT}/cause_fmt.json", "w", encoding="utf-8"), ensure_ascii=False)
for k in (1, 2, 3):
    print(k, len(json.load(open(f"{OUT}/cause_ops_p{k}.json", encoding="utf-8"))))
