"""Bản 2: hình 3 nguyên nhân ở slide 5, dựng bằng phần tử gốc Canva.

Mỗi ô dùng toạ độ cục bộ của thẻ (x sang phải, y xuống dưới, gốc ở góc trái trên thẻ).
Ra: v2_p{1,2,3}.json (operation Canva), v2_fmt.json (định dạng chữ), v2_preview.svg/png (xem trước).
Chạy: python make_cause_canva_v2.py <thư mục ra> <ảnh slide hiện tại để làm nền xem trước>
"""
import base64, json, math, sys
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
BG = sys.argv[2] if len(sys.argv) > 2 else None
PAGE = "PBK9Jjh99HC3H5r7"
CARDS = [(61.9, 271.9), (671.5, 271.9), (1281.2, 271.9)]
CW, CH = 576.9, 460.8
NAVY, BLUE, TEXT = "#0f3460", "#245095", "#10074b"
RED, GREEN, ROAD, ROAD_D = "#c8553d", "#2e8b57", "#8c9198", "#5f646b"
GREY = "#6b7280"
fmt, svg = {}, []


class Path:
    def __init__(self, i):
        self.ox, self.oy = CARDS[i]
        self.d, self.xs, self.ys = [], [], []

    def _p(self, x, y):
        X, Y = self.ox + x, self.oy + y
        self.xs.append(X); self.ys.append(Y)
        return X, Y

    def poly(self, pts):
        for k, (x, y) in enumerate(pts):
            self.d.append(("M" if k == 0 else "L", self._p(x, y)))
        self.d.append(("Z", None))
        return self

    def ellipse(self, cx, cy, rx, ry, deg=0):
        """deg: xoay theo chiều kim đồng hồ trên màn hình."""
        r = math.radians(deg)
        ax, ay = rx * math.cos(r), rx * math.sin(r)
        self.d.append(("M", self._p(cx + ax, cy + ay)))
        self.d.append(("A", (rx, ry, deg, 1, 1, *self._p(cx - ax, cy - ay))))
        self.d.append(("A", (rx, ry, deg, 1, 1, *self._p(cx + ax, cy + ay))))
        self.d.append(("Z", None))
        hw = math.hypot(rx * math.cos(r), ry * math.sin(r)); hh = math.hypot(rx * math.sin(r), ry * math.cos(r))
        self._p(cx - hw, cy - hh); self._p(cx + hw, cy + hh)
        return self

    def circle(self, cx, cy, r):
        return self.ellipse(cx, cy, r, r)

    def seg(self, a, b, w):
        (x1, y1), (x2, y2) = a, b
        L = math.hypot(x2 - x1, y2 - y1) or 1e-6
        nx, ny = -(y2 - y1) / L * w / 2, (x2 - x1) / L * w / 2
        return self.poly([(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)])

    def dashed(self, a, b, dash, gap, w):
        (x1, y1), (x2, y2) = a, b
        L = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / L, (y2 - y1) / L
        t = 0
        while t < L:
            e = min(t + dash, L)
            self.seg((x1 + ux * t, y1 + uy * t), (x1 + ux * e, y1 + uy * e), w)
            t = e + gap
        return self

    def arrow(self, a, b, w, hl, hw):
        (x1, y1), (x2, y2) = a, b
        L = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / L, (y2 - y1) / L
        bx, by = x2 - ux * hl, y2 - uy * hl
        self.seg(a, (bx + ux * 1, by + uy * 1), w)
        return self.poly([b, (bx - uy * hw, by + ux * hw), (bx + uy * hw, by - ux * hw)])

    def band(self, cx, cy, r, w, t1, t2):
        """Cung tròn dày w (dải kín), góc độ t1→t2 (< 180°)."""
        ro, ri = r + w / 2, r - w / 2
        c = lambda rr, t: (cx + rr * math.cos(math.radians(t)), cy + rr * math.sin(math.radians(t)))
        self.d.append(("M", self._p(*c(ro, t1))))
        self.d.append(("A", (ro, ro, 0, 0, 1, *self._p(*c(ro, t2)))))
        self.d.append(("L", self._p(*c(ri, t2))))
        self.d.append(("A", (ri, ri, 0, 0, 0, *self._p(*c(ri, t1)))))
        self.d.append(("Z", None))
        for t in np.linspace(t1, t2, 9):
            self._p(*c(ro, t))
        return self

    def op(self, fill, stroke=None, sw=0, opacity=None, rnd=None):
        pad = sw / 2 + 1
        bx0, by0 = min(self.xs) - pad, min(self.ys) - pad
        bw, bh = max(self.xs) + pad - bx0, max(self.ys) + pad - by0
        parts = []
        for c, v in self.d:
            if c == "A":
                rx, ry, rot, la, s, x, y = v
                parts.append(f"A{rx:.1f} {ry:.1f} {rot:.1f} {la} {s} {x - bx0:.1f} {y - by0:.1f}")
            elif c == "Z":
                parts.append("Z")
            else:
                parts.append(f"{c}{v[0] - bx0:.1f} {v[1] - by0:.1f}")
        d = " ".join(parts)
        o = dict(type="insert_shape", page_id=PAGE, top=round(by0, 1), left=round(bx0, 1), width=round(bw, 1),
                 height=round(bh, 1), path=d, view_box_width=round(bw, 1), view_box_height=round(bh, 1), color=fill)
        if stroke: o["stroke_color"] = stroke; o["stroke_weight"] = sw
        if opacity is not None: o["opacity"] = opacity
        if rnd: o["corner_rounding"] = rnd
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        svg.append(f'<path transform="translate({bx0:.1f},{by0:.1f})" d="{d}" fill="{fill}"{st}'
                   f' opacity="{1 if opacity is None else opacity}"/>')
        return o


def rect(i, x0, y0, x1, y1, fill, rnd=None, **kw):
    p = Path(i).poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    if rnd:  # xem trước: vẽ bo góc bằng rect svg
        ox, oy = CARDS[i]
        st = f' stroke="{kw["stroke"]}" stroke-width="{kw["sw"]}"' if kw.get("stroke") else ""
        svg.append(f'<rect x="{ox + x0}" y="{oy + y0}" width="{x1 - x0}" height="{y1 - y0}" rx="{rnd}" fill="{fill}"{st}/>')
        n = len(svg); o = p.op(fill, rnd=rnd, **kw); svg.pop(n)
        return o
    return p.op(fill, **kw)


def text(i, s, x, y, size, color, ha="left", va="top", w=400, bold=False, lh=1.2):
    """(x, y): điểm neo trong thẻ; va theo hộp chữ."""
    ox, oy = CARDS[i]
    lines = s.split("\n"); h = len(lines) * lh * size
    top = {"top": y, "center": y - h / 2, "bottom": y - h}[va]
    left = {"left": x, "center": x - w / 2, "right": x - w}[ha]
    fmt[s] = dict(font_size=size, color=color, font_weight="bold" if bold else "normal", line_height=lh,
                  text_align={"left": "start", "center": "center", "right": "end"}[ha])
    anchor = {"left": "start", "center": "middle", "right": "end"}[ha]
    ax = ox + {"left": left, "center": left + w / 2, "right": left + w}[ha]
    for k, ln in enumerate(lines):
        by = oy + top + (k + 0.5) * lh * size + 0.35 * size
        svg.append(f'<text x="{ax:.1f}" y="{by:.1f}" font-family="Arial" font-size="{size}" fill="{color}"'
                   f' text-anchor="{anchor}" font-weight="{"bold" if bold else "normal"}">{ln}</text>')
    return dict(type="add_text", page_id=PAGE, text=s, top=round(oy + top, 1), left=round(ox + left, 1), width=round(w, 1))


def card(i):
    return rect(i, 0, 0, CW, CH, "#ffffff", rnd=22, stroke="#b9d3ee", sw=2)


def runs(ok, ts):
    out, cur = [], []
    for t, k in zip(ts, ok):
        if k: cur.append(t)
        elif cur: out.append(cur); cur = []
    if cur: out.append(cur)
    # nối vòng qua 360°
    if len(out) > 1 and out[0][0] == ts[0] and out[-1][-1] == ts[-1]:
        out[0] = [t - 360 for t in out[-1]] + out[0]; out.pop()
    return out


# ============ ô 1: tia lidar và tia camera (nhìn ngang) ============
i, ops = 0, [card(0)]
G, s, x0 = 372, 1.6, 22                              # mặt đường, tỉ lệ xe, mép trái xe
LID = (x0 + 63 * s, G - 84 * s)                      # đầu lidar trên nóc
CAM = (x0 + 124 * s, G - 62 * s)                     # camera trước kính
ops.append(rect(i, 18, G, CW - 18, CH - 20, "#eceef1"))
ops.append(Path(i).seg((18, G), (CW - 18, G), 4).op(ROAD_D))
# tia lidar (vẽ trước để nằm sau thân xe)
L_HITS, C_HITS = [300, 420, 540], [358, 480]
p = Path(i)
for hx in L_HITS: p.seg(LID, (hx, G), 3.5)
ops.append(p.op(GREEN))
# xe nhìn ngang
ops.append(rect(i, x0, G - 50 * s, x0 + 120 * s, G - 16 * s, BLUE, rnd=8))
ops.append(Path(i).poly([(x0 + 22 * s, G - 50 * s), (x0 + 38 * s, G - 74 * s), (x0 + 88 * s, G - 74 * s),
                         (x0 + 104 * s, G - 50 * s)]).op(BLUE))
p = Path(i); p.circle(x0 + 26 * s, G - 14 * s, 13 * s); p.circle(x0 + 94 * s, G - 14 * s, 13 * s)
ops.append(p.op(NAVY, stroke="#ffffff", sw=2))
ops.append(rect(i, x0 + 53 * s, G - 90 * s, x0 + 73 * s, G - 74 * s, NAVY, rnd=3))
ops.append(rect(i, x0 + 104 * s, G - 70 * s, x0 + 124 * s, G - 54 * s, NAVY, rnd=3))
# điểm lidar gộp nhiều frame: phủ dày trên mặt đường
p = Path(i)
for x in range(244, int(CW) - 26, 13): p.circle(x, G, 3.5)
ops.append(p.op(GREEN, opacity=0.55))
# tia camera
p = Path(i)
for hx in C_HITS: p.dashed(CAM, (hx, G), 11, 7, 3.5)
ops.append(p.op(RED))
p = Path(i)
for hx in L_HITS: p.circle(hx, G, 8)
ops.append(p.op(GREEN, stroke="#ffffff", sw=2))
p = Path(i)
for hx in C_HITS: p.circle(hx, G, 8)
ops.append(p.op(RED, stroke="#ffffff", sw=2))
# nhãn
ops.append(text(i, "Nhìn ngang", 22, 22, 22, GREY))
ops.append(Path(i).seg((24, 76), (64, 76), 4).op(GREEN))
ops.append(text(i, "tia lidar: có loss độ sâu", 74, 76, 22, TEXT, va="center", w=480))
ops.append(Path(i).dashed((24, 114), (64, 114), 11, 7, 4).op(RED))
ops.append(text(i, "tia camera: không có loss độ sâu", 74, 114, 22, RED, va="center", w=480, bold=True))
ops.append(text(i, "điểm lidar gộp nhiều frame: phủ dày", 380, G + 20, 20, GREY, ha="center", w=400))
json.dump(ops, open(f"{OUT}/v2_p1.json", "w", encoding="utf-8"), ensure_ascii=False)

# ============ ô 2: mặt cắt dọc ============
i, ops = 1, [card(1)]
G = 300                                              # mặt đường
ops.append(rect(i, 18, G, CW - 18, CH - 20, "#eceef1"))
p = Path(i).seg((18, G), (CW - 18, G), 4); ops.append(p.op(ROAD_D))
# xe nhìn ngang + camera
x0 = 30
ops.append(rect(i, x0, G - 50, x0 + 120, G - 16, BLUE, rnd=8))
ops.append(Path(i).poly([(x0 + 22, G - 50), (x0 + 38, G - 74), (x0 + 88, G - 74), (x0 + 104, G - 50)]).op(BLUE))
p = Path(i); p.circle(x0 + 26, G - 14, 13); p.circle(x0 + 94, G - 14, 13); ops.append(p.op(NAVY, stroke="#ffffff", sw=2))
ops.append(rect(i, x0 + 104, G - 70, x0 + 124, G - 54, NAVY, rnd=3))
cam = (x0 + 124, G - 62)
P_ = (300, G); k = (P_[1] - cam[1]) / (P_[0] - cam[0]); Q = (472, G + k * (472 - 300))
# lớp Gaussian mặt đường mờ
p = Path(i)
for x in range(48, int(CW) - 30, 36): p.ellipse(x, G, 24, 8)
ops.append(p.op(ROAD, opacity=0.35))
# nhiều Gaussian cùng màu nằm dọc tia camera, phía sau mặt đường
ray_y = lambda x: G + k * (x - P_[0])
p = Path(i)
for gx, rx, ry, a in ((338, 22, 10, 28), (380, 26, 12, -18), (424, 24, 11, 34), (Q[0], 34, 15, -10), (522, 26, 12, 22)):
    p.ellipse(gx, ray_y(gx), rx, ry, a)
ops.append(p.op(ROAD, stroke=ROAD_D, sw=1.5, opacity=0.9))
# tia camera
ops.append(Path(i).seg(cam, P_, 4).op(NAVY))
ops.append(Path(i).dashed(P_, (548, ray_y(548)), 12, 7, 4).op(RED))
ops.append(Path(i).circle(*P_, 9).op(GREEN, stroke="#ffffff", sw=2))
ops.append(Path(i).circle(*Q, 9).op(RED, stroke="#ffffff", sw=2))
# hai ô màu bằng nhau
SW_, sx, sy = 56, 300, 52
ops.append(rect(i, sx, sy, sx + SW_, sy + SW_, ROAD, rnd=8))
ops.append(rect(i, sx + 112, sy, sx + 112 + SW_, sy + SW_, ROAD, rnd=8))
p = Path(i); p.seg((sx + 70, sy + 22), (sx + 98, sy + 22), 5); p.seg((sx + 70, sy + 34), (sx + 98, sy + 34), 5)
ops.append(p.op(TEXT))
ops.append(text(i, "ảnh thật", sx + SW_ / 2, sy + SW_ + 6, 20, TEXT, ha="center", w=120))
ops.append(text(i, "render", sx + 112 + SW_ / 2, sy + SW_ + 6, 20, TEXT, ha="center", w=120))
ops.append(text(i, "✓ màu khớp", sx + 84, sy + SW_ + 40, 24, GREEN, ha="center", w=260, bold=True))
ops.append(text(i, "độ sâu đúng", P_[0] + 14, G - 12, 22, GREEN, va="bottom", w=170, bold=True))
ops.append(text(i, "✗ độ sâu render: quá xa", Q[0] - 14, Q[1] + 26, 22, RED, ha="right", w=300, bold=True))
json.dump(ops, open(f"{OUT}/v2_p2.json", "w", encoding="utf-8"), ensure_ascii=False)

# ============ ô 3: hình dạng Gaussian ============
i, ops = 2, [card(2)]
rng = np.random.default_rng(7)
slope = 0; tn = math.tan(math.radians(slope))
xs = np.linspace(70, CW - 70, 6)


def row(y0, free, color):
    out = []
    yl = lambda x: y0 - (x - 30) * tn
    out.append(Path(i).dashed((30, yl(30)), (CW - 30, yl(CW - 30)), 10, 7, 3).op("#b0b5bb"))
    el, ar = Path(i), Path(i)
    for x in xs:
        if free:
            a = -slope + rng.choice([-1, 1]) * rng.uniform(25, 60); ry = rng.uniform(15, 22); dy = rng.uniform(-10, 10)
        else:
            a, ry, dy = -slope, 6, 0
        cx, cy = x, yl(x) + dy
        el.ellipse(cx, cy, 40, ry, a)
        n = math.radians(a - 90)
        ar.arrow((cx, cy), (cx + 44 * math.cos(n), cy + 44 * math.sin(n)), 3, 13, 7)
    out.append(el.op(color, stroke="#ffffff", sw=1.5, opacity=0.85))
    out.append(ar.op(NAVY))
    return out


ops.append(text(i, "✗ Hiện tại: dày, nghiêng lung tung", 26, 24, 24, RED, w=530, bold=True))
ops += row(170, True, RED)
ops.append(text(i, "✓ Cần có: dẹt, nằm theo mặt đường", 26, 240, 24, GREEN, w=530, bold=True))
ops += row(380, False, GREEN)
ops.append(text(i, "mũi tên = pháp tuyến", CW - 24, CH - 16, 20, GREY, ha="right", va="bottom", w=300))
json.dump(ops, open(f"{OUT}/v2_p3.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(fmt, open(f"{OUT}/v2_fmt.json", "w", encoding="utf-8"), ensure_ascii=False)

# ============ xem trước ============
head = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1920" height="1080">'
bg = ""
if BG:
    b64 = base64.b64encode(open(BG, "rb").read()).decode()
    bg = f'<image x="0" y="0" width="1920" height="1080" xlink:href="data:image/png;base64,{b64}"/>'
open(f"{OUT}/v2_preview.svg", "w", encoding="utf-8").write(head + bg + "".join(svg) + "</svg>")
for k in (1, 2, 3):
    print(k, len(json.load(open(f"{OUT}/v2_p{k}.json", encoding="utf-8"))))
