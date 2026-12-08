"""Thao tác Canva cho slide 11 (Bản đồ độ cao mặt đất): ít chữ, 4 bước có minh hoạ bằng hình khối gốc của Canva,
dưới là bản đồ h(x, y) thật (figs/hm_height.png) cạnh ảnh lidar một lượt quét.
   python make_slide11_canva_ops.py step1            -> canva_results/p11_step1.json
   python make_slide11_canva_ops.py order id1,id2,…  -> canva_results/p11_step2.json (id chữ mới theo thứ tự add_text)"""
import json
import math
import random
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "canva_results"
OUT.mkdir(exist_ok=True)
PID = "PBD0jzTJxcFpY93t"
HM_MEDIA = "MAHc9yBxTRA"
NAVY, BLUE, GREY, LINE, RED, GREEN = "#0f3460", "#245095", "#6b7280", "#b8c9e4", "#c8553d", "#2e8b57"

ops, texts = [], []          # texts: (text, format dict) theo thứ tự add_text


def shape(left, top, w, h, d, color=None, stroke=None, sw=None):
    o = {"type": "insert_shape", "page_id": PID, "top": top, "left": left, "width": w, "height": h,
         "path": d, "view_box_width": w, "view_box_height": h}
    if color:
        o["color"] = color
    if stroke:
        o["stroke_color"], o["stroke_weight"] = stroke, sw or 2
    ops.append(o)


def text(t, left, top, width, fmt):
    ops.append({"type": "add_text", "page_id": PID, "text": t, "top": top, "left": left, "width": width})
    texts.append((t, fmt))


def rrect(w, h, r):
    return (f"M{r} 0L{w - r} 0A{r} {r} 0 0 1 {w} {r}L{w} {h - r}A{r} {r} 0 0 1 {w - r} {h}L{r} {h}"
            f"A{r} {r} 0 0 1 0 {h - r}L0 {r}A{r} {r} 0 0 1 {r} 0Z")


def dots(pts, r):
    return "".join(f"M{x - r:.1f} {y:.1f}A{r} {r} 0 1 0 {x + r:.1f} {y:.1f}A{r} {r} 0 1 0 {x - r:.1f} {y:.1f}Z" for x, y in pts)


def rects(rs):
    return "".join(f"M{x:.1f} {y:.1f}L{x + w:.1f} {y:.1f}L{x + w:.1f} {y + h:.1f}L{x:.1f} {y + h:.1f}Z" for x, y, w, h in rs)


def cross(cx, cy, s, t=3):
    a = t / math.sqrt(2)
    p1 = [(cx - s, cy - s), (cx + s, cy + s)]
    p2 = [(cx - s, cy + s), (cx + s, cy - s)]
    d = ""
    for (x0, y0), (x1, y1) in (p1, p2):
        nx, ny = (y1 - y0), -(x1 - x0)
        L = math.hypot(nx, ny); nx, ny = nx / L * a, ny / L * a
        d += f"M{x0 + nx:.1f} {y0 + ny:.1f}L{x1 + nx:.1f} {y1 + ny:.1f}L{x1 - nx:.1f} {y1 - ny:.1f}L{x0 - nx:.1f} {y0 - ny:.1f}Z"
    return d


T_TITLE = {"font_size": 24, "font_weight": "bold", "color": NAVY, "line_height": 1.2}
T_CAP = {"font_size": 19, "color": GREY, "line_height": 1.3}
T_LAB = {"font_size": 20, "font_weight": "bold", "color": BLUE, "line_height": 1.3}


Y0, H, W, GAP = 318, 292, 405, 52
CAPS = [("Gộp lidar train", "chỉ giữ điểm cách quỹ đạo xe ≤ 40 m"),
        ("Ô 0,5 m: phân vị 10%", "bỏ qua điểm trên xe, cây; ô cần ≥ 3 điểm"),
        ("Loại ô bất thường", "so với mức chung của vùng 4,5 m quanh ô"),
        ("Lấp trống, làm mượt", "ô trống ≤ 3 m lấy ô gần nhất; lọc Gauss")]


def build():
    ops.append({"type": "replace_text", "locator_id": f"{PID}-LBwYMJjbBlP2kCnJ",
                "text": "Dựng một lần từ lidar train, dùng chung cho mọi thành phần phía sau."})
    ops.append({"type": "format_text", "locator_id": f"{PID}-LBwYMJjbBlP2kCnJ",
                "formatting": {"font_size": 30, "list_level": 0, "list_marker": "none", "line_height": 1.4}})
    ops.append({"type": "resize_element", "locator_id": f"{PID}-LBwYMJjbBlP2kCnJ", "width": 1776})
    ops.append({"type": "position_element", "locator_id": f"{PID}-LBwYMJjbBlP2kCnJ", "top": 250, "left": 72})
    ops.append({"type": "delete_element", "locator_id": f"{PID}-LBPtzZ1ZTGmJ6Pf1"})
    ops.append({"type": "delete_element", "locator_id": f"{PID}-LBcDtYD87Mr62Jxm"})

    for i in range(4):
        L = 72 + i * (W + GAP)
        shape(L, Y0, W, H, rrect(W, H, 14), color="#ffffff", stroke=LINE, sw=2)
        shape(L + 18, Y0 + 18, 40, 40, dots([(20, 20)], 20), color=BLUE)
        if i < 3:   # mũi tên sang bước sau
            shape(L + W + 8, Y0 + 132, 36, 22, "M0 8L22 8L22 0L36 11L22 22L22 14L0 14Z", color="#5a7bb0")
    ax, ay = 20, 76       # vùng minh hoạ trong thẻ: (L+20, Y0+76), 365 x 140
    rnd = random.Random(7)

    # --- bước 1: điểm lidar quanh quỹ đạo, dải 40 m
    L = 72 + ax; T = Y0 + ay
    top = lambda x: 22 - 14 * (1 - ((x - 182) / 182) ** 2)
    band = "M0 22C120 3 244 3 365 22L365 108C244 89 120 89 0 108Z"
    shape(L, T, 365, 140, band, color="#dbe8f7")
    shape(L, T, 365, 140, "M0 63.5C120 44.5 244 44.5 365 63.5L365 67.5C244 48.5 120 48.5 0 67.5Z", color=RED)
    pin, pout = [], []
    while len(pin) < 75 or len(pout) < 22:
        x, y = rnd.uniform(6, 359), rnd.uniform(4, 136)
        t = top(x)
        if t + 4 < y < t + 82 and len(pin) < 75 and abs(y - (t + 43)) > 5:
            pin.append((x, y))
        elif (y < t - 3 or y > t + 90) and len(pout) < 22:
            pout.append((x, y))
    shape(L, T, 365, 140, dots(pin, 3), color=BLUE)
    shape(L, T, 365, 140, dots(pout, 3), color="#c3cad6")

    # --- bước 2: nhìn ngang một ô: điểm mặt đất, điểm trên xe; vạch phân vị 10%
    L = 72 + (W + GAP) + ax
    shape(L, T, 365, 140, rects([(0, 126, 365, 3)]), color="#9aa5b8")                       # mặt đất
    shape(L + 95, T, 175, 136, rrect(175, 136, 8), color="#f1f6fc", stroke=LINE, sw=2)      # cột ô
    car = "M20 70C20 58 28 52 40 50L62 30C68 24 76 22 86 22L120 22C130 22 138 26 144 34L156 50C168 52 176 58 176 70L176 92L20 92Z"
    shape(L + 85, T, 200, 140, car, color="#e3e7ee")
    hi = [(rnd.uniform(118, 250), rnd.uniform(26, 92)) for _ in range(16)]
    gr = [(rnd.uniform(108, 258), rnd.uniform(112, 122)) for _ in range(14)]
    shape(L, T, 365, 140, dots(hi, 3.2), color="#9aa5b8")
    shape(L, T, 365, 140, dots(gr, 3.2), color=BLUE)
    shape(L, T, 365, 140, dots([(190, 131)], 3.2), color="#9aa5b8")                         # nhiễu dưới đất
    shape(L, T, 365, 140, rects([(85, 115.5, 195, 3)]), color=RED)
    text("p10", L + 288, T + 103, 60, {"font_size": 18, "font_weight": "bold", "color": RED, "line_height": 1.2})

    # --- bước 3: cột độ cao các ô; hai ô lệch bị loại
    L = 72 + 2 * (W + GAP) + ax
    base = 136
    tops = [74, 72, 71, 18, 70, 69, 70, 68, 124, 67, 66]
    good, bad = [], []
    for k, tp in enumerate(tops):
        r = (6 + k * 32.5, tp, 26, base - tp)
        (bad if k in (3, 8) else good).append(r)
    shape(L, T, 365, 140, rects(good), color="#8fb3e3")
    shape(L, T, 365, 140, rects(bad), color="#efb5a8")
    shape(L, T, 365, 140, rects([(2 + 18 * j, 69.5, 11, 3) for j in range(20)]), color=GREEN)  # mức tham chiếu
    shape(L, T, 365, 140, cross(6 + 3 * 32.5 + 13, 40, 11) + cross(6 + 8 * 32.5 + 13, 104, 11), color=RED)

    # --- bước 4: bậc thang có chỗ trống -> lấp -> làm mượt
    L = 72 + 3 * (W + GAP) + ax
    tops = [86, 86, 86, 86, None, None, 56, 56, 56, 56, 56]
    xs = [6 + k * 32.5 for k in range(11)]
    shape(L, T, 365, 140, rects([(x, t, 26, base - t) for x, t in zip(xs, tops) if t]), color="#c3d4ea")
    shape(L, T, 365, 140, rects([(xs[4], 86, 26, base - 86), (xs[5], 56, 26, base - 56)]), color="#e6eef8")
    # đường cong mượt (dày 4 px) đi qua đỉnh cột
    pts = [(x + 13, 86 - 30 / (1 + math.exp(-(x + 13 - 165) / 22))) for x in [i * 13.24 for i in range(26)]]
    up = " ".join(f"L{x:.1f} {y - 2:.1f}" for x, y in pts)
    dn = " ".join(f"L{x:.1f} {y + 2:.1f}" for x, y in reversed(pts))
    shape(L, T, 365, 140, f"M{pts[0][0]:.1f} {pts[0][1] - 2:.1f}" + up[up.index('L', 1):] + " " + dn + "Z", color=BLUE)

    # chữ trong thẻ: số, tiêu đề, chú thích
    for i, (ttl, cap) in enumerate(CAPS):
        Lc = 72 + i * (W + GAP)
        text(str(i + 1), Lc + 18, Y0 + 25, 40, {"font_size": 22, "font_weight": "bold", "color": "#ffffff",
                                               "text_align": "center", "line_height": 1.2})
        text(ttl, Lc + 72, Y0 + 24, 320, T_TITLE)
        text(cap, Lc + 20, Y0 + 226, 365, T_CAP)

    # hàng dưới: bản đồ thật + lidar một lượt
    ops.append({"type": "insert_fill", "page_id": PID, "asset_type": "image", "asset_id": HM_MEDIA,
                "alt_text": "Bản đồ độ cao h(x, y) của scene 084 nhìn từ trên xuống, đường đỏ là quỹ đạo xe",
                "top": 668, "left": 72, "width": 1000, "height": 375})
    ops.append({"type": "position_element", "locator_id": f"{PID}-LBt4zglFbmrdsJvs", "top": 676, "left": 1120})
    text("KẾT QUẢ: h(x, y) PHỦ KÍN VÙNG QUANH XE", 72, 634, 1000, T_LAB)
    text("LIDAR MỘT LƯỢT QUÉT: CHỈ VÀI VẠCH THƯA", 1120, 634, 700, T_LAB)
    ops.append({"type": "replace_speaker_notes", "page_id": PID, "notes": NOTES})


NOTES = """Mọi thành phần phía sau đều dựa vào một bản đồ độ cao mặt đất h(x, y), dựng một lần trước khi train.

Bốn bước, theo hình:
1. Gộp lidar của các frame train về cùng hệ toạ độ, chỉ giữ điểm trong 40 m quanh quỹ đạo xe (dải xanh quanh đường đỏ).
2. Chia mặt đất thành lưới ô 0,5 × 0,5 m. Trong mỗi ô, sắp điểm theo độ cao và lấy phân vị 10% (vạch đỏ). Điểm trên xe, cây, cột nằm cao hơn nên bị bỏ qua. Ô cần ít nhất 3 điểm.
3. So mỗi ô với mức chung của vùng 4,5 m xung quanh: ô cao hơn 0,3 m hoặc thấp hơn 0,5 m so với mức đó thì bị loại (hai cột đỏ).
4. Ô trống cách ô có dữ liệu không quá 3 m thì lấy độ cao ô gần nhất, rồi làm mượt bằng bộ lọc Gauss. Chi tiết làm mượt ở slide sau.

Hàng dưới: bên trái là bản đồ thật của scene 084, nhìn từ trên xuống, đường đỏ là quỹ đạo xe. Bên phải là lidar của một lượt quét chiếu lên ảnh: trên mặt đường chỉ có vài vạch thưa. Bản đồ phủ kín cả vùng lidar không quét tới, nên dùng được cho mọi pixel đường."""


if __name__ == "__main__":
    mode = sys.argv[1]
    build()
    if mode == "step1":
        (OUT / "p11_step1.json").write_text(json.dumps(ops, ensure_ascii=True))
        (OUT / "p11_texts.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
        print(len(ops), "ops,", len(texts), "texts")
    else:
        ids = sys.argv[2].split(",")
        assert len(ids) == len(texts), (len(ids), len(texts))
        s2 = [{"type": "format_text", "locator_id": f"{PID}-{i}", "formatting": f} for i, (_, f) in zip(ids, texts)]
        (OUT / "p11_step2.json").write_text(json.dumps(s2, ensure_ascii=True))
        print(len(s2), "format ops")
