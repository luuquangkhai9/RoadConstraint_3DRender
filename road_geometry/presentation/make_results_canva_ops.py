"""Sinh thao tác Canva cho phần Kết quả theo r13 (deck DAHc2DYgCY4).
Ra: canva_results/<key>_step1.json (xoá/thay chữ/chèn ảnh/hình/thêm chữ) và <key>_texts.json (định dạng cho chữ mới).
Sau khi chạy step1, lấy id phần tử chữ mới theo thứ tự rồi sinh step2 bằng: python make_results_canva_ops.py fmt <key> <resp.json>
   python road_geometry/presentation/make_results_canva_ops.py"""
import json, sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "canva_results"
OUT.mkdir(exist_ok=True)
NAVY, BLUE, TEXT, RED, GREEN, GREY = "#0f3460", "#245095", "#10074b", "#c8553d", "#2e8b57", "#6b7280"
CORAL, LIGHT, GRID = "#e8957f", "#8fb3e3", "#c3cfe0"
M = {l.split()[0]: l.split()[1] for l in open(Path(__file__).parent / "figs_results_r13/media_ids.txt")}
PG = {21: "PB15svzG5X1vF6ND", 22: "PB4pQ8KTbJVG6tpZ", 23: "PB6CPxhKjlRc8FBp", 25: "PBLHgYWCXByCWNp3",
      26: "PBLV1Mt6gHhBQ7hm", 27: "PBMc5Pg4dDCJTvHN", 28: "PBZR3Hkpbjxjdv9W", 29: "PBL3t7YFvCdjB4xb",
      31: "PBQcq1HWp014gnPj", 32: "PBdhzhrv12b1bCpJ", 33: "PByS0qqMQ6yNwzKw", 35: "PBPs71ZyRfyz59r7"}


def f(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


class Page:
    def __init__(self, key, pid):
        self.key, self.pid, self.pre, self.img, self.shp, self.txt = key, pid, [], [], [], []

    def L(self, e):
        return f"{self.pid}-{e}"

    def delete(self, *ids):
        self.pre += [{"type": "delete_element", "locator_id": self.L(i)} for i in ids]

    def replace(self, i, text):
        self.pre.append({"type": "replace_text", "locator_id": self.L(i), "text": text})

    def far(self, i, a, b):
        self.pre.append({"type": "find_and_replace_text", "locator_id": self.L(i), "find_text": a, "replace_text": b})

    def move(self, i, top, left):
        self.pre.append({"type": "position_element", "locator_id": self.L(i), "top": top, "left": left})

    def width(self, i, w):
        self.pre.append({"type": "resize_element", "locator_id": self.L(i), "width": w})

    def fmt(self, i, **k):
        self.pre.append({"type": "format_text", "locator_id": self.L(i), "formatting": k})

    def image(self, name, left, top, width, height, alt):
        self.img.append({"type": "insert_fill", "page_id": self.pid, "asset_type": "image", "asset_id": M[name],
                         "alt_text": alt, "left": left, "top": top, "width": width, "height": height})

    def rect(self, x, y, w, h, color, opacity=None, r=0, stroke=None):
        w, h = max(w, 1), max(h, 1)
        if r:
            d = (f"M{r} 0L{f(w - r)} 0A{r} {r} 0 0 1 {f(w)} {r}L{f(w)} {f(h - r)}A{r} {r} 0 0 1 {f(w - r)} {f(h)}"
                 f"L{r} {f(h)}A{r} {r} 0 0 1 0 {f(h - r)}L0 {r}A{r} {r} 0 0 1 {r} 0Z")
        else:
            d = f"M0 0L{f(w)} 0L{f(w)} {f(h)}L0 {f(h)}Z"
        o = {"type": "insert_shape", "page_id": self.pid, "top": round(y, 1), "left": round(x, 1), "width": round(w, 1),
             "height": round(h, 1), "path": d, "view_box_width": round(w, 1), "view_box_height": round(h, 1), "color": color}
        if opacity is not None:
            o["opacity"] = opacity
        if stroke:
            o["stroke_color"], o["stroke_weight"] = stroke, 2
        self.shp.append(o)

    def path(self, d, x, y, w, h, color):
        self.shp.append({"type": "insert_shape", "page_id": self.pid, "top": round(y, 1), "left": round(x, 1),
                         "width": round(w, 1), "height": round(h, 1), "path": d, "view_box_width": round(w, 1),
                         "view_box_height": round(h, 1), "color": color})

    def polyline(self, pts, wid, color, dot=0):
        """Đường gấp khúc dày `wid` (đa giác) + chấm tròn bán kính `dot` tại mỗi điểm."""
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        pad = max(wid, dot) + 2
        x0, y0 = min(xs) - pad, min(ys) - pad
        w, h = max(xs) - x0 + pad, max(ys) - y0 + pad
        P = [(x - x0, y - y0) for x, y in pts]
        up, dn = [], []
        import math
        for i in range(len(P)):
            a = P[max(i - 1, 0)]; b = P[min(i + 1, len(P) - 1)]
            dx, dy = b[0] - a[0], b[1] - a[1]; n = math.hypot(dx, dy)
            nx, ny = -dy / n * wid / 2, dx / n * wid / 2
            up.append((P[i][0] + nx, P[i][1] + ny)); dn.append((P[i][0] - nx, P[i][1] - ny))
        ring = up + dn[::-1]
        d = "M" + "L".join(f"{f(x)} {f(y)}" for x, y in ring) + "Z"
        for x, y in P if dot else []:
            d += f"M{f(x - dot)} {f(y)}A{dot} {dot} 0 1 0 {f(x + dot)} {f(y)}A{dot} {dot} 0 1 0 {f(x - dot)} {f(y)}Z"
        self.path(d, x0, y0, w, h, color)

    def text(self, s, left, top, width=None, size=24, color=TEXT, bold=False, align="start", italic=False, lh=1.3):
        self.txt.append({"text": s, "left": round(left, 1), "top": round(top, 1), "width": round(width, 1) if width else None,
                         "size": size, "color": color, "bold": bold, "align": align, "italic": italic, "lh": lh})

    def save(self):
        adds = []
        for t in self.txt:
            o = {"type": "add_text", "page_id": self.pid, "text": t["text"], "top": t["top"], "left": t["left"]}
            if t["width"]:
                o["width"] = t["width"]
            adds.append(o)
        ops = self.pre + self.img + self.shp + adds
        json.dump(ops, open(OUT / f"{self.key}_step1.json", "w", encoding="utf-8"), ensure_ascii=False)
        json.dump(self.txt, open(OUT / f"{self.key}_texts.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(self.key, len(ops), "ops,", len(self.txt), "texts")


def build():
    # ---------- 21: video SplatAD gốc (giữ), sửa tiêu đề ----------
    p = Page("p21", PG[21])
    p.replace("LBZ8LgPDBgMwXl74", "Render scene 084 (PandaSet) bằng SplatAD gốc")
    p.replace("LB8FLGPbMJw3JYBL", "SplatAD gốc")
    p.save()

    # ---------- 22: base và r13 ở vị trí thật ----------
    p = Page("p22", PG[22])
    p.delete("LBlc2nLwtNwccBmC", "LB0SZvKtq4b43Pg6")
    p.replace("LBDVxJjRQyGYTYW8", "SplatAD gốc và phương pháp đề xuất ở vị trí camera thật")
    p.width("LBDVxJjRQyGYTYW8", 1700)
    GX, GY, GW = 300, 240, 1530
    tw, gap = GW * 960 / 2904, GW * 12 / 2904
    th = tw * 540 / 960
    p.image("grid_render.jpg", GX, GY, GW, GW * 1092 / 2904, "Ảnh render, độ sâu render và sai số độ sâu mặt đường của SplatAD gốc và phương pháp đề xuất, camera trước")
    for c, s in enumerate(("Ảnh render", "Độ sâu render", "Sai số độ sâu mặt đường")):
        p.text(s, GX + c * (tw + gap), 192, tw, 26, NAVY, True, "center")
    for r, (name, val) in enumerate((("SplatAD gốc", "19,8%"), ("Đề xuất", "0,0%"))):
        cy = GY + r * (th + gap) + th / 2
        p.text(name, 72, cy - 52, 215, 28, TEXT, True)
        p.text(f"Bad₁₅ khung này:\n{val}", 72, cy - 8, 215, 22, GREY)
    bx, by, bw = GX + (tw + gap) + 33, GY + 2 * th + gap + 18, 440
    p.image("cb_depth.png", bx, by, bw, 16, "Thang màu độ sâu 1 đến 80 m")
    for d, x in ((1, 0), (5, .564), (20, .805), (80, 1)):
        al = "start" if x == 0 else ("end" if x == 1 else "center")
        lx = bx + x * bw - (0 if x == 0 else (70 if x == 1 else 35))
        p.text(f"{d} m", lx, by + 20, 70, 20, GREY, False, al)
    ex = GX + 2 * (tw + gap) + 33
    p.image("cb_err.png", ex, by, bw, 16, "Thang màu sai số độ sâu từ âm 30% đến dương 30%")
    p.text("−30%: báo gần", ex, by + 20, 180, 20, BLUE)
    p.text("0", ex + bw / 2 - 30, by + 20, 60, 20, GREY, False, "center")
    p.text("+30%: báo xa", ex + bw - 180, by + 20, 180, 20, RED, False, "end")
    p.text("Camera trước, frame eval 10 (không dùng để train)", GX, by - 2, 500, 20, GREY)
    p.text("Ảnh render của hai mô hình gần như giống nhau; khác biệt nằm ở độ sâu: SplatAD gốc báo xa trên nhiều mảng "
           "đường (đỏ), đề xuất khớp độ sâu tham chiếu (trắng).", 72, 900, 1700, 28, TEXT)
    p.save()

    # ---------- 23: metric, bỏ AbsRel ----------
    p = Page("p23", PG[23])
    p.far("LB0mLRsbKKGybl43", "với độ sâu tham chiếu trên các pixel mặt đường, bằng hai chỉ số:",
          "với độ sâu tham chiếu D* trên các pixel mặt đường:")
    p.far("LB0mLRsbKKGybl43", "AbsRel: sai số tương đối trung bình. Chỉ số cho biết trung bình mỗi pixel sai bao nhiêu phần trăm.",
          "Đo ở vị trí camera thật và khi dịch camera ngang ±2, ±3 m (dịch làn).")
    p.delete("LB4FppHLWlHVX7CJ")
    p.move("LBnDlcgypv3Xw2sS", 384, 142)
    p.move("LBnKVJX0qBBWNQsq", 384, 760)
    p.save()

    # ---------- 25: bảng tổng quan ----------
    p = Page("p25", PG[25])
    T = "LB7fYGSvQHkjS7Xv"
    cells = {"A2": "SplatAD gốc", "A3": "Đề xuất",
             "B1": "Bad₁₅ ↓ 0–10 / 10–20 / 20–40 m (%)", "B2": "62,6 / 55,1 / 41,6", "B3": "0,1 / 2,8 / 2,9",
             "C1": "Bad₁₅ dịch làn ↓ (%)", "C2": "67,9", "C3": "7,8",
             "D3": "0,33", "E3": "4,6", "F3": "24,20", "G3": "0,703", "H3": "0,277", "I3": "82,4 / 98,9", "J3": "99,4"}
    for c, s in cells.items():
        p.replace(f"{T}-{c}", s)
    p.replace("LBtygdnMrH4XTDfX",
              "Độ sâu mặt đường ở vị trí thật: pixel sai quá 15% giảm từ 42–63% xuống dưới 3% ở mọi khoảng cách.\n"
              "Dịch làn (54 góc nhìn): tỉ lệ pixel sai trung bình giảm từ 67,9% xuống 7,8%.\n"
              "Đường phẳng: lồi lõm 8,5 → 0,33 cm; lệch pháp tuyến 62° → 4,6°.\n"
              "Chất lượng ảnh: PSNR, SSIM tăng nhẹ, LPIPS xấu hơn nhẹ (+0,015); FID ngoại suy tốt hơn hoặc ngang.")
    p.save()

    # ---------- 26: Bad15 theo khoảng cách (biểu đồ gốc Canva) ----------
    p = Page("p26", PG[26])
    p.delete("LB7hn4pmB7P9RZfw")
    p.replace("LBvxc8rJGV0sQtxT", "Kết quả đánh giá")
    p.replace("LBnpMhgJv52p9qXZ", "Độ sâu mặt đường theo khoảng cách")
    p.replace("LBXk3fzclZw3fxw1",
              "SplatAD gốc sai 28–88% pixel đường ở mọi khoảng cách, nặng nhất ở 5–10 m của hai camera bên.\n"
              "Đề xuất: ≤ 0,2% trong 0–10 m; còn sót ở xa của camera phải (10–20 m: 7,8%; 20–40 m: 4,9%).")
    p.move("LBXk3fzclZw3fxw1", 795, 70)
    p.width("LBXk3fzclZw3fxw1", 1720)
    p.fmt("LBXk3fzclZw3fxw1", font_size=34)
    data = {"Camera trước": [None, (45.0, 0.0), (28.4, 0.0), (27.5, 0.7)],
            "Camera trái": [(68.8, 0.0), (87.7, 0.2), (69.5, 0.5), (48.5, 3.0)],
            "Camera phải": [(54.5, 0.1), (83.6, 0.2), (67.3, 7.8), (48.8, 4.9)]}
    Y0, K, PW = 700, 4.1, 520
    for j, (cam, vals) in enumerate(data.items()):
        x0 = 120 + j * 590
        p.rect(x0, Y0 - 100 * K, PW, 2, GRID); p.rect(x0, Y0 - 50 * K, PW, 2, GRID)
        p.text(cam, x0, 222, PW, 26, NAVY, True, "center")
        for i, v in enumerate(vals):
            cx = x0 + 65 + 130 * i
            p.text(("0–5 m", "5–10 m", "10–20 m", "20–40 m")[i], cx - 65, Y0 + 10, 130, 20, GREY, False, "center")
            if v is None:
                p.text("không có\npixel đường", cx - 60, Y0 - 62, 120, 16, GREY, False, "center")
                continue
            for k, (val, col, tc) in enumerate(((v[0], CORAL, RED), (v[1], BLUE, BLUE))):
                h = max(val * K, 3)
                bx = cx - 48 + k * 52
                p.rect(bx, Y0 - h, 44, h, col)
                p.text(f"{val:.1f}".replace(".", ","), bx - 18, Y0 - h - 30, 80, 20, tc, k == 1, "center")
        p.rect(x0, Y0, PW, 3, GREY)
    for v in (0, 50, 100):
        p.text(f"{v}%", 40, Y0 - v * K - 12, 70, 18, GREY, False, "end")
    p.rect(1330, 160, 22, 22, CORAL); p.text("SplatAD gốc", 1360, 152, None, 24, TEXT)
    p.rect(1560, 160, 22, 22, BLUE); p.text("Đề xuất", 1590, 152, None, 24, TEXT)
    p.save()

    # ---------- 27: hình học bề mặt (gộp 27 + 28 cũ) ----------
    p = Page("p27", PG[27])
    p.delete("LB5TmHRHl8zyP6NW", "LBZNS8GyGC6qLvW5")
    p.replace("LB5myrG07jM6TdgF", "Hình học bề mặt render: độ cao và pháp tuyến")
    p.width("LB5myrG07jM6TdgF", 1400)
    GX, GY, GW = 290, 250, 1180
    tw, gap = GW * 960 / 1932, GW * 12 / 1932
    th = tw * 310 / 960
    p.image("grid_geo.jpg", GX, GY, GW, GW * 632 / 1932, "Độ lệch độ cao và lệch pháp tuyến của bề mặt render, SplatAD gốc và phương pháp đề xuất")
    p.text("Độ cao render − mặt đất thật (δ)", GX, 205, tw, 26, NAVY, True, "center")
    p.text("Lệch pháp tuyến (θ)", GX + tw + gap, 205, tw, 26, NAVY, True, "center")
    for r, name in enumerate(("SplatAD gốc", "Đề xuất")):
        p.text(name, 72, GY + r * (th + gap) + th / 2 - 20, 210, 28, TEXT, True)
    by = GY + 2 * th + gap + 18
    bx = GX + 73
    p.image("cb_dz.png", bx, by, 440, 16, "Thang màu độ lệch độ cao từ âm 20 cm đến dương 20 cm")
    p.text("−20 cm: thấp hơn", bx, by + 20, 200, 20, BLUE)
    p.text("0", bx + 190, by + 20, 60, 20, GREY, False, "center")
    p.text("+20 cm: cao hơn", bx + 240, by + 20, 200, 20, RED, False, "end")
    nx = GX + tw + gap + 73
    p.image("cb_ne.png", nx, by, 440, 16, "Thang màu lệch pháp tuyến từ 0 đến 30 độ")
    p.text("0°", nx, by + 20, 60, 20, GREY)
    p.text("15°", nx + 190, by + 20, 60, 20, GREY, False, "center")
    p.text("≥ 30°", nx + 340, by + 20, 100, 20, GREY, False, "end")
    p.rect(1500, 235, 360, 400, "#ffffff", r=14, stroke="#b8c9e4")
    for i, (lab, val) in enumerate((("Lệch độ cao, trung vị", "34,7 → 1,4 cm"), ("Lệch độ cao, p90", "594 → 5,4 cm"),
                                    ("Lồi lõm R, trung vị", "8,51 → 0,33 cm"), ("Lệch pháp tuyến θ, trung vị", "62,2° → 4,6°"))):
        p.text(lab, 1522, 252 + i * 88, 320, 20, GREY)
        p.text(val, 1522, 278 + i * 88, 320, 32, NAVY, True)
    p.text("SplatAD gốc → đề xuất; 3 camera, 1–30 m, frame eval", 1500, 645, 360, 18, GREY)
    p.replace("LBnRSl3BCgJKw4vq",
              "SplatAD gốc: bề mặt render nằm thấp hơn mặt đất thật trên diện rộng (xanh đậm), Gaussian nghiêng gần như "
              "ngẫu nhiên (vàng = lệch ≥ 30°).\n"
              "Đề xuất: bề mặt bám sát mặt đất thật (gần trắng), Gaussian nằm áp theo mặt đường; phần lệch còn lại tập trung ở mép vùng đường.")
    p.move("LBnRSl3BCgJKw4vq", 745, 72)
    p.width("LBnRSl3BCgJKw4vq", 1720)
    p.fmt("LBnRSl3BCgJKw4vq", font_size=32)
    p.save()

    # ---------- 28: dịch làn (thay slide đường phẳng cũ) ----------
    p = Page("p28", PG[28])
    p.delete("LBnJXhNHQdbjjHM7", "LB7t0lwf60bzQqvy", "LBHzK1JtgyPkLx0W")
    p.replace("LB8HmGc8jXpt3s6H", "Dịch làn: độ sâu mặt đường ở góc nhìn chưa thấy")
    p.width("LB8HmGc8jXpt3s6H", 1400)
    GX, GY, GW = 250, 245, 1040
    tw, gap = GW * 960 / 2904, GW * 12 / 2904
    th = tw * 370 / 960
    p.image("grid_lane.jpg", GX, GY, GW, GW * 1134 / 2904, "Sai số độ sâu mặt đường của SplatAD gốc, bản đầu và đề xuất khi dịch camera phải sang trái 0, 2 và 3 m")
    for c, s in enumerate(("Vị trí thật", "Dịch trái 2 m", "Dịch trái 3 m")):
        p.text(s, GX + c * (tw + gap), 205, tw, 24, NAVY, True, "center")
    vals = (("SplatAD gốc", ("78,8", "84,8", "86,6")), ("Bản đầu", ("1,0", "100", "99,5")), ("Đề xuất", ("0,5", "0,6", "20,0")))
    for r, (name, vs) in enumerate(vals):
        top = GY + r * (th + gap)
        p.text(name, 72, top + th / 2 - 18, 170, 24, TEXT, True)
        for c, v in enumerate(vs):
            p.text(f"{v}%", GX + c * (tw + gap) + 8, top + 4, 120, 22, "#ffffff", True)
    p.text("(chưa có loss độ rộng,\ncamera ảo)", 72, GY + (th + gap) + th / 2 + 12, 175, 15, GREY)
    by = GY + 3 * th + 2 * gap + 14
    p.image("cb_err.png", GX + 300, by, 440, 14, "Thang màu sai số độ sâu")
    p.text("−30%: báo gần", GX + 300, by + 17, 180, 18, BLUE)
    p.text("0", GX + 490, by + 17, 60, 18, GREY, False, "center")
    p.text("+30%: báo xa", GX + 560, by + 17, 180, 18, RED, False, "end")
    p.text("Camera phải, frame eval 0 (đầu cảnh)", GX, by + 42, 700, 18, GREY)
    # biểu đồ đường: Bad15 theo mức dịch (r1, r13), thang 0-10%
    p.text("Bad₁₅ theo mức dịch, 3 camera (%)", 1340, 205, 510, 22, NAVY, True)
    X = [1410 + i * 135 for i in range(4)]
    YB, KK = 520, 26
    for v in (0, 5, 10):
        p.rect(1400, YB - v * KK - 1, 430, 2, GREY if v == 0 else GRID)
        p.text(str(v), 1340, YB - v * KK - 11, 50, 16, GREY, False, "end")
    r1 = (0.9, 1.8, 4.0, 7.6); r13 = (0.6, 0.5, 1.3, 2.2)
    p.polyline([(x, YB - v * KK) for x, v in zip(X, r1)], 4, GREY, 6)
    p.polyline([(x, YB - v * KK) for x, v in zip(X, r13)], 4, BLUE, 6)
    p.text("7,6", X[3] - 30, YB - 7.6 * KK - 32, 60, 18, GREY, True, "center")
    p.text("2,2", X[3] - 30, YB - 2.2 * KK - 32, 60, 18, BLUE, True, "center")
    for i, x in enumerate(X):
        p.text(f"{i} m", x - 30, YB + 6, 60, 16, GREY, False, "center")
    p.rect(1345, 568, 26, 4, GREY); p.text("Bản đầu", 1378, 556, None, 18, TEXT)
    p.rect(1500, 568, 26, 4, BLUE); p.text("Đề xuất", 1533, 556, None, 18, TEXT)
    p.text("SplatAD gốc: 59,0 → 65,4% (ngoài thang)", 1345, 584, 505, 16, GREY)
    # bảng 54 góc nhìn
    p.text("54 góc nhìn (3 camera, dịch 0, ±2, ±3 m)", 1345, 620, 505, 18, NAVY, True)
    for k, h in enumerate(("Gốc", "Bản đầu", "Đề xuất")):
        p.text(h, 1555 + k * 98, 648, 95, 17, TEXT, True, "center")
    rows = (("Bad₁₅ trung bình", "67,9", "16,6", "7,8"), ("Trung vị", "74,8", "2,3", "0,8"), ("Số góc sai > 50%", "43", "8", "3"))
    for i, row in enumerate(rows):
        p.text(row[0], 1345, 674 + i * 26, 210, 17, TEXT)
        for k in range(3):
            p.text(row[k + 1], 1555 + k * 98, 674 + i * 26, 95, 17, BLUE if k == 2 else TEXT, k == 2, "center")
    p.replace("LBZsZrYf9kyyR7H5",
              "Bản đầu đúng ở vị trí thật nhưng báo gần gần như toàn bộ mặt đường khi dịch 2–3 m ở đầu cảnh: Gaussian mặt "
              "đường quá rộng, nhìn xiên thì độ sâu theo tâm lệch về phía camera.\n"
              "Đề xuất giữ độ sâu đúng ở góc dịch; lệch độ cao p90 khi dịch 3 m: 672 cm (gốc) → 21 cm (bản đầu) → 9 cm.")
    p.move("LBZsZrYf9kyyR7H5", 785, 72)
    p.width("LBZsZrYf9kyyR7H5", 1720)
    p.fmt("LBZsZrYf9kyyR7H5", font_size=30)
    p.save()

    # ---------- 29: chất lượng ảnh và góc nhìn ngoại suy ----------
    p = Page("p29", PG[29])
    p.delete("LBbfCysLPSpqbS9s", "LBLxj57rsmMDfHk1", "LBm0sypWn2Tp2jLX", "LBDHfQpjYhBCkjZ6", "LBKpWggQK0qfRjS3", "LBknDqJxmRjYYnkz")
    p.move("LBQx7g7tmCRYVBsw", 132, 72)
    GX, GY, GW = 250, 245, 1000
    tw, gap = GW * 960 / 1932, GW * 12 / 1932
    th = tw * 540 / 960
    p.image("grid_nvs.jpg", GX, GY, GW, GW * 1092 / 1932, "Ảnh render của SplatAD gốc và phương pháp đề xuất khi dịch camera trước sang phải và sang trái 3 m")
    p.text("Dịch phải 3 m", GX, 205, tw, 24, NAVY, True, "center")
    p.text("Dịch trái 3 m", GX + tw + gap, 205, tw, 24, NAVY, True, "center")
    for r, name in enumerate(("SplatAD gốc", "Đề xuất")):
        p.text(name, 72, GY + r * (th + gap) + th / 2 - 20, 170, 26, TEXT, True)
    p.text("Camera trước, frame eval 10: góc nhìn không có ảnh thật", GX, GY + 2 * th + gap + 10, GW, 18, GREY)
    p.rect(1295, 200, 565, 600, "#ffffff", r=14, stroke="#b8c9e4")
    p.text("Chỉ số", 1318, 218, 280, 22, NAVY, True)
    p.text("Gốc", 1600, 218, 110, 22, NAVY, True, "center")
    p.text("Đề xuất", 1715, 218, 130, 22, NAVY, True, "center")
    p.rect(1315, 256, 525, 2, GRID)
    rows = (("PSNR ↑", "24,17", "24,20"), ("SSIM ↑", "0,699", "0,703"), ("LPIPS ↓", "0,262", "0,277"),
            ("PSNR vùng đường ↑", "28,18", "28,51"), ("FID dịch làn 2 m ↓", "82,8", "82,4"),
            ("FID dịch làn 3 m ↓", "101,9", "98,9"), ("FID nâng camera 1 m ↓", "102,2", "99,4"),
            ("FID dịch xe ↓", "68,7", "69,8"), ("FID xoay xe ↓", "73,0", "73,2"))
    better = {0: 1, 1: 1, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1, 7: 0, 8: 0}
    for i, (lab, a, b) in enumerate(rows):
        y = 268 + i * 48 + (10 if i >= 4 else 0)
        p.text(lab, 1318, y, 285, 22, TEXT)
        p.text(a, 1600, y, 110, 22, TEXT, better[i] == 0, "center")
        p.text(b, 1715, y, 130, 22, BLUE, better[i] == 1, "center")
    p.rect(1315, 268 + 4 * 48 - 2, 525, 2, GRID)
    p.text("Đậm = tốt hơn. Chỉ số ảnh tính trên mọi ảnh eval của 6 camera.", 1318, 728, 525, 17, GREY)
    p.text("Ảnh gần như không đổi: PSNR, SSIM, FID dịch làn và nâng camera ngang hoặc tốt hơn; LPIPS xấu hơn 0,015 "
           "(xem phần Hạn chế).", 72, 880, 1700, 28, TEXT)
    p.save()

    # ---------- 31: LPIPS ----------
    p = Page("p31", PG[31])
    p.delete("LBknnmqqJKFWbsQX")
    p.replace("LB62gTcNrk6hX5CW", "Mặt đường mịn hơn, LPIPS xấu hơn nhẹ")
    tw = 1776 * 880 / 2664
    p.image("texture.jpg", 72, 290, 1776, 1776 * 280 / 2664, "Phóng to vân mặt đường: ảnh thật, SplatAD gốc và phương pháp đề xuất")
    for c, s in enumerate(("Ảnh thật", "SplatAD gốc", "Đề xuất")):
        p.text(s, 72 + c * (tw + 1776 * 12 / 2664), 245, tw, 24, NAVY, True, "center")
    p.text("Phóng to 2× vùng đường gần xe, camera trước, frame eval 10", 72, 490, 1000, 18, GREY)
    p.replace("LByY3cS78yDKNnsM",
              "LPIPS toàn ảnh: 0,262 → 0,277 (+0,015); riêng vùng đường: 0,105 → 0,121. PSNR vùng đường vẫn tăng "
              "(28,18 → 28,51 dB).\n"
              "Nguyên nhân dự đoán: LPIPS nhạy với vân và chi tiết nhỏ. Các loss hình học ép Gaussian mặt đường dẹt, "
              "nằm áp mặt đường và nhỏ lại, nên vân mặt đường mịn đi.")
    p.move("LByY3cS78yDKNnsM", 560, 72)
    p.width("LByY3cS78yDKNnsM", 1720)
    p.fmt("LByY3cS78yDKNnsM", font_size=34)
    p.save()

    # ---------- 32: dịch làn ở đầu cảnh ----------
    p = Page("p32", PG[32])
    p.delete("LB7FpKmgGLMskPbT")
    p.replace("LBqQ4d6DlBpHvb14", "Dịch làn ở đầu cảnh vẫn còn lỗi")
    tw = 1776 * 960 / 2904
    p.image("lim_lane.jpg", 72, 290, 1776, 1776 * 370 / 2904, "Sai số độ sâu mặt đường của phương pháp đề xuất ở ba góc dịch làn còn lỗi, camera phải")
    for c, s in enumerate(("Frame 1, dịch trái 2 m: 79,8%", "Frame 1, dịch trái 3 m: 40,8%", "Frame 13, dịch phải 3 m: 58,6%")):
        p.text(s, 72 + c * (tw + 1776 * 12 / 2904), 245, tw, 24, NAVY, True, "center")
    p.text("Đề xuất, camera phải, sai số độ sâu mặt đường (xanh = báo gần, đỏ = báo xa)", 72, 525, 1200, 18, GREY)
    p.replace("LBX0hkCmHlfj3g7f",
              "9/54 góc nhìn còn sai > 15%. Nặng nhất ở đầu cảnh (camera phải, frame 0–1): mỗi điểm đường ở đoạn này chỉ "
              "được khoảng 11 ảnh train nhìn thấy.\n"
              "Lỗi còn lại là báo gần, trong khi camera ảo chỉ phạt báo xa và chỉ tập dịch 0,5–2 m.\n"
              "Frame 13 dịch phải 3 m: mọi mô hình, kể cả bản đầu, đều sai khoảng 57%; nhiều khả năng do vật che thật mà D* không biết.")
    p.move("LBX0hkCmHlfj3g7f", 570, 72)
    p.width("LBX0hkCmHlfj3g7f", 1720)
    p.fmt("LBX0hkCmHlfj3g7f", font_size=32)
    p.save()

    # ---------- 33: giả định ----------
    p = Page("p33", PG[33])
    p.replace("LB18yPtsm6qWkDrQ", "Giả định và giới hạn đánh giá")
    p.replace("LBYkTrHYFshMDkP2",
              "Cần lidar và phụ thuộc mặt nạ SegFormer.\n"
              "Mỗi vị trí chỉ có một độ cao, nên chưa xử lý được cầu vượt.\n"
              "Chưa xét đến các trường hợp mặt đường bị sụt lún hoặc có hố sâu bất ngờ.\n"
              "Chỉ đánh giá trên một scene (084), một seed; mô hình chốt được chọn sau khi xem kết quả trên chính scene này.\n"
              "Các tham số (λ = 0,1, ngưỡng 10 cm, khoảng dịch 0,5–2 m) chưa được tinh chỉnh.")
    p.width("LBYkTrHYFshMDkP2", 1780)
    p.save()

    # ---------- 35: kết luận ----------
    p = Page("p35", PG[35])
    p.replace("LBxmNvRLRKbSpSjd",
              "SplatAD render ảnh đúng nhưng độ sâu mặt đường sai: mặt đường đều màu, tia camera không có giám sát độ sâu, "
              "Gaussian khởi tạo nằm dưới mặt đất, và Gaussian rộng làm độ sâu báo gần khi dịch làn. Đề tài thêm giám sát "
              "độ sâu và ràng buộc hình dạng Gaussian theo bản đồ độ cao dựng từ lidar, không đổi kiến trúc.")
    G = "LBGN294NWJzddfzw"
    p.far(G, "Dựng bản đồ độ cao cục bộ: bản đồ độ cao không phẳng tuyệt đối và thay đổi dốc nhẹ theo tự nhiên của từng vùng mặt đường",
          "Độ sâu tham chiếu dày cho mặt đường: giao điểm tia camera với bản đồ độ cao cục bộ dựng từ lidar.")
    p.far(G, "Độ sâu tham chiếu dày cho mặt đường: giao điểm của tia camera với bản đồ độ cao lidar, chỉ áp cho pixel đường.",
          "Loss hình học theo độ dốc thật: loss dẹt, loss pháp tuyến và loss độ rộng cho Gaussian mặt đường.")
    p.far(G, "Loss hình học theo độ dốc thật: loss độ dẹt và loss pháp tuyến, với pháp tuyến cục bộ lấy từ bản đồ độ cao.",
          "Camera ảo: giám sát độ sâu ở góc dịch làn mà không cần ảnh thật.")
    p.replace("LBbtj4f7j6ryZbWY",
              "Mặt đường gần xe đúng độ sâu cả ở vị trí thật (Bad₁₅ dưới 3%) lẫn khi dịch làn (67,9% → 7,8%). "
              "Đánh đổi chính: LPIPS xấu hơn nhẹ (+0,015) vì mặt đường mịn hơn.")
    p.save()


def appendix(pid):
    """Trang phụ lục (mới, cuối deck): ablation."""
    p = Page("pA", pid)
    p.img.append({"type": "insert_fill", "page_id": pid, "asset_type": "image", "asset_id": "MAGYdo1wtPE", "alt_text": "nền",
                  "left": -35.06, "top": -105.66, "width": 1990.12, "height": 621.08, "opacity": 0.44})
    p.rect(0, 0, 1728, 108, NAVY); p.rect(1615.5, 0, 304.5, 108, BLUE)
    p.text("Phụ lục", 108, 30, 767, 40, "#ffffff", True, lh=1.4)
    p.text("Vai trò của loss độ rộng và camera ảo", 72, 138, 1500, 42.6667, TEXT, True, lh=1.6)
    p.text("Camera phải dịch trái 3 m: % pixel đường sai > 15% (frame eval)", 72, 210, 1100, 22, GREY)
    p.rect(1200, 216, 22, 22, NAVY); p.text("4 frame đầu", 1230, 208, None, 22, TEXT)
    p.rect(1420, 216, 22, 22, LIGHT); p.text("các frame sau", 1450, 208, None, 22, TEXT)
    p.text("LPIPS", 1650, 250, 120, 22, NAVY, True, "center")
    rows = (("Bản đầu", 84.7, 12.9, "0,273"), ("+ camera ảo", 89.2, 19.1, "0,274"),
            ("+ loss độ rộng (chỉ lớp mặt đường)", 38.0, 7.5, "0,274"),
            ("+ loss độ rộng (lớp mặt) + camera ảo", 50.3, 4.0, "0,274"),
            ("+ loss độ rộng (cả dưới mặt đường) + camera ảo = Đề xuất", 15.4, 1.9, "0,277"))
    X0, K = 700, 8.0
    for i, (lab, a, b, lp) in enumerate(rows):
        y = 290 + i * 98
        last = i == len(rows) - 1
        p.text(lab, 72, y + 8, 600, 24, GREEN if last else TEXT, last)
        for k, (v, col) in enumerate(((a, NAVY), (b, LIGHT))):
            p.rect(X0, y + k * 36, max(v * K, 3), 30, GREEN if (last and k == 0) else col)
            p.text(f"{v:.1f}".replace(".", ","), X0 + v * K + 10, y + k * 36 + 2, 90, 20, TEXT, last)
        p.text(lp, 1650, y + 20, 120, 22, TEXT, last, "center")
    p.rect(X0, 285, 2, 5 * 98 - 20, GREY)
    p.text("Chỉ thêm camera ảo không đủ: Gaussian mặt đường vẫn rộng nên độ sâu theo tâm vẫn báo gần.\n"
           "Thu nhỏ Gaussian lớp mặt giảm mạnh lỗi (84,7 → 38,0%), nhưng tia lọt xuống lớp Gaussian rộng nằm dưới mặt đường; "
           "cần ràng buộc cả lớp này.\n"
           "Ghép đủ: đầu cảnh 84,7 → 15,4%, các frame sau 12,9 → 1,9%; LPIPS kém hơn bản đầu 0,004.", 72, 790, 1720, 26, TEXT)
    p.text("Các biến thể được chạy và chọn trên cùng scene 084: đây là kết quả thăm dò, không phải thí nghiệm đặt trước.",
           72, 990, 1600, 17, GREY, italic=True)
    p.save()


def fmt_ops(key, resp):
    """Sinh format_text cho chữ mới: so khớp nội dung chữ trong phản hồi edit-design (file JSON)."""
    texts = json.load(open(OUT / f"{key}_texts.json", encoding="utf-8"))
    d = json.load(open(resp, encoding="utf-8"))
    pages = d.get("design_content", d).get("pages", []) if isinstance(d, dict) else []
    els = [e for pg in pages for e in pg.get("elements", []) if e.get("type") == "text"]
    by = {}
    for e in els:
        s = "".join(r["characters"] for r in e.get("textRegions", []))
        by.setdefault(s, []).append(e)
    ops, miss = [], []
    for t in texts:
        cand = by.get(t["text"]) or by.get(t["text"] + "\n")
        if not cand:
            miss.append(t["text"]); continue
        e = cand.pop()   # phần tử mới nhất có cùng nội dung
        fm = {"font_size": int(round(t["size"])) if t["size"] == int(t["size"]) else int(round(t["size"])),
              "color": t["color"], "font_weight": "bold" if t["bold"] else "normal", "line_height": t["lh"]}
        if t["italic"]:
            fm["font_style"] = "italic"
        if t["align"] != "start":
            fm["text_align"] = t["align"]
        ops.append({"type": "format_text", "locator_id": e["locator_id"], "formatting": fm})
    json.dump(ops, open(OUT / f"{key}_step2.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(key, len(ops), "format ops; thiếu:", miss)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fmt":
        fmt_ops(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == "appendix":
        appendix(sys.argv[2])
    else:
        build()


def fmt_order(key, pid, ids):
    """Như fmt_ops nhưng nhận danh sách id phần tử chữ mới theo đúng thứ tự trong <key>_texts.json."""
    texts = json.load(open(OUT / f"{key}_texts.json", encoding="utf-8"))
    assert len(texts) == len(ids), (len(texts), len(ids))
    ops = []
    for t, i in zip(texts, ids):
        fm = {"font_size": int(round(t["size"])), "color": t["color"], "font_weight": "bold" if t["bold"] else "normal",
              "line_height": t["lh"]}
        if t["italic"]:
            fm["font_style"] = "italic"
        if t["align"] != "start":
            fm["text_align"] = t["align"]
        ops.append({"type": "format_text", "locator_id": f"{pid}-{i}", "formatting": fm})
    json.dump(ops, open(OUT / f"{key}_step2.json", "w", encoding="utf-8"), ensure_ascii=True)
    print(key, len(ops), "format ops")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "order":
    fmt_order(sys.argv[2], sys.argv[3], sys.argv[4].split(","))
